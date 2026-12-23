//! LSN-ordered WAL streaming replication between primary and replica shard nodes.
//!
//! Each mutating operation committed on a primary shard is appended to [`ReplicationLog`]
//! with a strictly monotonic `lsn` (`1, 2, 3, ...`) and persisted as NDJSON when file-backed.
//! Replicas run [`ReplicationPuller`], polling `GET /internal/wal/since/{applied_lsn}`,
//! applying entries idempotently to their local [`LocusDb`], and notifying waiters blocked
//! on [`ReplicaState::wait_for_lsn`] for read-your-writes / bounded staleness guarantees.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use locusdb_core::collection::LocusDb;
use locusdb_core::{CollectionConfig, ExternalId, PointRecord};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Notify};
use tokio::task::JoinHandle;

use crate::error::{ClusterError, Result};

/// Default number of WAL replication entries fetched per pull request.
pub const DEFAULT_REPLICATION_BATCH_SIZE: usize = 256;

/// Default poll interval for replica pull loops when caught up.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Default timeout for `min_lsn` read-after-write waits.
pub const DEFAULT_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Replicated state-machine operation emitted by a primary shard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplicatedOp {
    /// Create a collection on the shard.
    CreateCollection(CollectionConfig),
    /// Drop the named collection on the shard.
    DropCollection,
    /// Insert or overwrite a point record.
    Upsert(PointRecord),
    /// Delete a point by external identifier.
    Delete(ExternalId),
}

/// Single LSN-ordered replication log entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalReplicationEntry {
    /// Monotonically increasing log sequence number assigned by the primary.
    pub lsn: u64,
    /// Target collection name.
    pub collection: String,
    /// Operation payload.
    pub op: ReplicatedOp,
}

/// Response returned by `GET /internal/wal/since/:lsn`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalStreamResponse {
    pub shard_id: u32,
    pub from_lsn: u64,
    pub current_lsn: u64,
    pub entries: Vec<WalReplicationEntry>,
    pub has_more: bool,
}

/// Response returned by `GET /internal/wal/watermark`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalWatermarkResponse {
    pub node_id: String,
    pub shard_id: u32,
    pub role: String,
    pub current_lsn: u64,
    pub primary_lsn: Option<u64>,
    pub replication_lag: Option<u64>,
}

struct LogInner {
    entries: Vec<WalReplicationEntry>,
    writer: Option<BufWriter<File>>,
}

/// Append-only, LSN-ordered replication log maintained by a primary shard node.
pub struct ReplicationLog {
    inner: RwLock<LogInner>,
    current_lsn: AtomicU64,
    lsn_notify: Notify,
}

impl ReplicationLog {
    /// Creates an in-memory replication log (used by tests and replicas that do not persist WAL stream).
    pub fn in_memory() -> Self {
        Self {
            inner: RwLock::new(LogInner {
                entries: Vec::new(),
                writer: None,
            }),
            current_lsn: AtomicU64::new(0),
            lsn_notify: Notify::new(),
        }
    }

    /// Opens or creates an NDJSON-persisted replication log at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut entries = Vec::new();
        let mut last_lsn = 0u64;

        if path.exists() {
            let file = File::open(path)?;
            let reader = BufReader::new(file);
            for (line_idx, line) in reader.lines().enumerate() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<WalReplicationEntry>(trimmed) {
                    Ok(entry) => {
                        if entry.lsn > last_lsn {
                            last_lsn = entry.lsn;
                        }
                        entries.push(entry);
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = %path.display(),
                            line = line_idx + 1,
                            error = %err,
                            "skipping trailing/corrupt replication log line during recovery"
                        );
                    }
                }
            }
        }

        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            inner: RwLock::new(LogInner {
                entries,
                writer: Some(BufWriter::new(file)),
            }),
            current_lsn: AtomicU64::new(last_lsn),
            lsn_notify: Notify::new(),
        })
    }

    /// Appends a new operation, assigns the next monotonic LSN, flushes to disk if
    /// file-backed, and wakes any waiters watching `wait_for_lsn`.
    pub fn append(&self, collection: impl Into<String>, op: ReplicatedOp) -> Result<u64> {
        let mut inner = self.inner.write();
        let lsn = self.current_lsn.load(Ordering::Relaxed) + 1;
        let entry = WalReplicationEntry {
            lsn,
            collection: collection.into(),
            op,
        };

        if let Some(ref mut writer) = inner.writer {
            serde_json::to_writer(&mut *writer, &entry)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }

        inner.entries.push(entry);
        self.current_lsn.store(lsn, Ordering::Release);
        drop(inner);

        self.lsn_notify.notify_waiters();
        Ok(lsn)
    }

    /// Returns the latest committed LSN (`0` if empty).
    #[inline]
    pub fn current_lsn(&self) -> u64 {
        self.current_lsn.load(Ordering::Acquire)
    }

    /// Returns up to `max_entries` entries with `entry.lsn > after_lsn` in strict LSN order,
    /// along with `(current_lsn, has_more)`.
    pub fn since(
        &self,
        after_lsn: u64,
        max_entries: usize,
    ) -> (Vec<WalReplicationEntry>, u64, bool) {
        let inner = self.inner.read();
        let current_lsn = self.current_lsn.load(Ordering::Acquire);
        let start = inner.entries.partition_point(|e| e.lsn <= after_lsn);
        let remaining = inner.entries.len().saturating_sub(start);
        let take = remaining.min(max_entries.max(1));
        let entries = inner.entries[start..start + take].to_vec();
        let has_more = start + take < inner.entries.len();
        (entries, current_lsn, has_more)
    }

    /// Waits until `current_lsn() >= min_lsn` or `timeout` elapses.
    pub async fn wait_for_lsn(&self, min_lsn: u64, timeout: Duration) -> Result<u64> {
        wait_on_atomic_lsn(&self.current_lsn, &self.lsn_notify, min_lsn, timeout).await
    }
}

/// Persisted snapshot of replica replication progress.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistedReplicaState {
    applied_lsn: u64,
}

/// Tracks a replica's applied LSN, last observed primary LSN, and notifies readers
/// waiting for read-your-writes (`min_lsn`).
pub struct ReplicaState {
    applied_lsn: AtomicU64,
    known_primary_lsn: AtomicU64,
    notify: Notify,
    state_path: Option<PathBuf>,
}

impl ReplicaState {
    /// Creates an in-memory replica state starting at LSN `0`.
    pub fn in_memory() -> Self {
        Self {
            applied_lsn: AtomicU64::new(0),
            known_primary_lsn: AtomicU64::new(0),
            notify: Notify::new(),
            state_path: None,
        }
    }

    /// Loads or creates a persisted replica state file at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let applied_lsn = if path.exists() {
            let text = fs::read_to_string(path)?;
            let persisted: PersistedReplicaState = serde_json::from_str(&text)?;
            persisted.applied_lsn
        } else {
            0
        };

        Ok(Self {
            applied_lsn: AtomicU64::new(applied_lsn),
            known_primary_lsn: AtomicU64::new(applied_lsn),
            notify: Notify::new(),
            state_path: Some(path.to_path_buf()),
        })
    }

    /// Returns the highest LSN fully applied to the replica's local [`LocusDb`].
    #[inline]
    pub fn applied_lsn(&self) -> u64 {
        self.applied_lsn.load(Ordering::Acquire)
    }

    /// Returns the latest primary LSN reported in a WAL stream response.
    #[inline]
    pub fn known_primary_lsn(&self) -> u64 {
        self.known_primary_lsn.load(Ordering::Acquire)
    }

    /// Current replication lag (`primary_lsn - applied_lsn`, saturating at `0`).
    #[inline]
    pub fn replication_lag(&self) -> u64 {
        self.known_primary_lsn().saturating_sub(self.applied_lsn())
    }

    /// Records the latest observed primary LSN from the stream header.
    pub fn observe_primary_lsn(&self, primary_lsn: u64) {
        self.known_primary_lsn
            .fetch_max(primary_lsn, Ordering::Release);
    }

    /// Advances `applied_lsn`, persists it if configured, and wakes waiters.
    pub fn advance_applied_lsn(&self, lsn: u64) -> Result<()> {
        let prev = self.applied_lsn.fetch_max(lsn, Ordering::AcqRel);
        let current = prev.max(lsn);
        if let Some(ref path) = self.state_path {
            if current > prev {
                let tmp = path.with_extension("json.tmp");
                let json = serde_json::to_string(&PersistedReplicaState {
                    applied_lsn: current,
                })?;
                fs::write(&tmp, json)?;
                fs::rename(&tmp, path)?;
            }
        }
        self.notify.notify_waiters();
        Ok(())
    }

    /// Waits until `applied_lsn() >= min_lsn` or `timeout` elapses.
    pub async fn wait_for_lsn(&self, min_lsn: u64, timeout: Duration) -> Result<u64> {
        wait_on_atomic_lsn(&self.applied_lsn, &self.notify, min_lsn, timeout).await
    }
}

/// Race-free wait helper on an `AtomicU64` + `tokio::sync::Notify`.
async fn wait_on_atomic_lsn(
    atomic: &AtomicU64,
    notify: &Notify,
    min_lsn: u64,
    timeout: Duration,
) -> Result<u64> {
    let deadline = Instant::now() + timeout;
    loop {
        let cur = atomic.load(Ordering::Acquire);
        if cur >= min_lsn {
            return Ok(cur);
        }

        // Register waiter BEFORE re-checking `atomic` to prevent lost wakeups.
        let fut = notify.notified();
        tokio::pin!(fut);
        fut.as_mut().enable();

        let cur = atomic.load(Ordering::Acquire);
        if cur >= min_lsn {
            return Ok(cur);
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ClusterError::ReplicationTimeout {
                required_lsn: min_lsn,
                current_lsn: cur,
                timeout_ms: timeout.as_millis() as u64,
            });
        }

        if tokio::time::timeout(remaining, fut).await.is_err() {
            let final_lsn = atomic.load(Ordering::Acquire);
            if final_lsn >= min_lsn {
                return Ok(final_lsn);
            }
            return Err(ClusterError::ReplicationTimeout {
                required_lsn: min_lsn,
                current_lsn: final_lsn,
                timeout_ms: timeout.as_millis() as u64,
            });
        }
    }
}

/// Idempotently applies a single [`WalReplicationEntry`] to a local [`LocusDb`].
pub fn apply_entry(db: &LocusDb, entry: &WalReplicationEntry) -> Result<()> {
    match &entry.op {
        ReplicatedOp::CreateCollection(config) => {
            if db.get_collection(&config.name).is_ok() {
                // Already exists (replayed entry) — idempotent no-op.
                return Ok(());
            }
            db.create_collection(config.clone())?;
        }
        ReplicatedOp::DropCollection => {
            let _ = db.drop_collection(&entry.collection)?;
        }
        ReplicatedOp::Upsert(record) => {
            let collection = db.get_collection(&entry.collection)?;
            collection.upsert(record.clone())?;
        }
        ReplicatedOp::Delete(id) => {
            let collection = db.get_collection(&entry.collection)?;
            let _ = collection.delete(*id)?;
        }
    }
    Ok(())
}

/// Configuration for a replica's background WAL puller loop.
#[derive(Clone, Debug)]
pub struct ReplicationPullerConfig {
    pub primary_url: String,
    pub poll_interval: Duration,
    pub batch_size: usize,
    pub request_timeout: Duration,
}

impl ReplicationPullerConfig {
    pub fn new(primary_url: impl Into<String>) -> Self {
        Self {
            primary_url: primary_url.into().trim_end_matches('/').to_string(),
            poll_interval: DEFAULT_POLL_INTERVAL,
            batch_size: DEFAULT_REPLICATION_BATCH_SIZE,
            request_timeout: Duration::from_secs(5),
        }
    }
}

/// Background pull-based replicator running on a replica shard node.
pub struct ReplicationPuller;

impl ReplicationPuller {
    /// Spawns the async pull loop on the current Tokio runtime.
    pub fn spawn(
        config: ReplicationPullerConfig,
        db: Arc<LocusDb>,
        state: Arc<ReplicaState>,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        tokio::spawn(async move {
            let client = match reqwest::Client::builder()
                .timeout(config.request_timeout)
                .connect_timeout(Duration::from_secs(2))
                .build()
            {
                Ok(c) => c,
                Err(err) => {
                    tracing::error!(error = %err, "failed to build HTTP client for replication puller");
                    return;
                }
            };

            let primary_url = config.primary_url.trim_end_matches('/');
            tracing::info!(%primary_url, poll_ms = config.poll_interval.as_millis() as u64, "replication puller started");

            loop {
                if *shutdown_rx.borrow() {
                    break;
                }

                let after_lsn = state.applied_lsn();
                let url = format!(
                    "{primary_url}/internal/wal/since/{after_lsn}?limit={}",
                    config.batch_size
                );

                let catch_up = match client.get(&url).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        match resp.json::<WalStreamResponse>().await {
                            Ok(stream) => {
                                state.observe_primary_lsn(stream.current_lsn);
                                if stream.entries.is_empty() {
                                    false
                                } else {
                                    let mut apply_ok = true;
                                    for entry in stream.entries {
                                        if entry.lsn <= state.applied_lsn() {
                                            continue;
                                        }
                                        let entry_lsn = entry.lsn;
                                        let db_clone = Arc::clone(&db);
                                        let res = tokio::task::spawn_blocking(move || {
                                            apply_entry(&db_clone, &entry)
                                        })
                                        .await;

                                        match res {
                                            Ok(Ok(())) => {
                                                if let Err(err) =
                                                    state.advance_applied_lsn(entry_lsn)
                                                {
                                                    tracing::error!(
                                                        lsn = entry_lsn,
                                                        error = %err,
                                                        "failed to persist applied_lsn on replica"
                                                    );
                                                    apply_ok = false;
                                                    break;
                                                }
                                            }
                                            Ok(Err(err)) => {
                                                tracing::warn!(
                                                    lsn = entry_lsn,
                                                    error = %err,
                                                    "failed to apply replicated WAL entry; will retry"
                                                );
                                                apply_ok = false;
                                                break;
                                            }
                                            Err(err) => {
                                                tracing::error!(
                                                    lsn = entry_lsn,
                                                    error = %err,
                                                    "blocking task panicked while applying WAL entry"
                                                );
                                                apply_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    apply_ok && stream.has_more
                                }
                            }
                            Err(err) => {
                                tracing::warn!(%url, error = %err, "failed to decode WAL stream response");
                                false
                            }
                        }
                    }
                    Ok(resp) => {
                        tracing::warn!(%url, status = resp.status().as_u16(), "primary returned non-success for WAL stream");
                        false
                    }
                    Err(err) => {
                        tracing::warn!(%url, error = %err, "failed to poll primary WAL stream");
                        false
                    }
                };

                if catch_up {
                    tokio::task::yield_now().await;
                    continue;
                }

                tokio::select! {
                    _ = tokio::time::sleep(config.poll_interval) => {}
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }

            tracing::info!(%primary_url, applied_lsn = state.applied_lsn(), "replication puller stopped");
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    #[test]
    fn replication_log_persists_and_recovers_lsn_order() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("wal.ndjson");

        {
            let log = ReplicationLog::open(&path).unwrap();
            assert_eq!(log.current_lsn(), 0);
            let l1 = log
                .append(
                    "docs",
                    ReplicatedOp::CreateCollection(CollectionConfig::new("docs", 4)),
                )
                .unwrap();
            let l2 = log
                .append(
                    "docs",
                    ReplicatedOp::Upsert(PointRecord {
                        id: 1,
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: Some("hello".into()),
                    }),
                )
                .unwrap();
            let l3 = log.append("docs", ReplicatedOp::Delete(1)).unwrap();
            assert_eq!((l1, l2, l3), (1, 2, 3));
        }

        let recovered = ReplicationLog::open(&path).unwrap();
        assert_eq!(recovered.current_lsn(), 3);

        let (batch1, cur, has_more) = recovered.since(0, 2);
        assert_eq!(cur, 3);
        assert!(has_more);
        assert_eq!(batch1.len(), 2);
        assert_eq!(batch1[0].lsn, 1);
        assert_eq!(batch1[1].lsn, 2);

        let (batch2, cur2, has_more2) = recovered.since(2, 2);
        assert_eq!(cur2, 3);
        assert!(!has_more2);
        assert_eq!(batch2.len(), 1);
        assert_eq!(batch2[0].lsn, 3);

        // Next append continues monotonically at 4.
        let l4 = recovered
            .append("docs", ReplicatedOp::DropCollection)
            .unwrap();
        assert_eq!(l4, 4);
    }

    #[tokio::test]
    async fn replica_state_wait_for_lsn_wakes_and_times_out() {
        let state = Arc::new(ReplicaState::in_memory());
        let waiter_state = Arc::clone(&state);

        let handle = tokio::spawn(async move {
            waiter_state
                .wait_for_lsn(5, Duration::from_secs(2))
                .await
                .unwrap()
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        state.advance_applied_lsn(3).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        state.advance_applied_lsn(5).unwrap();

        assert_eq!(handle.await.unwrap(), 5);

        let err = state
            .wait_for_lsn(99, Duration::from_millis(30))
            .await
            .unwrap_err();
        assert!(matches!(err, ClusterError::ReplicationTimeout { .. }));
    }

    #[test]
    fn apply_entry_is_idempotent() {
        let dir = tempdir().unwrap();
        let db = LocusDb::open(dir.path()).unwrap();

        let create = WalReplicationEntry {
            lsn: 1,
            collection: "docs".into(),
            op: ReplicatedOp::CreateCollection(CollectionConfig::new("docs", 2)),
        };
        apply_entry(&db, &create).unwrap();
        apply_entry(&db, &create).unwrap();

        let upsert = WalReplicationEntry {
            lsn: 2,
            collection: "docs".into(),
            op: ReplicatedOp::Upsert(PointRecord {
                id: 7,
                vector: vec![0.5, 0.5],
                metadata: BTreeMap::new(),
                text: Some("rust".into()),
            }),
        };
        apply_entry(&db, &upsert).unwrap();
        apply_entry(&db, &upsert).unwrap();
        assert_eq!(db.get_collection("docs").unwrap().stats().live_count, 1);

        let del = WalReplicationEntry {
            lsn: 3,
            collection: "docs".into(),
            op: ReplicatedOp::Delete(7),
        };
        apply_entry(&db, &del).unwrap();
        apply_entry(&db, &del).unwrap();
        assert_eq!(db.get_collection("docs").unwrap().stats().live_count, 0);
    }
}
