//! Runnable Axum HTTP shard node server supporting both Primary and Replica roles.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use locusdb_core::collection::LocusDb;
use locusdb_core::{
    CollectionConfig, CollectionStats, ExternalId, PointRecord, SearchHit, SearchRequest,
};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::{watch, Mutex};
use tokio::task::JoinHandle;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::error::{ClusterError, Result};
use crate::replication::{
    ReplicaState, ReplicatedOp, ReplicationLog, ReplicationPuller, ReplicationPullerConfig,
    WalStreamResponse, WalWatermarkResponse, DEFAULT_POLL_INTERVAL, DEFAULT_REPLICATION_BATCH_SIZE,
    DEFAULT_WAIT_TIMEOUT,
};

/// Operating role of a [`ShardNode`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    /// Authoritative writable shard node that records mutations in its replication log.
    Primary { shard_id: u32 },
    /// Read-only replica that streams WAL entries from its configured primary node.
    Replica { shard_id: u32, primary_url: String },
}

impl NodeRole {
    pub fn shard_id(&self) -> u32 {
        match self {
            Self::Primary { shard_id } | Self::Replica { shard_id, .. } => *shard_id,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Primary { .. } => "primary",
            Self::Replica { .. } => "replica",
        }
    }

    pub fn is_primary(&self) -> bool {
        matches!(self, Self::Primary { .. })
    }
}

/// Configuration used to open and run a [`ShardNode`].
#[derive(Clone, Debug)]
pub struct ShardNodeConfig {
    pub node_id: String,
    pub role: NodeRole,
    pub data_dir: PathBuf,
    pub poll_interval: Duration,
    pub replication_batch_size: usize,
    pub default_wait_timeout: Duration,
}

impl ShardNodeConfig {
    pub fn primary(
        node_id: impl Into<String>,
        shard_id: u32,
        data_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            role: NodeRole::Primary { shard_id },
            data_dir: data_dir.into(),
            poll_interval: DEFAULT_POLL_INTERVAL,
            replication_batch_size: DEFAULT_REPLICATION_BATCH_SIZE,
            default_wait_timeout: DEFAULT_WAIT_TIMEOUT,
        }
    }

    pub fn replica(
        node_id: impl Into<String>,
        shard_id: u32,
        primary_url: impl Into<String>,
        data_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            role: NodeRole::Replica {
                shard_id,
                primary_url: primary_url.into().trim_end_matches('/').to_string(),
            },
            data_dir: data_dir.into(),
            poll_interval: DEFAULT_POLL_INTERVAL,
            replication_batch_size: DEFAULT_REPLICATION_BATCH_SIZE,
            default_wait_timeout: DEFAULT_WAIT_TIMEOUT,
        }
    }
}

struct ShardNodeInner {
    node_id: String,
    role: NodeRole,
    db: Arc<LocusDb>,
    replication_log: Arc<ReplicationLog>,
    replica_state: Option<Arc<ReplicaState>>,
    write_lock: Mutex<()>,
    poll_interval: Duration,
    replication_batch_size: usize,
    default_wait_timeout: Duration,
}

/// Shared handle to a LocusDB shard node instance.
#[derive(Clone)]
pub struct ShardNode {
    inner: Arc<ShardNodeInner>,
}

/// Live shard node server bound to a local TCP socket.
pub struct RunningNode {
    pub addr: SocketAddr,
    pub node: ShardNode,
    shutdown_tx: watch::Sender<bool>,
    server_handle: JoinHandle<std::io::Result<()>>,
    puller_handle: Option<JoinHandle<()>>,
}

impl RunningNode {
    /// Base HTTP URL (`http://{addr}`) for this running node.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Gracefully stops the HTTP server and background replication puller.
    pub async fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.puller_handle {
            let _ = handle.await;
        }
        let _ = self.server_handle.await;
    }
}

/// Response for `GET /health`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeHealthResponse {
    pub status: String,
    pub node_id: String,
    pub shard_id: u32,
    pub role: String,
}

/// Response for `GET /internal/status`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeStatusResponse {
    pub node_id: String,
    pub shard_id: u32,
    pub role: String,
    pub current_lsn: u64,
    pub primary_lsn: Option<u64>,
    pub replication_lag: Option<u64>,
    pub collections: Vec<CollectionStats>,
}

/// Response for `POST /internal/collections`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateCollectionNodeResponse {
    pub stats: CollectionStats,
    pub lsn: u64,
}

/// Response for `DELETE /internal/collections/:name`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropCollectionNodeResponse {
    pub deleted: bool,
    pub lsn: u64,
}

/// Response for `POST /internal/collections/:name/points/batch`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertBatchNodeResponse {
    pub inserted: usize,
    pub lsn: u64,
}

/// Response for `DELETE /internal/collections/:name/points/:id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePointNodeResponse {
    pub deleted: bool,
    pub lsn: u64,
}

/// Query string supporting optional read-your-writes waiting (`min_lsn`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ReadConsistencyQuery {
    #[serde(default)]
    pub min_lsn: Option<u64>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Query string for `GET /internal/wal/since/:lsn`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct WalSinceQuery {
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Search payload accepted by `POST /internal/collections/:name/search`.
///
/// Flattens [`SearchRequest`] so plain search requests and requests specifying
/// `min_lsn` both deserialize seamlessly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardSearchRequest {
    #[serde(flatten)]
    pub request: SearchRequest,
    #[serde(default)]
    pub min_lsn: Option<u64>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

impl ShardNode {
    /// Opens the underlying [`LocusDb`] and replication state for a shard node.
    pub fn open(config: ShardNodeConfig) -> Result<Self> {
        std::fs::create_dir_all(&config.data_dir)?;
        let db = Arc::new(LocusDb::open(&config.data_dir)?);

        let (replication_log, replica_state) = match &config.role {
            NodeRole::Primary { .. } => {
                let log_path = config.data_dir.join("replication_log.ndjson");
                (Arc::new(ReplicationLog::open(log_path)?), None)
            }
            NodeRole::Replica { .. } => {
                let state_path = config.data_dir.join("replica_state.json");
                let state = Arc::new(ReplicaState::open(state_path)?);
                (Arc::new(ReplicationLog::in_memory()), Some(state))
            }
        };

        Ok(Self {
            inner: Arc::new(ShardNodeInner {
                node_id: config.node_id,
                role: config.role,
                db,
                replication_log,
                replica_state,
                write_lock: Mutex::new(()),
                poll_interval: config.poll_interval,
                replication_batch_size: config.replication_batch_size,
                default_wait_timeout: config.default_wait_timeout,
            }),
        })
    }

    pub fn node_id(&self) -> &str {
        &self.inner.node_id
    }

    pub fn role(&self) -> &NodeRole {
        &self.inner.role
    }

    pub fn shard_id(&self) -> u32 {
        self.inner.role.shard_id()
    }

    pub fn db(&self) -> &Arc<LocusDb> {
        &self.inner.db
    }

    pub fn current_lsn(&self) -> u64 {
        match &self.inner.replica_state {
            Some(state) => state.applied_lsn(),
            None => self.inner.replication_log.current_lsn(),
        }
    }

    pub fn primary_lsn(&self) -> Option<u64> {
        match &self.inner.replica_state {
            Some(state) => Some(state.known_primary_lsn()),
            None => Some(self.inner.replication_log.current_lsn()),
        }
    }

    pub fn replication_lag(&self) -> Option<u64> {
        match &self.inner.replica_state {
            Some(state) => Some(state.replication_lag()),
            None => Some(0),
        }
    }

    /// Waits until this node has committed/applied at least `min_lsn`.
    pub async fn wait_for_lsn(&self, min_lsn: u64, timeout: Duration) -> Result<u64> {
        match &self.inner.replica_state {
            Some(state) => state.wait_for_lsn(min_lsn, timeout).await,
            None => {
                self.inner
                    .replication_log
                    .wait_for_lsn(min_lsn, timeout)
                    .await
            }
        }
    }

    /// Spawns the background WAL puller if this node is a replica.
    pub fn start_replication(&self, shutdown_rx: watch::Receiver<bool>) -> Option<JoinHandle<()>> {
        match (&self.inner.role, &self.inner.replica_state) {
            (NodeRole::Replica { primary_url, .. }, Some(state)) => {
                let cfg = ReplicationPullerConfig {
                    primary_url: primary_url.clone(),
                    poll_interval: self.inner.poll_interval,
                    batch_size: self.inner.replication_batch_size,
                    request_timeout: Duration::from_secs(5),
                };
                Some(ReplicationPuller::spawn(
                    cfg,
                    Arc::clone(&self.inner.db),
                    Arc::clone(state),
                    shutdown_rx,
                ))
            }
            _ => None,
        }
    }

    /// Builds the Axum HTTP [`Router`] exposing all shard node endpoints.
    pub fn router(&self) -> Router {
        Router::new()
            .route("/health", get(health))
            .route("/internal/status", get(status))
            .route("/internal/wal/watermark", get(wal_watermark))
            .route("/internal/wal/since/:lsn", get(wal_since))
            .route("/internal/collections", post(create_collection))
            .route("/internal/collections/:name", delete(drop_collection))
            .route("/internal/collections/:name/stats", get(collection_stats))
            .route(
                "/internal/collections/:name/points/batch",
                post(upsert_batch),
            )
            .route(
                "/internal/collections/:name/points/:id",
                get(get_point).delete(delete_point),
            )
            .route("/internal/collections/:name/search", post(search))
            .layer(CorsLayer::permissive())
            .layer(TraceLayer::new_for_http())
            .with_state(self.clone())
    }

    /// Binds to `addr`, spawns replication (if replica), and serves HTTP until shutdown.
    pub async fn spawn(self, addr: SocketAddr) -> Result<RunningNode> {
        let listener = TcpListener::bind(addr).await?;
        let bound_addr = listener.local_addr()?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let puller_handle = self.start_replication(shutdown_rx.clone());
        let router = self.router();
        let mut server_shutdown = shutdown_rx;

        let server_handle = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = server_shutdown.changed().await;
                })
                .await
        });

        Ok(RunningNode {
            addr: bound_addr,
            node: self,
            shutdown_tx,
            server_handle,
            puller_handle,
        })
    }

    fn ensure_primary(&self) -> Result<()> {
        if self.inner.role.is_primary() {
            Ok(())
        } else {
            Err(ClusterError::ReadOnlyReplica {
                node_id: self.inner.node_id.clone(),
            })
        }
    }

    async fn maybe_wait_min_lsn(
        &self,
        min_lsn: Option<u64>,
        timeout_ms: Option<u64>,
    ) -> Result<()> {
        if let Some(target) = min_lsn {
            let timeout = timeout_ms
                .map(Duration::from_millis)
                .unwrap_or(self.inner.default_wait_timeout);
            self.wait_for_lsn(target, timeout).await?;
        }
        Ok(())
    }
}

async fn health(State(node): State<ShardNode>) -> Json<NodeHealthResponse> {
    Json(NodeHealthResponse {
        status: "ok".to_string(),
        node_id: node.node_id().to_string(),
        shard_id: node.shard_id(),
        role: node.role().as_str().to_string(),
    })
}

async fn status(State(node): State<ShardNode>) -> Result<Json<NodeStatusResponse>> {
    let db = Arc::clone(&node.inner.db);
    let collections = tokio::task::spawn_blocking(move || db.list_collections()).await?;
    Ok(Json(NodeStatusResponse {
        node_id: node.node_id().to_string(),
        shard_id: node.shard_id(),
        role: node.role().as_str().to_string(),
        current_lsn: node.current_lsn(),
        primary_lsn: node.primary_lsn(),
        replication_lag: node.replication_lag(),
        collections,
    }))
}

async fn wal_watermark(State(node): State<ShardNode>) -> Json<WalWatermarkResponse> {
    Json(WalWatermarkResponse {
        node_id: node.node_id().to_string(),
        shard_id: node.shard_id(),
        role: node.role().as_str().to_string(),
        current_lsn: node.current_lsn(),
        primary_lsn: node.primary_lsn(),
        replication_lag: node.replication_lag(),
    })
}

async fn wal_since(
    State(node): State<ShardNode>,
    Path(from_lsn): Path<u64>,
    Query(query): Query<WalSinceQuery>,
) -> Result<Json<WalStreamResponse>> {
    node.ensure_primary()?;
    let limit = query
        .limit
        .unwrap_or(node.inner.replication_batch_size)
        .clamp(1, 4096);
    let (entries, current_lsn, has_more) = node.inner.replication_log.since(from_lsn, limit);
    Ok(Json(WalStreamResponse {
        shard_id: node.shard_id(),
        from_lsn,
        current_lsn,
        entries,
        has_more,
    }))
}

async fn create_collection(
    State(node): State<ShardNode>,
    Json(config): Json<CollectionConfig>,
) -> Result<(StatusCode, Json<CreateCollectionNodeResponse>)> {
    node.ensure_primary()?;
    let _guard = node.inner.write_lock.lock().await;

    let db = Arc::clone(&node.inner.db);
    let log = Arc::clone(&node.inner.replication_log);
    let resp = tokio::task::spawn_blocking(move || -> Result<CreateCollectionNodeResponse> {
        let collection = db.create_collection(config.clone())?;
        let stats = collection.stats();
        let lsn = log.append(config.name.clone(), ReplicatedOp::CreateCollection(config))?;
        Ok(CreateCollectionNodeResponse { stats, lsn })
    })
    .await??;

    Ok((StatusCode::CREATED, Json(resp)))
}

async fn drop_collection(
    State(node): State<ShardNode>,
    Path(name): Path<String>,
) -> Result<Json<DropCollectionNodeResponse>> {
    node.ensure_primary()?;
    let _guard = node.inner.write_lock.lock().await;

    let db = Arc::clone(&node.inner.db);
    let log = Arc::clone(&node.inner.replication_log);
    let resp = tokio::task::spawn_blocking(move || -> Result<DropCollectionNodeResponse> {
        let deleted = db.drop_collection(&name)?;
        let lsn = if deleted {
            log.append(name, ReplicatedOp::DropCollection)?
        } else {
            log.current_lsn()
        };
        Ok(DropCollectionNodeResponse { deleted, lsn })
    })
    .await??;

    Ok(Json(resp))
}

async fn collection_stats(
    State(node): State<ShardNode>,
    Path(name): Path<String>,
    Query(consistency): Query<ReadConsistencyQuery>,
) -> Result<Json<CollectionStats>> {
    node.maybe_wait_min_lsn(consistency.min_lsn, consistency.timeout_ms)
        .await?;
    let db = Arc::clone(&node.inner.db);
    let stats = tokio::task::spawn_blocking(move || -> Result<CollectionStats> {
        let collection = db.get_collection(&name)?;
        Ok(collection.stats())
    })
    .await??;
    Ok(Json(stats))
}

async fn upsert_batch(
    State(node): State<ShardNode>,
    Path(name): Path<String>,
    Json(points): Json<Vec<PointRecord>>,
) -> Result<Json<UpsertBatchNodeResponse>> {
    node.ensure_primary()?;
    let _guard = node.inner.write_lock.lock().await;

    let db = Arc::clone(&node.inner.db);
    let log = Arc::clone(&node.inner.replication_log);
    let resp = tokio::task::spawn_blocking(move || -> Result<UpsertBatchNodeResponse> {
        let collection = db.get_collection(&name)?;
        if points.is_empty() {
            return Ok(UpsertBatchNodeResponse {
                inserted: 0,
                lsn: log.current_lsn(),
            });
        }

        let expected_dim = collection.config().dimension;
        for pt in &points {
            if pt.vector.len() != expected_dim {
                return Err(ClusterError::Core(
                    locusdb_core::LocusError::InvalidDimension {
                        expected: expected_dim,
                        actual: pt.vector.len(),
                    },
                ));
            }
        }

        let inserted = collection.upsert_batch(points.clone())?;
        let mut last_lsn = log.current_lsn();
        for pt in points {
            last_lsn = log.append(name.clone(), ReplicatedOp::Upsert(pt))?;
        }
        Ok(UpsertBatchNodeResponse {
            inserted,
            lsn: last_lsn,
        })
    })
    .await??;

    Ok(Json(resp))
}

async fn delete_point(
    State(node): State<ShardNode>,
    Path((name, id)): Path<(String, ExternalId)>,
) -> Result<Json<DeletePointNodeResponse>> {
    node.ensure_primary()?;
    let _guard = node.inner.write_lock.lock().await;

    let db = Arc::clone(&node.inner.db);
    let log = Arc::clone(&node.inner.replication_log);
    let resp = tokio::task::spawn_blocking(move || -> Result<DeletePointNodeResponse> {
        let collection = db.get_collection(&name)?;
        let deleted = collection.delete(id)?;
        let lsn = if deleted {
            log.append(name, ReplicatedOp::Delete(id))?
        } else {
            log.current_lsn()
        };
        Ok(DeletePointNodeResponse { deleted, lsn })
    })
    .await??;

    Ok(Json(resp))
}

async fn get_point(
    State(node): State<ShardNode>,
    Path((name, id)): Path<(String, ExternalId)>,
    Query(consistency): Query<ReadConsistencyQuery>,
) -> Result<Json<PointRecord>> {
    node.maybe_wait_min_lsn(consistency.min_lsn, consistency.timeout_ms)
        .await?;
    let db = Arc::clone(&node.inner.db);
    let point = tokio::task::spawn_blocking(move || -> Result<Option<PointRecord>> {
        let collection = db.get_collection(&name)?;
        Ok(collection.get(id)?)
    })
    .await??;

    match point {
        Some(record) => Ok(Json(record)),
        None => Err(ClusterError::NotFound(format!(
            "point with external id {id} not found"
        ))),
    }
}

async fn search(
    State(node): State<ShardNode>,
    Path(name): Path<String>,
    Json(req): Json<ShardSearchRequest>,
) -> Result<Json<Vec<SearchHit>>> {
    node.maybe_wait_min_lsn(req.min_lsn, req.timeout_ms).await?;
    let db = Arc::clone(&node.inner.db);
    let hits = tokio::task::spawn_blocking(move || -> Result<Vec<SearchHit>> {
        let collection = db.get_collection(&name)?;
        Ok(collection.search(&req.request)?)
    })
    .await??;
    Ok(Json(hits))
}
