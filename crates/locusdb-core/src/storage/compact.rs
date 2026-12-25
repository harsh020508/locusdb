//! Compaction, checkpointing, and combined snapshot + WAL recovery helpers.

use std::fs;
use std::path::{Path, PathBuf};

use roaring::RoaringBitmap;

use crate::error::Result;
use crate::storage::snapshot::{
    read_manifest, snapshot_filename, write_manifest, write_snapshot, Manifest, MmapSnapshot,
    SnapshotData, SnapshotHeader,
};
use crate::storage::wal::{FsyncMode, WriteAheadLog};
use crate::traits::WalStorage;
use crate::types::{Lsn, Metric, PointRecord, QuantizationMode, WalEntry, WalOp};

/// Outcome of a completed snapshot compaction and WAL truncation cycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompactionResult {
    pub generation: u64,
    pub checkpoint_lsn: Lsn,
    pub snapshot_path: PathBuf,
    pub snapshot_header: SnapshotHeader,
    pub live_count: usize,
    pub purged_tombstones: usize,
    pub old_snapshot_removed: bool,
    pub manifest: Manifest,
}

/// Combined state returned when recovering a collection directory on startup.
pub struct RecoveredState {
    pub manifest: Option<Manifest>,
    pub snapshot: Option<MmapSnapshot>,
    pub wal: WriteAheadLog,
    /// Verified WAL entries strictly newer than `snapshot.lsn` (or all entries if no snapshot).
    pub wal_entries: Vec<WalEntry>,
}

/// Recovers a storage directory by loading & validating `manifest.json`, mapping the active
/// snapshot (if present), opening the WAL (auto-truncating any torn tail), and returning all
/// verified WAL entries with `lsn > snapshot.lsn`.
pub fn recover_state(data_dir: &Path, fsync_mode: FsyncMode) -> Result<RecoveredState> {
    fs::create_dir_all(data_dir)?;
    let manifest = read_manifest(data_dir)?;

    let (snapshot, wal_name, min_lsn) = match &manifest {
        Some(m) => {
            let snap_path = data_dir.join(&m.snapshot_file);
            let snap = MmapSnapshot::open(&snap_path)?;
            let base_lsn = snap.header().lsn;
            (Some(snap), m.wal_file.clone(), base_lsn)
        }
        None => (None, "wal.log".to_string(), 0),
    };

    let wal_path = data_dir.join(&wal_name);
    let mut wal = WriteAheadLog::open_with_min_lsn(&wal_path, fsync_mode, min_lsn)?;
    let wal_entries = wal.recover_after(min_lsn)?;

    Ok(RecoveredState {
        manifest,
        snapshot,
        wal,
        wal_entries,
    })
}

/// Writes a clean compacted snapshot from live records (purging tombstones), atomically
/// updates `manifest.json`, truncates WAL entries `<= checkpoint_lsn`, and removes the
/// superseded snapshot file when safe.
#[allow(clippy::too_many_arguments)]
pub fn compact_records(
    data_dir: &Path,
    wal: &mut WriteAheadLog,
    dim: usize,
    metric: Metric,
    quant: QuantizationMode,
    live_records: &[PointRecord],
    purged_tombstones: usize,
    checkpoint_lsn: Lsn,
    index_blob: Vec<u8>,
) -> Result<CompactionResult> {
    fs::create_dir_all(data_dir)?;

    let prev_manifest = read_manifest(data_dir)?;
    let prev_gen = prev_manifest.as_ref().map(|m| m.generation).unwrap_or(0);
    let old_snapshot_file = prev_manifest.map(|m| m.snapshot_file);
    let generation = prev_gen + 1;

    let mut snap_data =
        SnapshotData::from_records(checkpoint_lsn, dim, metric, quant, live_records)?;
    snap_data.index_blob = index_blob;

    let new_snapshot_file = snapshot_filename(checkpoint_lsn);
    let snapshot_path = data_dir.join(&new_snapshot_file);
    let summary = write_snapshot(&snapshot_path, &snap_data)?;

    let wal_file = wal
        .path()
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("wal.log")
        .to_string();

    let manifest = Manifest::new(
        generation,
        checkpoint_lsn,
        new_snapshot_file.clone(),
        summary.file_crc32,
        summary.file_size,
        wal_file,
        live_records.len() as u64,
        summary.header.dim,
    );

    // Commit point: atomically swap manifest.json BEFORE truncating the WAL.
    write_manifest(data_dir, &manifest)?;

    // Ensure high-water LSN is preserved even if the WAL truncates down to empty.
    wal.ensure_min_lsn(checkpoint_lsn);
    wal.truncate_before(checkpoint_lsn.saturating_add(1))?;

    let mut old_snapshot_removed = false;
    if let Some(old_name) = old_snapshot_file {
        if old_name != new_snapshot_file {
            let old_path = data_dir.join(&old_name);
            if old_path.exists() && fs::remove_file(&old_path).is_ok() {
                old_snapshot_removed = true;
            }
        }
    }

    Ok(CompactionResult {
        generation,
        checkpoint_lsn,
        snapshot_path,
        snapshot_header: summary.header,
        live_count: live_records.len(),
        purged_tombstones,
        old_snapshot_removed,
        manifest,
    })
}

/// Appends a [`WalOp::Checkpoint`] marker to `wal` and compacts `live_records` at the
/// newly assigned checkpoint LSN.
#[allow(clippy::too_many_arguments)]
pub fn compact_and_checkpoint(
    data_dir: &Path,
    wal: &mut WriteAheadLog,
    dim: usize,
    metric: Metric,
    quant: QuantizationMode,
    live_records: &[PointRecord],
    purged_tombstones: usize,
    index_blob: Vec<u8>,
) -> Result<CompactionResult> {
    let payload = (live_records.len() as u64).to_le_bytes();
    let checkpoint_lsn = wal.append(WalOp::Checkpoint, &payload)?;
    wal.sync()?;
    compact_records(
        data_dir,
        wal,
        dim,
        metric,
        quant,
        live_records,
        purged_tombstones,
        checkpoint_lsn,
        index_blob,
    )
}

/// Compacts an existing [`MmapSnapshot`] by value, purging both embedded tombstones and
/// `extra_tombstones`, then explicitly drops the Windows `mmap` handle before removing the
/// superseded snapshot file.
pub fn compact_from_snapshot(
    data_dir: &Path,
    snapshot: MmapSnapshot,
    extra_tombstones: &RoaringBitmap,
    wal: &mut WriteAheadLog,
    checkpoint_lsn: Lsn,
) -> Result<CompactionResult> {
    let header = *snapshot.header();
    let mut combined_tombstones = snapshot.tombstones().clone();
    combined_tombstones |= extra_tombstones;

    let mut live_records = Vec::new();
    let mut purged_tombstones = 0_usize;
    for row_idx in 0..snapshot.row_count() {
        if combined_tombstones.contains(row_idx as u32) {
            purged_tombstones += 1;
            continue;
        }
        if let Some(vec) = snapshot.get_vector(row_idx) {
            live_records.push(PointRecord {
                id: snapshot.meta().external_ids[row_idx],
                vector: vec.to_vec(),
                metadata: snapshot.meta().metadata[row_idx].clone(),
                text: snapshot.meta().texts[row_idx].clone(),
            });
        }
    }
    let index_blob = snapshot.meta().index_blob.clone();

    // Explicitly unmap before writing the new manifest and attempting old-file deletion (Windows).
    drop(snapshot);

    compact_records(
        data_dir,
        wal,
        header.dim as usize,
        header.metric,
        header.quant,
        &live_records,
        purged_tombstones,
        checkpoint_lsn,
        index_blob,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::snapshot::{read_manifest, MmapSnapshot};
    use crate::types::{Metadata, MetadataValue};
    use tempfile::tempdir;

    fn sample_record(id: u64) -> PointRecord {
        let mut metadata = Metadata::new();
        metadata.insert("k".to_string(), MetadataValue::from(id as i64));
        PointRecord {
            id,
            vector: vec![id as f32, 0.5, -0.25, 1.0],
            metadata,
            text: Some(format!("item {id}")),
        }
    }

    #[test]
    fn compaction_purges_tombstones_swaps_manifest_and_truncates_wal() {
        let dir = tempdir().unwrap();
        let wal_path = dir.path().join("wal.log");
        let mut wal = WriteAheadLog::open(&wal_path, FsyncMode::EveryWrite).unwrap();

        let initial: Vec<PointRecord> = (1..=20).map(sample_record).collect();
        for rec in &initial {
            let bytes = bincode::serialize(rec).unwrap();
            wal.append(WalOp::Insert, &bytes).unwrap();
        }
        // Delete records 1..=5 logically.
        for del_id in 1..=5_u64 {
            wal.append(WalOp::Delete, &del_id.to_le_bytes()).unwrap();
        }
        assert_eq!(wal.last_lsn(), 25);

        // First compaction at LSN 25 with 5 purged tombstones.
        let live_gen1: Vec<PointRecord> = initial.iter().skip(5).cloned().collect();
        let r1 = compact_records(
            dir.path(),
            &mut wal,
            4,
            Metric::Cosine,
            QuantizationMode::Fp32,
            &live_gen1,
            5,
            25,
            b"idx-v1".to_vec(),
        )
        .unwrap();
        assert_eq!(r1.generation, 1);
        assert_eq!(r1.live_count, 15);
        assert_eq!(r1.purged_tombstones, 5);
        assert_eq!(wal.file_len(), 0);
        assert_eq!(wal.last_lsn(), 25);
        assert_eq!(read_manifest(dir.path()).unwrap().unwrap().generation, 1);

        // Append more writes after compaction (LSN 26, 27).
        let extra = sample_record(21);
        wal.append(WalOp::Insert, &bincode::serialize(&extra).unwrap())
            .unwrap();
        let lsn27 = wal.append(WalOp::Insert, b"future-marker").unwrap();
        assert_eq!(lsn27, 27);

        // Second compaction directly from mapped snapshot (Windows mmap-drop safety check).
        let snap1 = MmapSnapshot::open(&r1.snapshot_path).unwrap();
        let mut extra_tombstones = RoaringBitmap::new();
        extra_tombstones.insert(0);
        extra_tombstones.insert(1);
        extra_tombstones.insert(2);

        let r2 = compact_from_snapshot(dir.path(), snap1, &extra_tombstones, &mut wal, 26).unwrap();
        assert_eq!(r2.generation, 2);
        assert_eq!(r2.live_count, 12);
        assert_eq!(r2.purged_tombstones, 3);
        assert!(r2.old_snapshot_removed);
        assert!(!r1.snapshot_path.exists());
        assert!(r2.snapshot_path.exists());

        // Entry with LSN 27 (> checkpoint_lsn 26) must still be in the WAL!
        let remaining = wal.replay_from(1).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].lsn, 27);
        assert_eq!(remaining[0].payload, b"future-marker");

        // Verify manifest points to generation 2 and recover_state succeeds cleanly.
        drop(wal);
        let recovered = recover_state(dir.path(), FsyncMode::EveryWrite).unwrap();
        assert_eq!(recovered.manifest.unwrap().generation, 2);
        assert_eq!(recovered.snapshot.unwrap().row_count(), 12);
        assert_eq!(recovered.wal_entries.len(), 1);
        assert_eq!(recovered.wal_entries[0].lsn, 27);
    }

    #[test]
    fn compact_and_checkpoint_emits_marker_and_truncates() {
        let dir = tempdir().unwrap();
        let wal_path = dir.path().join("wal.log");
        let mut wal = WriteAheadLog::open(&wal_path, FsyncMode::GroupCommit).unwrap();
        let recs: Vec<PointRecord> = (1..=3).map(sample_record).collect();
        for rec in &recs {
            wal.append(WalOp::Insert, &bincode::serialize(rec).unwrap())
                .unwrap();
        }
        let res = compact_and_checkpoint(
            dir.path(),
            &mut wal,
            4,
            Metric::L2,
            QuantizationMode::Fp32,
            &recs,
            0,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(res.checkpoint_lsn, 4);
        assert_eq!(wal.last_lsn(), 4);
        assert_eq!(wal.file_len(), 0);
        let next = wal.append(WalOp::Insert, b"post").unwrap();
        assert_eq!(next, 5);
    }
}
