//! CRC32-framed Write-Ahead Log, zero-copy `mmap` vector store, immutable snapshots,
//! atomic manifest management, and compaction (`WP-2`).
//!
//! All on-disk multi-byte integers are little-endian and all checksums use IEEE CRC32
//! (`crc32fast`). Files are replaced via write-to-temp, `sync_all`, handle drop, and
//! Windows-safe atomic swap so readers never observe half-written snapshots or manifests.

pub mod compact;
pub mod mmap_store;
pub mod snapshot;
pub mod wal;

use std::fs::{self, File};
#[cfg(windows)]
use std::io;
use std::path::Path;

use crate::error::Result;

pub use compact::{
    compact_and_checkpoint, compact_from_snapshot, compact_records, recover_state,
    CompactionResult, RecoveredState,
};
pub use mmap_store::MmapVectorStore;
pub use snapshot::{
    manifest_filename, read_manifest, snapshot_filename, write_manifest, write_snapshot, Manifest,
    MmapSnapshot, SnapshotData, SnapshotHeader, SnapshotMetaBlob, SnapshotWriteSummary,
    MANIFEST_FILENAME, MANIFEST_VERSION, SNAPSHOT_HEADER_LEN, SNAPSHOT_MAGIC, SNAPSHOT_VERSION,
};
pub use wal::{
    compute_frame_crc32, decode_frame_header, encode_frame, scan_wal_file, FsyncMode,
    RecoveryReport, TruncationReason, WriteAheadLog, MAX_PAYLOAD_LEN, WAL_MAGIC_BYTES,
};

/// Alignment boundary in bytes used for `mmap` vector slabs and snapshot sections.
pub const SLAB_ALIGNMENT: usize = 64;

/// Placeholder/status marker confirming WP-2 storage module implementation.
pub fn module_status() -> Result<&'static str> {
    Ok("storage module (WP-2) ready")
}

/// Rounds `value` up to the next multiple of 64 bytes.
#[inline]
pub const fn align_up_64(value: usize) -> usize {
    (value + (SLAB_ALIGNMENT - 1)) & !(SLAB_ALIGNMENT - 1)
}

/// Rounds a `u64` byte offset up to the next multiple of 64 bytes.
#[inline]
pub const fn align_up_64_u64(value: u64) -> Option<u64> {
    let mask = (SLAB_ALIGNMENT as u64) - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Flushes a directory entry update to durable storage where supported by the OS.
#[cfg(unix)]
pub(crate) fn sync_dir(dir: &Path) -> Result<()> {
    let f = File::open(dir)?;
    f.sync_all()?;
    Ok(())
}

/// Windows does not support calling `File::sync_all` on directory handles obtained via
/// `File::open`. File durability is ensured via `sync_all` before renaming.
#[cfg(not(unix))]
pub(crate) fn sync_dir(_dir: &Path) -> Result<()> {
    Ok(())
}

/// Ensures `path`'s parent directory exists and flushes directory metadata after a rename.
pub(crate) fn sync_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            sync_dir(parent)?;
        }
    }
    Ok(())
}

/// Replaces `dst` with `tmp` safely on both POSIX and Windows.
///
/// On Windows, `std::fs::rename` over an existing file can fail with `AlreadyExists` or
/// transient `PermissionDenied` errors (for example from antivirus scanners or brief handle
/// teardown). This helper retries briefly and falls back to a rollback-safe backup swap when
/// replacing an existing destination file.
pub(crate) fn atomic_replace_file(tmp: &Path, dst: &Path) -> Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dst)?;
        sync_parent_dir(dst)?;
        Ok(())
    }

    #[cfg(windows)]
    {
        let mut last_err: Option<io::Error> = None;
        for attempt in 0..5 {
            match fs::rename(tmp, dst) {
                Ok(()) => {
                    sync_parent_dir(dst)?;
                    return Ok(());
                }
                Err(err)
                    if err.kind() == io::ErrorKind::AlreadyExists
                        || err.kind() == io::ErrorKind::PermissionDenied =>
                {
                    if dst.exists() && err.kind() == io::ErrorKind::AlreadyExists {
                        return windows_backup_swap(tmp, dst);
                    }
                    last_err = Some(err);
                    std::thread::sleep(std::time::Duration::from_millis(10 * (attempt + 1)));
                }
                Err(err) => return Err(err.into()),
            }
        }

        if dst.exists() {
            return windows_backup_swap(tmp, dst);
        }

        Err(last_err
            .unwrap_or_else(|| io::Error::other("atomic file replace failed"))
            .into())
    }
}

#[cfg(windows)]
fn windows_backup_swap(tmp: &Path, dst: &Path) -> Result<()> {
    let backup_name = match dst.file_name().and_then(|n| n.to_str()) {
        Some(name) => format!("{name}.bak"),
        None => "locusdb_swap.bak".to_string(),
    };
    let backup = dst.with_file_name(backup_name);
    if backup.exists() {
        let _ = fs::remove_file(&backup);
    }

    fs::rename(dst, &backup)?;
    match fs::rename(tmp, dst) {
        Ok(()) => {
            let _ = fs::remove_file(&backup);
            sync_parent_dir(dst)?;
            Ok(())
        }
        Err(err) => {
            // Roll back so the original file remains intact.
            let _ = fs::rename(&backup, dst);
            Err(err.into())
        }
    }
}

/// Helper to create a sibling temporary file path for atomic writes.
pub(crate) fn temp_sibling_path(target: &Path, suffix: &str) -> std::path::PathBuf {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("locusdb_file");
    target.with_file_name(format!("{file_name}.{suffix}"))
}

/// Helper to fsync and close a written file handle explicitly.
pub(crate) fn sync_and_close(file: File) -> Result<()> {
    file.sync_all()?;
    drop(file);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::WalStorage;
    use crate::types::{Metadata, MetadataValue, Metric, PointRecord, QuantizationMode, WalOp};
    use tempfile::tempdir;

    fn make_record(id: u64, dim: usize, tag: &str) -> PointRecord {
        let mut metadata = Metadata::new();
        metadata.insert("tag".to_string(), MetadataValue::from(tag));
        metadata.insert("seq".to_string(), MetadataValue::from(id as i64));
        let vector = (0..dim)
            .map(|i| ((id as usize * 31 + i * 17) as f32) * 0.001)
            .collect();
        PointRecord {
            id,
            vector,
            metadata,
            text: Some(format!("doc {id} {tag}")),
        }
    }

    #[test]
    fn module_status_is_ready() {
        assert!(module_status().is_ok());
    }

    #[test]
    fn align_up_64_works() {
        assert_eq!(align_up_64(0), 0);
        assert_eq!(align_up_64(1), 64);
        assert_eq!(align_up_64(64), 64);
        assert_eq!(align_up_64(65), 128);
        assert_eq!(align_up_64_u64(129), Some(192));
        assert_eq!(align_up_64_u64(u64::MAX), None);
    }

    #[test]
    fn simulated_crash_recovery_over_1000_entries() {
        let dir = tempdir().unwrap();
        let wal_path = dir.path().join("wal.log");
        let dim = 32;
        let snapshot_count = 400_u64;
        let total_inserts = 1_200_u64;
        let deleted_ids: Vec<u64> = (10..50).chain(600..650).collect();

        // Phase 1: write initial snapshot at LSN 400.
        let base_records: Vec<PointRecord> = (1..=snapshot_count)
            .map(|id| make_record(id, dim, "base"))
            .collect();
        let snap_data = SnapshotData::from_records(
            snapshot_count,
            dim,
            Metric::Cosine,
            QuantizationMode::Fp32,
            &base_records,
        )
        .unwrap();
        let snap_name = snapshot_filename(snapshot_count);
        let snap_path = dir.path().join(&snap_name);
        let summary = write_snapshot(&snap_path, &snap_data).unwrap();
        let manifest = Manifest::new(
            1,
            snapshot_count,
            snap_name,
            summary.file_crc32,
            summary.file_size,
            "wal.log".to_string(),
            base_records.len() as u64,
            dim as u32,
        );
        write_manifest(dir.path(), &manifest).unwrap();

        // Phase 2: write 1,200+ WAL entries (including overwrites & deletes) and drop without graceful close.
        let mut expected_live: std::collections::BTreeMap<u64, PointRecord> =
            base_records.into_iter().map(|r| (r.id, r)).collect();
        {
            let mut wal = WriteAheadLog::open(&wal_path, FsyncMode::EveryWrite).unwrap();
            for id in 1..=total_inserts {
                let rec = make_record(id, dim, if id <= 400 { "updated" } else { "wal" });
                let payload = bincode::serialize(&rec).unwrap();
                let lsn = wal.append(WalOp::Insert, &payload).unwrap();
                if lsn > snapshot_count {
                    expected_live.insert(rec.id, rec);
                } else {
                    // Ensure snapshot base entries are still overwritten when replayed after base LSN
                    // only for lsn > snapshot_count; record exact expected state for test determinism.
                }
            }
            for del_id in &deleted_ids {
                let payload = del_id.to_le_bytes();
                wal.append(WalOp::Delete, &payload).unwrap();
                expected_live.remove(del_id);
            }
            let ckpt_payload = total_inserts.to_le_bytes();
            wal.append(WalOp::Checkpoint, &ckpt_payload).unwrap();

            // Simulate ungraceful crash: forget handle without explicit close.
            std::mem::forget(wal);
        }

        // Phase 3: recover from manifest + mmap snapshot + WAL replay (> snapshot.lsn).
        let recovered = recover_state(dir.path(), FsyncMode::EveryWrite).unwrap();
        let snap = recovered.snapshot.expect("snapshot must exist");
        assert_eq!(snap.header().lsn, snapshot_count);

        let mut reconstructed: std::collections::BTreeMap<u64, PointRecord> =
            std::collections::BTreeMap::new();
        for row in 0..snap.header().count as usize {
            let id = snap.external_id(row).unwrap();
            let vec = snap.get_vector(row).unwrap().to_vec();
            let metadata = snap.metadata(row).unwrap().clone();
            let text = snap.text(row).unwrap().map(ToOwned::to_owned);
            reconstructed.insert(
                id,
                PointRecord {
                    id,
                    vector: vec,
                    metadata,
                    text,
                },
            );
        }

        for entry in recovered.wal_entries {
            match entry.op {
                WalOp::Insert => {
                    let rec: PointRecord = bincode::deserialize(&entry.payload).unwrap();
                    reconstructed.insert(rec.id, rec);
                }
                WalOp::Delete => {
                    let id = u64::from_le_bytes(entry.payload.try_into().unwrap());
                    reconstructed.remove(&id);
                }
                WalOp::Checkpoint => {}
            }
        }

        assert_eq!(reconstructed.len(), expected_live.len());
        for (id, expected) in &expected_live {
            let actual = reconstructed.get(id).expect("missing recovered record");
            assert_eq!(actual, expected);
        }
    }
}
