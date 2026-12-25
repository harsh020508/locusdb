//! Immutable versioned `mmap` snapshots (`snapshot_<lsn>.locus`) and atomic `manifest.json`.
//!
//! Snapshot binary layout (all integers little-endian):
//! - **Header (128 bytes, 64-byte aligned):**
//!   `magic[8] ("LXSNAP01")`, `version u32`, `header_len u32`, `lsn u64`, `dim u32`,
//!   `metric u8`, `quant u8`, `flags u16`, `count u64`, `row_stride u64`, `vec_offset u64`,
//!   `vec_byte_len u64`, `meta_offset u64`, `meta_byte_len u64`, `total_len u64`,
//!   `payload_crc32 u32`, `reserved[32]`, `header_crc32 u32`.
//! - **Vector slab (`vec_offset..vec_offset + vec_byte_len`):**
//!   64-byte aligned rows of `dim * 4` raw `f32` bytes plus zero padding to `row_stride`.
//! - **Metadata/index blob (`meta_offset..meta_offset + meta_byte_len`):**
//!   bincode-serialized [`SnapshotMetaBlob`] (external IDs, metadata maps, texts,
//!   serialized tombstone bitmap, and opaque index state bytes).

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::mem::{align_of, size_of};
use std::path::Path;
use std::slice;

use crc32fast::Hasher;
use memmap2::{Mmap, MmapOptions};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::error::{LocusError, Result};
use crate::storage::{
    align_up_64, align_up_64_u64, atomic_replace_file, sync_and_close, temp_sibling_path,
};
use crate::types::{ExternalId, Lsn, Metadata, Metric, PointRecord, QuantizationMode};

/// Magic bytes identifying a LocusDB snapshot file.
pub const SNAPSHOT_MAGIC: [u8; 8] = *b"LXSNAP01";

/// Current snapshot binary format version.
pub const SNAPSHOT_VERSION: u32 = 1;

/// Fixed byte length of the 64-byte-aligned snapshot header.
pub const SNAPSHOT_HEADER_LEN: usize = 128;

/// Default filename for the atomic snapshot manifest.
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// Current manifest schema version.
pub const MANIFEST_VERSION: u32 = 1;

/// Returns the canonical snapshot filename for a given checkpoint LSN.
pub fn snapshot_filename(lsn: Lsn) -> String {
    format!("snapshot_{lsn}.locus")
}

/// Returns the canonical manifest filename.
pub fn manifest_filename() -> &'static str {
    MANIFEST_FILENAME
}

fn metric_to_u8(metric: Metric) -> u8 {
    match metric {
        Metric::Cosine => 0,
        Metric::Dot => 1,
        Metric::L2 => 2,
    }
}

fn metric_from_u8(val: u8) -> Result<Metric> {
    match val {
        0 => Ok(Metric::Cosine),
        1 => Ok(Metric::Dot),
        2 => Ok(Metric::L2),
        other => Err(LocusError::SnapshotCorrupt(format!(
            "unknown metric tag {other}"
        ))),
    }
}

fn quant_to_u8(quant: QuantizationMode) -> u8 {
    match quant {
        QuantizationMode::Fp32 => 0,
        QuantizationMode::Sq8 => 1,
        QuantizationMode::Binary => 2,
    }
}

fn quant_from_u8(val: u8) -> Result<QuantizationMode> {
    match val {
        0 => Ok(QuantizationMode::Fp32),
        1 => Ok(QuantizationMode::Sq8),
        2 => Ok(QuantizationMode::Binary),
        other => Err(LocusError::SnapshotCorrupt(format!(
            "unknown quantization tag {other}"
        ))),
    }
}

/// Parsed and CRC-verified header of a `.locus` snapshot file.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SnapshotHeader {
    pub version: u32,
    pub lsn: Lsn,
    pub dim: u32,
    pub metric: Metric,
    pub quant: QuantizationMode,
    pub count: u64,
    pub row_stride: u64,
    pub vec_offset: u64,
    pub vec_byte_len: u64,
    pub meta_offset: u64,
    pub meta_byte_len: u64,
    pub total_len: u64,
    pub payload_crc32: u32,
    pub header_crc32: u32,
}

impl SnapshotHeader {
    fn encode(&self) -> [u8; SNAPSHOT_HEADER_LEN] {
        let mut buf = [0u8; SNAPSHOT_HEADER_LEN];
        buf[0..8].copy_from_slice(&SNAPSHOT_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&(SNAPSHOT_HEADER_LEN as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&self.lsn.to_le_bytes());
        buf[24..28].copy_from_slice(&self.dim.to_le_bytes());
        buf[28] = metric_to_u8(self.metric);
        buf[29] = quant_to_u8(self.quant);
        buf[30..32].copy_from_slice(&0_u16.to_le_bytes());
        buf[32..40].copy_from_slice(&self.count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.row_stride.to_le_bytes());
        buf[48..56].copy_from_slice(&self.vec_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.vec_byte_len.to_le_bytes());
        buf[64..72].copy_from_slice(&self.meta_offset.to_le_bytes());
        buf[72..80].copy_from_slice(&self.meta_byte_len.to_le_bytes());
        buf[80..88].copy_from_slice(&self.total_len.to_le_bytes());
        buf[88..92].copy_from_slice(&self.payload_crc32.to_le_bytes());
        let header_crc = crc32fast::hash(&buf[0..124]);
        buf[124..128].copy_from_slice(&header_crc.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8; SNAPSHOT_HEADER_LEN]) -> Result<Self> {
        if buf[0..8] != SNAPSHOT_MAGIC {
            return Err(LocusError::SnapshotCorrupt("invalid snapshot magic".into()));
        }
        let stored_header_crc = u32::from_le_bytes([buf[124], buf[125], buf[126], buf[127]]);
        let computed_header_crc = crc32fast::hash(&buf[0..124]);
        if stored_header_crc != computed_header_crc {
            return Err(LocusError::SnapshotCorrupt(format!(
                "header CRC32 mismatch: expected 0x{stored_header_crc:08x}, got 0x{computed_header_crc:08x}"
            )));
        }

        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if version != SNAPSHOT_VERSION {
            return Err(LocusError::SnapshotCorrupt(format!(
                "unsupported snapshot version {version}"
            )));
        }
        let header_len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if header_len as usize != SNAPSHOT_HEADER_LEN {
            return Err(LocusError::SnapshotCorrupt(format!(
                "unexpected header length {header_len}"
            )));
        }

        let lsn = u64::from_le_bytes(buf[16..24].try_into().unwrap_or([0; 8]));
        let dim = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        if dim == 0 {
            return Err(LocusError::SnapshotCorrupt(
                "snapshot dim must be > 0".into(),
            ));
        }
        let metric = metric_from_u8(buf[28])?;
        let quant = quant_from_u8(buf[29])?;
        let count = u64::from_le_bytes(buf[32..40].try_into().unwrap_or([0; 8]));
        let row_stride = u64::from_le_bytes(buf[40..48].try_into().unwrap_or([0; 8]));
        let vec_offset = u64::from_le_bytes(buf[48..56].try_into().unwrap_or([0; 8]));
        let vec_byte_len = u64::from_le_bytes(buf[56..64].try_into().unwrap_or([0; 8]));
        let meta_offset = u64::from_le_bytes(buf[64..72].try_into().unwrap_or([0; 8]));
        let meta_byte_len = u64::from_le_bytes(buf[72..80].try_into().unwrap_or([0; 8]));
        let total_len = u64::from_le_bytes(buf[80..88].try_into().unwrap_or([0; 8]));
        let payload_crc32 = u32::from_le_bytes([buf[88], buf[89], buf[90], buf[91]]);

        let expected_stride = align_up_64_u64(u64::from(dim) * size_of::<f32>() as u64)
            .ok_or_else(|| LocusError::SnapshotCorrupt("row stride overflow".into()))?;
        if row_stride != expected_stride {
            return Err(LocusError::SnapshotCorrupt(format!(
                "invalid row_stride: expected {expected_stride}, got {row_stride}"
            )));
        }
        if vec_offset % 64 != 0 || vec_offset < SNAPSHOT_HEADER_LEN as u64 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "vec_offset {vec_offset} is not 64-byte aligned"
            )));
        }
        let expected_vec_bytes = count
            .checked_mul(row_stride)
            .ok_or_else(|| LocusError::SnapshotCorrupt("vector slab size overflow".into()))?;
        if vec_byte_len != expected_vec_bytes {
            return Err(LocusError::SnapshotCorrupt(format!(
                "vec_byte_len mismatch: expected {expected_vec_bytes}, got {vec_byte_len}"
            )));
        }
        let vec_end = vec_offset
            .checked_add(vec_byte_len)
            .ok_or_else(|| LocusError::SnapshotCorrupt("vec_end overflow".into()))?;
        if meta_offset < vec_end || meta_offset % 64 != 0 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "invalid meta_offset {meta_offset}"
            )));
        }
        let expected_total = meta_offset
            .checked_add(meta_byte_len)
            .ok_or_else(|| LocusError::SnapshotCorrupt("total_len overflow".into()))?;
        if total_len != expected_total {
            return Err(LocusError::SnapshotCorrupt(format!(
                "total_len mismatch: expected {expected_total}, got {total_len}"
            )));
        }

        Ok(Self {
            version,
            lsn,
            dim,
            metric,
            quant,
            count,
            row_stride,
            vec_offset,
            vec_byte_len,
            meta_offset,
            meta_byte_len,
            total_len,
            payload_crc32,
            header_crc32: stored_header_crc,
        })
    }
}

/// Serialized metadata and opaque index payload stored after the 64-byte-aligned vector slab.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SnapshotMetaBlob {
    /// External IDs indexed by dense internal row slot.
    pub external_ids: Vec<ExternalId>,
    /// Metadata maps indexed by dense internal row slot.
    pub metadata: Vec<Metadata>,
    /// Optional document text indexed by dense internal row slot.
    pub texts: Vec<Option<String>>,
    /// Portable `RoaringBitmap` bytes encoding logically deleted slots.
    pub tombstones_bytes: Vec<u8>,
    /// Opaque serialized collection/graph/BM25 index state.
    pub index_blob: Vec<u8>,
}

impl SnapshotMetaBlob {
    /// Deserializes the embedded tombstone bitmap.
    pub fn tombstones(&self) -> Result<RoaringBitmap> {
        if self.tombstones_bytes.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        RoaringBitmap::deserialize_from(&self.tombstones_bytes[..]).map_err(|err| {
            LocusError::SnapshotCorrupt(format!("invalid tombstone bitmap in snapshot: {err}"))
        })
    }
}

/// In-memory input bundle used to write an immutable `.locus` snapshot.
#[derive(Clone, Debug)]
pub struct SnapshotData {
    pub lsn: Lsn,
    pub dim: usize,
    pub metric: Metric,
    pub quant: QuantizationMode,
    pub vectors: Vec<Vec<f32>>,
    pub external_ids: Vec<ExternalId>,
    pub metadata: Vec<Metadata>,
    pub texts: Vec<Option<String>>,
    pub tombstones: RoaringBitmap,
    pub index_blob: Vec<u8>,
}

impl SnapshotData {
    /// Builds a clean snapshot payload from a slice of live [`PointRecord`]s.
    pub fn from_records(
        lsn: Lsn,
        dim: usize,
        metric: Metric,
        quant: QuantizationMode,
        records: &[PointRecord],
    ) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig("dimension must be > 0".into()));
        }
        let mut vectors = Vec::with_capacity(records.len());
        let mut external_ids = Vec::with_capacity(records.len());
        let mut metadata = Vec::with_capacity(records.len());
        let mut texts = Vec::with_capacity(records.len());

        for rec in records {
            if rec.vector.len() != dim {
                return Err(LocusError::InvalidDimension {
                    expected: dim,
                    actual: rec.vector.len(),
                });
            }
            vectors.push(rec.vector.clone());
            external_ids.push(rec.id);
            metadata.push(rec.metadata.clone());
            texts.push(rec.text.clone());
        }

        Ok(Self {
            lsn,
            dim,
            metric,
            quant,
            vectors,
            external_ids,
            metadata,
            texts,
            tombstones: RoaringBitmap::new(),
            index_blob: Vec::new(),
        })
    }
}

/// Summary returned after atomically writing a snapshot file.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SnapshotWriteSummary {
    pub header: SnapshotHeader,
    /// CRC32 covering the entire snapshot file (header + vector slab + metadata blob).
    pub file_crc32: u32,
    /// Total snapshot file size in bytes.
    pub file_size: u64,
}

/// Atomically writes an immutable snapshot file to `target_path`.
///
/// Writes to a sibling `*.tmp` file, calls `sync_all()`, closes the handle, and replaces
/// `target_path` using a Windows-safe atomic swap.
pub fn write_snapshot(target_path: &Path, data: &SnapshotData) -> Result<SnapshotWriteSummary> {
    if data.dim == 0 {
        return Err(LocusError::InvalidConfig("dimension must be > 0".into()));
    }
    let count = data.vectors.len();
    if data.external_ids.len() != count {
        return Err(LocusError::SnapshotCorrupt(format!(
            "external_ids len {} != vector count {count}",
            data.external_ids.len()
        )));
    }
    if data.metadata.len() != count {
        return Err(LocusError::SnapshotCorrupt(format!(
            "metadata len {} != vector count {count}",
            data.metadata.len()
        )));
    }
    if data.texts.len() != count {
        return Err(LocusError::SnapshotCorrupt(format!(
            "texts len {} != vector count {count}",
            data.texts.len()
        )));
    }
    for vec in &data.vectors {
        if vec.len() != data.dim {
            return Err(LocusError::InvalidDimension {
                expected: data.dim,
                actual: vec.len(),
            });
        }
    }

    if let Some(parent) = target_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut tombstones_bytes = Vec::new();
    if !data.tombstones.is_empty() {
        data.tombstones
            .serialize_into(&mut tombstones_bytes)
            .map_err(|err| LocusError::Serialization(err.to_string()))?;
    }

    let meta_blob = SnapshotMetaBlob {
        external_ids: data.external_ids.clone(),
        metadata: data.metadata.clone(),
        texts: data.texts.clone(),
        tombstones_bytes,
        index_blob: data.index_blob.clone(),
    };
    let meta_bytes = bincode::serialize(&meta_blob)?;

    let row_bytes = data.dim * size_of::<f32>();
    let row_stride = align_up_64(row_bytes);
    let pad_len = row_stride - row_bytes;
    let vec_offset = SNAPSHOT_HEADER_LEN as u64;
    let vec_byte_len = (count as u64)
        .checked_mul(row_stride as u64)
        .ok_or_else(|| LocusError::SnapshotCorrupt("vector slab size overflow".into()))?;
    let meta_offset = vec_offset
        .checked_add(vec_byte_len)
        .ok_or_else(|| LocusError::SnapshotCorrupt("meta offset overflow".into()))?;
    debug_assert_eq!(meta_offset % 64, 0);
    let meta_byte_len = meta_bytes.len() as u64;
    let total_len = meta_offset
        .checked_add(meta_byte_len)
        .ok_or_else(|| LocusError::SnapshotCorrupt("snapshot size overflow".into()))?;

    let tmp_path = temp_sibling_path(target_path, "tmp");
    let raw_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)?;
    let mut writer = BufWriter::new(raw_file);

    // Reserve header bytes; finalized after payload CRC32 is computed.
    writer.write_all(&[0u8; SNAPSHOT_HEADER_LEN])?;

    let mut payload_hasher = Hasher::new();
    let pad_buf = [0u8; 64];
    for vec in &data.vectors {
        for &v in vec {
            let b = v.to_le_bytes();
            writer.write_all(&b)?;
            payload_hasher.update(&b);
        }
        if pad_len > 0 {
            writer.write_all(&pad_buf[..pad_len])?;
            payload_hasher.update(&pad_buf[..pad_len]);
        }
    }

    writer.write_all(&meta_bytes)?;
    payload_hasher.update(&meta_bytes);
    let payload_crc32 = payload_hasher.finalize();

    let mut header = SnapshotHeader {
        version: SNAPSHOT_VERSION,
        lsn: data.lsn,
        dim: u32::try_from(data.dim)
            .map_err(|_| LocusError::InvalidConfig("dimension exceeds u32::MAX".into()))?,
        metric: data.metric,
        quant: data.quant,
        count: count as u64,
        row_stride: row_stride as u64,
        vec_offset,
        vec_byte_len,
        meta_offset,
        meta_byte_len,
        total_len,
        payload_crc32,
        header_crc32: 0,
    };
    let header_bytes = header.encode();
    header.header_crc32 = u32::from_le_bytes([
        header_bytes[124],
        header_bytes[125],
        header_bytes[126],
        header_bytes[127],
    ]);

    writer.flush()?;
    let mut file = writer
        .into_inner()
        .map_err(|err| LocusError::Io(err.into_error()))?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_bytes)?;
    file.flush()?;

    // Compute full-file CRC32 for manifest verification.
    let file_crc32 = compute_file_crc32(&mut file)?;
    sync_and_close(file)?;

    if let Err(err) = atomic_replace_file(&tmp_path, target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(SnapshotWriteSummary {
        header,
        file_crc32,
        file_size: total_len,
    })
}

fn compute_file_crc32(file: &mut File) -> Result<u32> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

/// Zero-copy read-only `mmap` handle over an immutable `.locus` snapshot.
///
/// The underlying `File` handle is dropped immediately after mapping. On Windows, dropping
/// this [`MmapSnapshot`] unmaps the view immediately so the file can be safely deleted or
/// replaced during compaction.
pub struct MmapSnapshot {
    mmap: Mmap,
    header: SnapshotHeader,
    meta: SnapshotMetaBlob,
    tombstones: RoaringBitmap,
}

impl MmapSnapshot {
    /// Opens, memory-maps, and fully CRC32-verifies a `.locus` snapshot file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        if file_len < SNAPSHOT_HEADER_LEN as u64 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "snapshot file too small: {file_len} bytes"
            )));
        }

        // SAFETY: Snapshot files are immutable once atomically renamed into place.
        // We validate header CRC, bounds, payload CRC, and pointer alignment before
        // constructing any `&[f32]` slices over the mapping.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        // Explicitly drop the File handle so Windows holds only the mapping object.
        drop(file);

        let header_bytes: &[u8; SNAPSHOT_HEADER_LEN] = mmap[..SNAPSHOT_HEADER_LEN]
            .try_into()
            .map_err(|_| LocusError::SnapshotCorrupt("short header slice".into()))?;
        let header = SnapshotHeader::decode(header_bytes)?;

        if file_len != header.total_len {
            return Err(LocusError::SnapshotCorrupt(format!(
                "file size mismatch: header says {}, actual is {file_len}",
                header.total_len
            )));
        }

        let payload_slice = &mmap[SNAPSHOT_HEADER_LEN..header.total_len as usize];
        let computed_payload_crc = crc32fast::hash(payload_slice);
        if computed_payload_crc != header.payload_crc32 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "payload CRC32 mismatch: expected 0x{:08x}, got 0x{computed_payload_crc:08x}",
                header.payload_crc32
            )));
        }

        let meta_start = header.meta_offset as usize;
        let meta_end = meta_start + header.meta_byte_len as usize;
        let meta: SnapshotMetaBlob = bincode::deserialize(&mmap[meta_start..meta_end])?;
        if meta.external_ids.len() != header.count as usize
            || meta.metadata.len() != header.count as usize
            || meta.texts.len() != header.count as usize
        {
            return Err(LocusError::SnapshotCorrupt(
                "metadata array lengths do not match snapshot vector count".into(),
            ));
        }
        let tombstones = meta.tombstones()?;

        Ok(Self {
            mmap,
            header,
            meta,
            tombstones,
        })
    }

    /// Returns the verified snapshot header.
    pub fn header(&self) -> &SnapshotHeader {
        &self.header
    }

    /// Returns the decoded metadata blob.
    pub fn meta(&self) -> &SnapshotMetaBlob {
        &self.meta
    }

    /// Returns the decoded tombstone bitmap.
    pub fn tombstones(&self) -> &RoaringBitmap {
        &self.tombstones
    }

    /// Returns the total number of stored rows (including any tombstones).
    pub fn row_count(&self) -> usize {
        self.header.count as usize
    }

    /// Returns the number of live (non-tombstone) rows.
    pub fn live_count(&self) -> usize {
        self.row_count()
            .saturating_sub(self.tombstones.len() as usize)
    }

    /// Returns the vector dimensionality.
    pub fn dim(&self) -> usize {
        self.header.dim as usize
    }

    /// Returns the raw zero-copy FP32 byte length of the vector slab (including alignment padding).
    pub fn slab_bytes(&self) -> usize {
        self.header.vec_byte_len as usize
    }

    /// Computes the IEEE CRC32 over the entire mapped snapshot file.
    pub fn file_crc32(&self) -> u32 {
        crc32fast::hash(&self.mmap)
    }

    /// Returns `true` if row `row_idx`'s base pointer is 64-byte aligned.
    pub fn is_row_64b_aligned(&self, row_idx: usize) -> bool {
        if row_idx >= self.row_count() {
            return false;
        }
        let offset = self.header.vec_offset as usize + row_idx * self.header.row_stride as usize;
        let addr = self.mmap.as_ptr() as usize + offset;
        addr % 64 == 0
    }

    /// Returns a zero-copy `&[f32]` slice directly into the `mmap` vector slab.
    ///
    /// Returns `None` if `row_idx` is out of bounds or (defensively) if host mapping
    /// alignment does not satisfy `align_of::<f32>()`.
    #[inline]
    pub fn get_vector(&self, row_idx: usize) -> Option<&[f32]> {
        if row_idx >= self.row_count() {
            return None;
        }
        let dim = self.dim();
        let start = self.header.vec_offset as usize + row_idx * self.header.row_stride as usize;
        let byte_len = dim * size_of::<f32>();
        let end = start + byte_len;
        if end > self.mmap.len() {
            return None;
        }
        let ptr = self.mmap[start..end].as_ptr();
        if (ptr as usize) % align_of::<f32>() != 0 {
            return None;
        }
        // SAFETY: `start..end` is verified in-bounds, `ptr` is aligned to `f32`,
        // and `self.mmap` is immutable and lives as long as `&self`.
        Some(unsafe { slice::from_raw_parts(ptr.cast::<f32>(), dim) })
    }

    /// Returns the external ID for `row_idx`.
    #[inline]
    pub fn external_id(&self, row_idx: usize) -> Option<ExternalId> {
        self.meta.external_ids.get(row_idx).copied()
    }

    /// Returns the metadata map for `row_idx`.
    #[inline]
    pub fn metadata(&self, row_idx: usize) -> Option<&Metadata> {
        self.meta.metadata.get(row_idx)
    }

    /// Returns the optional document text for `row_idx`.
    #[inline]
    pub fn text(&self, row_idx: usize) -> Option<Option<&str>> {
        self.meta.texts.get(row_idx).map(|t| t.as_deref())
    }

    /// Reconstructs owned [`PointRecord`]s for all live (non-tombstone) rows.
    pub fn live_records(&self) -> Vec<PointRecord> {
        let mut records = Vec::with_capacity(self.live_count());
        for row_idx in 0..self.row_count() {
            if self.tombstones.contains(row_idx as u32) {
                continue;
            }
            if let Some(vec) = self.get_vector(row_idx) {
                records.push(PointRecord {
                    id: self.meta.external_ids[row_idx],
                    vector: vec.to_vec(),
                    metadata: self.meta.metadata[row_idx].clone(),
                    text: self.meta.texts[row_idx].clone(),
                });
            }
        }
        records
    }
}

/// Atomic pointer to the current active snapshot generation and WAL state.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub generation: u64,
    pub snapshot_lsn: Lsn,
    pub snapshot_file: String,
    pub snapshot_crc32: u32,
    pub snapshot_size: u64,
    pub wal_file: String,
    pub live_count: u64,
    pub dim: u32,
    pub manifest_crc32: u32,
}

impl Manifest {
    /// Creates a new manifest with its integrity CRC32 computed deterministically.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        generation: u64,
        snapshot_lsn: Lsn,
        snapshot_file: String,
        snapshot_crc32: u32,
        snapshot_size: u64,
        wal_file: String,
        live_count: u64,
        dim: u32,
    ) -> Self {
        let mut manifest = Self {
            version: MANIFEST_VERSION,
            generation,
            snapshot_lsn,
            snapshot_file,
            snapshot_crc32,
            snapshot_size,
            wal_file,
            live_count,
            dim,
            manifest_crc32: 0,
        };
        manifest.manifest_crc32 = manifest.compute_crc32();
        manifest
    }

    /// Computes a field-order-independent CRC32 over all manifest fields.
    pub fn compute_crc32(&self) -> u32 {
        let mut h = Hasher::new();
        h.update(&self.version.to_le_bytes());
        h.update(&self.generation.to_le_bytes());
        h.update(&self.snapshot_lsn.to_le_bytes());
        h.update(&(self.snapshot_file.len() as u32).to_le_bytes());
        h.update(self.snapshot_file.as_bytes());
        h.update(&self.snapshot_crc32.to_le_bytes());
        h.update(&self.snapshot_size.to_le_bytes());
        h.update(&(self.wal_file.len() as u32).to_le_bytes());
        h.update(self.wal_file.as_bytes());
        h.update(&self.live_count.to_le_bytes());
        h.update(&self.dim.to_le_bytes());
        h.finalize()
    }

    /// Validates manifest schema version and checksum.
    pub fn verify(&self) -> Result<()> {
        if self.version != MANIFEST_VERSION {
            return Err(LocusError::SnapshotCorrupt(format!(
                "unsupported manifest version {}",
                self.version
            )));
        }
        let expected = self.compute_crc32();
        if self.manifest_crc32 != expected {
            return Err(LocusError::SnapshotCorrupt(format!(
                "manifest CRC32 mismatch: expected 0x{:08x}, got 0x{expected:08x}",
                self.manifest_crc32
            )));
        }
        Ok(())
    }
}

/// Atomically persists `manifest.json` inside `data_dir` via `manifest.tmp` -> `sync_all` -> swap.
pub fn write_manifest(data_dir: &Path, manifest: &Manifest) -> Result<()> {
    fs::create_dir_all(data_dir)?;
    manifest.verify()?;

    let manifest_path = data_dir.join(MANIFEST_FILENAME);
    let tmp_path = data_dir.join("manifest.tmp");
    let json = serde_json::to_vec_pretty(manifest)?;

    let mut tmp_file = File::create(&tmp_path)?;
    tmp_file.write_all(&json)?;
    sync_and_close(tmp_file)?;

    if let Err(err) = atomic_replace_file(&tmp_path, &manifest_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Reads and verifies `manifest.json` inside `data_dir`, returning `Ok(None)` if absent.
pub fn read_manifest(data_dir: &Path) -> Result<Option<Manifest>> {
    let manifest_path = data_dir.join(MANIFEST_FILENAME);
    if !manifest_path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&manifest_path)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    manifest.verify()?;
    Ok(Some(manifest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MetadataValue;
    use tempfile::tempdir;

    #[test]
    fn snapshot_write_mmap_read_and_64b_alignment() {
        let dir = tempdir().unwrap();
        let snap_path = dir.path().join(snapshot_filename(42));
        let dim = 19; // intentionally non-multiple of 16 to verify padding

        let records: Vec<PointRecord> = (0..10_u64)
            .map(|id| {
                let mut metadata = Metadata::new();
                metadata.insert("group".to_string(), MetadataValue::from(id as i64 % 3));
                PointRecord {
                    id: 100 + id,
                    vector: (0..dim).map(|d| (id as f32) + (d as f32) * 0.125).collect(),
                    metadata,
                    text: Some(format!("row {id}")),
                }
            })
            .collect();

        let data =
            SnapshotData::from_records(42, dim, Metric::L2, QuantizationMode::Fp32, &records)
                .unwrap();
        let summary = write_snapshot(&snap_path, &data).unwrap();
        assert_eq!(summary.header.lsn, 42);
        assert_eq!(summary.header.count, 10);
        assert_eq!(summary.header.row_stride, 128); // ceil(19*4 / 64)*64 = 128

        let snap = MmapSnapshot::open(&snap_path).unwrap();
        assert_eq!(snap.file_crc32(), summary.file_crc32);
        assert_eq!(snap.row_count(), 10);
        for (i, rec) in records.iter().enumerate() {
            assert!(snap.is_row_64b_aligned(i));
            assert_eq!(snap.get_vector(i).unwrap(), rec.vector.as_slice());
            assert_eq!(snap.external_id(i), Some(rec.id));
            assert_eq!(snap.metadata(i), Some(&rec.metadata));
            assert_eq!(snap.text(i), Some(rec.text.as_deref()));
        }

        // Drop mmap explicitly and verify Windows allows immediate removal.
        drop(snap);
        fs::remove_file(&snap_path).unwrap();
        assert!(!snap_path.exists());
    }

    #[test]
    fn snapshot_corruption_detected() {
        let dir = tempdir().unwrap();
        let snap_path = dir.path().join(snapshot_filename(1));
        let rec = PointRecord {
            id: 1,
            vector: vec![1.0, 2.0, 3.0, 4.0],
            metadata: Metadata::new(),
            text: None,
        };
        let data = SnapshotData::from_records(1, 4, Metric::Cosine, QuantizationMode::Fp32, &[rec])
            .unwrap();
        write_snapshot(&snap_path, &data).unwrap();

        // Flip a byte inside the vector slab.
        let mut bytes = fs::read(&snap_path).unwrap();
        bytes[SNAPSHOT_HEADER_LEN + 2] ^= 0xFF;
        fs::write(&snap_path, &bytes).unwrap();
        assert!(matches!(
            MmapSnapshot::open(&snap_path),
            Err(LocusError::SnapshotCorrupt(_))
        ));
    }

    #[test]
    fn empty_snapshot_round_trip() {
        let dir = tempdir().unwrap();
        let snap_path = dir.path().join(snapshot_filename(0));
        let data =
            SnapshotData::from_records(0, 8, Metric::Cosine, QuantizationMode::Fp32, &[]).unwrap();
        write_snapshot(&snap_path, &data).unwrap();
        let snap = MmapSnapshot::open(&snap_path).unwrap();
        assert_eq!(snap.row_count(), 0);
        assert!(snap.get_vector(0).is_none());
    }

    #[test]
    fn manifest_atomic_replace_and_corruption_check() {
        let dir = tempdir().unwrap();
        assert!(read_manifest(dir.path()).unwrap().is_none());

        let m1 = Manifest::new(
            1,
            100,
            snapshot_filename(100),
            0x1234_5678,
            4096,
            "wal.log".into(),
            50,
            128,
        );
        write_manifest(dir.path(), &m1).unwrap();
        assert_eq!(read_manifest(dir.path()).unwrap(), Some(m1));

        let m2 = Manifest::new(
            2,
            250,
            snapshot_filename(250),
            0xCAFE_BABE,
            8192,
            "wal.log".into(),
            90,
            128,
        );
        write_manifest(dir.path(), &m2).unwrap();
        assert_eq!(read_manifest(dir.path()).unwrap(), Some(m2));
        assert!(!dir.path().join("manifest.tmp").exists());

        // Tamper with manifest.json -> verify() catches CRC mismatch.
        let path = dir.path().join(MANIFEST_FILENAME);
        let text = fs::read_to_string(&path).unwrap().replace("250", "999");
        fs::write(&path, text).unwrap();
        assert!(matches!(
            read_manifest(dir.path()),
            Err(LocusError::SnapshotCorrupt(_))
        ));
    }
}
