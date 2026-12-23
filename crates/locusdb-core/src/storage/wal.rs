//! CRC32-framed Write-Ahead Log (`WalStorage`) with torn-write & corruption recovery.
//!
//! Wire layout per frame (little-endian):
//! ```text
//! [magic: 2B (0x4C, 0x58)][crc32: 4B LE][payload_len: 4B LE][op_type: 1B][lsn: 8B LE][payload: N B]
//! ```
//! CRC32 (IEEE / `crc32fast`) is computed over bytes `[6..19 + payload_len]`, covering
//! `payload_len`, `op_type`, `lsn`, and `payload`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crc32fast::Hasher;
use parking_lot::Mutex;

use crate::error::{LocusError, Result};
use crate::storage::{atomic_replace_file, temp_sibling_path};
use crate::traits::WalStorage;
use crate::types::{Lsn, WalEntry, WalOp, WAL_HEADER_LEN, WAL_MAGIC};

/// Magic header bytes `"LX"` (`0x4C, 0x58`) at the start of every WAL frame.
pub const WAL_MAGIC_BYTES: [u8; 2] = WAL_MAGIC.to_be_bytes();

/// Maximum allowed WAL payload size (64 MiB) to bound allocations against corrupt headers.
pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

/// Durability policy controlling when buffered WAL appends are flushed with `sync_data()`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum FsyncMode {
    /// Flush and call `file.sync_data()` on every `append`.
    #[default]
    EveryWrite,
    /// Write into a user-space buffer and call `file.sync_data()` on explicit `sync()`
    /// (or at the end of `append_batch`).
    GroupCommit,
}

/// Reason why WAL scanning stopped early and truncated trailing bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TruncationReason {
    /// Fewer than [`WAL_HEADER_LEN`] bytes remained at the tail.
    TruncatedHeader { offset: u64, remaining: u64 },
    /// Frame magic bytes did not match `0x4C 0x58` (`"LX"`).
    BadMagic { offset: u64, found: [u8; 2] },
    /// Declared payload length exceeded [`MAX_PAYLOAD_LEN`].
    PayloadTooLarge { offset: u64, payload_len: u32 },
    /// Declared payload extended past the end of the file.
    TruncatedPayload {
        offset: u64,
        expected: u64,
        available: u64,
    },
    /// Computed CRC32 did not match the stored frame checksum.
    CrcMismatch {
        offset: u64,
        lsn: Lsn,
        expected: u32,
        actual: u32,
    },
    /// Encoded opcode was not a known [`WalOp`] discriminant.
    InvalidOpcode { offset: u64, lsn: Lsn, opcode: u8 },
    /// Frame LSN was `0` or not strictly greater than the previous valid frame's LSN.
    NonMonotonicLsn {
        offset: u64,
        previous: Lsn,
        found: Lsn,
    },
}

/// Outcome of scanning (and optionally truncating) a WAL file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecoveryReport {
    /// All verified frames in strictly increasing LSN order.
    pub entries: Vec<WalEntry>,
    /// Highest valid LSN observed (`0` if empty).
    pub last_lsn: Lsn,
    /// Byte offset immediately following the last valid frame.
    pub last_good_offset: u64,
    /// Original file length observed before any truncation.
    pub original_file_len: u64,
    /// Number of trailing bytes removed (or that would be removed in read-only scans).
    pub truncated_bytes: u64,
    /// Detailed reason if scanning stopped early due to a torn or corrupt tail.
    pub truncation_reason: Option<TruncationReason>,
}

/// Decoded 19-byte WAL frame header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DecodedHeader {
    pub magic: [u8; 2],
    pub crc32: u32,
    pub payload_len: u32,
    pub op: u8,
    pub lsn: Lsn,
}

/// Computes CRC32 over `[payload_len: 4B LE][op: 1B][lsn: 8B LE][payload]`.
#[inline]
pub fn compute_frame_crc32(payload_len: u32, op: u8, lsn: Lsn, payload: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(&payload_len.to_le_bytes());
    hasher.update(&[op]);
    hasher.update(&lsn.to_le_bytes());
    hasher.update(payload);
    hasher.finalize()
}

/// Encodes a single WAL frame into a contiguous byte vector ready for `write_all`.
pub fn encode_frame(lsn: Lsn, op: WalOp, payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > MAX_PAYLOAD_LEN {
        return Err(LocusError::CorruptWal {
            lsn,
            reason: format!(
                "payload length {} exceeds maximum {MAX_PAYLOAD_LEN}",
                payload.len()
            ),
        });
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| LocusError::CorruptWal {
        lsn,
        reason: format!("payload length {} overflows u32", payload.len()),
    })?;
    let crc = compute_frame_crc32(payload_len, op as u8, lsn, payload);

    let mut frame = Vec::with_capacity(WAL_HEADER_LEN + payload.len());
    frame.extend_from_slice(&WAL_MAGIC_BYTES);
    frame.extend_from_slice(&crc.to_le_bytes());
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.push(op as u8);
    frame.extend_from_slice(&lsn.to_le_bytes());
    frame.extend_from_slice(payload);
    debug_assert_eq!(frame.len(), WAL_HEADER_LEN + payload.len());
    Ok(frame)
}

/// Decodes a raw 19-byte WAL frame header without trusting its fields.
#[inline]
pub fn decode_frame_header(header: &[u8; WAL_HEADER_LEN]) -> DecodedHeader {
    let magic = [header[0], header[1]];
    let crc32 = u32::from_le_bytes([header[2], header[3], header[4], header[5]]);
    let payload_len = u32::from_le_bytes([header[6], header[7], header[8], header[9]]);
    let op = header[10];
    let lsn = u64::from_le_bytes([
        header[11], header[12], header[13], header[14], header[15], header[16], header[17],
        header[18],
    ]);
    DecodedHeader {
        magic,
        crc32,
        payload_len,
        op,
        lsn,
    }
}

/// Read-only scan of a WAL file validating magic bytes, lengths, opcodes, LSN order, and CRC32.
///
/// Never panics on truncated, corrupted, or zero-filled tails.
pub fn scan_wal_file(path: &Path) -> Result<RecoveryReport> {
    if !path.exists() {
        return Ok(RecoveryReport {
            entries: Vec::new(),
            last_lsn: 0,
            last_good_offset: 0,
            original_file_len: 0,
            truncated_bytes: 0,
            truncation_reason: None,
        });
    }
    let mut file = File::open(path)?;
    scan_reader(&mut file, 0)
}

fn scan_reader<R: Read + Seek>(reader: &mut R, min_lsn_exclusive: Lsn) -> Result<RecoveryReport> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;

    let mut entries = Vec::new();
    let mut offset: u64 = 0;
    let mut last_good_offset: u64 = 0;
    let mut last_lsn: Lsn = 0;
    let mut truncation_reason: Option<TruncationReason> = None;

    let mut header_buf = [0u8; WAL_HEADER_LEN];

    while offset < file_len {
        let remaining = file_len - offset;
        if remaining < WAL_HEADER_LEN as u64 {
            truncation_reason = Some(TruncationReason::TruncatedHeader { offset, remaining });
            break;
        }

        if let Err(err) = reader.read_exact(&mut header_buf) {
            if err.kind() == io::ErrorKind::UnexpectedEof {
                truncation_reason = Some(TruncationReason::TruncatedHeader { offset, remaining });
                break;
            }
            return Err(err.into());
        }

        let hdr = decode_frame_header(&header_buf);
        if hdr.magic != WAL_MAGIC_BYTES {
            truncation_reason = Some(TruncationReason::BadMagic {
                offset,
                found: hdr.magic,
            });
            break;
        }

        let payload_len_u64 = u64::from(hdr.payload_len);
        if payload_len_u64 > MAX_PAYLOAD_LEN as u64 {
            truncation_reason = Some(TruncationReason::PayloadTooLarge {
                offset,
                payload_len: hdr.payload_len,
            });
            break;
        }

        let frame_len = match (WAL_HEADER_LEN as u64).checked_add(payload_len_u64) {
            Some(len) => len,
            None => {
                truncation_reason = Some(TruncationReason::PayloadTooLarge {
                    offset,
                    payload_len: hdr.payload_len,
                });
                break;
            }
        };

        let frame_end = match offset.checked_add(frame_len) {
            Some(end) if end <= file_len => end,
            _ => {
                truncation_reason = Some(TruncationReason::TruncatedPayload {
                    offset,
                    expected: payload_len_u64,
                    available: remaining.saturating_sub(WAL_HEADER_LEN as u64),
                });
                break;
            }
        };

        let mut payload = vec![0u8; hdr.payload_len as usize];
        if !payload.is_empty() {
            if let Err(err) = reader.read_exact(&mut payload) {
                if err.kind() == io::ErrorKind::UnexpectedEof {
                    truncation_reason = Some(TruncationReason::TruncatedPayload {
                        offset,
                        expected: payload_len_u64,
                        available: remaining.saturating_sub(WAL_HEADER_LEN as u64),
                    });
                    break;
                }
                return Err(err.into());
            }
        }

        let computed_crc = compute_frame_crc32(hdr.payload_len, hdr.op, hdr.lsn, &payload);
        if computed_crc != hdr.crc32 {
            truncation_reason = Some(TruncationReason::CrcMismatch {
                offset,
                lsn: hdr.lsn,
                expected: hdr.crc32,
                actual: computed_crc,
            });
            break;
        }

        let op = match WalOp::try_from(hdr.op) {
            Ok(op) => op,
            Err(_) => {
                truncation_reason = Some(TruncationReason::InvalidOpcode {
                    offset,
                    lsn: hdr.lsn,
                    opcode: hdr.op,
                });
                break;
            }
        };

        if hdr.lsn == 0 || hdr.lsn <= last_lsn {
            truncation_reason = Some(TruncationReason::NonMonotonicLsn {
                offset,
                previous: last_lsn,
                found: hdr.lsn,
            });
            break;
        }

        last_lsn = hdr.lsn;
        last_good_offset = frame_end;
        offset = frame_end;

        if hdr.lsn > min_lsn_exclusive {
            entries.push(WalEntry {
                lsn: hdr.lsn,
                op,
                payload,
            });
        }
    }

    Ok(RecoveryReport {
        entries,
        last_lsn,
        last_good_offset,
        original_file_len: file_len,
        truncated_bytes: file_len.saturating_sub(last_good_offset),
        truncation_reason,
    })
}

struct WalInner {
    /// Wrapped in `Option` so Windows can cleanly close the file handle before atomic swap.
    writer: Option<BufWriter<File>>,
    file_len: u64,
    last_lsn: Lsn,
    dirty: bool,
}

impl WalInner {
    fn writer_mut(&mut self) -> Result<&mut BufWriter<File>> {
        self.writer
            .as_mut()
            .ok_or_else(|| io::Error::other("WAL file handle is closed").into())
    }
}

/// Durable CRC32-framed Write-Ahead Log implementing [`WalStorage`].
pub struct WriteAheadLog {
    path: PathBuf,
    fsync_mode: FsyncMode,
    inner: Mutex<WalInner>,
}

impl WriteAheadLog {
    /// Opens or creates a WAL file, automatically verifying frames and truncating any
    /// torn or corrupted tail to the last valid frame boundary.
    pub fn open(path: impl AsRef<Path>, fsync_mode: FsyncMode) -> Result<Self> {
        Self::open_with_min_lsn(path, fsync_mode, 0)
    }

    /// Opens or creates a WAL file while ensuring newly appended entries receive LSNs
    /// strictly greater than `min_lsn` (useful immediately after snapshot compaction).
    pub fn open_with_min_lsn(
        path: impl AsRef<Path>,
        fsync_mode: FsyncMode,
        min_lsn: Lsn,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;

        let report = scan_reader(&mut file, 0)?;
        if report.truncated_bytes > 0 {
            file.set_len(report.last_good_offset)?;
            file.sync_data()?;
        }
        file.seek(SeekFrom::Start(report.last_good_offset))?;

        let last_lsn = report.last_lsn.max(min_lsn);
        Ok(Self {
            path,
            fsync_mode,
            inner: Mutex::new(WalInner {
                writer: Some(BufWriter::new(file)),
                file_len: report.last_good_offset,
                last_lsn,
                dirty: false,
            }),
        })
    }

    /// Returns the path of the underlying WAL file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the configured durability mode.
    pub fn fsync_mode(&self) -> FsyncMode {
        self.fsync_mode
    }

    /// Returns the current committed file length in bytes (including buffered frames).
    pub fn file_len(&self) -> u64 {
        self.inner.lock().file_len
    }

    /// Scans the WAL sequentially, truncates any torn/corrupted tail safely on disk,
    /// and returns a full [`RecoveryReport`].
    pub fn recover(&mut self) -> Result<RecoveryReport> {
        let mut inner = self.inner.lock();
        if inner.dirty {
            inner.writer_mut()?.flush()?;
            inner.dirty = false;
        }
        let report = {
            let file = inner.writer_mut()?.get_mut();
            let report = scan_reader(file, 0)?;
            if report.truncated_bytes > 0 {
                file.set_len(report.last_good_offset)?;
                file.sync_data()?;
            }
            file.seek(SeekFrom::Start(report.last_good_offset))?;
            report
        };
        inner.file_len = report.last_good_offset;
        inner.last_lsn = inner.last_lsn.max(report.last_lsn);
        Ok(report)
    }

    /// Scans and truncates any corrupted tail, returning all verified entries with
    /// `entry.lsn > min_lsn`.
    pub fn recover_after(&mut self, min_lsn: Lsn) -> Result<Vec<WalEntry>> {
        let report = self.recover()?;
        Ok(report
            .entries
            .into_iter()
            .filter(|e| e.lsn > min_lsn)
            .collect())
    }

    /// Replays all valid frames with `entry.lsn > min_lsn` (strictly greater, matching
    /// snapshot base LSN recovery).
    ///
    /// Note: [`WalStorage::replay_from`] is **inclusive** (`entry.lsn >= from_lsn`) per the
    /// locked trait contract in `traits.rs`.
    pub fn replay_after(&self, min_lsn: Lsn) -> Result<Vec<WalEntry>> {
        let mut inner = self.inner.lock();
        if inner.dirty {
            inner.writer_mut()?.flush()?;
            inner.dirty = false;
        }
        drop(inner);

        let mut file = File::open(&self.path)?;
        let report = scan_reader(&mut file, min_lsn)?;
        Ok(report.entries)
    }

    /// Advances the internal high-water LSN marker if `lsn > last_lsn`.
    pub fn ensure_min_lsn(&mut self, min_lsn: Lsn) {
        let mut inner = self.inner.lock();
        if min_lsn > inner.last_lsn {
            inner.last_lsn = min_lsn;
        }
    }

    fn write_frame_locked(inner: &mut WalInner, op: WalOp, payload: &[u8]) -> Result<(Lsn, usize)> {
        let next_lsn = inner
            .last_lsn
            .checked_add(1)
            .ok_or_else(|| LocusError::CorruptWal {
                lsn: inner.last_lsn,
                reason: "WAL LSN space exhausted (u64::MAX)".to_string(),
            })?;
        let frame = encode_frame(next_lsn, op, payload)?;
        let frame_len = frame.len();
        inner.writer_mut()?.write_all(&frame)?;
        inner.dirty = true;
        Ok((next_lsn, frame_len))
    }

    fn reopen_at_end(path: &Path) -> Result<(BufWriter<File>, u64)> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let len = file.seek(SeekFrom::End(0))?;
        Ok((BufWriter::new(file), len))
    }
}

impl WalStorage for WriteAheadLog {
    fn append(&mut self, op: WalOp, payload: &[u8]) -> Result<Lsn> {
        let mut inner = self.inner.lock();
        let prev_len = inner.file_len;
        let prev_lsn = inner.last_lsn;

        let (lsn, written) = match Self::write_frame_locked(&mut inner, op, payload) {
            Ok(res) => res,
            Err(err) => {
                // Best-effort rollback of partial write before acknowledging.
                if let Some(ref mut w) = inner.writer {
                    let _ = w.flush();
                    let _ = w.get_mut().set_len(prev_len);
                    let _ = w.get_mut().seek(SeekFrom::Start(prev_len));
                }
                inner.last_lsn = prev_lsn;
                inner.dirty = false;
                return Err(err);
            }
        };

        inner.file_len = prev_len + written as u64;
        inner.last_lsn = lsn;

        if self.fsync_mode == FsyncMode::EveryWrite {
            let writer = inner.writer_mut()?;
            writer.flush()?;
            writer.get_ref().sync_data()?;
            inner.dirty = false;
        }
        Ok(lsn)
    }

    fn append_batch(&mut self, entries: &[(WalOp, &[u8])]) -> Result<Lsn> {
        if entries.is_empty() {
            return Ok(self.last_lsn());
        }

        let mut inner = self.inner.lock();
        let prev_len = inner.file_len;
        let prev_lsn = inner.last_lsn;

        for &(op, payload) in entries {
            match Self::write_frame_locked(&mut inner, op, payload) {
                Ok((lsn, written)) => {
                    inner.last_lsn = lsn;
                    inner.file_len += written as u64;
                }
                Err(err) => {
                    if let Some(ref mut w) = inner.writer {
                        let _ = w.flush();
                        let _ = w.get_mut().set_len(prev_len);
                        let _ = w.get_mut().seek(SeekFrom::Start(prev_len));
                    }
                    inner.file_len = prev_len;
                    inner.last_lsn = prev_lsn;
                    inner.dirty = false;
                    return Err(err);
                }
            }
        }

        let writer = inner.writer_mut()?;
        writer.flush()?;
        writer.get_ref().sync_data()?;
        inner.dirty = false;
        Ok(inner.last_lsn)
    }

    fn sync(&mut self) -> Result<()> {
        let mut inner = self.inner.lock();
        let writer = inner.writer_mut()?;
        writer.flush()?;
        writer.get_ref().sync_data()?;
        inner.dirty = false;
        Ok(())
    }

    fn replay_from(&self, from_lsn: Lsn) -> Result<Vec<WalEntry>> {
        let min_exclusive = from_lsn.saturating_sub(1);
        let mut entries = self.replay_after(min_exclusive)?;
        if from_lsn == 0 {
            return Ok(entries);
        }
        entries.retain(|e| e.lsn >= from_lsn);
        Ok(entries)
    }

    fn last_lsn(&self) -> Lsn {
        self.inner.lock().last_lsn
    }

    fn truncate_before(&mut self, lsn: Lsn) -> Result<()> {
        let mut inner = self.inner.lock();
        if inner.dirty {
            inner.writer_mut()?.flush()?;
            inner.dirty = false;
        }
        let prev_last_lsn = inner.last_lsn;

        let kept_entries = {
            let file = inner.writer_mut()?.get_mut();
            let report = scan_reader(file, 0)?;
            report
                .entries
                .into_iter()
                .filter(|e| e.lsn >= lsn)
                .collect::<Vec<_>>()
        };

        let tmp_path = temp_sibling_path(&self.path, "compact.tmp");
        let mut tmp_file = File::create(&tmp_path)?;
        let mut new_len: u64 = 0;
        let mut max_kept_lsn: Lsn = 0;
        for entry in &kept_entries {
            let frame = encode_frame(entry.lsn, entry.op, &entry.payload)?;
            tmp_file.write_all(&frame)?;
            new_len += frame.len() as u64;
            max_kept_lsn = max_kept_lsn.max(entry.lsn);
        }
        tmp_file.sync_all()?;
        drop(tmp_file);

        // Close active handle before atomic replace (required on Windows).
        inner.writer = None;

        if let Err(err) = atomic_replace_file(&tmp_path, &self.path) {
            let _ = fs::remove_file(&tmp_path);
            if let Ok((writer, len)) = Self::reopen_at_end(&self.path) {
                inner.writer = Some(writer);
                inner.file_len = len;
            }
            return Err(err);
        }

        let (writer, len) = Self::reopen_at_end(&self.path)?;
        debug_assert_eq!(len, new_len);
        inner.writer = Some(writer);
        inner.file_len = new_len;
        inner.last_lsn = prev_last_lsn.max(max_kept_lsn);
        inner.dirty = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn worked_example_from_wal_format_spec_matches_byte_for_byte() {
        let payload = [
            0x01, 0x00, 0x03, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x80, 0x3F, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00,
        ];
        let frame = encode_frame(42, WalOp::Insert, &payload).unwrap();
        let expected_hex = concat!(
            "4C582ADBF68D20000000012A00000000000000",
            "0100030007000000000000000000803F00000040000040400000000000000000"
        );
        let actual_hex: String = frame.iter().map(|b| format!("{b:02X}")).collect();
        assert_eq!(actual_hex, expected_hex);
    }

    #[test]
    fn append_and_replay_round_trip_all_ops() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("wal.log");

        let mut wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
        assert_eq!(wal.last_lsn(), 0);

        let lsn1 = wal.append(WalOp::Insert, b"insert-payload-1").unwrap();
        let lsn2 = wal.append(WalOp::Delete, &42_u64.to_le_bytes()).unwrap();
        let lsn3 = wal.append(WalOp::Checkpoint, &2_u64.to_le_bytes()).unwrap();
        assert_eq!((lsn1, lsn2, lsn3), (1, 2, 3));
        assert_eq!(wal.last_lsn(), 3);

        // WalStorage::replay_from is inclusive (`>= from_lsn`).
        let all = wal.replay_from(1).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].op, WalOp::Insert);
        assert_eq!(all[0].payload, b"insert-payload-1");
        assert_eq!(all[1].op, WalOp::Delete);
        assert_eq!(all[1].payload, 42_u64.to_le_bytes());
        assert_eq!(all[2].op, WalOp::Checkpoint);
        assert_eq!(all[2].payload, 2_u64.to_le_bytes());

        let from_2 = wal.replay_from(2).unwrap();
        assert_eq!(from_2.iter().map(|e| e.lsn).collect::<Vec<_>>(), vec![2, 3]);

        // replay_after is strictly greater (`> min_lsn`).
        let after_2 = wal.replay_after(2).unwrap();
        assert_eq!(after_2.iter().map(|e| e.lsn).collect::<Vec<_>>(), vec![3]);
    }

    #[test]
    fn group_commit_batch_and_sync() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("wal.group.log");

        let mut wal = WriteAheadLog::open(&path, FsyncMode::GroupCommit).unwrap();
        let lsn1 = wal.append(WalOp::Insert, b"a").unwrap();
        let lsn2 = wal.append(WalOp::Insert, b"b").unwrap();
        assert_eq!((lsn1, lsn2), (1, 2));

        // Visible via replay_from (flushes buffer without failing).
        assert_eq!(wal.replay_from(1).unwrap().len(), 2);

        wal.sync().unwrap();
        let batch_last = wal
            .append_batch(&[
                (WalOp::Insert, b"c"),
                (WalOp::Delete, b"d"),
                (WalOp::Checkpoint, b"e"),
            ])
            .unwrap();
        assert_eq!(batch_last, 5);
        drop(wal);

        let reopened = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
        assert_eq!(reopened.last_lsn(), 5);
        assert_eq!(reopened.replay_from(1).unwrap().len(), 5);
    }

    fn append_raw(path: &Path, bytes: &[u8]) {
        let mut f = OpenOptions::new().append(true).open(path).unwrap();
        f.write_all(bytes).unwrap();
        f.sync_all().unwrap();
    }

    #[test]
    fn torn_header_payload_bad_magic_and_crc_recovery() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("wal.fault.log");

        let expected: Vec<Vec<u8>> = (0..5).map(|i| format!("record-{i}").into_bytes()).collect();
        let good_len;
        {
            let mut wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
            for p in &expected {
                wal.append(WalOp::Insert, p).unwrap();
            }
            good_len = wal.file_len();
        }

        // Case 1: partial header (7 bytes).
        append_raw(&path, &[0x4C, 0x58, 0x01, 0x02, 0x03, 0x04, 0x05]);
        {
            let wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
            assert_eq!(wal.file_len(), good_len);
            assert_eq!(wal.last_lsn(), 5);
            assert_eq!(wal.replay_from(1).unwrap().len(), 5);
        }

        // Case 2: truncated payload.
        let mut full_frame = encode_frame(6, WalOp::Insert, b"truncated-payload-data").unwrap();
        full_frame.truncate(full_frame.len() - 5);
        append_raw(&path, &full_frame);
        {
            let mut wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
            let report = wal.recover().unwrap();
            assert_eq!(report.truncated_bytes, 0); // already truncated during open()
            assert_eq!(wal.file_len(), good_len);
            assert_eq!(wal.last_lsn(), 5);
        }

        // Case 3: bad magic bytes.
        append_raw(
            &path,
            &[
                0xDE, 0xAD, 0, 0, 0, 0, 0, 0, 0, 0, 1, 6, 0, 0, 0, 0, 0, 0, 0,
            ],
        );
        {
            let report = scan_wal_file(&path).unwrap();
            assert!(matches!(
                report.truncation_reason,
                Some(TruncationReason::BadMagic { .. })
            ));
            let wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
            assert_eq!(wal.file_len(), good_len);
            assert_eq!(wal.last_lsn(), 5);
        }

        // Case 4: bit-flipped payload (CRC32 mismatch).
        let mut corrupt_payload = encode_frame(6, WalOp::Insert, b"important-data").unwrap();
        let last_idx = corrupt_payload.len() - 1;
        corrupt_payload[last_idx] ^= 0x40;
        append_raw(&path, &corrupt_payload);
        {
            let report = scan_wal_file(&path).unwrap();
            assert!(matches!(
                report.truncation_reason,
                Some(TruncationReason::CrcMismatch { .. })
            ));
            let wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
            assert_eq!(wal.file_len(), good_len);
            assert_eq!(wal.last_lsn(), 5);
        }

        // Case 5: bit-flipped payload_len in header (caught by CRC32 / bounds check).
        let mut corrupt_len = encode_frame(6, WalOp::Insert, b"hello").unwrap();
        corrupt_len[9] = 0x7F; // huge payload_len
        append_raw(&path, &corrupt_len);
        {
            let mut wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
            assert_eq!(wal.file_len(), good_len);
            assert_eq!(wal.last_lsn(), 5);

            // Subsequent appends after truncation must succeed cleanly.
            let lsn6 = wal.append(WalOp::Insert, b"after-recovery").unwrap();
            assert_eq!(lsn6, 6);
        }

        // Reopen again to confirm file integrity across restart.
        let wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
        let entries = wal.replay_from(1).unwrap();
        assert_eq!(entries.len(), 6);
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(&entries[i].payload, exp);
        }
        assert_eq!(entries[5].payload, b"after-recovery");
    }

    #[test]
    fn truncate_before_preserves_lsn_monotonicity() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("wal.trunc.log");

        let mut wal = WriteAheadLog::open(&path, FsyncMode::EveryWrite).unwrap();
        for i in 1..=10_u64 {
            wal.append(WalOp::Insert, &i.to_le_bytes()).unwrap();
        }
        wal.truncate_before(7).unwrap();
        assert_eq!(wal.last_lsn(), 10);

        let kept = wal.replay_from(1).unwrap();
        assert_eq!(
            kept.iter().map(|e| e.lsn).collect::<Vec<_>>(),
            vec![7, 8, 9, 10]
        );

        let lsn11 = wal.append(WalOp::Insert, &11_u64.to_le_bytes()).unwrap();
        assert_eq!(lsn11, 11);

        // Truncate everything and ensure LSN stays at 11.
        wal.truncate_before(12).unwrap();
        assert_eq!(wal.file_len(), 0);
        assert_eq!(wal.last_lsn(), 11);
        let lsn12 = wal.append(WalOp::Insert, &12_u64.to_le_bytes()).unwrap();
        assert_eq!(lsn12, 12);
    }
}
