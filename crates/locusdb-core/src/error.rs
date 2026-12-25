//! Error types and `Result` alias for LocusDB.
//!
//! **LOCKED CONTRACT (WP-0):** Downstream work packages depend on these variants.
//! Do not break or remove existing variants without cross-team coordination.

use crate::types::{ExternalId, InternalId, Lsn};
use thiserror::Error;

/// Unified error type returned by all LocusDB core operations.
#[derive(Debug, Error)]
pub enum LocusError {
    /// Vector dimension does not match the collection configuration.
    #[error("invalid vector dimension: expected {expected}, got {actual}")]
    InvalidDimension { expected: usize, actual: usize },

    /// Vector contains invalid values (e.g. NaN, infinity, or zero norm where disallowed).
    #[error("invalid vector: {0}")]
    InvalidVector(String),

    /// Collection, index, or search configuration failed validation.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// External point ID was not found in the collection.
    #[error("point with external id {0} not found")]
    PointNotFound(ExternalId),

    /// Internal storage slot ID was not found or is out of bounds.
    #[error("internal slot id {0} not found")]
    InternalIdNotFound(InternalId),

    /// External point ID already exists where uniqueness is required.
    #[error("duplicate external id {0}")]
    DuplicateId(ExternalId),

    /// Internal ID space (`u32::MAX`) or configured capacity was exceeded.
    #[error("storage capacity exceeded (max {max})")]
    CapacityExceeded { max: usize },

    /// Underlying filesystem or mmap I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Binary or JSON serialization/deserialization error.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// WAL frame could not be decoded or violates framing invariants.
    #[error("corrupt WAL frame at lsn {lsn}: {reason}")]
    CorruptWal { lsn: Lsn, reason: String },

    /// WAL frame magic bytes did not match `WAL_MAGIC`.
    #[error("WAL magic mismatch: expected 0x{expected:04x}, got 0x{actual:04x}")]
    WalMagicMismatch { expected: u16, actual: u16 },

    /// WAL frame CRC32 checksum verification failed.
    #[error("WAL CRC32 mismatch at lsn {lsn}: expected 0x{expected:08x}, got 0x{actual:08x}")]
    WalCrcMismatch {
        lsn: Lsn,
        expected: u32,
        actual: u32,
    },

    /// Filter expression is malformed or compares incompatible value types.
    #[error("invalid filter expression: {0}")]
    InvalidFilter(String),

    /// Requested distance metric is unsupported in the current context.
    #[error("unsupported metric: {0}")]
    UnsupportedMetric(String),

    /// Requested quantization mode is unsupported in the current context.
    #[error("unsupported quantization mode: {0}")]
    UnsupportedQuantization(String),

    /// Error raised inside the vector, text, or metadata index.
    #[error("index error: {0}")]
    IndexError(String),

    /// Snapshot file header, version, or payload integrity check failed.
    #[error("corrupt snapshot: {0}")]
    SnapshotCorrupt(String),

    /// Placeholder error returned by WP-0 stub modules prior to implementation.
    #[error("not yet implemented: {0}")]
    NotImplemented(&'static str),
}

impl From<bincode::Error> for LocusError {
    fn from(err: bincode::Error) -> Self {
        Self::Serialization(err.to_string())
    }
}

impl From<serde_json::Error> for LocusError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serialization(err.to_string())
    }
}

/// Convenience `Result` type for LocusDB core operations.
pub type Result<T> = std::result::Result<T, LocusError>;
