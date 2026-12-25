//! # locusdb-core
//!
//! High-performance Vector & Hybrid Search engine written from scratch in Rust.
//!
//! Locked WP-0 contract modules:
//! - [`error`] — [`LocusError`] and [`Result`]
//! - [`types`] — IDs, metrics, quantization modes, configs, filters, search & WAL types
//! - [`traits`] — object-safe subsystem trait boundaries
//!
//! Work-package implementation modules:
//! - [`simd`] — WP-1: AVX2/NEON/scalar distance kernels & SQ8/Binary quantization
//! - [`storage`] — WP-2: CRC32-framed WAL, `mmap` FP32 vector store & snapshots
//! - [`index`] — WP-3: HNSW (Algorithm 4 pruning, tombstones) & ACORN-1 filtered traversal
//! - [`text`] — WP-4: Okapi BM25 inverted index & RRF/linear hybrid fusion
//! - [`filter`] — WP-4: `RoaringBitmap` metadata index & `FilterExpr` evaluation
//! - [`collection`] — WP-5: Collection orchestrator, adaptive planner & compaction

pub mod error;
pub mod traits;
pub mod types;

pub mod collection;
pub mod filter;
pub mod index;
pub mod simd;
pub mod sql;
pub mod storage;
pub mod text;

/// Common imports for downstream crates and tests.
pub mod prelude {
    pub use crate::error::{LocusError, Result};
    pub use crate::filter::planner::{AdaptivePlanner, ExecutionPlan, PlanExplanation};
    pub use crate::sql::{execute_sql, SqlResult, SqlRow, SqlValue};
    pub use crate::traits::{
        DistanceKernel, MetadataIndex, TextIndex, VectorIndex, VectorStorage, WalStorage,
    };
    pub use crate::types::{
        CollectionConfig, CollectionStats, ExternalId, FilterExpr, FusionStrategy, HnswConfig,
        InternalId, Lsn, Metadata, MetadataValue, Metric, PointRecord, QuantizationMode, SearchHit,
        SearchRequest, WalEntry, WalOp, DEFAULT_FILTER_EXACT_THRESHOLD, DEFAULT_RESCORE_FACTOR,
        WAL_HEADER_LEN, WAL_MAGIC,
    };
}

pub use collection::{Collection, LocusDb};
pub use error::{LocusError, Result};
pub use filter::planner::{AdaptivePlanner, ExecutionPlan, PlanExplanation};
pub use sql::{execute_sql, LocusDbSql, SqlResult, SqlRow, SqlValue};
pub use traits::{
    DistanceKernel, MetadataIndex, TextIndex, VectorIndex, VectorStorage, WalStorage,
};
pub use types::{
    CollectionConfig, CollectionStats, ExternalId, FilterExpr, FusionStrategy, HnswConfig,
    InternalId, Lsn, Metadata, MetadataValue, Metric, PointRecord, QuantizationMode, SearchHit,
    SearchRequest, WalEntry, WalOp, DEFAULT_FILTER_EXACT_THRESHOLD, DEFAULT_RESCORE_FACTOR,
    WAL_HEADER_LEN, WAL_MAGIC,
};
