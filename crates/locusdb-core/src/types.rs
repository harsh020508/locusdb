//! Core data types, configuration structs, filter AST, and WAL framing constants.
//!
//! **LOCKED CONTRACT (WP-0):** Shared across WP-1 through WP-7.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{LocusError, Result};

/// Dense internal slot identifier used inside storage, bitmaps, and HNSW graphs.
pub type InternalId = u32;

/// Caller-facing stable external point identifier.
pub type ExternalId = u64;

/// Monotonically increasing Write-Ahead Log sequence number.
pub type Lsn = u64;

/// Magic bytes (`"LX"`) placed at the start of every WAL frame.
pub const WAL_MAGIC: u16 = 0x4C58;

/// Byte size of the fixed WAL frame header:
/// `[magic:2B][crc32:4B][len:4B][op:1B][lsn:8B]`.
pub const WAL_HEADER_LEN: usize = 19;

/// Default selectivity threshold below which the adaptive planner performs an
/// exact SIMD scan over the filtered `RoaringBitmap` instead of graph traversal.
pub const DEFAULT_FILTER_EXACT_THRESHOLD: f32 = 0.05;

/// Default oversampling multiplier for FP32 rescoring when quantization is enabled.
pub const DEFAULT_RESCORE_FACTOR: usize = 4;

/// Distance metric used for vector comparison and HNSW graph construction.
///
/// Distance convention (lower is closer):
/// - `Cosine`: `1.0 - cosine_similarity(a, b)`
/// - `Dot`: `-dot(a, b)`
/// - `L2`: squared Euclidean distance `sum((a_i - b_i)^2)`
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    /// Cosine distance (`1.0 - cosine_similarity`).
    #[default]
    Cosine,
    /// Negative inner product (`-dot`).
    Dot,
    /// Squared Euclidean (L2) distance.
    L2,
}

impl Metric {
    /// Returns the canonical lowercase name of the metric.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Dot => "dot",
            Self::L2 => "l2",
        }
    }

    /// Converts a lower-is-better distance into a higher-is-better search score.
    #[inline]
    pub fn distance_to_score(self, distance: f32) -> f32 {
        match self {
            Self::Cosine => 1.0 - distance,
            Self::Dot => -distance,
            Self::L2 => -distance,
        }
    }
}

/// Vector compression mode used during active graph traversal.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationMode {
    /// Full 32-bit floating-point vectors (`1x`).
    #[default]
    Fp32,
    /// 8-bit scalar quantization (`4x` memory reduction) with FP32 rescoring.
    Sq8,
    /// 1-bit sign binary quantization (`32x` memory reduction) with FP32 rescoring.
    Binary,
}

impl QuantizationMode {
    /// Returns the canonical lowercase name of the quantization mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Sq8 => "sq8",
            Self::Binary => "binary",
        }
    }
}

/// Hyperparameters governing HNSW graph construction and search.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Maximum number of bidirectional links per node on layers > 0 (`M_max0 = 2 * m`).
    pub m: usize,
    /// Dynamic candidate list size during graph insertion.
    pub ef_construction: usize,
    /// Default dynamic candidate list size during query traversal.
    pub ef_search: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        }
    }
}

impl HnswConfig {
    /// Validates that HNSW parameters are within usable bounds.
    pub fn validate(&self) -> Result<()> {
        if self.m < 2 {
            return Err(LocusError::InvalidConfig(format!(
                "hnsw.m must be >= 2, got {}",
                self.m
            )));
        }
        if self.ef_construction == 0 {
            return Err(LocusError::InvalidConfig(
                "hnsw.ef_construction must be > 0".to_string(),
            ));
        }
        if self.ef_search == 0 {
            return Err(LocusError::InvalidConfig(
                "hnsw.ef_search must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Top-level configuration for a LocusDB collection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollectionConfig {
    /// Human-readable collection name.
    pub name: String,
    /// Fixed embedding vector dimensionality.
    pub dimension: usize,
    /// Distance metric for vector comparisons.
    pub metric: Metric,
    /// Active quantization strategy for fast in-memory traversal.
    pub quantization: QuantizationMode,
    /// HNSW graph hyperparameters.
    pub hnsw: HnswConfig,
    /// Oversampling factor for FP32 rescoring when quantization is enabled.
    pub rescore_factor: usize,
    /// Selectivity cutoff (`[0.0, 1.0]`) below which filtered queries switch to
    /// exact SIMD scanning over the matching `RoaringBitmap`.
    pub filter_exact_threshold: f32,
    /// Whether each WAL append calls `fsync` before returning.
    pub wal_sync_on_write: bool,
}

impl Default for CollectionConfig {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            dimension: 128,
            metric: Metric::Cosine,
            quantization: QuantizationMode::Fp32,
            hnsw: HnswConfig::default(),
            rescore_factor: DEFAULT_RESCORE_FACTOR,
            filter_exact_threshold: DEFAULT_FILTER_EXACT_THRESHOLD,
            wal_sync_on_write: true,
        }
    }
}

impl CollectionConfig {
    /// Creates a configuration with default tuning parameters for the given name and dimension.
    pub fn new(name: impl Into<String>, dimension: usize) -> Self {
        Self {
            name: name.into(),
            dimension,
            ..Self::default()
        }
    }

    /// Validates all fields of the collection configuration.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(LocusError::InvalidConfig(
                "collection name must not be empty".to_string(),
            ));
        }
        if self.dimension == 0 {
            return Err(LocusError::InvalidConfig(
                "dimension must be > 0".to_string(),
            ));
        }
        if self.rescore_factor == 0 {
            return Err(LocusError::InvalidConfig(
                "rescore_factor must be > 0".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&self.filter_exact_threshold) {
            return Err(LocusError::InvalidConfig(format!(
                "filter_exact_threshold must be in [0.0, 1.0], got {}",
                self.filter_exact_threshold
            )));
        }
        self.hnsw.validate()
    }
}

/// Typed value stored inside point metadata maps and filter expressions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetadataValue {
    /// UTF-8 string value.
    String(String),
    /// Signed 64-bit integer value.
    Int64(i64),
    /// IEEE-754 64-bit floating-point value.
    Float64(f64),
    /// Boolean flag value.
    Bool(bool),
    /// Multi-valued string tag set.
    Tags(Vec<String>),
}

impl From<String> for MetadataValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for MetadataValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

impl From<i64> for MetadataValue {
    fn from(value: i64) -> Self {
        Self::Int64(value)
    }
}

impl From<f64> for MetadataValue {
    fn from(value: f64) -> Self {
        Self::Float64(value)
    }
}

impl From<bool> for MetadataValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<Vec<String>> for MetadataValue {
    fn from(value: Vec<String>) -> Self {
        Self::Tags(value)
    }
}

/// Deterministic ordered map of metadata field names to typed values.
pub type Metadata = BTreeMap<String, MetadataValue>;

/// Full record ingested into or stored by a LocusDB collection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointRecord {
    /// Caller-assigned external identifier.
    pub id: ExternalId,
    /// Dense FP32 embedding vector.
    pub vector: Vec<f32>,
    /// Optional structured metadata for filtering and projection.
    #[serde(default)]
    pub metadata: Metadata,
    /// Optional document text indexed by BM25 for keyword/hybrid search.
    #[serde(default)]
    pub text: Option<String>,
}

/// Single ranked result returned by vector, text, or hybrid search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Caller-assigned external identifier.
    pub id: ExternalId,
    /// Internal storage slot identifier.
    pub internal_id: InternalId,
    /// Higher-is-better similarity, BM25, or fused hybrid score.
    pub score: f32,
    /// Optional metadata payload (included when requested).
    #[serde(default)]
    pub metadata: Option<Metadata>,
    /// Optional source document text (included when requested).
    #[serde(default)]
    pub text: Option<String>,
}

/// Strategy for combining dense vector rankings and sparse BM25 rankings.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionStrategy {
    /// Reciprocal Rank Fusion: `sum(1.0 / (k + rank_i))`.
    Rrf {
        /// Rank smoothing constant (commonly `60`).
        k: usize,
    },
    /// Min-max normalized linear blend: `alpha * dense + (1.0 - alpha) * sparse`.
    Linear {
        /// Weight assigned to the dense vector score in `[0.0, 1.0]`.
        alpha: f32,
    },
}

impl Default for FusionStrategy {
    fn default() -> Self {
        Self::Rrf { k: 60 }
    }
}

/// Composable metadata filter expression AST evaluated into a `RoaringBitmap`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterExpr {
    /// Field equals value (or tag set contains string value).
    Eq { field: String, value: MetadataValue },
    /// Field does not equal value.
    Ne { field: String, value: MetadataValue },
    /// Numeric field strictly greater than value.
    Gt { field: String, value: MetadataValue },
    /// Numeric field greater than or equal to value.
    Gte { field: String, value: MetadataValue },
    /// Numeric field strictly less than value.
    Lt { field: String, value: MetadataValue },
    /// Numeric field less than or equal to value.
    Lte { field: String, value: MetadataValue },
    /// Field equals any value in the provided list.
    In {
        field: String,
        values: Vec<MetadataValue>,
    },
    /// Logical conjunction (bitmap intersection) of child expressions.
    And(Vec<FilterExpr>),
    /// Logical disjunction (bitmap union) of child expressions.
    Or(Vec<FilterExpr>),
}

impl FilterExpr {
    /// Builds an equality predicate.
    pub fn eq(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Eq {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Builds an inequality predicate.
    pub fn ne(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Ne {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Builds a greater-than predicate.
    pub fn gt(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Gt {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Builds a greater-than-or-equal predicate.
    pub fn gte(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Gte {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Builds a less-than predicate.
    pub fn lt(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Lt {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Builds a less-than-or-equal predicate.
    pub fn lte(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Lte {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Builds a set-membership predicate.
    pub fn is_in(field: impl Into<String>, values: Vec<MetadataValue>) -> Self {
        Self::In {
            field: field.into(),
            values,
        }
    }

    /// Builds a logical AND over child expressions.
    pub fn and(exprs: Vec<FilterExpr>) -> Self {
        Self::And(exprs)
    }

    /// Builds a logical OR over child expressions.
    pub fn or(exprs: Vec<FilterExpr>) -> Self {
        Self::Or(exprs)
    }
}

/// Request parameters for dense, sparse (BM25), filtered, or hybrid search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchRequest {
    /// Optional dense query embedding vector.
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
    /// Optional sparse BM25 query string.
    #[serde(default)]
    pub text: Option<String>,
    /// Maximum number of hits to return.
    pub top_k: usize,
    /// Optional per-query override for HNSW `ef_search`.
    #[serde(default)]
    pub ef_search: Option<usize>,
    /// Optional structured metadata filter expression.
    #[serde(default)]
    pub filter: Option<FilterExpr>,
    /// Hybrid ranking fusion strategy (used when both `vector` and `text` are set).
    #[serde(default)]
    pub fusion: FusionStrategy,
    /// Whether to attach metadata maps to returned hits.
    #[serde(default = "default_true")]
    pub include_metadata: bool,
    /// Whether to attach source text to returned hits.
    #[serde(default)]
    pub include_text: bool,
    /// Optional per-query override for FP32 oversampling rescore factor.
    #[serde(default)]
    pub rescore_factor: Option<usize>,
}

const fn default_true() -> bool {
    true
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            vector: None,
            text: None,
            top_k: 10,
            ef_search: None,
            filter: None,
            fusion: FusionStrategy::default(),
            include_metadata: true,
            include_text: false,
            rescore_factor: None,
        }
    }
}

impl SearchRequest {
    /// Validates that the request specifies at least one query modality and valid bounds.
    pub fn validate(&self, expected_dimension: usize) -> Result<()> {
        if self.vector.is_none() && self.text.is_none() {
            return Err(LocusError::InvalidConfig(
                "search request must include at least `vector` or `text`".to_string(),
            ));
        }
        if let Some(ref vec) = self.vector {
            if vec.len() != expected_dimension {
                return Err(LocusError::InvalidDimension {
                    expected: expected_dimension,
                    actual: vec.len(),
                });
            }
        }
        if let Some(ef) = self.ef_search {
            if ef == 0 {
                return Err(LocusError::InvalidConfig(
                    "ef_search must be > 0".to_string(),
                ));
            }
        }
        if let Some(factor) = self.rescore_factor {
            if factor == 0 {
                return Err(LocusError::InvalidConfig(
                    "rescore_factor must be > 0".to_string(),
                ));
            }
        }
        if let FusionStrategy::Linear { alpha } = self.fusion {
            if !(0.0..=1.0).contains(&alpha) {
                return Err(LocusError::InvalidConfig(format!(
                    "fusion linear alpha must be in [0.0, 1.0], got {alpha}"
                )));
            }
        }
        Ok(())
    }
}

/// Snapshot of runtime statistics and memory usage for a collection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollectionStats {
    /// Collection name.
    pub name: String,
    /// Fixed embedding dimension.
    pub dimension: usize,
    /// Configured distance metric.
    pub metric: Metric,
    /// Configured quantization mode.
    pub quantization: QuantizationMode,
    /// Number of active (non-deleted) points.
    pub live_count: usize,
    /// Number of tombstone-deleted points awaiting compaction.
    pub deleted_count: usize,
    /// Total allocated internal storage slots (`live_count + deleted_count`).
    pub total_slots: usize,
    /// Latest committed WAL log sequence number.
    pub wal_lsn: Lsn,
    /// Bytes occupied by raw FP32 vectors (on-disk/mmap or resident).
    pub vector_bytes: usize,
    /// Bytes occupied by active quantized vectors (`0` or equal to `vector_bytes` for `Fp32`).
    pub quantized_bytes: usize,
    /// Estimated bytes occupied by HNSW, BM25, and metadata indexes.
    pub index_bytes: usize,
    /// Compression ratio (`vector_bytes / quantized_bytes`, or `1.0` for `Fp32`).
    pub memory_savings_ratio: f32,
}

/// Operation tag encoded in the 1-byte `op` field of each WAL frame header.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum WalOp {
    /// Insert or overwrite a point record.
    Insert = 1,
    /// Tombstone-delete a point by external ID.
    Delete = 2,
    /// Snapshot checkpoint marker recording the flushed LSN.
    Checkpoint = 3,
}

impl TryFrom<u8> for WalOp {
    type Error = LocusError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Insert),
            2 => Ok(Self::Delete),
            3 => Ok(Self::Checkpoint),
            other => Err(LocusError::CorruptWal {
                lsn: 0,
                reason: format!("unknown WAL opcode: {other}"),
            }),
        }
    }
}

/// Decoded Write-Ahead Log entry returned during replay.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalEntry {
    /// Log sequence number assigned to this entry.
    pub lsn: Lsn,
    /// Operation tag.
    pub op: WalOp,
    /// Opaque serialized payload bytes.
    pub payload: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let cfg = CollectionConfig::new("docs", 384);
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.filter_exact_threshold, 0.05);
        assert_eq!(cfg.rescore_factor, 4);
    }

    #[test]
    fn invalid_configs_rejected() {
        let mut cfg = CollectionConfig::new("docs", 0);
        assert!(cfg.validate().is_err());

        cfg.dimension = 64;
        cfg.filter_exact_threshold = 1.5;
        assert!(cfg.validate().is_err());

        cfg.filter_exact_threshold = 0.05;
        cfg.hnsw.m = 1;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn metric_distance_to_score_is_monotonic() {
        assert!(Metric::Cosine.distance_to_score(0.1) > Metric::Cosine.distance_to_score(0.5));
        assert!(Metric::Dot.distance_to_score(-10.0) > Metric::Dot.distance_to_score(-2.0));
        assert!(Metric::L2.distance_to_score(0.2) > Metric::L2.distance_to_score(4.0));
    }

    #[test]
    fn wal_op_round_trip() {
        for op in [WalOp::Insert, WalOp::Delete, WalOp::Checkpoint] {
            assert_eq!(WalOp::try_from(op as u8).unwrap(), op);
        }
        assert!(WalOp::try_from(99).is_err());
    }

    #[test]
    fn search_request_and_filter_serde_round_trip() {
        let filter = FilterExpr::and(vec![
            FilterExpr::eq("category", "rust"),
            FilterExpr::gte("year", 2024_i64),
        ]);
        let req = SearchRequest {
            vector: Some(vec![0.1, 0.2, 0.3, 0.4]),
            text: Some("acorn hnsw".to_string()),
            top_k: 5,
            filter: Some(filter),
            ..SearchRequest::default()
        };
        assert!(req.validate(4).is_ok());
        assert!(req.validate(8).is_err());

        let json = serde_json::to_string(&req).unwrap();
        let decoded: SearchRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, req);

        // Verify bincode round-trip for WAL-serialized PointRecord & Metadata.
        let mut metadata = Metadata::new();
        metadata.insert("category".to_string(), MetadataValue::from("rust"));
        metadata.insert("year".to_string(), MetadataValue::from(2026_i64));
        metadata.insert("score".to_string(), MetadataValue::from(0.95_f64));
        metadata.insert("active".to_string(), MetadataValue::from(true));
        metadata.insert(
            "tags".to_string(),
            MetadataValue::from(vec!["hnsw".to_string(), "acorn".to_string()]),
        );
        let record = PointRecord {
            id: 42,
            vector: vec![0.1, 0.2, 0.3, 0.4],
            metadata,
            text: Some("acorn hnsw".to_string()),
        };
        let bytes = bincode::serialize(&record).unwrap();
        let roundtrip: PointRecord = bincode::deserialize(&bytes).unwrap();
        assert_eq!(roundtrip, record);

        let req_bytes = bincode::serialize(&req).unwrap();
        let req_roundtrip: SearchRequest = bincode::deserialize(&req_bytes).unwrap();
        assert_eq!(req_roundtrip, req);
    }
}
