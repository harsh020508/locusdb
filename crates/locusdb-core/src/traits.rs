//! Locked subsystem trait contracts for parallel LocusDB development.
//!
//! **LOCKED CONTRACT (WP-0):** All traits are object-safe (`dyn Trait`) and
//! `Send + Sync` so parallel work packages (`WP-1` through `WP-5`) can implement
//! and compose subsystems independently without modifying `types.rs` or `traits.rs`.

use roaring::RoaringBitmap;

use crate::error::Result;
use crate::types::{
    FilterExpr, InternalId, Lsn, Metadata, Metric, QuantizationMode, WalEntry, WalOp,
};

/// Hardware-dispatched vector distance and similarity kernels (`WP-1`).
///
/// Implementations return **lower-is-better** distances from [`DistanceKernel::distance`]:
/// - [`Metric::Cosine`]: `1.0 - cosine_similarity(a, b)`
/// - [`Metric::Dot`]: `-dot(a, b)`
/// - [`Metric::L2`]: squared Euclidean distance `sum((a_i - b_i)^2)`
pub trait DistanceKernel: Send + Sync {
    /// Human-readable backend name (e.g. `"avx2_fma"`, `"neon"`, `"scalar"`).
    fn name(&self) -> &'static str;

    /// Distance metric implemented by this kernel.
    fn metric(&self) -> Metric;

    /// Computes lower-is-better distance between two equal-length vectors.
    fn distance(&self, a: &[f32], b: &[f32]) -> f32;

    /// Computes the raw dot product of two equal-length vectors.
    fn dot(&self, a: &[f32], b: &[f32]) -> f32;

    /// Computes the squared Euclidean (L2) distance between two equal-length vectors.
    fn l2_squared(&self, a: &[f32], b: &[f32]) -> f32;

    /// Converts a lower-is-better distance to a higher-is-better score.
    fn distance_to_score(&self, distance: f32) -> f32 {
        self.metric().distance_to_score(distance)
    }

    /// Computes distances from `query` to each vector in `vectors`, writing into `out`.
    fn batch_distances(&self, query: &[f32], vectors: &[&[f32]], out: &mut [f32]) {
        debug_assert_eq!(vectors.len(), out.len());
        for (dst, vec) in out.iter_mut().zip(vectors.iter()) {
            *dst = self.distance(query, vec);
        }
    }
}

/// Dense vector storage abstraction supporting FP32, SQ8, and Binary modes (`WP-1`, `WP-2`).
///
/// Typically pairs an `mmap`-backed FP32 slab for exact rescoring with an optional
/// compact quantized buffer (SQ8 4x or Binary 32x) for fast graph traversal.
pub trait VectorStorage: Send + Sync {
    /// Fixed dimensionality of vectors held in this store.
    fn dimension(&self) -> usize;

    /// Distance metric used when scoring vectors.
    fn metric(&self) -> Metric;

    /// Quantization mode used for [`VectorStorage::approx_distance`].
    fn quantization(&self) -> QuantizationMode;

    /// Total number of allocated internal vector slots.
    fn len(&self) -> usize;

    /// Returns `true` if no vector slots have been allocated.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends a new vector and returns its assigned [`InternalId`].
    fn push(&mut self, vector: &[f32]) -> Result<InternalId>;

    /// Overwrites the vector stored at an existing [`InternalId`].
    fn set(&mut self, id: InternalId, vector: &[f32]) -> Result<()>;

    /// Returns a zero-copy FP32 slice for `id` when available.
    fn get_fp32(&self, id: InternalId) -> Option<&[f32]>;

    /// Computes exact FP32 distance between stored slot `id` and `query`.
    fn distance(&self, id: InternalId, query: &[f32]) -> Option<f32>;

    /// Computes fast approximate (quantized) distance between slot `id` and `query`.
    /// Falls back to exact FP32 distance when quantization is [`QuantizationMode::Fp32`].
    fn approx_distance(&self, id: InternalId, query: &[f32]) -> Option<f32>;

    /// Computes fast approximate (quantized) distance between two stored slots.
    fn approx_distance_pair(&self, a: InternalId, b: InternalId) -> Option<f32>;

    /// Total bytes occupied by raw FP32 vectors.
    fn raw_bytes(&self) -> usize;

    /// Total bytes occupied by quantized vectors (`0` when unquantized).
    fn quantized_bytes(&self) -> usize;

    /// Flushes any buffered or memory-mapped writes to durable storage.
    fn flush(&self) -> Result<()> {
        Ok(())
    }
}

/// Approximate Nearest Neighbor index with tombstone deletion and ACORN-1 filtering (`WP-3`).
pub trait VectorIndex: Send + Sync {
    /// Inserts slot `id` into the graph using `storage` for neighbor distance evaluations.
    fn insert(&mut self, id: InternalId, vector: &[f32], storage: &dyn VectorStorage)
        -> Result<()>;

    /// Marks `id` as logically deleted (tombstone). Returns `true` if newly deleted.
    fn delete(&mut self, id: InternalId) -> Result<bool>;

    /// Returns `true` if `id` is currently marked as deleted.
    fn is_deleted(&self, id: InternalId) -> bool;

    /// Performs unfiltered ANN search, returning up to `k` `(internal_id, distance)` pairs
    /// sorted ascending by distance (lower is closer).
    fn search(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>>;

    /// Performs predicate-aware filtered ANN search (ACORN-1 / 2-hop expansion),
    /// returning up to `k` live `(internal_id, distance)` pairs present in `allowed`,
    /// sorted ascending by distance.
    fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        allowed: &RoaringBitmap,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>>;

    /// Number of indexed (non-deleted) entries.
    fn len(&self) -> usize;

    /// Returns `true` if the index contains no live entries.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of tombstone-deleted entries awaiting compaction.
    fn deleted_count(&self) -> usize;

    /// Estimated heap memory consumed by the graph structure in bytes.
    fn memory_bytes(&self) -> usize;

    /// Rebuilds the graph cleanly from the given slice of live slot IDs.
    fn rebuild(&mut self, live_ids: &[InternalId], storage: &dyn VectorStorage) -> Result<()>;
}

/// Sparse keyword search index implementing Okapi BM25 (`WP-4`).
pub trait TextIndex: Send + Sync {
    /// Tokenizes and indexes (or replaces) document text for slot `id`.
    fn index_document(&mut self, id: InternalId, text: &str) -> Result<()>;

    /// Removes slot `id` from the inverted index. Returns `true` if it was present.
    fn remove_document(&mut self, id: InternalId) -> Result<bool>;

    /// Searches indexed documents using BM25, optionally restricted to `allowed`.
    /// Returns up to `k` `(internal_id, score)` pairs sorted descending by score.
    fn search(
        &self,
        query: &str,
        k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> Result<Vec<(InternalId, f32)>>;

    /// Number of indexed documents.
    fn doc_count(&self) -> usize;

    /// Estimated heap memory consumed by postings and document lengths in bytes.
    fn memory_bytes(&self) -> usize;
}

/// Structured metadata inverted index producing `RoaringBitmap` candidate sets (`WP-4`).
pub trait MetadataIndex: Send + Sync {
    /// Indexes (or replaces) metadata fields for slot `id`.
    fn insert(&mut self, id: InternalId, metadata: &Metadata) -> Result<()>;

    /// Removes all metadata entries associated with slot `id`. Returns `true` if present.
    fn remove(&mut self, id: InternalId) -> Result<bool>;

    /// Evaluates a [`FilterExpr`] AST into the matching bitmap of internal IDs.
    fn evaluate(&self, expr: &FilterExpr) -> Result<RoaringBitmap>;

    /// Returns the estimated selectivity fraction in `[0.0, 1.0]` for `expr`.
    fn selectivity(&self, expr: &FilterExpr, total_live: usize) -> Result<f32> {
        if total_live == 0 {
            return Ok(0.0);
        }
        let matches = self.evaluate(expr)?.len() as f32;
        Ok((matches / total_live as f32).clamp(0.0, 1.0))
    }

    /// Returns a bitmap containing all currently indexed internal IDs.
    fn all_ids(&self) -> RoaringBitmap;

    /// Estimated heap memory consumed by inverted maps and range indexes in bytes.
    fn memory_bytes(&self) -> usize;
}

/// Durable CRC32-framed Write-Ahead Log storage (`WP-2`).
///
/// Frame wire layout (little-endian):
/// `[magic:2B][crc32:4B][len:4B][op:1B][lsn:8B][payload:len B]`
pub trait WalStorage: Send + Sync {
    /// Appends a single framed entry and returns its assigned [`Lsn`].
    fn append(&mut self, op: WalOp, payload: &[u8]) -> Result<Lsn>;

    /// Appends a batch of framed entries and syncs once, returning the last assigned [`Lsn`].
    fn append_batch(&mut self, entries: &[(WalOp, &[u8])]) -> Result<Lsn> {
        let mut last = self.last_lsn();
        for &(op, payload) in entries {
            last = self.append(op, payload)?;
        }
        self.sync()?;
        Ok(last)
    }

    /// Forces buffered WAL writes to stable storage (`fsync`).
    fn sync(&mut self) -> Result<()>;

    /// Replays all valid frames with `entry.lsn >= from_lsn`, stopping cleanly at any
    /// truncated tail after validating magic bytes and CRC32 checksums.
    fn replay_from(&self, from_lsn: Lsn) -> Result<Vec<WalEntry>>;

    /// Returns the highest committed [`Lsn`] (`0` if empty).
    fn last_lsn(&self) -> Lsn;

    /// Truncates or compacts WAL segments containing entries strictly older than `lsn`.
    fn truncate_before(&mut self, lsn: Lsn) -> Result<()>;
}
