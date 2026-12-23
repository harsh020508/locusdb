//! Exact brute-force nearest-neighbor search and low-selectivity bitmap scanner.
//!
//! Serves two roles in LocusDB:
//! 1. **Adaptive Planner exact bitmap scan**: when filter selectivity is below
//!    `filter_exact_threshold` (default `5%`), scanning the matching
//!    [`RoaringBitmap`] directly with SIMD distances yields 100% recall faster
//!    than graph traversal.
//! 2. **Ground-truth oracle**: computes exact top-$k$ distances for Recall@k
//!    evaluation in unit tests and benchmarks.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use roaring::RoaringBitmap;

use crate::error::{LocusError, Result};
use crate::index::tombstone::TombstoneSet;
use crate::traits::{DistanceKernel, VectorIndex, VectorStorage};
use crate::types::InternalId;

/// Candidate ordered by `(distance, id)` with NaN-safe total ordering.
///
/// In a [`BinaryHeap`], the element with the largest distance (or largest ID
/// on tie) sits at the top, making it ideal for maintaining a bounded top-$k$
/// min-distance result set.
#[derive(Copy, Clone, Debug)]
pub(crate) struct OrderedCandidate {
    pub(crate) distance: f32,
    pub(crate) id: InternalId,
}

impl OrderedCandidate {
    #[inline]
    pub(crate) fn new(id: InternalId, distance: f32) -> Self {
        Self { distance, id }
    }
}

#[inline]
pub(crate) fn cmp_distance(a: f32, b: f32) -> Ordering {
    // Treat NaN as strictly worse (+infinity) so comparisons never panic.
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

impl PartialEq for OrderedCandidate {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        cmp_distance(self.distance, other.distance) == Ordering::Equal && self.id == other.id
    }
}

impl Eq for OrderedCandidate {}

impl PartialOrd for OrderedCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_distance(self.distance, other.distance).then_with(|| self.id.cmp(&other.id))
    }
}

/// Exact top-$k$ vector scanner and ground-truth [`VectorIndex`] oracle.
#[derive(Clone, Debug, Default)]
pub struct BruteForceIndex {
    ids: RoaringBitmap,
    tombstones: TombstoneSet,
}

impl BruteForceIndex {
    /// Creates an empty exact brute-force index.
    pub fn new() -> Self {
        Self {
            ids: RoaringBitmap::new(),
            tombstones: TombstoneSet::new(),
        }
    }

    /// Returns a reference to the internal tombstone set.
    #[inline]
    pub fn tombstones(&self) -> &TombstoneSet {
        &self.tombstones
    }

    /// Computes exact top-$k$ `(internal_id, distance)` pairs sorted ascending
    /// by distance over `storage` using `kernel`.
    ///
    /// When `allowed` is `Some(bitmap)`, only IDs present in `bitmap` are
    /// scored ($O(|\text{allowed}|)$ work). Tombstoned IDs are always skipped.
    pub fn search_exact(
        query: &[f32],
        k: usize,
        storage: &dyn VectorStorage,
        kernel: &dyn DistanceKernel,
        allowed: Option<&RoaringBitmap>,
        tombstones: Option<&TombstoneSet>,
    ) -> Result<Vec<(InternalId, f32)>> {
        if query.len() != storage.dimension() {
            return Err(LocusError::InvalidDimension {
                expected: storage.dimension(),
                actual: query.len(),
            });
        }
        if k == 0 || storage.is_empty() {
            return Ok(Vec::new());
        }

        let mut heap: BinaryHeap<OrderedCandidate> = BinaryHeap::with_capacity(k + 1);
        let max_slot = storage.len() as u32;

        let mut eval = |id: InternalId| {
            if id >= max_slot {
                return;
            }
            if let Some(ts) = tombstones {
                if ts.is_deleted(id) {
                    return;
                }
            }
            let dist = if let Some(vec) = storage.get_fp32(id) {
                kernel.distance(query, vec)
            } else if let Some(d) = storage.distance(id, query) {
                d
            } else {
                return;
            };
            push_top_k(&mut heap, id, dist, k);
        };

        if let Some(bitmap) = allowed {
            for id in bitmap.iter() {
                eval(id);
            }
        } else {
            for id in 0..max_slot {
                eval(id);
            }
        }

        Ok(drain_sorted_asc(heap))
    }

    /// Exact bitmap scan helper for the Adaptive Planner's low-selectivity path.
    ///
    /// Scores only live IDs inside `allowed` using `kernel` and returns up to
    /// `k` `(internal_id, distance)` pairs sorted ascending by distance.
    pub fn scan_bitmap(
        query: &[f32],
        k: usize,
        allowed: &RoaringBitmap,
        storage: &dyn VectorStorage,
        kernel: &dyn DistanceKernel,
        tombstones: &TombstoneSet,
    ) -> Result<Vec<(InternalId, f32)>> {
        Self::search_exact(query, k, storage, kernel, Some(allowed), Some(tombstones))
    }

    /// Exact top-$k$ search using `storage`'s built-in [`VectorStorage::distance`]
    /// method when no separate [`DistanceKernel`] is provided.
    pub fn search_storage(
        query: &[f32],
        k: usize,
        storage: &dyn VectorStorage,
        allowed: Option<&RoaringBitmap>,
        tombstones: Option<&TombstoneSet>,
    ) -> Result<Vec<(InternalId, f32)>> {
        if query.len() != storage.dimension() {
            return Err(LocusError::InvalidDimension {
                expected: storage.dimension(),
                actual: query.len(),
            });
        }
        if k == 0 || storage.is_empty() {
            return Ok(Vec::new());
        }

        let mut heap: BinaryHeap<OrderedCandidate> = BinaryHeap::with_capacity(k + 1);
        let max_slot = storage.len() as u32;

        let mut eval = |id: InternalId| {
            if id >= max_slot {
                return;
            }
            if let Some(ts) = tombstones {
                if ts.is_deleted(id) {
                    return;
                }
            }
            if let Some(dist) = storage.distance(id, query) {
                push_top_k(&mut heap, id, dist, k);
            }
        };

        if let Some(bitmap) = allowed {
            for id in bitmap.iter() {
                eval(id);
            }
        } else {
            for id in 0..max_slot {
                eval(id);
            }
        }

        Ok(drain_sorted_asc(heap))
    }

    fn search_indexed(
        &self,
        query: &[f32],
        k: usize,
        allowed: Option<&RoaringBitmap>,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        if query.len() != storage.dimension() {
            return Err(LocusError::InvalidDimension {
                expected: storage.dimension(),
                actual: query.len(),
            });
        }
        if k == 0 || self.ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut heap: BinaryHeap<OrderedCandidate> = BinaryHeap::with_capacity(k + 1);

        let mut eval = |id: InternalId| {
            if self.tombstones.is_deleted(id) {
                return;
            }
            if let Some(dist) = storage.distance(id, query) {
                push_top_k(&mut heap, id, dist, k);
            }
        };

        if let Some(bm) = allowed {
            if bm.len() < self.ids.len() {
                for id in bm.iter() {
                    if self.ids.contains(id) {
                        eval(id);
                    }
                }
            } else {
                for id in self.ids.iter() {
                    if bm.contains(id) {
                        eval(id);
                    }
                }
            }
        } else {
            for id in self.ids.iter() {
                eval(id);
            }
        }

        Ok(drain_sorted_asc(heap))
    }
}

#[inline]
pub(crate) fn push_top_k(
    heap: &mut BinaryHeap<OrderedCandidate>,
    id: InternalId,
    distance: f32,
    k: usize,
) {
    if distance.is_nan() {
        return;
    }
    let cand = OrderedCandidate::new(id, distance);
    if heap.len() < k {
        heap.push(cand);
    } else if let Some(worst) = heap.peek() {
        if cand < *worst {
            heap.pop();
            heap.push(cand);
        }
    }
}

#[inline]
pub(crate) fn drain_sorted_asc(heap: BinaryHeap<OrderedCandidate>) -> Vec<(InternalId, f32)> {
    heap.into_sorted_vec()
        .into_iter()
        .map(|c| (c.id, c.distance))
        .collect()
}

impl VectorIndex for BruteForceIndex {
    fn insert(
        &mut self,
        id: InternalId,
        vector: &[f32],
        storage: &dyn VectorStorage,
    ) -> Result<()> {
        if vector.len() != storage.dimension() {
            return Err(LocusError::InvalidDimension {
                expected: storage.dimension(),
                actual: vector.len(),
            });
        }
        self.tombstones.clear_deleted(id);
        self.ids.insert(id);
        Ok(())
    }

    fn delete(&mut self, id: InternalId) -> Result<bool> {
        if !self.ids.contains(id) {
            return Ok(false);
        }
        Ok(self.tombstones.mark_deleted(id))
    }

    fn is_deleted(&self, id: InternalId) -> bool {
        self.tombstones.is_deleted(id)
    }

    fn search(
        &self,
        query: &[f32],
        k: usize,
        _ef_search: usize,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        self.search_indexed(query, k, None, storage)
    }

    fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        _ef_search: usize,
        allowed: &RoaringBitmap,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        self.search_indexed(query, k, Some(allowed), storage)
    }

    fn len(&self) -> usize {
        let total = self.ids.len() as usize;
        let deleted = self.tombstones.bitmap().intersection_len(&self.ids) as usize;
        total.saturating_sub(deleted)
    }

    fn deleted_count(&self) -> usize {
        self.tombstones.bitmap().intersection_len(&self.ids) as usize
    }

    fn memory_bytes(&self) -> usize {
        self.ids.serialized_size() + self.tombstones.memory_bytes()
    }

    fn rebuild(&mut self, live_ids: &[InternalId], _storage: &dyn VectorStorage) -> Result<()> {
        let mut next_ids = RoaringBitmap::new();
        for &id in live_ids {
            next_ids.insert(id);
        }
        self.ids = next_ids;
        self.tombstones.clear();
        Ok(())
    }
}
