//! ACORN-1 predicate-aware 2-hop filtered traversal and epoch-based visited pool.
//!
//! When searching an HNSW graph with a restrictive metadata filter bitmap
//! (`allowed`), standard post-filtering collapses because most direct 1-hop
//! neighbors fail the predicate. ACORN-1 solves this at query time without
//! building per-predicate sub-indexes:
//!
//! - On layer 0, when expanding node `u`, every live matching 1-hop neighbor
//!   is evaluated immediately.
//! - When `u` has too few matching 1-hop neighbors (or is itself non-matching),
//!   ACORN-1 expands **2-hop neighbors** through non-matching (or tombstoned)
//!   1-hop bridge nodes `v`, evaluating distances only on live nodes inside
//!   `allowed`.
//! - A separate `bridged` epoch tracker guarantees each non-matching bridge
//!   node's adjacency list is scanned at most once per query, keeping latency
//!   strictly bounded.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use parking_lot::Mutex;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::index::brute_force::{cmp_distance, drain_sorted_asc, push_top_k, OrderedCandidate};
use crate::index::tombstone::TombstoneSet;
use crate::traits::VectorStorage;
use crate::types::InternalId;

/// Tuning parameters controlling ACORN-1 2-hop expansion during filtered search.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcornConfig {
    /// If the fraction of direct 1-hop neighbors matching `allowed` falls below
    /// this threshold, 2-hop expansion is triggered through non-matching bridges.
    pub one_hop_match_ratio: f32,
    /// Upper cap on the number of non-matching bridge nodes expanded per query
    /// (relative to `ef_search` and selectivity) to keep tail latency bounded.
    pub min_bridge_budget: usize,
    /// Hard upper multiplier over `ef_search` for matching distance evaluations.
    pub eval_budget_multiplier: usize,
}

impl Default for AcornConfig {
    fn default() -> Self {
        Self {
            one_hop_match_ratio: 0.75,
            min_bridge_budget: 256,
            eval_budget_multiplier: 12,
        }
    }
}

/// Fast $O(1)$-reset epoch-stamped visited bitset.
///
/// Avoids clearing the backing buffer between queries by incrementing a `u32`
/// generation counter. The array is zeroed only once every $2^{32} - 1$ resets.
#[derive(Debug, Default)]
pub(crate) struct VisitedTracker {
    marks: Vec<u32>,
    generation: u32,
}

impl VisitedTracker {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            marks: vec![0; capacity],
            generation: 1,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self, required_len: usize) {
        if self.marks.len() < required_len {
            self.marks.resize(required_len, 0);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.marks.fill(0);
            self.generation = 1;
        }
    }

    /// Marks `id` visited. Returns `true` if `id` was **not** previously visited.
    #[inline]
    pub(crate) fn insert(&mut self, id: InternalId) -> bool {
        let idx = id as usize;
        if idx >= self.marks.len() {
            self.marks.resize(idx + 1, 0);
        }
        if self.marks[idx] == self.generation {
            return false;
        }
        self.marks[idx] = self.generation;
        true
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn contains(&self, id: InternalId) -> bool {
        let idx = id as usize;
        idx < self.marks.len() && self.marks[idx] == self.generation
    }
}

/// Thread-safe reusable pool of [`VisitedTracker`]s.
///
/// Skipped during `serde` serialization and rebuilt lazily on demand.
#[derive(Debug, Default)]
pub(crate) struct VisitedPool {
    pool: Mutex<Vec<VisitedTracker>>,
}

impl Clone for VisitedPool {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl VisitedPool {
    pub(crate) fn acquire(&self, required_len: usize) -> VisitedGuard<'_> {
        let mut tracker = self
            .pool
            .lock()
            .pop()
            .unwrap_or_else(|| VisitedTracker::new(required_len));
        tracker.reset(required_len);
        VisitedGuard {
            pool: self,
            tracker: Some(tracker),
        }
    }
}

/// RAII guard returning a [`VisitedTracker`] to its [`VisitedPool`] on drop.
pub(crate) struct VisitedGuard<'a> {
    pool: &'a VisitedPool,
    tracker: Option<VisitedTracker>,
}

impl std::ops::Deref for VisitedGuard<'_> {
    type Target = VisitedTracker;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.tracker
            .as_ref()
            .expect("tracker present while guarded")
    }
}

impl std::ops::DerefMut for VisitedGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.tracker
            .as_mut()
            .expect("tracker present while guarded")
    }
}

impl Drop for VisitedGuard<'_> {
    fn drop(&mut self) {
        if let Some(tracker) = self.tracker.take() {
            self.pool.pool.lock().push(tracker);
        }
    }
}

/// Executes ACORN-1 predicate-aware layer-0 search starting from `entry`.
///
/// Guarantees:
/// - Deleted nodes are never returned in results, though they may serve as
///   routing bridges.
/// - Non-matching nodes are never returned in results, though their 2-hop
///   neighborhoods are explored when direct 1-hop matches are sparse.
/// - If the graph contains at least `k` live nodes present in `allowed`, this
///   function always returns `k` results (falling back to bridge BFS and, only
///   if disconnected, remaining `allowed` IDs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_layer0_acorn<'a, F>(
    query: &[f32],
    entry: InternalId,
    k: usize,
    ef_search: usize,
    allowed: &RoaringBitmap,
    tombstones: &TombstoneSet,
    storage: &dyn VectorStorage,
    node_count: usize,
    live_count: usize,
    acorn_cfg: AcornConfig,
    visited_pool: &VisitedPool,
    mut layer0_neighbors: F,
    mut is_present: impl FnMut(InternalId) -> bool,
) -> Vec<(InternalId, f32)>
where
    F: FnMut(InternalId) -> &'a [InternalId],
{
    if k == 0 || allowed.is_empty() || live_count == 0 {
        return Vec::new();
    }

    let ef = ef_search.max(k);
    let selectivity = (allowed.len() as f64 / live_count.max(1) as f64).clamp(0.0001, 1.0);

    // Bounded budgets that adapt to filter selectivity.
    // At high selectivity (>= 0.30) the matching subgraph is well-connected, so
    // behave like normal HNSW traversal with generous eval budget and minimal 2-hop.
    // At low selectivity, scale budgets up inversely to selectivity to preserve recall.
    let max_evals = if selectivity >= 0.30 {
        (ef.saturating_mul(acorn_cfg.eval_budget_multiplier))
            .max(ef.saturating_mul(4))
            .min(node_count.max(1))
    } else {
        (ef.saturating_mul(acorn_cfg.eval_budget_multiplier))
            .max(((ef as f64) * (1.5 / selectivity)).min(node_count as f64) as usize)
            .min(node_count.max(1))
    };
    let max_bridges = if selectivity >= 0.30 {
        // High selectivity: 2-hop expansion is rarely needed; keep it tight.
        acorn_cfg.min_bridge_budget.min(node_count.max(1))
    } else {
        acorn_cfg
            .min_bridge_budget
            .max(((ef as f64) * (2.0 / selectivity)).min(node_count as f64) as usize)
            .min(node_count.max(1))
    };

    let mut evaluated = visited_pool.acquire(node_count);
    let mut bridged = visited_pool.acquire(node_count);

    // Min-heap of matching (or initial entry) candidates ordered closest-first.
    let mut candidates: BinaryHeap<Reverse<OrderedCandidate>> = BinaryHeap::with_capacity(ef * 2);
    // Max-heap of top-`ef` live matching results ordered farthest-first.
    let mut results: BinaryHeap<OrderedCandidate> = BinaryHeap::with_capacity(ef + 1);

    let mut eval_count: usize = 0;
    let mut bridge_count: usize = 0;

    let entry_is_valid = allowed.contains(entry) && !tombstones.is_deleted(entry);
    if let Some(entry_dist) = storage.approx_distance(entry, query) {
        if !entry_dist.is_nan() {
            evaluated.insert(entry);
            candidates.push(Reverse(OrderedCandidate::new(entry, entry_dist)));
            if entry_is_valid {
                push_top_k(&mut results, entry, entry_dist, ef);
                eval_count += 1;
            }
        }
    }

    // Track non-matching neighbors encountered while `results.len() < k` so we
    // can seed additional hops via BFS if the starting neighborhood is dry.
    let mut seed_queue: VecDeque<InternalId> = VecDeque::new();
    let mut deferred_bridges: Vec<InternalId> = Vec::new();

    while let Some(Reverse(curr)) = candidates.pop() {
        let worst_dist = results.peek().map(|r| r.distance).unwrap_or(f32::INFINITY);
        if results.len() >= ef && cmp_distance(curr.distance, worst_dist).is_gt() {
            break;
        }
        if results.len() >= k && eval_count >= max_evals {
            break;
        }

        let neighbors = layer0_neighbors(curr.id);
        if neighbors.is_empty() {
            continue;
        }

        let mut matching_1hop = 0usize;
        deferred_bridges.clear();

        // Pass 1: evaluate all matching 1-hop neighbors and collect non-matching bridges.
        for &nb in neighbors {
            if allowed.contains(nb) && !tombstones.is_deleted(nb) {
                matching_1hop += 1;
                if evaluated.insert(nb) {
                    if let Some(d) = storage.approx_distance(nb, query) {
                        if !d.is_nan() {
                            eval_count += 1;
                            let current_worst =
                                results.peek().map(|r| r.distance).unwrap_or(f32::INFINITY);
                            if results.len() < ef || cmp_distance(d, current_worst).is_le() {
                                candidates.push(Reverse(OrderedCandidate::new(nb, d)));
                                push_top_k(&mut results, nb, d, ef);
                            }
                        }
                    }
                }
            } else {
                deferred_bridges.push(nb);
            }
        }

        // Pass 2 (ACORN-1 2-hop expansion): only expand through non-matching
        // bridge nodes when 1-hop matching neighbors are sparse, or when the
        // current node itself doesn't match the predicate (routing case).
        // At high selectivity the matching subgraph is already well-connected,
        // so avoid wasting work on 2-hop expansion.
        let curr_matches = allowed.contains(curr.id) && !tombstones.is_deleted(curr.id);
        let match_ratio = matching_1hop as f32 / neighbors.len() as f32;
        let need_more = results.len() < ef;
        let should_expand_2hop = if selectivity >= 0.30 {
            (!curr_matches && need_more) || match_ratio < 0.25
        } else {
            !curr_matches || need_more || match_ratio < acorn_cfg.one_hop_match_ratio
        };

        if should_expand_2hop && !deferred_bridges.is_empty() {
            for &bridge in &deferred_bridges {
                if results.len() >= k && bridge_count >= max_bridges {
                    break;
                }
                // Core ACORN-1 optimization: only expand 2-hop through non-matching
                // (or tombstoned) bridge nodes. Matching nodes were already evaluated.
                let bridge_matches = allowed.contains(bridge) && !tombstones.is_deleted(bridge);
                if bridge_matches {
                    continue;
                }
                if !bridged.insert(bridge) {
                    continue;
                }
                bridge_count += 1;

                if results.len() < k {
                    seed_queue.push_back(bridge);
                }

                for &two_hop in layer0_neighbors(bridge) {
                    if !allowed.contains(two_hop) || tombstones.is_deleted(two_hop) {
                        continue;
                    }
                    if !evaluated.insert(two_hop) {
                        continue;
                    }
                    if let Some(d) = storage.approx_distance(two_hop, query) {
                        if !d.is_nan() {
                            eval_count += 1;
                            let current_worst =
                                results.peek().map(|r| r.distance).unwrap_or(f32::INFINITY);
                            if results.len() < ef || cmp_distance(d, current_worst).is_le() {
                                candidates.push(Reverse(OrderedCandidate::new(two_hop, d)));
                                push_top_k(&mut results, two_hop, d, ef);
                            }
                        }
                    }
                }
            }
        }
    }

    // If the starting neighborhood yielded fewer than `k` matching nodes
    // (extreme low selectivity), run a bounded BFS over unbridged graph hops
    // to locate enough matching nodes before checking remaining bitmap entries.
    if results.len() < k {
        if seed_queue.is_empty() && bridged.insert(entry) {
            seed_queue.push_back(entry);
        }
        while let Some(u) = seed_queue.pop_front() {
            if results.len() >= ef {
                break;
            }
            for &nb in layer0_neighbors(u) {
                if allowed.contains(nb) && !tombstones.is_deleted(nb) {
                    if evaluated.insert(nb) {
                        if let Some(d) = storage.approx_distance(nb, query) {
                            if !d.is_nan() {
                                push_top_k(&mut results, nb, d, ef);
                            }
                        }
                    }
                } else if bridged.insert(nb) {
                    seed_queue.push_back(nb);
                }
            }
        }
    }

    // Final safety net for disconnected components or sparse graphs: ensure we
    // never return fewer than `k` when `allowed` actually contains >= `k` live
    // indexed nodes.
    if results.len() < k {
        for id in allowed.iter() {
            if !is_present(id) || tombstones.is_deleted(id) {
                continue;
            }
            if !evaluated.insert(id) {
                continue;
            }
            if let Some(d) = storage.approx_distance(id, query) {
                if !d.is_nan() {
                    push_top_k(&mut results, id, d, ef);
                }
            }
        }
    }

    let mut sorted = drain_sorted_asc(results);
    sorted.truncate(k);
    sorted
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::HnswIndex;
    use crate::simd::slab::AlignedVectorSlab;
    use crate::traits::{VectorIndex, VectorStorage};
    use crate::types::{HnswConfig, Metric};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn random_vec(rng: &mut StdRng, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect()
    }

    fn brute_force_topk(
        storage: &AlignedVectorSlab,
        query: &[f32],
        allowed: &RoaringBitmap,
        k: usize,
    ) -> Vec<u32> {
        let mut scored: Vec<(u32, f32)> = allowed
            .iter()
            .filter_map(|id| storage.approx_distance(id, query).map(|d| (id, d)))
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        scored.truncate(k);
        scored.into_iter().map(|(id, _)| id).collect()
    }

    #[test]
    fn acorn_high_selectivity_50pct_recall() {
        let dim = 64usize;
        let n = 2000u32;
        let mut rng = StdRng::seed_from_u64(42);
        let mut slab = AlignedVectorSlab::new(dim, Metric::L2, n as usize).unwrap();
        let mut index = HnswIndex::new(HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 64,
        })
        .unwrap();
        for i in 0..n {
            let v = random_vec(&mut rng, dim);
            slab.insert(&v).unwrap();
            index.insert(i, &v, &slab).unwrap();
        }

        // 50% selectivity bitmap
        let mut allowed = RoaringBitmap::new();
        for i in 0..n {
            if i % 2 == 0 {
                allowed.insert(i);
            }
        }

        let k = 10usize;
        let mut recall_sum = 0.0f32;
        let queries = 50usize;
        for qi in 0..queries {
            let q = random_vec(&mut StdRng::seed_from_u64(1000 + qi as u64), dim);
            let truth = brute_force_topk(&slab, &q, &allowed, k);
            let got = index.search_filtered(&q, k, 64, &allowed, &slab).unwrap();
            let got_ids: Vec<u32> = got.into_iter().map(|(id, _)| id).collect();
            let hit = got_ids.iter().filter(|id| truth.contains(id)).count();
            recall_sum += hit as f32 / k as f32;
        }
        let recall = recall_sum / queries as f32;
        assert!(recall >= 0.90, "50% selectivity recall too low: {}", recall);
    }
}
