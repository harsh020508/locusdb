//! From-scratch Hierarchical Navigable Small World (HNSW) vector index.
//!
//! Features:
//! - Deterministic seedable level RNG (`ChaCha8Rng`) with
//!   $l = \lfloor -\ln(u) / \ln(M) \rfloor$.
//! - Cache-friendly flat contiguous layer-0 adjacency buffer (`M_max0 = 2 * M`)
//!   and compact sparse upper-layer lists (`M_max = M`).
//! - Algorithm 4 heuristic neighbor selection (`select_neighbors_heuristic`)
//!   with `extend_candidates` and `keep_pruned_connections` to preserve
//!   long-range connectivity on clustered embeddings.
//! - Tombstone-aware traversal (deleted nodes stay routable, never returned).
//! - ACORN-1 predicate-aware 2-hop filtered search (`search_filtered`).
//! - Snapshot serialization (`serde` + `to_bytes`/`from_bytes` with magic header).
//! - Graph compaction / rebuild excluding tombstones.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::error::{LocusError, Result};
use crate::index::acorn::{search_layer0_acorn, AcornConfig, VisitedPool};
use crate::index::brute_force::{cmp_distance, drain_sorted_asc, push_top_k, OrderedCandidate};
use crate::index::tombstone::TombstoneSet;
use crate::traits::{VectorIndex, VectorStorage};
use crate::types::{HnswConfig, InternalId};

/// Magic header for binary HNSW snapshots (`"LXHN"`).
const HNSW_SNAPSHOT_MAGIC: [u8; 4] = *b"LXHN";

/// Binary snapshot format version.
const HNSW_SNAPSHOT_VERSION: u32 = 1;

/// Sentinel marking an unpopulated slot in `levels`.
const ABSENT_LEVEL: u8 = u8::MAX;

/// Sentinel marking a node without upper-layer adjacency lists (`level == 0`).
const NO_UPPER: u32 = u32::MAX;

/// Hard upper bound on HNSW hierarchy depth (far beyond $10^{18}$ nodes).
const MAX_ALLOWED_LEVEL: usize = 63;

/// Default deterministic seed used by [`HnswIndex::new`].
const DEFAULT_SEED: u64 = 0x4C4F_4355_535F_484E;

/// Serializable RNG state for deterministic round-trips across snapshots.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct RngState {
    seed: u64,
    word_pos: u128,
}

impl RngState {
    fn from_rng(seed: u64, rng: &ChaCha8Rng) -> Self {
        Self {
            seed,
            word_pos: rng.get_word_pos(),
        }
    }

    fn into_rng(self) -> ChaCha8Rng {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        rng.set_word_pos(self.word_pos);
        rng
    }
}

/// On-wire representation of [`HnswIndex`] used for `serde` and binary snapshots.
#[derive(Serialize, Deserialize)]
struct HnswSnapshot {
    config: HnswConfig,
    acorn: AcornConfig,
    m_max: usize,
    m_max0: usize,
    ml: f64,
    entry_point: Option<InternalId>,
    max_level: usize,
    levels: Vec<u8>,
    layer0_edges: Vec<InternalId>,
    layer0_len: Vec<u32>,
    upper_idx: Vec<u32>,
    upper_nodes: Vec<Vec<Vec<InternalId>>>,
    total_present: usize,
    tombstones: TombstoneSet,
    rng_state: RngState,
}

/// Multi-layer HNSW approximate nearest-neighbor graph index with tombstone
/// deletion and ACORN-1 predicate-aware filtered traversal.
pub struct HnswIndex {
    config: HnswConfig,
    acorn: AcornConfig,
    m_max: usize,
    m_max0: usize,
    ml: f64,
    entry_point: Option<InternalId>,
    max_level: usize,
    /// Per-slot assigned max level (`ABSENT_LEVEL` if slot is empty).
    levels: Vec<u8>,
    /// Flat contiguous layer-0 neighbor table: slot `id` occupies
    /// `[id * m_max0 .. id * m_max0 + layer0_len[id]]`.
    layer0_edges: Vec<InternalId>,
    /// Active neighbor count at layer 0 for each slot.
    layer0_len: Vec<u32>,
    /// Index into `upper_nodes` for slots with `level >= 1`, or `NO_UPPER`.
    upper_idx: Vec<u32>,
    /// For a node with `level >= 1`, `upper_nodes[idx][layer - 1]` holds its
    /// neighbors on `layer`.
    upper_nodes: Vec<Vec<Vec<InternalId>>>,
    /// Total number of indexed slots (live + tombstoned).
    total_present: usize,
    /// Soft-deleted slot IDs (still routable, excluded from returned results).
    tombstones: TombstoneSet,
    /// Base seed used for level generation and deterministic compaction.
    seed: u64,
    /// Deterministic RNG generating node levels.
    rng: ChaCha8Rng,
    /// Reusable epoch-based visited tracker pool for concurrent searches.
    visited_pool: VisitedPool,
}

impl std::fmt::Debug for HnswIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HnswIndex")
            .field("config", &self.config)
            .field("entry_point", &self.entry_point)
            .field("max_level", &self.max_level)
            .field("total_present", &self.total_present)
            .field("deleted_count", &self.tombstones.deleted_count())
            .finish()
    }
}

impl Clone for HnswIndex {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            acorn: self.acorn,
            m_max: self.m_max,
            m_max0: self.m_max0,
            ml: self.ml,
            entry_point: self.entry_point,
            max_level: self.max_level,
            levels: self.levels.clone(),
            layer0_edges: self.layer0_edges.clone(),
            layer0_len: self.layer0_len.clone(),
            upper_idx: self.upper_idx.clone(),
            upper_nodes: self.upper_nodes.clone(),
            total_present: self.total_present,
            tombstones: self.tombstones.clone(),
            seed: self.seed,
            rng: self.rng.clone(),
            visited_pool: VisitedPool::default(),
        }
    }
}

impl Serialize for HnswIndex {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.to_snapshot().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for HnswIndex {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let snap = HnswSnapshot::deserialize(deserializer)?;
        Self::from_snapshot(snap).map_err(serde::de::Error::custom)
    }
}

impl HnswIndex {
    /// Creates a new empty HNSW index with the default deterministic RNG seed.
    pub fn new(config: HnswConfig) -> Result<Self> {
        Self::with_seed(config, DEFAULT_SEED)
    }

    /// Creates a new empty HNSW index using an explicit RNG seed for
    /// reproducible level assignments.
    pub fn with_seed(config: HnswConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let m_max = config.m;
        let m_max0 = config.m.checked_mul(2).ok_or_else(|| {
            LocusError::InvalidConfig(format!("hnsw.m is too large: {}", config.m))
        })?;
        let ml = 1.0 / (config.m as f64).ln();
        Ok(Self {
            config,
            acorn: AcornConfig::default(),
            m_max,
            m_max0,
            ml,
            entry_point: None,
            max_level: 0,
            levels: Vec::new(),
            layer0_edges: Vec::new(),
            layer0_len: Vec::new(),
            upper_idx: Vec::new(),
            upper_nodes: Vec::new(),
            total_present: 0,
            tombstones: TombstoneSet::new(),
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            visited_pool: VisitedPool::default(),
        })
    }

    /// Overrides the ACORN-1 filtered traversal configuration.
    pub fn set_acorn_config(&mut self, acorn: AcornConfig) {
        self.acorn = acorn;
    }

    /// Returns the active ACORN-1 configuration.
    #[inline]
    pub fn acorn_config(&self) -> AcornConfig {
        self.acorn
    }

    /// Returns the HNSW hyperparameters.
    #[inline]
    pub fn config(&self) -> &HnswConfig {
        &self.config
    }

    /// Returns the current graph entry point, if non-empty.
    #[inline]
    pub fn entry_point(&self) -> Option<InternalId> {
        self.entry_point
    }

    /// Returns the highest layer currently present in the graph.
    #[inline]
    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// Returns the total number of indexed slots including tombstones.
    #[inline]
    pub fn total_nodes(&self) -> usize {
        self.total_present
    }

    /// Returns a reference to the internal [`TombstoneSet`].
    #[inline]
    pub fn tombstones(&self) -> &TombstoneSet {
        &self.tombstones
    }

    /// Returns the fraction of indexed slots that are currently tombstoned.
    #[inline]
    pub fn deleted_ratio(&self) -> f32 {
        self.tombstones.deleted_ratio(self.total_present)
    }

    /// Returns `true` if `id` exists in the graph (even if tombstoned).
    #[inline]
    pub fn contains(&self, id: InternalId) -> bool {
        self.is_present(id)
    }

    /// Returns the neighbor slice of `id` at `layer`.
    pub fn neighbors(&self, id: InternalId, layer: usize) -> &[InternalId] {
        if !self.is_present(id) {
            return &[];
        }
        self.node_neighbors(id, layer)
    }

    /// Returns the assigned maximum layer of `id`, if present.
    pub fn node_level(&self, id: InternalId) -> Option<usize> {
        let lvl = *self.levels.get(id as usize)?;
        (lvl != ABSENT_LEVEL).then_some(lvl as usize)
    }

    /// Serializes the full HNSW graph into a versioned binary snapshot.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let snap = self.to_snapshot();
        let payload_len = bincode::serialized_size(&snap)? as usize;
        let mut out = Vec::with_capacity(8 + payload_len);
        out.extend_from_slice(&HNSW_SNAPSHOT_MAGIC);
        out.extend_from_slice(&HNSW_SNAPSHOT_VERSION.to_le_bytes());
        bincode::serialize_into(&mut out, &snap)?;
        Ok(out)
    }

    /// Deserializes a binary snapshot produced by [`HnswIndex::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(LocusError::SnapshotCorrupt(
                "HNSW snapshot shorter than 8-byte header".to_string(),
            ));
        }
        if bytes[0..4] != HNSW_SNAPSHOT_MAGIC {
            return Err(LocusError::SnapshotCorrupt(
                "HNSW snapshot magic mismatch".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != HNSW_SNAPSHOT_VERSION {
            return Err(LocusError::SnapshotCorrupt(format!(
                "unsupported HNSW snapshot version: {version}"
            )));
        }
        let snap: HnswSnapshot = bincode::deserialize(&bytes[8..])
            .map_err(|e| LocusError::SnapshotCorrupt(format!("corrupt HNSW payload: {e}")))?;
        Self::from_snapshot(snap)
    }

    /// Builds a fresh, compacted HNSW graph containing only live (non-deleted)
    /// nodes from `self`.
    pub fn compact(&self, storage: &dyn VectorStorage) -> Result<Self> {
        let mut live_ids = Vec::with_capacity(self.len());
        for (idx, &lvl) in self.levels.iter().enumerate() {
            let id = idx as InternalId;
            if lvl != ABSENT_LEVEL && !self.tombstones.is_deleted(id) {
                live_ids.push(id);
            }
        }
        let mut rebuilt = Self::with_seed(self.config, self.seed)?;
        rebuilt.set_acorn_config(self.acorn);
        for id in live_ids {
            let vec = storage
                .get_fp32(id)
                .ok_or(LocusError::InternalIdNotFound(id))?;
            rebuilt.insert(id, vec, storage)?;
        }
        Ok(rebuilt)
    }

    /// Compacts `self` in place by rebuilding without tombstoned nodes.
    pub fn compact_in_place(&mut self, storage: &dyn VectorStorage) -> Result<()> {
        let rebuilt = self.compact(storage)?;
        *self = rebuilt;
        Ok(())
    }

    /// Naive post-filtering helper exposed for benchmarks (WP-7).
    ///
    /// Runs standard unfiltered HNSW search for top `k` candidates and drops
    /// those absent from `allowed`. Demonstrates the recall and result-count
    /// collapse that ACORN-1 and the Adaptive Planner eliminate.
    pub fn search_naive_postfilter(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        allowed: &RoaringBitmap,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        let raw = self.search(query, k, ef_search, storage)?;
        Ok(raw
            .into_iter()
            .filter(|(id, _)| allowed.contains(*id))
            .collect())
    }

    /// Oversampled naive post-filtering helper for benchmarks (WP-7).
    ///
    /// Fetches `k * oversample` unfiltered HNSW hits, drops non-matching IDs,
    /// and truncates to `k`.
    pub fn search_naive_postfilter_oversampled(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        oversample: usize,
        allowed: &RoaringBitmap,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        let fetch_k = k.saturating_mul(oversample.max(1));
        let ef = ef_search.max(fetch_k);
        let raw = self.search(query, fetch_k, ef, storage)?;
        Ok(raw
            .into_iter()
            .filter(|(id, _)| allowed.contains(*id))
            .take(k)
            .collect())
    }

    /// Algorithm 4 from Malkov & Yashunin (2018): heuristic neighbor selection
    /// that preserves diverse long-range edges on clustered distributions.
    ///
    /// - `candidates`: `(id, distance_to_base)` pairs.
    /// - `max_m`: maximum number of neighbors to return.
    /// - `layer`: graph layer used when `extend_candidates` is enabled.
    /// - `extend_candidates`: when `true`, expands `candidates` with each
    ///   candidate's existing neighbors at `layer`.
    /// - `keep_pruned_connections`: when `true`, backfills from discarded
    ///   candidates closest-first up to `max_m` so nodes never get orphaned.
    #[allow(clippy::too_many_arguments)]
    pub fn select_neighbors_heuristic(
        &self,
        base_id: InternalId,
        candidates: &[(InternalId, f32)],
        max_m: usize,
        layer: usize,
        extend_candidates: bool,
        keep_pruned_connections: bool,
        storage: &dyn VectorStorage,
    ) -> Vec<InternalId> {
        if max_m == 0 || candidates.is_empty() {
            return Vec::new();
        }

        let mut working: BinaryHeap<Reverse<OrderedCandidate>> =
            BinaryHeap::with_capacity(candidates.len());

        if extend_candidates {
            let mut seen = self.visited_pool.acquire(self.levels.len());
            seen.insert(base_id);
            for &(cid, dist) in candidates {
                if dist.is_nan() || !seen.insert(cid) {
                    continue;
                }
                working.push(Reverse(OrderedCandidate::new(cid, dist)));
            }
            for &(cid, _) in candidates {
                for &nb in self.node_neighbors(cid, layer) {
                    if !seen.insert(nb) {
                        continue;
                    }
                    if let Some(d) = storage.approx_distance_pair(base_id, nb) {
                        if !d.is_nan() {
                            working.push(Reverse(OrderedCandidate::new(nb, d)));
                        }
                    }
                }
            }
        } else {
            // Deduplicate only when inserting into working heap.
            let mut seen = self.visited_pool.acquire(self.levels.len());
            seen.insert(base_id);
            for &(cid, dist) in candidates {
                if dist.is_nan() || !seen.insert(cid) {
                    continue;
                }
                working.push(Reverse(OrderedCandidate::new(cid, dist)));
            }
        }

        // Fast path: if all candidates already fit within `max_m`, no pruning needed.
        if working.len() <= max_m {
            return working.into_iter().map(|r| r.0.id).collect();
        }

        let mut selected: Vec<InternalId> = Vec::with_capacity(max_m);
        let mut discarded: Vec<OrderedCandidate> = Vec::new();

        while let Some(Reverse(e)) = working.pop() {
            if selected.len() >= max_m {
                break;
            }
            let mut good = true;
            for &r in &selected {
                if let Some(dist_er) = storage.approx_distance_pair(e.id, r) {
                    // Occluded if `e` is closer to an already-selected neighbor `r`
                    // than to `base_id`.
                    if cmp_distance(dist_er, e.distance).is_lt() {
                        good = false;
                        break;
                    }
                }
            }
            if good {
                selected.push(e.id);
            } else {
                discarded.push(e);
            }
        }

        if keep_pruned_connections && selected.len() < max_m {
            // `working` pops in ascending distance order, so `discarded` is already
            // sorted ascending by distance to `base_id`.
            for d in discarded {
                if selected.len() >= max_m {
                    break;
                }
                selected.push(d.id);
            }
        }

        selected
    }

    fn to_snapshot(&self) -> HnswSnapshot {
        HnswSnapshot {
            config: self.config,
            acorn: self.acorn,
            m_max: self.m_max,
            m_max0: self.m_max0,
            ml: self.ml,
            entry_point: self.entry_point,
            max_level: self.max_level,
            levels: self.levels.clone(),
            layer0_edges: self.layer0_edges.clone(),
            layer0_len: self.layer0_len.clone(),
            upper_idx: self.upper_idx.clone(),
            upper_nodes: self.upper_nodes.clone(),
            total_present: self.total_present,
            tombstones: self.tombstones.clone(),
            rng_state: RngState::from_rng(self.seed, &self.rng),
        }
    }

    fn from_snapshot(snap: HnswSnapshot) -> Result<Self> {
        snap.config.validate()?;
        let expected_m_max0 = snap.config.m.checked_mul(2).ok_or_else(|| {
            LocusError::SnapshotCorrupt(format!("invalid hnsw.m in snapshot: {}", snap.config.m))
        })?;
        if snap.m_max != snap.config.m || snap.m_max0 != expected_m_max0 {
            return Err(LocusError::SnapshotCorrupt(
                "HNSW snapshot degree limits do not match config".to_string(),
            ));
        }
        let slot_count = snap.levels.len();
        if snap.layer0_len.len() != slot_count || snap.upper_idx.len() != slot_count {
            return Err(LocusError::SnapshotCorrupt(
                "HNSW snapshot slot array length mismatch".to_string(),
            ));
        }
        let expected_edges = slot_count.checked_mul(snap.m_max0).ok_or_else(|| {
            LocusError::SnapshotCorrupt("HNSW snapshot edge buffer overflow".to_string())
        })?;
        if snap.layer0_edges.len() != expected_edges {
            return Err(LocusError::SnapshotCorrupt(
                "HNSW snapshot layer-0 edge buffer length mismatch".to_string(),
            ));
        }
        if let Some(ep) = snap.entry_point {
            if ep as usize >= slot_count || snap.levels[ep as usize] == ABSENT_LEVEL {
                return Err(LocusError::SnapshotCorrupt(format!(
                    "HNSW snapshot entry point {ep} is invalid"
                )));
            }
        }
        let rng = snap.rng_state.into_rng();
        Ok(Self {
            config: snap.config,
            acorn: snap.acorn,
            m_max: snap.m_max,
            m_max0: snap.m_max0,
            ml: snap.ml,
            entry_point: snap.entry_point,
            max_level: snap.max_level,
            levels: snap.levels,
            layer0_edges: snap.layer0_edges,
            layer0_len: snap.layer0_len,
            upper_idx: snap.upper_idx,
            upper_nodes: snap.upper_nodes,
            total_present: snap.total_present,
            tombstones: snap.tombstones,
            seed: snap.rng_state.seed,
            rng,
            visited_pool: VisitedPool::default(),
        })
    }

    #[inline]
    fn is_present(&self, id: InternalId) -> bool {
        let idx = id as usize;
        idx < self.levels.len() && self.levels[idx] != ABSENT_LEVEL
    }

    #[inline]
    fn max_links_for_layer(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m_max0
        } else {
            self.m_max
        }
    }

    #[inline]
    fn sample_level(&mut self) -> usize {
        let u: f64 = self.rng.gen::<f64>().max(f64::MIN_POSITIVE);
        let level = (-u.ln() * self.ml).floor() as usize;
        level.min(MAX_ALLOWED_LEVEL)
    }

    fn ensure_slot(&mut self, id: InternalId, level: usize) {
        let idx = id as usize;
        if idx >= self.levels.len() {
            let new_len = idx + 1;
            self.levels.resize(new_len, ABSENT_LEVEL);
            self.layer0_len.resize(new_len, 0);
            self.upper_idx.resize(new_len, NO_UPPER);
            self.layer0_edges.resize(new_len * self.m_max0, 0);
        }
        self.levels[idx] = level as u8;
        self.layer0_len[idx] = 0;

        if level > 0 {
            let layers = vec![Vec::with_capacity(self.m_max); level];
            if self.upper_idx[idx] == NO_UPPER {
                let u_idx = self.upper_nodes.len() as u32;
                self.upper_nodes.push(layers);
                self.upper_idx[idx] = u_idx;
            } else {
                self.upper_nodes[self.upper_idx[idx] as usize] = layers;
            }
        } else {
            self.upper_idx[idx] = NO_UPPER;
        }
    }

    #[inline]
    fn layer0_slice(&self, id: InternalId) -> &[InternalId] {
        let idx = id as usize;
        if idx >= self.layer0_len.len() {
            return &[];
        }
        let start = idx * self.m_max0;
        let len = self.layer0_len[idx] as usize;
        &self.layer0_edges[start..start + len]
    }

    #[inline]
    fn node_neighbors(&self, id: InternalId, layer: usize) -> &[InternalId] {
        if layer == 0 {
            self.layer0_slice(id)
        } else {
            let idx = id as usize;
            if idx >= self.upper_idx.len() {
                return &[];
            }
            let u_idx = self.upper_idx[idx];
            if u_idx == NO_UPPER {
                return &[];
            }
            let layers = &self.upper_nodes[u_idx as usize];
            if layer > layers.len() {
                return &[];
            }
            &layers[layer - 1]
        }
    }

    fn set_node_neighbors(&mut self, id: InternalId, layer: usize, neighbors: &[InternalId]) {
        let idx = id as usize;
        if layer == 0 {
            let max_m = self.m_max0;
            let count = neighbors.len().min(max_m);
            let start = idx * max_m;
            self.layer0_edges[start..start + count].copy_from_slice(&neighbors[..count]);
            self.layer0_len[idx] = count as u32;
        } else {
            let u_idx = self.upper_idx[idx];
            debug_assert_ne!(u_idx, NO_UPPER);
            let list = &mut self.upper_nodes[u_idx as usize][layer - 1];
            list.clear();
            let count = neighbors.len().min(self.m_max);
            list.extend_from_slice(&neighbors[..count]);
        }
    }

    /// Removes all bidirectional links referencing `id` prior to re-insertion.
    fn unlink_node(&mut self, id: InternalId) {
        let level = match self.node_level(id) {
            Some(l) => l,
            None => return,
        };
        for layer in 0..=level {
            let old_neighbors: Vec<InternalId> = self.node_neighbors(id, layer).to_vec();
            for nb in old_neighbors {
                if layer == 0 {
                    let idx = nb as usize;
                    let start = idx * self.m_max0;
                    let mut len = self.layer0_len[idx] as usize;
                    let mut i = 0;
                    while i < len {
                        if self.layer0_edges[start + i] == id {
                            len -= 1;
                            self.layer0_edges[start + i] = self.layer0_edges[start + len];
                        } else {
                            i += 1;
                        }
                    }
                    self.layer0_len[idx] = len as u32;
                } else {
                    let u_idx = self.upper_idx[nb as usize];
                    if u_idx != NO_UPPER {
                        if let Some(list) = self.upper_nodes[u_idx as usize].get_mut(layer - 1) {
                            list.retain(|&x| x != id);
                        }
                    }
                }
            }
            if layer == 0 {
                self.layer0_len[id as usize] = 0;
            } else {
                let u_idx = self.upper_idx[id as usize];
                if u_idx != NO_UPPER {
                    if let Some(list) = self.upper_nodes[u_idx as usize].get_mut(layer - 1) {
                        list.clear();
                    }
                }
            }
        }
        self.tombstones.clear_deleted(id);
        self.levels[id as usize] = ABSENT_LEVEL;
        self.total_present = self.total_present.saturating_sub(1);

        if self.entry_point == Some(id) {
            let mut best_ep: Option<InternalId> = None;
            let mut best_lvl: usize = 0;
            for (i, &lvl) in self.levels.iter().enumerate() {
                if lvl != ABSENT_LEVEL && (best_ep.is_none() || lvl as usize > best_lvl) {
                    best_ep = Some(i as InternalId);
                    best_lvl = lvl as usize;
                }
            }
            self.entry_point = best_ep;
            self.max_level = best_lvl;
        }
    }

    /// Greedy single-element descent on upper layers (`layer > 0`).
    ///
    /// Deleted nodes remain valid routing hops so connectivity is preserved.
    fn greedy_search_layer(
        &self,
        query: &[f32],
        mut curr: InternalId,
        mut curr_dist: f32,
        layer: usize,
        storage: &dyn VectorStorage,
    ) -> (InternalId, f32) {
        loop {
            let mut improved = false;
            for &nb in self.node_neighbors(curr, layer) {
                if let Some(d) = storage.approx_distance(nb, query) {
                    if !d.is_nan() && cmp_distance(d, curr_dist).is_lt() {
                        curr = nb;
                        curr_dist = d;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (curr, curr_dist)
    }

    /// Standard HNSW beam search on `layer` returning up to `ef` nearest
    /// `(internal_id, distance)` pairs sorted ascending by distance.
    ///
    /// When `exclude_tombstones` is `true`, deleted nodes are still expanded as
    /// routing hops while only live nodes occupy slots in the result heap.
    fn search_layer(
        &self,
        query: &[f32],
        entry: OrderedCandidate,
        ef: usize,
        layer: usize,
        exclude_tombstones: bool,
        storage: &dyn VectorStorage,
    ) -> Vec<(InternalId, f32)> {
        let mut visited = self.visited_pool.acquire(self.levels.len());
        visited.insert(entry.id);

        let mut candidates: BinaryHeap<Reverse<OrderedCandidate>> =
            BinaryHeap::with_capacity(ef.saturating_mul(2).max(16));
        let mut results: BinaryHeap<OrderedCandidate> = BinaryHeap::with_capacity(ef + 1);

        candidates.push(Reverse(entry));
        if !exclude_tombstones || !self.tombstones.is_deleted(entry.id) {
            results.push(entry);
        }

        while let Some(Reverse(curr)) = candidates.pop() {
            if results.len() >= ef {
                if let Some(worst) = results.peek() {
                    if cmp_distance(curr.distance, worst.distance).is_gt() {
                        break;
                    }
                }
            }

            for &nb in self.node_neighbors(curr.id, layer) {
                if !visited.insert(nb) {
                    continue;
                }
                let dist = match storage.approx_distance(nb, query) {
                    Some(d) if !d.is_nan() => d,
                    _ => continue,
                };

                let should_push = if results.len() < ef {
                    true
                } else if let Some(worst) = results.peek() {
                    cmp_distance(dist, worst.distance).is_le()
                } else {
                    true
                };

                if should_push {
                    candidates.push(Reverse(OrderedCandidate::new(nb, dist)));
                    if !exclude_tombstones || !self.tombstones.is_deleted(nb) {
                        push_top_k(&mut results, nb, dist, ef);
                    }
                }
            }
        }

        drain_sorted_asc(results)
    }

    /// Adds bidirectional link `new_id <-> neighbor` at `layer`, pruning
    /// `neighbor`'s adjacency list via Algorithm 4 when it exceeds `max_m`.
    fn connect_neighbor(
        &mut self,
        new_id: InternalId,
        neighbor: InternalId,
        layer: usize,
        max_m: usize,
        storage: &dyn VectorStorage,
    ) {
        if new_id == neighbor {
            return;
        }
        // Check duplicate edge.
        if self.node_neighbors(neighbor, layer).contains(&new_id) {
            return;
        }

        let current_len = self.node_neighbors(neighbor, layer).len();
        if current_len < max_m {
            if layer == 0 {
                let idx = neighbor as usize;
                let pos = idx * self.m_max0 + current_len;
                self.layer0_edges[pos] = new_id;
                self.layer0_len[idx] = (current_len + 1) as u32;
            } else {
                let u_idx = self.upper_idx[neighbor as usize];
                self.upper_nodes[u_idx as usize][layer - 1].push(new_id);
            }
            return;
        }

        // Neighbor is full: apply Algorithm 4 heuristic shrinkage.
        let mut combined: Vec<(InternalId, f32)> = Vec::with_capacity(current_len + 1);
        for &existing in self.node_neighbors(neighbor, layer) {
            if let Some(d) = storage.approx_distance_pair(neighbor, existing) {
                if !d.is_nan() {
                    combined.push((existing, d));
                }
            }
        }
        if let Some(d) = storage.approx_distance_pair(neighbor, new_id) {
            if !d.is_nan() {
                combined.push((new_id, d));
            }
        }

        let pruned = self
            .select_neighbors_heuristic(neighbor, &combined, max_m, layer, false, true, storage);
        self.set_node_neighbors(neighbor, layer, &pruned);
    }
}

impl VectorIndex for HnswIndex {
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
        if id as usize == u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }

        if self.is_present(id) {
            self.unlink_node(id);
        }

        let level = self.sample_level();
        self.ensure_slot(id, level);
        self.total_present += 1;

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(id);
            self.max_level = level;
            return Ok(());
        };

        let mut curr_dist = storage.approx_distance(curr_ep, vector).unwrap_or(f32::MAX);
        let top_level = self.max_level;

        // Phase 1: greedy descent on layers strictly above `level`.
        if top_level > level {
            for lc in ((level + 1)..=top_level).rev() {
                let (next_ep, next_dist) =
                    self.greedy_search_layer(vector, curr_ep, curr_dist, lc, storage);
                curr_ep = next_ep;
                curr_dist = next_dist;
            }
        }

        // Phase 2: beam search + Algorithm 4 linking from `min(level, top_level)` down to 0.
        let ef_c = self.config.ef_construction;
        let connect_top = level.min(top_level);
        for lc in (0..=connect_top).rev() {
            let candidates = self.search_layer(
                vector,
                OrderedCandidate::new(curr_ep, curr_dist),
                ef_c,
                lc,
                false,
                storage,
            );
            let max_m = self.max_links_for_layer(lc);
            let neighbors =
                self.select_neighbors_heuristic(id, &candidates, max_m, lc, false, true, storage);
            self.set_node_neighbors(id, lc, &neighbors);

            for nb in neighbors {
                self.connect_neighbor(id, nb, lc, max_m, storage);
            }

            if let Some(&(best_id, best_dist)) = candidates.first() {
                curr_ep = best_id;
                curr_dist = best_dist;
            }
        }

        if level > top_level {
            self.entry_point = Some(id);
            self.max_level = level;
        }

        Ok(())
    }

    fn delete(&mut self, id: InternalId) -> Result<bool> {
        if !self.is_present(id) {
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
        ef_search: usize,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        if query.len() != storage.dimension() {
            return Err(LocusError::InvalidDimension {
                expected: storage.dimension(),
                actual: query.len(),
            });
        }
        let Some(mut curr_ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        if k == 0 || self.len() == 0 {
            return Ok(Vec::new());
        }

        let mut curr_dist = match storage.approx_distance(curr_ep, query) {
            Some(d) if !d.is_nan() => d,
            _ => return Ok(Vec::new()),
        };

        for lc in (1..=self.max_level).rev() {
            let (next_ep, next_dist) =
                self.greedy_search_layer(query, curr_ep, curr_dist, lc, storage);
            curr_ep = next_ep;
            curr_dist = next_dist;
        }

        let ef = ef_search.max(k);
        let mut results = self.search_layer(
            query,
            OrderedCandidate::new(curr_ep, curr_dist),
            ef,
            0,
            true,
            storage,
        );
        results.truncate(k);
        Ok(results)
    }

    fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        allowed: &RoaringBitmap,
        storage: &dyn VectorStorage,
    ) -> Result<Vec<(InternalId, f32)>> {
        if query.len() != storage.dimension() {
            return Err(LocusError::InvalidDimension {
                expected: storage.dimension(),
                actual: query.len(),
            });
        }
        let Some(mut curr_ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        let live = self.len();
        if k == 0 || live == 0 || allowed.is_empty() {
            return Ok(Vec::new());
        }

        let mut curr_dist = match storage.approx_distance(curr_ep, query) {
            Some(d) if !d.is_nan() => d,
            _ => return Ok(Vec::new()),
        };

        // Upper layers descend greedily across all nodes (predicate-agnostic).
        for lc in (1..=self.max_level).rev() {
            let (next_ep, next_dist) =
                self.greedy_search_layer(query, curr_ep, curr_dist, lc, storage);
            curr_ep = next_ep;
            curr_dist = next_dist;
        }

        let results = search_layer0_acorn(
            query,
            curr_ep,
            k,
            ef_search,
            allowed,
            &self.tombstones,
            storage,
            self.levels.len(),
            live,
            self.acorn,
            &self.visited_pool,
            |id| self.layer0_slice(id),
            |id| self.is_present(id),
        );
        Ok(results)
    }

    fn len(&self) -> usize {
        self.total_present
            .saturating_sub(self.tombstones.deleted_count())
    }

    fn deleted_count(&self) -> usize {
        self.tombstones.deleted_count()
    }

    fn memory_bytes(&self) -> usize {
        let mut bytes = 0usize;
        bytes += self.levels.len() * std::mem::size_of::<u8>();
        bytes += self.layer0_edges.len() * std::mem::size_of::<InternalId>();
        bytes += self.layer0_len.len() * std::mem::size_of::<u32>();
        bytes += self.upper_idx.len() * std::mem::size_of::<u32>();
        bytes += self.upper_nodes.len() * std::mem::size_of::<Vec<Vec<InternalId>>>();
        for node_layers in &self.upper_nodes {
            bytes += node_layers.len() * std::mem::size_of::<Vec<InternalId>>();
            for layer in node_layers {
                bytes += layer.len() * std::mem::size_of::<InternalId>();
            }
        }
        bytes += self.tombstones.memory_bytes();
        bytes
    }

    fn rebuild(&mut self, live_ids: &[InternalId], storage: &dyn VectorStorage) -> Result<()> {
        let mut rebuilt = Self::with_seed(self.config, self.seed)?;
        rebuilt.set_acorn_config(self.acorn);
        let mut seen = RoaringBitmap::new();
        for &id in live_ids {
            if !seen.insert(id) {
                continue;
            }
            let vec = storage
                .get_fp32(id)
                .ok_or(LocusError::InternalIdNotFound(id))?;
            rebuilt.insert(id, vec, storage)?;
        }
        *self = rebuilt;
        Ok(())
    }
}
