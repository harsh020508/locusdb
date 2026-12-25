//! Consistent-hash shard routing for LocusDB clusters.
//!
//! Provides two complementary routers:
//! - [`jump_consistent_hash`]: Lamping & Veach (Google 2014) jump consistent hash with
//!   $O(\ln N)$ time, $O(1)$ memory, and exact $1/N$ key movement on bucket growth.
//! - [`ConsistentHashRing`]: virtual-node hash ring (`BTreeMap<u64, u32>`) supporting
//!   arbitrary shard addition/removal and distinct replica placement for replication factor $R$.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

/// Default number of virtual nodes per physical shard on [`ConsistentHashRing`].
pub const DEFAULT_VNODES_PER_SHARD: usize = 128;

/// SplitMix64 finalizer producing uniform 64-bit hashes with strong avalanche
/// across sequential or structured integer keys.
#[inline]
pub fn mix_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic FNV-1a 64-bit hash followed by SplitMix64 avalanche.
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    mix_u64(hash)
}

/// Lamping & Veach (2014) Jump Consistent Hash.
///
/// Maps `key` uniformly onto `[0, num_buckets)` in $O(\ln N)$ time and $O(1)$ memory.
/// When `num_buckets` increases from $N$ to $N+1$, only ~$\frac{1}{N+1}$ of keys move,
/// and they only move to the newly added bucket $N$.
///
/// # Panics
/// Panics if `num_buckets == 0`.
#[inline]
pub fn jump_consistent_hash(mut key: u64, num_buckets: u32) -> u32 {
    assert!(num_buckets > 0, "num_buckets must be > 0");
    if num_buckets == 1 {
        return 0;
    }

    let mut b: i64 = -1;
    let mut j: i64 = 0;
    let num = i64::from(num_buckets);
    let numerator = f64::from(1u32 << 31);

    while j < num {
        b = j;
        key = key.wrapping_mul(2_862_933_555_777_941_757).wrapping_add(1);
        let denom = ((key >> 33) + 1) as f64;
        j = ((b.wrapping_add(1)) as f64 * (numerator / denom)) as i64;
    }

    b as u32
}

/// Convenience wrapper applying SplitMix64 pre-hashing before [`jump_consistent_hash`].
#[inline]
pub fn jump_shard_for_id(id: u64, num_shards: u32) -> u32 {
    jump_consistent_hash(mix_u64(id), num_shards)
}

/// Virtual-node consistent hash ring supporting dynamic shard addition/removal
/// and replication-factor-$R$ distinct replica selection.
#[derive(Clone, Debug)]
pub struct ConsistentHashRing {
    vnodes_per_shard: usize,
    ring: BTreeMap<u64, u32>,
    shards: HashSet<u32>,
}

impl Default for ConsistentHashRing {
    fn default() -> Self {
        Self::new(DEFAULT_VNODES_PER_SHARD)
    }
}

impl ConsistentHashRing {
    /// Creates an empty hash ring with the requested number of virtual nodes per shard.
    ///
    /// # Panics
    /// Panics if `vnodes_per_shard == 0`.
    pub fn new(vnodes_per_shard: usize) -> Self {
        assert!(vnodes_per_shard > 0, "vnodes_per_shard must be > 0");
        Self {
            vnodes_per_shard,
            ring: BTreeMap::new(),
            shards: HashSet::new(),
        }
    }

    /// Creates a hash ring pre-populated with `shard_ids`.
    pub fn with_shards(shard_ids: impl IntoIterator<Item = u32>, vnodes_per_shard: usize) -> Self {
        let mut ring = Self::new(vnodes_per_shard);
        for shard_id in shard_ids {
            ring.add_shard(shard_id);
        }
        ring
    }

    /// Configured virtual nodes per physical shard.
    pub fn vnodes_per_shard(&self) -> usize {
        self.vnodes_per_shard
    }

    /// Number of physical shards registered on the ring.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Total number of virtual-node positions currently on the ring.
    pub fn vnode_count(&self) -> usize {
        self.ring.len()
    }

    /// Sorted list of physical shard IDs present on the ring.
    pub fn shard_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.shards.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Returns `true` if `shard_id` is currently registered on the ring.
    pub fn contains_shard(&self, shard_id: u32) -> bool {
        self.shards.contains(&shard_id)
    }

    /// Adds a physical shard and its virtual nodes to the ring.
    ///
    /// Returns `true` if the shard was newly added, or `false` if it was already present.
    pub fn add_shard(&mut self, shard_id: u32) -> bool {
        if !self.shards.insert(shard_id) {
            return false;
        }

        for vnode in 0..self.vnodes_per_shard {
            let mut token = self.vnode_hash(shard_id, vnode as u32);
            // Resolve any ultra-rare 64-bit hash collision deterministically.
            while self.ring.contains_key(&token) {
                token = mix_u64(token);
            }
            self.ring.insert(token, shard_id);
        }

        true
    }

    /// Removes a physical shard and all of its virtual nodes from the ring.
    ///
    /// Returns `true` if the shard existed and was removed.
    pub fn remove_shard(&mut self, shard_id: u32) -> bool {
        if !self.shards.remove(&shard_id) {
            return false;
        }
        self.ring.retain(|_, &mut owner| owner != shard_id);
        true
    }

    /// Returns the primary shard owning a 64-bit integer key.
    pub fn shard_for_key(&self, key: u64) -> Option<u32> {
        self.shard_for_hash(mix_u64(key))
    }

    /// Returns the primary shard owning an arbitrary byte key.
    pub fn shard_for_bytes(&self, key: &[u8]) -> Option<u32> {
        self.shard_for_hash(hash_bytes(key))
    }

    /// Returns the primary shard followed by up to `replication_factor - 1` distinct
    /// replica shards walking clockwise around the ring.
    pub fn replicas_for_key(&self, key: u64, replication_factor: usize) -> Vec<u32> {
        self.replicas_for_hash(mix_u64(key), replication_factor)
    }

    /// Byte-key variant of [`Self::replicas_for_key`].
    pub fn replicas_for_bytes(&self, key: &[u8], replication_factor: usize) -> Vec<u32> {
        self.replicas_for_hash(hash_bytes(key), replication_factor)
    }

    fn shard_for_hash(&self, hash: u64) -> Option<u32> {
        self.ring
            .range(hash..)
            .next()
            .or_else(|| self.ring.iter().next())
            .map(|(_, &shard_id)| shard_id)
    }

    fn replicas_for_hash(&self, hash: u64, replication_factor: usize) -> Vec<u32> {
        let target = replication_factor.min(self.shards.len());
        if target == 0 || self.ring.is_empty() {
            return Vec::new();
        }

        let mut selected = Vec::with_capacity(target);
        let mut seen = HashSet::with_capacity(target);

        let iter = self.ring.range(hash..).chain(self.ring.iter());
        for (_, &shard_id) in iter {
            if seen.insert(shard_id) {
                selected.push(shard_id);
                if selected.len() == target {
                    break;
                }
            }
        }

        selected
    }

    fn vnode_hash(&self, shard_id: u32, vnode: u32) -> u64 {
        let mut buf = [0u8; 8];
        buf[..4].copy_from_slice(&shard_id.to_le_bytes());
        buf[4..].copy_from_slice(&vnode.to_le_bytes());
        hash_bytes(&buf)
    }
}

/// Strategy enum selecting the active routing algorithm used by the coordinator.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterStrategy {
    /// Jump consistent hash over contiguous shard IDs `0..N`.
    #[default]
    JumpHash,
    /// Virtual-node consistent hash ring.
    HashRing { vnodes_per_shard: usize },
}

/// Unified shard router used by [`crate::coordinator::ClusterCoordinator`].
#[derive(Clone, Debug)]
pub enum ShardRouter {
    /// Lamping & Veach jump consistent hash mapping keys to `shard_ids[bucket]`.
    Jump { shard_ids: Vec<u32> },
    /// Virtual-node consistent hash ring.
    Ring(ConsistentHashRing),
}

impl ShardRouter {
    /// Creates a jump-consistent-hash router over the provided shard IDs (sorted).
    pub fn jump(mut shard_ids: Vec<u32>) -> Self {
        shard_ids.sort_unstable();
        shard_ids.dedup();
        Self::Jump { shard_ids }
    }

    /// Creates a virtual-node consistent-hash-ring router over the provided shard IDs.
    pub fn ring(shard_ids: impl IntoIterator<Item = u32>, vnodes_per_shard: usize) -> Self {
        Self::Ring(ConsistentHashRing::with_shards(shard_ids, vnodes_per_shard))
    }

    /// Builds a router according to `strategy`.
    pub fn from_strategy(shard_ids: Vec<u32>, strategy: RouterStrategy) -> Self {
        match strategy {
            RouterStrategy::JumpHash => Self::jump(shard_ids),
            RouterStrategy::HashRing { vnodes_per_shard } => {
                Self::ring(shard_ids, vnodes_per_shard)
            }
        }
    }

    /// Returns the owning shard ID for an external point ID.
    pub fn shard_for_key(&self, key: u64) -> Option<u32> {
        match self {
            Self::Jump { shard_ids } => {
                if shard_ids.is_empty() {
                    return None;
                }
                let bucket = jump_shard_for_id(key, shard_ids.len() as u32) as usize;
                Some(shard_ids[bucket])
            }
            Self::Ring(ring) => ring.shard_for_key(key),
        }
    }

    /// Returns primary + up to `replication_factor - 1` distinct shard IDs for `key`.
    pub fn replicas_for_key(&self, key: u64, replication_factor: usize) -> Vec<u32> {
        match self {
            Self::Jump { shard_ids } => {
                let target = replication_factor.min(shard_ids.len());
                if target == 0 {
                    return Vec::new();
                }
                let primary = jump_shard_for_id(key, shard_ids.len() as u32) as usize;
                (0..target)
                    .map(|offset| shard_ids[(primary + offset) % shard_ids.len()])
                    .collect()
            }
            Self::Ring(ring) => ring.replicas_for_key(key, replication_factor),
        }
    }

    /// Number of shards known to this router.
    pub fn shard_count(&self) -> usize {
        match self {
            Self::Jump { shard_ids } => shard_ids.len(),
            Self::Ring(ring) => ring.shard_count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chi_squared_and_max_dev(counts: &[usize], total: usize) -> (f64, f64) {
        let expected = total as f64 / counts.len() as f64;
        let mut chi_sq = 0.0;
        let mut max_dev = 0.0_f64;
        for &c in counts {
            let diff = c as f64 - expected;
            chi_sq += (diff * diff) / expected;
            max_dev = max_dev.max(diff.abs() / expected);
        }
        (chi_sq, max_dev)
    }

    #[test]
    fn jump_hash_distribution_uniformity_10k_keys() {
        let num_shards = 8u32;
        let total_keys = 10_000usize;
        let mut counts = vec![0usize; num_shards as usize];

        for key in 0..total_keys as u64 {
            let shard = jump_shard_for_id(key, num_shards) as usize;
            counts[shard] += 1;
        }

        let (chi_sq, max_dev) = chi_squared_and_max_dev(&counts, total_keys);
        // Critical value for df=7 at p=0.001 is 24.32; uniform hash should easily beat it.
        assert!(
            chi_sq < 25.0,
            "jump hash chi-squared too high: {chi_sq:.2}, counts={counts:?}"
        );
        assert!(
            max_dev < 0.08,
            "jump hash max deviation too high: {max_dev:.4}, counts={counts:?}"
        );
    }

    #[test]
    fn jump_hash_minimal_remapping_on_resize() {
        let total_keys = 10_000u64;
        let old_n = 3u32;
        let new_n = 4u32;

        let mut moved = 0usize;
        let mut moved_to_new = 0usize;
        for key in 0..total_keys {
            let old_s = jump_shard_for_id(key, old_n);
            let new_s = jump_shard_for_id(key, new_n);
            if old_s != new_s {
                moved += 1;
                if new_s == old_n {
                    moved_to_new += 1;
                }
            }
        }

        let frac_moved = moved as f64 / total_keys as f64;
        // Expected fraction moved when going 3 -> 4 is 1/4 = 0.25.
        assert!(
            (0.22..=0.28).contains(&frac_moved),
            "expected ~0.25 keys moved, got {frac_moved:.4}"
        );
        // Jump consistent hash ONLY moves keys to the newly added bucket.
        assert_eq!(moved, moved_to_new);
    }

    #[test]
    fn ring_distribution_uniformity_10k_keys() {
        let num_shards = 8u32;
        let total_keys = 10_000usize;
        let ring = ConsistentHashRing::with_shards(0..num_shards, 256);
        let mut counts = vec![0usize; num_shards as usize];

        for key in 0..total_keys as u64 {
            let shard = ring.shard_for_key(key).unwrap() as usize;
            counts[shard] += 1;
        }

        let (chi_sq, max_dev) = chi_squared_and_max_dev(&counts, total_keys);
        // With 256 vnodes/shard, distribution is close to uniform (allow slightly looser bound than jump hash).
        assert!(
            max_dev < 0.15,
            "hash ring max deviation too high: {max_dev:.4}, chi_sq={chi_sq:.2}, counts={counts:?}"
        );
        assert_eq!(ring.vnode_count(), num_shards as usize * 256);
    }

    #[test]
    fn ring_minimal_remapping_on_add_shard() {
        let total_keys = 10_000u64;
        let mut ring = ConsistentHashRing::with_shards(0..4, 128);
        let before: Vec<u32> = (0..total_keys)
            .map(|k| ring.shard_for_key(k).unwrap())
            .collect();

        assert!(ring.add_shard(4));
        assert!(!ring.add_shard(4)); // idempotent

        let mut moved = 0usize;
        for (k, &old_shard) in before.iter().enumerate() {
            let new_shard = ring.shard_for_key(k as u64).unwrap();
            if new_shard != old_shard {
                moved += 1;
                assert_eq!(new_shard, 4, "keys should only move to newly added shard 4");
            }
        }

        let frac_moved = moved as f64 / total_keys as f64;
        // Expected fraction moved when going 4 -> 5 is 1/5 = 0.20.
        assert!(
            (0.12..=0.30).contains(&frac_moved),
            "expected ~0.20 keys moved on ring resize, got {frac_moved:.4}"
        );

        // Removing shard 4 restores original mapping for every key.
        assert!(ring.remove_shard(4));
        assert!(!ring.remove_shard(4));
        for (k, &old_shard) in before.iter().enumerate() {
            assert_eq!(ring.shard_for_key(k as u64).unwrap(), old_shard);
        }
    }

    #[test]
    fn ring_replicas_are_distinct_and_ordered() {
        let ring = ConsistentHashRing::with_shards(0..5, 128);

        for key in 0..500u64 {
            let primary = ring.shard_for_key(key).unwrap();
            let replicas = ring.replicas_for_key(key, 3);
            assert_eq!(replicas.len(), 3);
            assert_eq!(replicas[0], primary);
            let unique: HashSet<u32> = replicas.iter().copied().collect();
            assert_eq!(unique.len(), 3, "replicas must be distinct for key {key}");

            // Capped at shard count when R > N.
            let all = ring.replicas_for_key(key, 10);
            assert_eq!(all.len(), 5);
            let unique_all: HashSet<u32> = all.iter().copied().collect();
            assert_eq!(unique_all.len(), 5);
        }
    }

    #[test]
    fn empty_ring_and_router_handle_gracefully() {
        let ring = ConsistentHashRing::new(128);
        assert_eq!(ring.shard_count(), 0);
        assert_eq!(ring.shard_for_key(42), None);
        assert!(ring.replicas_for_key(42, 3).is_empty());

        let router = ShardRouter::jump(vec![]);
        assert_eq!(router.shard_for_key(42), None);
        assert!(router.replicas_for_key(42, 2).is_empty());
    }
}
