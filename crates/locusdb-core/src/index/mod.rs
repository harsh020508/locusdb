//! **WP-3:** HNSW multi-layer vector graph (Algorithm 4 heuristic pruning,
//! tombstone deletion), ACORN-1 predicate-aware 2-hop filtered traversal, and
//! exact brute-force / bitmap scanner.

pub mod acorn;
pub mod brute_force;
pub mod hnsw;
pub mod tombstone;

pub use acorn::AcornConfig;
pub use brute_force::BruteForceIndex;
pub use hnsw::HnswIndex;
pub use tombstone::TombstoneSet;

use crate::error::Result;

/// Module readiness marker for WP-3.
pub fn module_status() -> Result<&'static str> {
    Ok("index module (WP-3) ready")
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use roaring::RoaringBitmap;

    use super::*;
    use crate::error::{LocusError, Result};
    use crate::traits::{DistanceKernel, VectorIndex, VectorStorage};
    use crate::types::{HnswConfig, InternalId, Metric, QuantizationMode};

    /// Self-contained scalar distance kernel used exclusively in WP-3 tests.
    struct ScalarKernel {
        metric: Metric,
    }

    impl ScalarKernel {
        fn new(metric: Metric) -> Self {
            Self { metric }
        }
    }

    impl DistanceKernel for ScalarKernel {
        fn name(&self) -> &'static str {
            "scalar_test"
        }

        fn metric(&self) -> Metric {
            self.metric
        }

        fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
            match self.metric {
                Metric::Cosine => {
                    let dot = self.dot(a, b);
                    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if na == 0.0 || nb == 0.0 {
                        1.0
                    } else {
                        1.0 - (dot / (na * nb)).clamp(-1.0, 1.0)
                    }
                }
                Metric::Dot => -self.dot(a, b),
                Metric::L2 => self.l2_squared(a, b),
            }
        }

        fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
        }

        fn l2_squared(&self, a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    let d = x - y;
                    d * d
                })
                .sum()
        }
    }

    /// Self-contained in-memory FP32 vector storage used exclusively in WP-3 tests.
    struct InMemStorage {
        dim: usize,
        metric: Metric,
        kernel: ScalarKernel,
        data: Vec<f32>,
    }

    impl InMemStorage {
        fn new(dim: usize, metric: Metric) -> Self {
            Self {
                dim,
                metric,
                kernel: ScalarKernel::new(metric),
                data: Vec::new(),
            }
        }
    }

    impl VectorStorage for InMemStorage {
        fn dimension(&self) -> usize {
            self.dim
        }

        fn metric(&self) -> Metric {
            self.metric
        }

        fn quantization(&self) -> QuantizationMode {
            QuantizationMode::Fp32
        }

        fn len(&self) -> usize {
            self.data.len() / self.dim
        }

        fn push(&mut self, vector: &[f32]) -> Result<InternalId> {
            if vector.len() != self.dim {
                return Err(LocusError::InvalidDimension {
                    expected: self.dim,
                    actual: vector.len(),
                });
            }
            let id = self.len() as InternalId;
            self.data.extend_from_slice(vector);
            Ok(id)
        }

        fn set(&mut self, id: InternalId, vector: &[f32]) -> Result<()> {
            if vector.len() != self.dim {
                return Err(LocusError::InvalidDimension {
                    expected: self.dim,
                    actual: vector.len(),
                });
            }
            let start = id as usize * self.dim;
            if start + self.dim > self.data.len() {
                return Err(LocusError::InternalIdNotFound(id));
            }
            self.data[start..start + self.dim].copy_from_slice(vector);
            Ok(())
        }

        fn get_fp32(&self, id: InternalId) -> Option<&[f32]> {
            let start = id as usize * self.dim;
            self.data.get(start..start + self.dim)
        }

        fn distance(&self, id: InternalId, query: &[f32]) -> Option<f32> {
            self.get_fp32(id).map(|v| self.kernel.distance(v, query))
        }

        fn approx_distance(&self, id: InternalId, query: &[f32]) -> Option<f32> {
            self.distance(id, query)
        }

        fn approx_distance_pair(&self, a: InternalId, b: InternalId) -> Option<f32> {
            let va = self.get_fp32(a)?;
            let vb = self.get_fp32(b)?;
            Some(self.kernel.distance(va, vb))
        }

        fn raw_bytes(&self) -> usize {
            self.data.len() * std::mem::size_of::<f32>()
        }

        fn quantized_bytes(&self) -> usize {
            0
        }
    }

    fn normalize(v: &mut [f32]) {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
    }

    /// Generates clustered unit-normalized vectors so HNSW connectivity and
    /// Algorithm 4 diversity pruning are genuinely stress-tested.
    fn generate_clustered_vectors(
        count: usize,
        dim: usize,
        num_clusters: usize,
        seed: u64,
    ) -> Vec<Vec<f32>> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut centroids = Vec::with_capacity(num_clusters);
        for _ in 0..num_clusters {
            let mut c: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            normalize(&mut c);
            centroids.push(c);
        }

        let mut vecs = Vec::with_capacity(count);
        for i in 0..count {
            let centroid = &centroids[i % num_clusters];
            let mut v: Vec<f32> = centroid
                .iter()
                .map(|&cx| cx + rng.gen_range(-0.22..0.22))
                .collect();
            normalize(&mut v);
            vecs.push(v);
        }
        vecs
    }

    /// Generates queries drawn around the same cluster centroids as the indexed
    /// vectors, using a separate RNG stream for point sampling. This matches
    /// realistic clustered ANN workloads where queries and data share a
    /// distribution.
    fn generate_clustered_queries(
        count: usize,
        dim: usize,
        num_clusters: usize,
        centroid_seed: u64,
        query_seed: u64,
    ) -> Vec<Vec<f32>> {
        let mut centroid_rng = ChaCha8Rng::seed_from_u64(centroid_seed);
        let mut centroids = Vec::with_capacity(num_clusters);
        for _ in 0..num_clusters {
            let mut c: Vec<f32> = (0..dim)
                .map(|_| centroid_rng.gen_range(-1.0..1.0))
                .collect();
            normalize(&mut c);
            centroids.push(c);
        }

        let mut query_rng = ChaCha8Rng::seed_from_u64(query_seed);
        let mut vecs = Vec::with_capacity(count);
        for i in 0..count {
            let centroid = &centroids[i % num_clusters];
            let mut v: Vec<f32> = centroid
                .iter()
                .map(|&cx| cx + query_rng.gen_range(-0.22..0.22))
                .collect();
            normalize(&mut v);
            vecs.push(v);
        }
        vecs
    }

    fn recall_at_k(exact: &[(InternalId, f32)], approx: &[(InternalId, f32)], k: usize) -> f64 {
        let gt: HashSet<InternalId> = exact.iter().take(k).map(|(id, _)| *id).collect();
        if gt.is_empty() {
            return 1.0;
        }
        let hits = approx
            .iter()
            .take(k)
            .filter(|(id, _)| gt.contains(id))
            .count();
        hits as f64 / gt.len() as f64
    }

    #[test]
    fn hnsw_recall_at_10_clustered_2k() {
        let n = 2_000;
        let dim = 64;
        let k = 10;
        let num_queries = 100;

        let vectors = generate_clustered_vectors(n, dim, 20, 42);
        let queries = generate_clustered_vectors(num_queries, dim, 20, 999);

        let mut storage = InMemStorage::new(dim, Metric::Cosine);
        let kernel = ScalarKernel::new(Metric::Cosine);
        let cfg = HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        };
        let mut index = HnswIndex::with_seed(cfg, 12345).unwrap();

        for v in &vectors {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }

        assert_eq!(index.len(), n);
        assert!(index.memory_bytes() > 0);

        let mut total_recall = 0.0;
        for q in &queries {
            let exact = BruteForceIndex::search_exact(q, k, &storage, &kernel, None, None).unwrap();
            let approx = index.search(q, k, cfg.ef_search, &storage).unwrap();
            assert_eq!(approx.len(), k);
            // Verify ascending distance order.
            for w in approx.windows(2) {
                assert!(w[0].1 <= w[1].1 + 1e-6);
            }
            total_recall += recall_at_k(&exact, &approx, k);
        }

        let avg_recall = total_recall / num_queries as f64;
        eprintln!("HNSW 2k 64d clustered Recall@10 = {avg_recall:.4}");
        assert!(
            avg_recall >= 0.95,
            "expected Recall@10 >= 0.95, got {avg_recall:.4}"
        );
    }

    #[test]
    fn acorn1_low_selectivity_filtered_recall_5pct_and_10pct() {
        let n = 2_000;
        let dim = 64;
        let k = 10;
        let num_queries = 100;

        let vectors = generate_clustered_vectors(n, dim, 20, 101);
        let queries = generate_clustered_vectors(num_queries, dim, 20, 202);

        let mut storage = InMemStorage::new(dim, Metric::Cosine);
        let kernel = ScalarKernel::new(Metric::Cosine);
        let cfg = HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        };
        let mut index = HnswIndex::with_seed(cfg, 777).unwrap();

        for v in &vectors {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }

        for (label, stride) in [("5%", 20u32), ("10%", 10u32)] {
            let mut rng = ChaCha8Rng::seed_from_u64(303 + stride as u64);
            let mut allowed = RoaringBitmap::new();
            for id in 0..n as u32 {
                // Mix modulo with pseudo-random selection so tags aren't tied to cluster index.
                if (id + rng.gen_range(0..stride)) % stride == 0 {
                    allowed.insert(id);
                }
            }
            assert!(allowed.len() as usize >= k * 5);

            let mut acorn_recall = 0.0;
            let mut naive_recall = 0.0;
            let mut naive_returned_total = 0usize;

            for q in &queries {
                let exact = BruteForceIndex::search_exact(
                    q,
                    k,
                    &storage,
                    &kernel,
                    Some(&allowed),
                    Some(index.tombstones()),
                )
                .unwrap();
                let acorn = index
                    .search_filtered(q, k, cfg.ef_search, &allowed, &storage)
                    .unwrap();
                let naive = index
                    .search_naive_postfilter(q, k, cfg.ef_search, &allowed, &storage)
                    .unwrap();

                assert_eq!(
                    acorn.len(),
                    k,
                    "ACORN-1 returned {} < {k} results at {label} selectivity",
                    acorn.len()
                );
                for (id, _) in &acorn {
                    assert!(allowed.contains(*id));
                }
                for w in acorn.windows(2) {
                    assert!(w[0].1 <= w[1].1 + 1e-6);
                }

                acorn_recall += recall_at_k(&exact, &acorn, k);
                naive_recall += recall_at_k(&exact, &naive, k);
                naive_returned_total += naive.len();
            }

            let avg_acorn = acorn_recall / num_queries as f64;
            let avg_naive = naive_recall / num_queries as f64;
            let avg_naive_len = naive_returned_total as f64 / num_queries as f64;
            eprintln!(
                "ACORN-1 ({label}, {} matching): Recall@10 = {avg_acorn:.4} | naive postfilter Recall@10 = {avg_naive:.4} (avg {avg_naive_len:.2} hits)",
                allowed.len()
            );
            assert!(
                avg_acorn >= 0.92,
                "expected ACORN-1 Recall@10 >= 0.92 at {label}, got {avg_acorn:.4}"
            );
            assert!(avg_acorn > avg_naive + 0.5);
        }
    }

    #[test]
    fn tombstone_deletes_preserve_recall_and_exclude_deleted() {
        let n = 2_000;
        let dim = 64;
        let k = 10;
        let num_queries = 100;

        let vectors = generate_clustered_vectors(n, dim, 20, 505);
        let queries = generate_clustered_vectors(num_queries, dim, 20, 606);

        let mut storage = InMemStorage::new(dim, Metric::Cosine);
        let kernel = ScalarKernel::new(Metric::Cosine);
        let cfg = HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        };
        let mut index = HnswIndex::with_seed(cfg, 888).unwrap();

        for v in &vectors {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }

        // Delete 30% of nodes pseudo-randomly.
        let mut rng = ChaCha8Rng::seed_from_u64(707);
        let mut deleted_ids = HashSet::new();
        for id in 0..n as u32 {
            if rng.gen_bool(0.30) {
                assert!(index.delete(id).unwrap());
                assert!(!index.delete(id).unwrap());
                assert!(index.is_deleted(id));
                deleted_ids.insert(id);
            }
        }
        assert_eq!(index.deleted_count(), deleted_ids.len());
        assert_eq!(index.len(), n - deleted_ids.len());
        assert!(index.deleted_ratio() > 0.25 && index.deleted_ratio() < 0.35);

        let mut total_recall = 0.0;
        for q in &queries {
            let exact = BruteForceIndex::search_exact(
                q,
                k,
                &storage,
                &kernel,
                None,
                Some(index.tombstones()),
            )
            .unwrap();
            let approx = index.search(q, k, cfg.ef_search, &storage).unwrap();
            assert_eq!(approx.len(), k);
            for (id, _) in &approx {
                assert!(
                    !deleted_ids.contains(id),
                    "deleted id {id} returned in search results"
                );
            }
            total_recall += recall_at_k(&exact, &approx, k);
        }

        let avg_recall = total_recall / num_queries as f64;
        eprintln!("HNSW after 30% tombstone deletes Recall@10 = {avg_recall:.4}");
        assert!(
            avg_recall >= 0.93,
            "expected post-delete Recall@10 >= 0.93, got {avg_recall:.4}"
        );

        // Verify compaction removes all tombstones cleanly and preserves recall.
        index.compact_in_place(&storage).unwrap();
        assert_eq!(index.deleted_count(), 0);
        assert_eq!(index.len(), n - deleted_ids.len());

        let mut compacted_recall = 0.0;
        for q in &queries {
            let mut allowed = RoaringBitmap::new();
            for id in 0..n as u32 {
                if !deleted_ids.contains(&id) {
                    allowed.insert(id);
                }
            }
            let exact =
                BruteForceIndex::search_exact(q, k, &storage, &kernel, Some(&allowed), None)
                    .unwrap();
            let approx = index.search(q, k, cfg.ef_search, &storage).unwrap();
            assert_eq!(approx.len(), k);
            for (id, _) in &approx {
                assert!(!deleted_ids.contains(id));
            }
            compacted_recall += recall_at_k(&exact, &approx, k);
        }
        let avg_compacted = compacted_recall / num_queries as f64;
        eprintln!("HNSW after compaction Recall@10 = {avg_compacted:.4}");
        assert!(avg_compacted >= 0.95);
    }

    #[test]
    fn serialization_round_trip_produces_identical_results() {
        let n = 500;
        let dim = 32;
        let k = 10;

        let vectors = generate_clustered_vectors(n, dim, 10, 111);
        let queries = generate_clustered_vectors(25, dim, 10, 222);

        let mut storage = InMemStorage::new(dim, Metric::L2);
        let cfg = HnswConfig {
            m: 12,
            ef_construction: 120,
            ef_search: 48,
        };
        let mut index = HnswIndex::with_seed(cfg, 4242).unwrap();

        for v in &vectors {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }
        for id in (0..n as u32).step_by(7) {
            index.delete(id).unwrap();
        }

        // Test versioned binary snapshot round-trip.
        let bytes = index.to_bytes().unwrap();
        let restored = HnswIndex::from_bytes(&bytes).unwrap();
        assert_eq!(restored.len(), index.len());
        assert_eq!(restored.deleted_count(), index.deleted_count());
        assert_eq!(restored.entry_point(), index.entry_point());
        assert_eq!(restored.max_level(), index.max_level());

        // Test raw serde round-trip (JSON).
        let json = serde_json::to_string(&index).unwrap();
        let restored_json: HnswIndex = serde_json::from_str(&json).unwrap();

        let mut allowed = RoaringBitmap::new();
        for id in (0..n as u32).step_by(5) {
            allowed.insert(id);
        }

        for q in &queries {
            let orig = index.search(q, k, cfg.ef_search, &storage).unwrap();
            let bin = restored.search(q, k, cfg.ef_search, &storage).unwrap();
            let js = restored_json.search(q, k, cfg.ef_search, &storage).unwrap();
            assert_eq!(orig, bin);
            assert_eq!(orig, js);

            let orig_f = index
                .search_filtered(q, k, cfg.ef_search, &allowed, &storage)
                .unwrap();
            let bin_f = restored
                .search_filtered(q, k, cfg.ef_search, &allowed, &storage)
                .unwrap();
            assert_eq!(orig_f, bin_f);
        }

        // Corrupt snapshot rejected cleanly.
        assert!(HnswIndex::from_bytes(b"bad").is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'Z';
        assert!(HnswIndex::from_bytes(&bad_magic).is_err());
    }

    #[test]
    fn extend_candidates_and_edge_cases() {
        let dim = 8;
        let mut storage = InMemStorage::new(dim, Metric::Dot);
        let cfg = HnswConfig {
            m: 4,
            ef_construction: 32,
            ef_search: 16,
        };
        let mut index = HnswIndex::with_seed(cfg, 9).unwrap();

        // Empty search returns empty.
        assert!(index.search(&[0.0; 8], 5, 16, &storage).unwrap().is_empty());
        assert!(index.is_empty());

        // Dimension mismatch rejected.
        assert!(index.insert(0, &[1.0, 2.0], &storage).is_err());

        let vecs = generate_clustered_vectors(64, dim, 4, 17);
        for v in &vecs {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }

        // Exercise Algorithm 4 with extend_candidates = true.
        let cands: Vec<(InternalId, f32)> = (1..20u32)
            .map(|id| (id, storage.approx_distance_pair(0, id).unwrap()))
            .collect();
        let selected = index.select_neighbors_heuristic(0, &cands, 4, 0, true, true, &storage);
        assert_eq!(selected.len(), 4);
        assert!(!selected.contains(&0));

        // BruteForceIndex as VectorIndex oracle + bitmap scan.
        let mut bf = BruteForceIndex::new();
        for (i, v) in vecs.iter().enumerate() {
            bf.insert(i as InternalId, v, &storage).unwrap();
        }
        assert_eq!(bf.len(), 64);
        let mut bm = RoaringBitmap::new();
        for i in (0..64u32).step_by(8) {
            bm.insert(i);
        }
        let kernel = ScalarKernel::new(Metric::Dot);
        let exact_scan =
            BruteForceIndex::scan_bitmap(&vecs[0], 5, &bm, &storage, &kernel, bf.tombstones())
                .unwrap();
        let bf_res = bf.search_filtered(&vecs[0], 5, 16, &bm, &storage).unwrap();
        assert_eq!(exact_scan, bf_res);
    }

    #[test]
    fn reinsert_existing_id_updates_cleanly() {
        let dim = 16;
        let mut storage = InMemStorage::new(dim, Metric::Cosine);
        let cfg = HnswConfig {
            m: 8,
            ef_construction: 64,
            ef_search: 32,
        };
        let mut index = HnswIndex::with_seed(cfg, 55).unwrap();
        let vecs = generate_clustered_vectors(50, dim, 5, 77);
        for v in &vecs {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }
        assert_eq!(index.len(), 50);

        // Overwrite slot 0 with vector identical to query and re-insert.
        let new_vec = vecs[49].clone();
        storage.set(0, &new_vec).unwrap();
        index.delete(0).unwrap();
        index.insert(0, &new_vec, &storage).unwrap();

        assert_eq!(index.len(), 50);
        assert_eq!(index.deleted_count(), 0);
        let top = index.search(&new_vec, 2, 32, &storage).unwrap();
        assert_eq!(top.len(), 2);
        assert!(top.iter().any(|(id, d)| *id == 0 && *d < 1e-5));
    }

    #[test]
    #[ignore = "larger 10k benchmark test; run with --release -- --ignored"]
    fn hnsw_recall_at_10_clustered_10k() {
        let n = 10_000;
        let dim = 64;
        let k = 10;
        let num_queries = 100;

        let vectors = generate_clustered_vectors(n, dim, 50, 1001);
        let queries = generate_clustered_queries(num_queries, dim, 50, 1001, 2002);

        let mut storage = InMemStorage::new(dim, Metric::Cosine);
        let kernel = ScalarKernel::new(Metric::Cosine);
        let cfg = HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        };
        let mut index = HnswIndex::with_seed(cfg, 9999).unwrap();

        for v in &vectors {
            let id = storage.push(v).unwrap();
            index.insert(id, v, &storage).unwrap();
        }

        let mut total_recall = 0.0;
        for q in &queries {
            let exact = BruteForceIndex::search_exact(q, k, &storage, &kernel, None, None).unwrap();
            let approx = index.search(q, k, cfg.ef_search, &storage).unwrap();
            total_recall += recall_at_k(&exact, &approx, k);
        }
        let avg_recall = total_recall / num_queries as f64;
        eprintln!("HNSW 10k 64d clustered Recall@10 = {avg_recall:.4}");
        assert!(
            avg_recall >= 0.95,
            "expected 10k Recall@10 >= 0.95, got {avg_recall:.4}"
        );
    }
}
