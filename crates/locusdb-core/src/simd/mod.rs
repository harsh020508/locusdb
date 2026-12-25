//! **WP-1:** AVX2/NEON/scalar SIMD distance kernels, 64-byte aligned vector slab,
//! and SQ8 / 1-bit Binary quantization engine.

#[cfg(target_arch = "x86_64")]
pub mod avx2;
pub mod dispatch;
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod quantizer;
pub mod scalar;
pub mod slab;

pub use dispatch::{
    active_simd_backend, cosine_distance_f32, cosine_distance_normalized_f32, dot_f32, dot_sq8_u8,
    hamming_distance_bq, l2_norm, l2_squared_f32, l2_squared_sq8_u8, normalize_in_place,
    select_kernel, SimdDistanceKernel,
};
pub use quantizer::{
    decode_binary, distance_sq8_asymmetric, distance_sq8_codes, encode_binary, encode_binary_vec,
    rescore_candidates, rescore_candidates_with_kernel, BinaryVectorSlab, Sq8Quantizer,
    Sq8VectorSlab,
};
pub use scalar::ScalarKernel;
pub use slab::{AlignedVectorSlab, CACHE_LINE_BYTES};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::hint::black_box;
    use std::time::Instant;

    use proptest::prelude::*;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::traits::{DistanceKernel, VectorStorage};
    use crate::types::{InternalId, Metric, QuantizationMode};

    const TEST_DIMS: &[usize] = &[1, 3, 7, 8, 15, 16, 17, 128, 384, 768, 1536];

    fn random_vec(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|_| rng.gen_range(-10.0_f32..10.0_f32))
            .collect()
    }

    fn random_unit_vec(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
        normalize_in_place(&mut v);
        v
    }

    fn spearman_rank_correlation(xs: &[f32], ys: &[f32]) -> f64 {
        assert_eq!(xs.len(), ys.len());
        let n = xs.len();
        let ranks = |vals: &[f32]| -> Vec<f64> {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
            let mut r = vec![0.0_f64; n];
            let mut i = 0;
            while i < n {
                let mut j = i + 1;
                while j < n && vals[order[j]] == vals[order[i]] {
                    j += 1;
                }
                let avg = ((i + j - 1) as f64) * 0.5;
                for k in i..j {
                    r[order[k]] = avg;
                }
                i = j;
            }
            r
        };
        let rx = ranks(xs);
        let ry = ranks(ys);
        let mean = (n - 1) as f64 * 0.5;
        let mut cov = 0.0_f64;
        let mut vx = 0.0_f64;
        let mut vy = 0.0_f64;
        for i in 0..n {
            let dx = rx[i] - mean;
            let dy = ry[i] - mean;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        cov / (vx * vy).sqrt()
    }

    fn exact_top_k(slab: &AlignedVectorSlab, query: &[f32], k: usize) -> Vec<(InternalId, f32)> {
        let mut out: Vec<(InternalId, f32)> = (0..(slab.len() as InternalId))
            .map(|id| (id, slab.distance(id, query).unwrap()))
            .collect();
        out.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(k);
        out
    }

    fn recall_at_k(truth: &[(InternalId, f32)], approx: &[(InternalId, f32)]) -> f32 {
        let gold: HashSet<InternalId> = truth.iter().map(|&(id, _)| id).collect();
        let hits = approx.iter().filter(|&&(id, _)| gold.contains(&id)).count();
        hits as f32 / gold.len() as f32
    }

    #[test]
    fn kernel_matches_scalar_across_standard_and_odd_dims() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_1234);
        let metrics = [Metric::Cosine, Metric::Dot, Metric::L2];

        for &dim in TEST_DIMS {
            let a = random_vec(&mut rng, dim);
            let b = random_vec(&mut rng, dim);

            for &metric in &metrics {
                let simd_k = select_kernel(metric).unwrap();
                let scalar_k = SimdDistanceKernel::scalar(metric);

                let d_simd = simd_k.distance(&a, &b);
                let d_scalar = scalar_k.distance(&a, &b);
                // Use relative tolerance scaled for large L2/dot magnitudes, bounded by 1e-4 for cosine/unit.
                let tol = 1e-4_f32.max(d_scalar.abs() * 1e-5);
                assert!(
                    (d_simd - d_scalar).abs() < tol,
                    "metric={metric:?} dim={dim} backend={} simd={d_simd} scalar={d_scalar} diff={}",
                    simd_k.name(),
                    (d_simd - d_scalar).abs()
                );

                // Normalized vectors must stay strictly under 1e-4 absolute error.
                let mut au = a.clone();
                let mut bu = b.clone();
                normalize_in_place(&mut au);
                normalize_in_place(&mut bu);
                let du_simd = simd_k.distance(&au, &bu);
                let du_scalar = scalar_k.distance(&au, &bu);
                assert!(
                    (du_simd - du_scalar).abs() < 1e-4,
                    "unit metric={metric:?} dim={dim} simd={du_simd} scalar={du_scalar}"
                );
            }

            // Norm helper agreement.
            let norm_simd = l2_norm(&a);
            let norm_scalar = scalar::l2_norm_scalar(&a);
            assert!(
                (norm_simd - norm_scalar).abs() < 1e-4_f32.max(norm_scalar * 1e-5),
                "l2_norm mismatch dim={dim}: {norm_simd} vs {norm_scalar}"
            );

            // Exact integer SQ8 kernel parity.
            let qa: Vec<u8> = (0..dim).map(|_| rng.gen::<u8>()).collect();
            let qb: Vec<u8> = (0..dim).map(|_| rng.gen::<u8>()).collect();
            assert_eq!(dot_sq8_u8(&qa, &qb), scalar::dot_sq8_u8_scalar(&qa, &qb));
            assert_eq!(
                l2_squared_sq8_u8(&qa, &qb),
                scalar::l2_squared_sq8_u8_scalar(&qa, &qb)
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_explicitly() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(0xABCD_9999);
        for &dim in TEST_DIMS {
            let a = random_unit_vec(&mut rng, dim);
            let b = random_unit_vec(&mut rng, dim);

            let (dot_a, l2_a, cos_a, norm_a) = unsafe {
                (
                    avx2::dot_avx2(&a, &b),
                    avx2::l2_squared_avx2(&a, &b),
                    avx2::cosine_distance_avx2(&a, &b),
                    avx2::l2_norm_avx2(&a),
                )
            };
            assert!((dot_a - scalar::dot_scalar(&a, &b)).abs() < 1e-4);
            assert!((l2_a - scalar::l2_squared_scalar(&a, &b)).abs() < 1e-4);
            assert!((cos_a - scalar::cosine_distance_scalar(&a, &b)).abs() < 1e-4);
            assert!((norm_a - scalar::l2_norm_scalar(&a)).abs() < 1e-4);

            // Also verify zero-length and zero-norm edge cases.
            let zeros = vec![0.0_f32; dim];
            assert_eq!(unsafe { avx2::cosine_distance_avx2(&zeros, &b) }, 1.0);
        }
        assert_eq!(unsafe { avx2::dot_avx2(&[], &[]) }, 0.0);
        assert_eq!(unsafe { avx2::l2_squared_avx2(&[], &[]) }, 0.0);
        assert_eq!(unsafe { avx2::cosine_distance_avx2(&[], &[]) }, 1.0);
    }

    #[test]
    fn aligned_slab_alignment_and_raw_bytes_round_trip() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for &dim in &[1, 15, 17, 128, 768] {
            let mut slab = AlignedVectorSlab::new(dim, Metric::Cosine, 2).unwrap();
            assert!(slab.is_aligned_64());
            assert_eq!(slab.stride_bytes() % CACHE_LINE_BYTES, 0);
            assert_eq!(slab.quantization(), QuantizationMode::Fp32);

            let mut expected = Vec::new();
            for i in 0..20 {
                let v = random_unit_vec(&mut rng, dim);
                let id = slab.insert(&v).unwrap();
                assert_eq!(id, i as InternalId);
                expected.push(v);
            }
            assert!(slab.is_aligned_64());
            assert_eq!(slab.len(), 20);

            for (i, v) in expected.iter().enumerate() {
                let row = slab.get_vector(i as InternalId).unwrap();
                assert_eq!(row.as_ptr() as usize % CACHE_LINE_BYTES, 0);
                assert_eq!(row, v.as_slice());
            }

            let raw = slab.as_raw_bytes();
            let restored =
                AlignedVectorSlab::from_raw_bytes(raw, dim, Metric::Cosine, false).unwrap();
            assert_eq!(restored.len(), 20);
            assert!(restored.is_aligned_64());
            for i in 0..20 {
                assert_eq!(
                    restored.get_fp32(i as InternalId).unwrap(),
                    slab.get_fp32(i as InternalId).unwrap()
                );
            }
        }
    }

    #[test]
    fn aligned_slab_cosine_prenormalized_matches_exact() {
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let mut raw_slab = AlignedVectorSlab::new(128, Metric::Cosine, 10).unwrap();
        let mut norm_slab =
            AlignedVectorSlab::with_cosine_normalization(128, Metric::Cosine, 10, true).unwrap();

        for _ in 0..10 {
            let v = random_vec(&mut rng, 128);
            raw_slab.insert(&v).unwrap();
            norm_slab.insert(&v).unwrap();
        }
        let query = random_vec(&mut rng, 128);
        for id in 0..10 {
            let d_raw = raw_slab.distance(id, &query).unwrap();
            let d_norm = norm_slab.distance(id, &query).unwrap();
            assert!((d_raw - d_norm).abs() < 1e-4, "id={id} {d_raw} vs {d_norm}");
        }
    }

    #[test]
    fn sq8_and_bq_compression_ratios_and_recall_768d() {
        let dim = 768;
        let num_vecs = 1000;
        let num_queries = 25;
        let top_k = 10;
        let mut rng = ChaCha8Rng::seed_from_u64(2026);

        // Build clustered unit-normalized 768d embeddings (representative of real embeddings).
        let num_centroids = 20;
        let centroids: Vec<Vec<f32>> = (0..num_centroids)
            .map(|_| random_unit_vec(&mut rng, dim))
            .collect();

        let mut fp32 = AlignedVectorSlab::new(dim, Metric::Cosine, num_vecs).unwrap();
        for i in 0..num_vecs {
            let c = &centroids[i % num_centroids];
            let mut v: Vec<f32> = c
                .iter()
                .map(|&x| x + rng.gen_range(-0.08_f32..0.08_f32))
                .collect();
            normalize_in_place(&mut v);
            fp32.insert(&v).unwrap();
        }

        let sq8 = Sq8VectorSlab::from_fp32_slab(&fp32).unwrap();
        let bq = BinaryVectorSlab::from_fp32_slab(&fp32).unwrap();

        // Memory compression ratio assertions.
        let fp32_bytes = fp32.memory_bytes();
        let sq8_ratio = fp32_bytes as f64 / sq8.memory_bytes() as f64;
        let bq_ratio = fp32_bytes as f64 / bq.memory_bytes() as f64;
        assert!(
            (sq8_ratio - 4.0).abs() < 0.01,
            "expected SQ8 ~4x compression, got {sq8_ratio:.2}x"
        );
        assert!(
            (bq_ratio - 32.0).abs() < 0.01,
            "expected BQ ~32x compression, got {bq_ratio:.2}x"
        );

        // Rank correlation on first query.
        let probe = fp32.get_vector(0).unwrap().to_vec();
        let exact_dists: Vec<f32> = (0..(num_vecs as InternalId))
            .map(|id| fp32.distance(id, &probe).unwrap())
            .collect();
        let sq8_dists: Vec<f32> = (0..(num_vecs as InternalId))
            .map(|id| sq8.distance_sq8_query(id, &probe).unwrap())
            .collect();
        let bq_dists: Vec<f32> = (0..(num_vecs as InternalId))
            .map(|id| bq.hamming_distance_f32(id, &probe).unwrap() as f32)
            .collect();

        let sq8_rho = spearman_rank_correlation(&exact_dists, &sq8_dists);
        let bq_rho = spearman_rank_correlation(&exact_dists, &bq_dists);
        assert!(
            sq8_rho > 0.99,
            "SQ8 Spearman rank correlation too low: {sq8_rho:.4}"
        );
        assert!(
            bq_rho > 0.70,
            "BQ Spearman rank correlation too low: {bq_rho:.4}"
        );

        // Oversampled FP32 rescoring recall@10.
        let mut sq8_recall_sum = 0.0_f32;
        let mut bq_recall_sum = 0.0_f32;
        for q in 0..num_queries {
            let base = fp32.get_vector((q * 37) as InternalId).unwrap();
            let mut query: Vec<f32> = base
                .iter()
                .map(|&x| x + rng.gen_range(-0.04_f32..0.04_f32))
                .collect();
            normalize_in_place(&mut query);

            let truth = exact_top_k(&fp32, &query, top_k);

            let sq8_cands = sq8.search_top_k(&query, top_k * 4);
            let sq8_final = rescore_candidates(&sq8_cands, &query, top_k, &fp32);
            sq8_recall_sum += recall_at_k(&truth, &sq8_final);

            let bq_cands = bq.search_top_k(&query, top_k * 8);
            let bq_final = rescore_candidates(&bq_cands, &query, top_k, &fp32);
            bq_recall_sum += recall_at_k(&truth, &bq_final);
        }

        let avg_sq8_recall = sq8_recall_sum / num_queries as f32;
        let avg_bq_recall = bq_recall_sum / num_queries as f32;
        println!(
            "768d Quantization: SQ8 ratio={sq8_ratio:.1}x rho={sq8_rho:.4} recall@10={avg_sq8_recall:.4} | BQ ratio={bq_ratio:.1}x rho={bq_rho:.4} recall@10={avg_bq_recall:.4}"
        );
        assert!(
            avg_sq8_recall > 0.95,
            "SQ8 rescoring recall@10 {avg_sq8_recall:.4} <= 0.95"
        );
        assert!(
            avg_bq_recall > 0.95,
            "BQ rescoring recall@10 {avg_bq_recall:.4} <= 0.95"
        );
    }

    #[test]
    fn binary_round_trip_non_multiple_of_64() {
        let v = vec![-1.0, 0.0, 0.1, -0.2, 5.0, 0.0, 3.0];
        let codes = encode_binary_vec(&v);
        assert_eq!(codes.len(), 1);
        // Bits set at indices 2, 4, 6 -> 0b0101_0100 = 0x54.
        assert_eq!(codes[0], 0b0101_0100);
        let mut decoded = vec![0.0_f32; v.len()];
        decode_binary(&codes, v.len(), &mut decoded).unwrap();
        assert_eq!(decoded, vec![-1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    }

    #[test]
    fn benchmark_simd_vs_scalar_768d() {
        let dim = 768;
        let num_vecs = 2_048;
        let rounds = 100;
        let mut rng = ChaCha8Rng::seed_from_u64(0xBEEF);

        let vectors: Vec<Vec<f32>> = (0..num_vecs)
            .map(|_| random_unit_vec(&mut rng, dim))
            .collect();
        let query = random_unit_vec(&mut rng, dim);

        let simd_k = SimdDistanceKernel::new(Metric::L2);
        let scalar_k = SimdDistanceKernel::scalar(Metric::L2);

        // Warmup
        let mut sink = 0.0_f32;
        for v in &vectors {
            sink += simd_k.distance(&query, v);
            sink += scalar_k.distance(&query, v);
        }
        black_box(sink);

        let t0 = Instant::now();
        let mut acc_scalar = 0.0_f32;
        for _ in 0..rounds {
            for v in &vectors {
                acc_scalar += scalar_k.distance(black_box(&query), black_box(v));
            }
        }
        let scalar_dur = t0.elapsed();
        black_box(acc_scalar);

        let t1 = Instant::now();
        let mut acc_simd = 0.0_f32;
        for _ in 0..rounds {
            for v in &vectors {
                acc_simd += simd_k.distance(black_box(&query), black_box(v));
            }
        }
        let simd_dur = t1.elapsed();
        black_box(acc_simd);

        let speedup = scalar_dur.as_secs_f64() / simd_dur.as_secs_f64().max(1e-9);
        println!(
            "Benchmark 768d L2 ({}x{} evals): backend={} scalar={:.2}ms simd={:.2}ms speedup={:.2}x",
            num_vecs,
            rounds,
            active_simd_backend(),
            scalar_dur.as_secs_f64() * 1e3,
            simd_dur.as_secs_f64() * 1e3,
            speedup
        );
    }

    proptest! {
        #[test]
        fn prop_simd_matches_scalar_arbitrary_dim(
            dim in 1usize..=257,
            seed in any::<u64>(),
        ) {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let a = random_unit_vec(&mut rng, dim);
            let b = random_unit_vec(&mut rng, dim);

            for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
                let simd_k = SimdDistanceKernel::new(metric);
                let scalar_k = SimdDistanceKernel::scalar(metric);
                let ds = simd_k.distance(&a, &b);
                let dc = scalar_k.distance(&a, &b);
                prop_assert!((ds - dc).abs() < 1e-4, "metric={metric:?} dim={dim} {ds} vs {dc}");
            }

            let qa: Vec<u8> = (0..dim).map(|_| rng.gen::<u8>()).collect();
            let qb: Vec<u8> = (0..dim).map(|_| rng.gen::<u8>()).collect();
            prop_assert_eq!(dot_sq8_u8(&qa, &qb), scalar::dot_sq8_u8_scalar(&qa, &qb));
            prop_assert_eq!(
                l2_squared_sq8_u8(&qa, &qb),
                scalar::l2_squared_sq8_u8_scalar(&qa, &qb)
            );
        }

        #[test]
        fn prop_sq8_round_trip_error_bounded(
            dim in 1usize..=128,
            seed in any::<u64>(),
        ) {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
            let q = Sq8Quantizer::fit_global(-1.0, 1.0, dim).unwrap();
            let codes = q.encode_vec(&v).unwrap();
            let decoded = q.decode_vec(&codes).unwrap();
            let max_err = 2.0_f32 / 510.0 + 1e-5;
            for (&orig, &rec) in v.iter().zip(decoded.iter()) {
                prop_assert!((orig - rec).abs() <= max_err, "orig={orig} rec={rec}");
            }
        }
    }
}
