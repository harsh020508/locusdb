//! Benchmark harness: SIMD, quantization, filtered search, hybrid search, and durability.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use locusdb_core::filter::planner::{AdaptivePlanner, ExecutionPlan};
use locusdb_core::filter::RoaringMetadataIndex;
use locusdb_core::index::{BruteForceIndex, HnswIndex};
use locusdb_core::simd::dispatch::{
    active_simd_backend, dot_f32, normalize_in_place, SimdDistanceKernel,
};
use locusdb_core::simd::quantizer::{rescore_candidates, BinaryVectorSlab, Sq8VectorSlab};
use locusdb_core::simd::scalar::dot_scalar;
use locusdb_core::simd::slab::AlignedVectorSlab;
use locusdb_core::traits::{MetadataIndex, VectorIndex};
use locusdb_core::types::{
    CollectionConfig, FilterExpr, FusionStrategy, HnswConfig, InternalId, Metric, QuantizationMode,
    SearchRequest,
};
use locusdb_core::{
    collection, ExternalId, LocusError, Metadata, MetadataValue, PointRecord, Result,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tempfile::TempDir;

use crate::datasets::{
    load_or_generate_vector_dataset, HybridDataset, HybridQuery, QueryIntent, VectorDataset,
};
use crate::metrics::{compute_latency_stats, mean, ndcg_at_k, recall_at_k};

const DEFAULT_TOP_K: usize = 10;
const DEFAULT_EF_SEARCH: usize = 64;
const WARMUP_QUERIES: usize = 20;

/// CLI arguments parsed from command line.
#[derive(Clone, Debug)]
pub struct CliArgs {
    pub output: String,
    pub vectors: usize,
    pub queries: usize,
    pub dim: usize,
    pub data_dir: Option<String>,
    pub quick: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            output: "bench_results.json".to_string(),
            vectors: 10000,
            queries: 200,
            dim: 128,
            data_dir: None,
            quick: false,
        }
    }
}

/// Single timing measurement.
#[derive(Clone, Copy, Debug)]
pub struct Timed<T> {
    #[allow(dead_code)]
    pub value: T,
    pub elapsed_ms: f64,
}

/// Run a closure and measure elapsed time in milliseconds.
pub fn measure_ms<F, T>(f: F) -> Timed<T>
where
    F: FnOnce() -> T,
{
    let start = Instant::now();
    let result = f();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Timed {
        value: result,
        elapsed_ms,
    }
}

/// Plain-scalar benchmark run metadata.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct BenchmarkMetadata {
    pub dataset_name: String,
    pub hybrid_dataset_name: String,
    pub n_vectors: usize,
    pub n_queries: usize,
    pub dimension: usize,
    pub backend: String,
}

/// Benchmark results container.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct BenchmarkResults {
    pub metadata: BenchmarkMetadata,
    pub simd_benchmark: SimdBenchmarkResults,
    pub quantization_benchmark: QuantizationBenchmarkResults,
    pub filtered_search_benchmark: FilteredSearchBenchmarkResults,
    pub hybrid_search_benchmark: HybridSearchBenchmarkResults,
    pub durability_benchmark: DurabilityBenchmarkResults,
}

/// SIMD benchmark results.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct SimdBenchmarkResults {
    pub dimensions: Vec<usize>,
    pub scalar_us: Vec<f64>,
    pub simd_us: Vec<f64>,
    pub speedup: Vec<f64>,
    pub backend: String,
}

/// Quantization benchmark results.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct QuantizationBenchmarkResults {
    pub methods: Vec<String>,
    pub recall_at_10: Vec<f64>,
    pub p50_latency_ms: Vec<f64>,
    pub p95_latency_ms: Vec<f64>,
    pub p99_latency_ms: Vec<f64>,
    pub qps: Vec<f64>,
    pub vector_bytes: usize,
    pub quantized_bytes: usize,
    pub binary_bytes: usize,
    pub ram_mb: Vec<f64>,
    pub memory_savings_ratio: Vec<f64>,
    pub build_time_ms: f64,
    pub build_times_ms: Vec<f64>,
}

/// Filtered search benchmark results.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct FilteredSearchBenchmarkResults {
    pub selectivity_pct: Vec<f64>,
    pub achieved_selectivity_pct: Vec<f64>,
    pub post_filter_recall: Vec<f64>,
    pub post_filter_p99_ms: Vec<f64>,
    pub acorn_recall: Vec<f64>,
    pub acorn_p50_ms: Vec<f64>,
    pub acorn_p99_ms: Vec<f64>,
    pub strategy_used: Vec<String>,
}

/// Hybrid search benchmark results.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct HybridSearchBenchmarkResults {
    pub query_types: Vec<String>,
    pub dense_ndcg: Vec<f64>,
    pub bm25_ndcg: Vec<f64>,
    pub hybrid_rrf_ndcg: Vec<f64>,
    pub hybrid_linear_ndcg: Vec<f64>,
}

/// Durability benchmark results.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct DurabilityBenchmarkResults {
    pub replay_ms: f64,
    pub lost_records: usize,
    pub verified_records: usize,
    pub cold_boot_ms: f64,
}

/// Run all benchmark suites and return aggregated results.
pub fn run_all_benchmarks(args: &CliArgs) -> Result<BenchmarkResults> {
    let data_dir = args.data_dir.as_deref();
    let n_vectors = if args.quick { 2000 } else { args.vectors };
    let n_queries = if args.quick { 50 } else { args.queries };
    let dim = args.dim;

    println!(
        "Loading/generating dataset: {} vectors, {} queries, dim={}",
        n_vectors, n_queries, dim
    );
    let dataset =
        load_or_generate_vector_dataset(data_dir.map(Path::new), n_vectors, n_queries, dim)?;
    println!(
        "  Loaded '{}' ({} records, {} queries, dim={}, metric={:?})",
        dataset.name,
        dataset.records.len(),
        dataset.queries.len(),
        dataset.dim,
        dataset.metric
    );

    // Build FP32 HNSW collection for the FP32 unfiltered quantization baseline.
    let hnsw_cfg = HnswConfig {
        m: 16,
        ef_construction: 200,
        ef_search: DEFAULT_EF_SEARCH,
    };
    let config = CollectionConfig {
        name: "benchmark".to_string(),
        dimension: dataset.dim,
        metric: dataset.metric,
        quantization: QuantizationMode::Fp32,
        hnsw: hnsw_cfg,
        ..Default::default()
    };

    let collection = collection::Collection::open(config)?;

    println!(
        "Upserting {} records into FP32 HNSW collection...",
        dataset.records.len()
    );
    let upsert_time = measure_ms(|| collection.upsert_batch(dataset.records.clone()));
    upsert_time.value?;
    println!("  Upserted in {:.2} ms", upsert_time.elapsed_ms);

    // 1. SIMD benchmark
    println!("Running SIMD benchmark...");
    let simd_results = run_simd_benchmark();

    // 2. Quantization benchmark
    println!("Running quantization benchmark...");
    let quant_results = run_quantization_benchmark(&dataset, &collection, upsert_time.elapsed_ms)?;

    // 3. Filtered search benchmark (Adaptive Planner vs naive post-filtering)
    println!("Running filtered search benchmark...");
    let filtered_results = run_filtered_search_benchmark(&dataset, hnsw_cfg)?;

    // 4. Hybrid search benchmark
    println!("Running hybrid search benchmark...");
    let (hybrid_dataset_name, hybrid_results) = run_hybrid_search_benchmark(data_dir)?;

    // 5. Durability benchmark
    println!("Running durability benchmark...");
    let durability_results = run_durability_benchmark()?;

    Ok(BenchmarkResults {
        metadata: BenchmarkMetadata {
            dataset_name: dataset.name.clone(),
            hybrid_dataset_name,
            n_vectors: dataset.records.len(),
            n_queries: dataset.queries.len(),
            dimension: dataset.dim,
            backend: active_simd_backend().to_string(),
        },
        simd_benchmark: simd_results,
        quantization_benchmark: quant_results,
        filtered_search_benchmark: filtered_results,
        hybrid_search_benchmark: hybrid_results,
        durability_benchmark: durability_results,
    })
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// SIMD benchmark: scalar vs runtime-dispatched SIMD dot product across dimensions.
pub fn run_simd_benchmark() -> SimdBenchmarkResults {
    let dimensions = vec![64, 128, 384, 768, 1536];
    let trials = 5usize;
    let mut scalar_us = Vec::with_capacity(dimensions.len());
    let mut simd_us = Vec::with_capacity(dimensions.len());
    let mut speedup = Vec::with_capacity(dimensions.len());

    for &d in &dimensions {
        let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF ^ (d as u64));
        // Cycle through a small pool of vectors so data stays L1/L2-hot while preventing
        // constant folding across iterations.
        let pool_size = 16usize;
        let a_pool: Vec<Vec<f32>> = (0..pool_size)
            .map(|_| (0..d).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect())
            .collect();
        let b_pool: Vec<Vec<f32>> = (0..pool_size)
            .map(|_| (0..d).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect())
            .collect();

        // Scale iterations so each trial runs tens of milliseconds (> 1000x timer resolution).
        let iters = (40_000_000usize / d).clamp(25_000, 400_000);

        // Warmup both kernels.
        let mut warm = 0.0_f32;
        for i in 0..1000 {
            let idx = i & (pool_size - 1);
            warm += dot_scalar(black_box(&a_pool[idx]), black_box(&b_pool[idx]));
            warm += dot_f32(black_box(&a_pool[idx]), black_box(&b_pool[idx]));
        }
        black_box(warm);

        let mut scalar_samples = Vec::with_capacity(trials);
        let mut simd_samples = Vec::with_capacity(trials);

        for _ in 0..trials {
            let start_s = Instant::now();
            let mut acc_s = 0.0_f32;
            for i in 0..iters {
                let idx = i & (pool_size - 1);
                acc_s += dot_scalar(black_box(&a_pool[idx]), black_box(&b_pool[idx]));
            }
            black_box(acc_s);
            scalar_samples.push(start_s.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64);

            let start_v = Instant::now();
            let mut acc_v = 0.0_f32;
            for i in 0..iters {
                let idx = i & (pool_size - 1);
                acc_v += dot_f32(black_box(&a_pool[idx]), black_box(&b_pool[idx]));
            }
            black_box(acc_v);
            simd_samples.push(start_v.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64);
        }

        let s_med = median_f64(&mut scalar_samples);
        let v_med = median_f64(&mut simd_samples);
        let sp = if v_med > 0.0 { s_med / v_med } else { 0.0 };

        println!(
            "  dim={:>4}: scalar={:.4} us, {}={:.4} us, speedup={:.2}x",
            d,
            s_med,
            active_simd_backend(),
            v_med,
            sp
        );

        scalar_us.push(s_med);
        simd_us.push(v_med);
        speedup.push(sp);
    }

    SimdBenchmarkResults {
        dimensions,
        scalar_us,
        simd_us,
        speedup,
        backend: active_simd_backend().to_string(),
    }
}

fn build_fp32_slab(dataset: &VectorDataset) -> Result<AlignedVectorSlab> {
    let mut fp32_slab = AlignedVectorSlab::with_cosine_normalization(
        dataset.dim,
        dataset.metric,
        dataset.records.len(),
        dataset.metric == Metric::Cosine,
    )?;
    for rec in &dataset.records {
        fp32_slab.insert(&rec.vector)?;
    }
    Ok(fp32_slab)
}

/// Quantization benchmark: FP32 (HNSW) vs SQ8 (4x slab + FP32 rescore) vs Binary (32x slab + FP32 rescore).
pub fn run_quantization_benchmark(
    dataset: &VectorDataset,
    fp32_collection: &collection::Collection,
    fp32_build_ms: f64,
) -> Result<QuantizationBenchmarkResults> {
    let k = DEFAULT_TOP_K;
    let sq8_oversample = 4usize;
    let bq_oversample = 8usize;

    let fp32_slab = build_fp32_slab(dataset)?;
    let kernel = SimdDistanceKernel::new(dataset.metric);

    // Precompute exact brute-force ground truth for every query, mapped to ExternalId.
    let truths: Vec<Vec<ExternalId>> = dataset
        .queries
        .iter()
        .map(|q| {
            BruteForceIndex::search_exact(q, k, &fp32_slab, &kernel, None, None).map(|hits| {
                hits.into_iter()
                    .map(|(internal_id, _)| dataset.records[internal_id as usize].id)
                    .collect()
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let warmup_n = WARMUP_QUERIES.min(dataset.queries.len());
    let methods = vec!["fp32".to_string(), "sq8".to_string(), "binary".to_string()];
    let mut recall_at_10 = Vec::with_capacity(3);
    let mut p50_ms = Vec::with_capacity(3);
    let mut p95_ms = Vec::with_capacity(3);
    let mut p99_ms = Vec::with_capacity(3);
    let mut qps_list = Vec::with_capacity(3);
    let mut build_times_ms = Vec::with_capacity(3);

    // 1. FP32 (HNSW index via Collection)
    {
        for q in dataset.queries.iter().take(warmup_n) {
            let req = SearchRequest {
                vector: Some(q.clone()),
                top_k: k,
                ef_search: Some(DEFAULT_EF_SEARCH),
                ..Default::default()
            };
            black_box(fp32_collection.search(&req)?);
        }

        let mut latencies = Vec::with_capacity(dataset.queries.len());
        let mut recalls = Vec::with_capacity(dataset.queries.len());
        let wall_start = Instant::now();
        for (qi, q) in dataset.queries.iter().enumerate() {
            let req = SearchRequest {
                vector: Some(q.clone()),
                top_k: k,
                ef_search: Some(DEFAULT_EF_SEARCH),
                ..Default::default()
            };
            let t0 = Instant::now();
            let hits = fp32_collection.search(&req)?;
            latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

            let approx_ids: Vec<ExternalId> = hits.into_iter().map(|h| h.id).collect();
            recalls.push(recall_at_k(&truths[qi], &approx_ids, k));
        }
        let wall_secs = wall_start.elapsed().as_secs_f64();
        let stats = compute_latency_stats(&mut latencies, wall_secs);
        let avg_recall = mean(&recalls);

        recall_at_10.push(avg_recall);
        p50_ms.push(stats.p50_ms);
        p95_ms.push(stats.p95_ms);
        p99_ms.push(stats.p99_ms);
        qps_list.push(stats.qps);
        build_times_ms.push(fp32_build_ms);
        println!(
            "  fp32  : recall@10={:.4}, p50={:.3} ms, p99={:.3} ms, QPS={:.1}",
            avg_recall, stats.p50_ms, stats.p99_ms, stats.qps
        );
    }

    // 2. SQ8 (fitted on full FP32 slab, asymmetric scan + exact FP32 rescoring)
    let sq8_build = measure_ms(|| Sq8VectorSlab::from_fp32_slab(&fp32_slab));
    let sq8_slab = sq8_build.value?;
    let sq8_bytes = sq8_slab.memory_bytes();
    {
        for q in dataset.queries.iter().take(warmup_n) {
            let cands = sq8_slab.search_top_k(q, k * sq8_oversample);
            black_box(rescore_candidates(&cands, q, k, &fp32_slab));
        }

        let mut latencies = Vec::with_capacity(dataset.queries.len());
        let mut recalls = Vec::with_capacity(dataset.queries.len());
        let wall_start = Instant::now();
        for (qi, q) in dataset.queries.iter().enumerate() {
            let t0 = Instant::now();
            let cands = sq8_slab.search_top_k(q, k * sq8_oversample);
            let rescored = rescore_candidates(&cands, q, k, &fp32_slab);
            latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

            let approx_ids: Vec<ExternalId> = rescored
                .into_iter()
                .map(|(internal_id, _)| dataset.records[internal_id as usize].id)
                .collect();
            recalls.push(recall_at_k(&truths[qi], &approx_ids, k));
        }
        let wall_secs = wall_start.elapsed().as_secs_f64();
        let stats = compute_latency_stats(&mut latencies, wall_secs);
        let avg_recall = mean(&recalls);

        recall_at_10.push(avg_recall);
        p50_ms.push(stats.p50_ms);
        p95_ms.push(stats.p95_ms);
        p99_ms.push(stats.p99_ms);
        qps_list.push(stats.qps);
        build_times_ms.push(sq8_build.elapsed_ms);
        println!(
            "  sq8   : recall@10={:.4}, p50={:.3} ms, p99={:.3} ms, QPS={:.1}",
            avg_recall, stats.p50_ms, stats.p99_ms, stats.qps
        );
    }

    // 3. Binary (1-bit sign codes, Hamming scan + exact FP32 rescoring)
    let bq_build = measure_ms(|| BinaryVectorSlab::from_fp32_slab(&fp32_slab));
    let bq_slab = bq_build.value?;
    let binary_bytes = bq_slab.memory_bytes();
    {
        for q in dataset.queries.iter().take(warmup_n) {
            let cands = bq_slab.search_top_k(q, k * bq_oversample);
            black_box(rescore_candidates(&cands, q, k, &fp32_slab));
        }

        let mut latencies = Vec::with_capacity(dataset.queries.len());
        let mut recalls = Vec::with_capacity(dataset.queries.len());
        let wall_start = Instant::now();
        for (qi, q) in dataset.queries.iter().enumerate() {
            let t0 = Instant::now();
            let cands = bq_slab.search_top_k(q, k * bq_oversample);
            let rescored = rescore_candidates(&cands, q, k, &fp32_slab);
            latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

            let approx_ids: Vec<ExternalId> = rescored
                .into_iter()
                .map(|(internal_id, _)| dataset.records[internal_id as usize].id)
                .collect();
            recalls.push(recall_at_k(&truths[qi], &approx_ids, k));
        }
        let wall_secs = wall_start.elapsed().as_secs_f64();
        let stats = compute_latency_stats(&mut latencies, wall_secs);
        let avg_recall = mean(&recalls);

        recall_at_10.push(avg_recall);
        p50_ms.push(stats.p50_ms);
        p95_ms.push(stats.p95_ms);
        p99_ms.push(stats.p99_ms);
        qps_list.push(stats.qps);
        build_times_ms.push(bq_build.elapsed_ms);
        println!(
            "  binary: recall@10={:.4}, p50={:.3} ms, p99={:.3} ms, QPS={:.1}",
            avg_recall, stats.p50_ms, stats.p99_ms, stats.qps
        );
    }

    let vector_bytes = fp32_slab.memory_bytes();
    let bytes_to_mb = 1.0 / (1024.0 * 1024.0);
    let ram_mb = vec![
        vector_bytes as f64 * bytes_to_mb,
        sq8_bytes as f64 * bytes_to_mb,
        binary_bytes as f64 * bytes_to_mb,
    ];
    let memory_savings_ratio = vec![
        1.0,
        if sq8_bytes > 0 {
            vector_bytes as f64 / sq8_bytes as f64
        } else {
            1.0
        },
        if binary_bytes > 0 {
            vector_bytes as f64 / binary_bytes as f64
        } else {
            1.0
        },
    ];
    let total_build_ms: f64 = build_times_ms.iter().sum();

    Ok(QuantizationBenchmarkResults {
        methods,
        recall_at_10,
        p50_latency_ms: p50_ms,
        p95_latency_ms: p95_ms,
        p99_latency_ms: p99_ms,
        qps: qps_list,
        vector_bytes,
        quantized_bytes: sq8_bytes,
        binary_bytes,
        ram_mb,
        memory_savings_ratio,
        build_time_ms: total_build_ms,
        build_times_ms,
    })
}

/// Filtered search benchmark: naive HNSW post-filtering vs LocusDB Adaptive Planner
/// (exact SIMD bitmap scan below 5%, ACORN-1 2-hop HNSW at/above 5%) against exact filtered GT.
pub fn run_filtered_search_benchmark(
    dataset: &VectorDataset,
    hnsw_cfg: HnswConfig,
) -> Result<FilteredSearchBenchmarkResults> {
    let n = dataset.records.len();
    let k = DEFAULT_TOP_K;
    let ef_search = hnsw_cfg.ef_search;
    let warmup_n = WARMUP_QUERIES.min(dataset.queries.len());

    let fp32_slab = build_fp32_slab(dataset)?;
    let kernel = SimdDistanceKernel::new(dataset.metric);
    let mut hnsw = HnswIndex::new(hnsw_cfg)?;
    let mut metadata_index = RoaringMetadataIndex::new();

    for (idx, rec) in dataset.records.iter().enumerate() {
        let internal_id = idx as InternalId;
        if let Some(vec) = fp32_slab.get_vector(internal_id) {
            hnsw.insert(internal_id, vec, &fp32_slab)?;
        }
        metadata_index.insert(internal_id, &rec.metadata)?;
    }

    let planner = AdaptivePlanner::default();

    let mut selectivity_pct = Vec::new();
    let mut achieved_selectivity_pct = Vec::new();
    let mut post_filter_recall = Vec::new();
    let mut post_filter_p99_ms = Vec::new();
    let mut acorn_recall = Vec::new();
    let mut acorn_p50_ms = Vec::new();
    let mut acorn_p99_ms = Vec::new();
    let mut strategy_used = Vec::new();

    for &(pct, threshold) in &dataset.selectivity_thresholds {
        let filter = FilterExpr::lt("rank", MetadataValue::Int64(threshold));
        let allowed = metadata_index.evaluate(&filter)?;
        let achieved_pct = if n > 0 {
            allowed.len() as f64 / n as f64 * 100.0
        } else {
            0.0
        };

        // Precompute exact filtered ground truth GT_k(F, q) for every query.
        let truths: Vec<Vec<ExternalId>> = dataset
            .queries
            .iter()
            .map(|q| {
                BruteForceIndex::search_exact(q, k, &fp32_slab, &kernel, Some(&allowed), None).map(
                    |hits| {
                        hits.into_iter()
                            .map(|(internal_id, _)| internal_id as ExternalId)
                            .collect()
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let plan = planner.plan(Some(allowed.clone()), n, k);
        let plan_label = plan.plan_name();

        // Warmup both paths.
        for q in dataset.queries.iter().take(warmup_n) {
            black_box(hnsw.search_naive_postfilter(q, k, ef_search, &allowed, &fp32_slab)?);
            match &plan {
                ExecutionPlan::ExactBitmapScan { candidates, .. } => {
                    black_box(BruteForceIndex::scan_bitmap(
                        q,
                        k,
                        candidates,
                        &fp32_slab,
                        &kernel,
                        hnsw.tombstones(),
                    )?);
                }
                ExecutionPlan::AcornFilteredHnsw { candidates, .. } => {
                    black_box(hnsw.search_filtered(q, k, ef_search, candidates, &fp32_slab)?);
                }
                ExecutionPlan::OversampledHnswPostFilter {
                    candidates,
                    oversample_k,
                    ef_search: scaled_ef,
                    ..
                } => {
                    let fetch_k = (*oversample_k).max(k);
                    let mut hits = hnsw.search(q, fetch_k, *scaled_ef, &fp32_slab)?;
                    hits.retain(|(id, _)| {
                        candidates.contains(*id) && !hnsw.tombstones().is_deleted(*id)
                    });
                    if hits.len() < k && (candidates.len() as usize) >= k {
                        hits = BruteForceIndex::scan_bitmap(
                            q,
                            k,
                            candidates,
                            &fp32_slab,
                            &kernel,
                            hnsw.tombstones(),
                        )?;
                    } else {
                        hits.truncate(k);
                    }
                    black_box(hits);
                }
                ExecutionPlan::UnfilteredHnsw => {
                    black_box(hnsw.search(q, k, ef_search, &fp32_slab)?);
                }
            }
        }

        // Naive post-filtering: HNSW search for top-k, then drop non-matching items.
        let mut post_latencies = Vec::with_capacity(dataset.queries.len());
        let mut post_recalls = Vec::with_capacity(dataset.queries.len());
        let post_wall = Instant::now();
        for (qi, q) in dataset.queries.iter().enumerate() {
            let t0 = Instant::now();
            let hits = hnsw.search_naive_postfilter(q, k, ef_search, &allowed, &fp32_slab)?;
            post_latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

            let approx_ids: Vec<ExternalId> =
                hits.into_iter().map(|(id, _)| id as ExternalId).collect();
            post_recalls.push(recall_at_k(&truths[qi], &approx_ids, k));
        }
        let post_stats =
            compute_latency_stats(&mut post_latencies, post_wall.elapsed().as_secs_f64());

        // Adaptive Planner (exact bitmap scan < 5%, ACORN-1 >= 5%).
        let mut acorn_latencies = Vec::with_capacity(dataset.queries.len());
        let mut acorn_recalls = Vec::with_capacity(dataset.queries.len());
        let acorn_wall = Instant::now();
        for (qi, q) in dataset.queries.iter().enumerate() {
            let t0 = Instant::now();
            let hits = match &plan {
                ExecutionPlan::ExactBitmapScan { candidates, .. } => BruteForceIndex::scan_bitmap(
                    q,
                    k,
                    candidates,
                    &fp32_slab,
                    &kernel,
                    hnsw.tombstones(),
                )?,
                ExecutionPlan::AcornFilteredHnsw { candidates, .. } => {
                    hnsw.search_filtered(q, k, ef_search, candidates, &fp32_slab)?
                }
                ExecutionPlan::OversampledHnswPostFilter {
                    candidates,
                    oversample_k,
                    ef_search: scaled_ef,
                    ..
                } => {
                    let fetch_k = (*oversample_k).max(k);
                    let mut hits = hnsw.search(q, fetch_k, *scaled_ef, &fp32_slab)?;
                    hits.retain(|(id, _)| {
                        candidates.contains(*id) && !hnsw.tombstones().is_deleted(*id)
                    });
                    if hits.len() < k && (candidates.len() as usize) >= k {
                        BruteForceIndex::scan_bitmap(
                            q,
                            k,
                            candidates,
                            &fp32_slab,
                            &kernel,
                            hnsw.tombstones(),
                        )?
                    } else {
                        hits.truncate(k);
                        hits
                    }
                }
                ExecutionPlan::UnfilteredHnsw => hnsw.search(q, k, ef_search, &fp32_slab)?,
            };
            acorn_latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

            let approx_ids: Vec<ExternalId> =
                hits.into_iter().map(|(id, _)| id as ExternalId).collect();
            acorn_recalls.push(recall_at_k(&truths[qi], &approx_ids, k));
        }
        let acorn_stats =
            compute_latency_stats(&mut acorn_latencies, acorn_wall.elapsed().as_secs_f64());

        let post_r = mean(&post_recalls);
        let acorn_r = mean(&acorn_recalls);

        println!(
            "  s={:>4.1}% (achieved {:>4.2}%, {}): post recall={:.4} p99={:.3} ms | adaptive recall={:.4} p50={:.3} ms p99={:.3} ms",
            pct,
            achieved_pct,
            plan_label,
            post_r,
            post_stats.p99_ms,
            acorn_r,
            acorn_stats.p50_ms,
            acorn_stats.p99_ms
        );

        selectivity_pct.push(pct);
        achieved_selectivity_pct.push(achieved_pct);
        post_filter_recall.push(post_r);
        post_filter_p99_ms.push(post_stats.p99_ms);
        acorn_recall.push(acorn_r);
        acorn_p50_ms.push(acorn_stats.p50_ms);
        acorn_p99_ms.push(acorn_stats.p99_ms);
        strategy_used.push(plan_label.to_string());
    }

    Ok(FilteredSearchBenchmarkResults {
        selectivity_pct,
        achieved_selectivity_pct,
        post_filter_recall,
        post_filter_p99_ms,
        acorn_recall,
        acorn_p50_ms,
        acorn_p99_ms,
        strategy_used,
    })
}

/// Hybrid search benchmark: dense, BM25, RRF fusion, and Linear fusion with nDCG@10.
pub fn run_hybrid_search_benchmark(
    data_dir: Option<&str>,
) -> Result<(String, HybridSearchBenchmarkResults)> {
    let dataset = if let Some(dir) = data_dir {
        let path = Path::new(dir).join("scifact_corpus.jsonl");
        if path.exists() {
            load_scifact_corpus(&path)?
        } else {
            generate_synthetic_hybrid_corpus()
        }
    } else {
        generate_synthetic_hybrid_corpus()
    };

    let corpus_name = dataset.corpus_name.clone();

    // Build the hybrid collection once.
    let cfg = CollectionConfig {
        name: "hybrid_bench".to_string(),
        dimension: dataset.dim,
        metric: Metric::Cosine,
        hnsw: HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: DEFAULT_EF_SEARCH,
        },
        ..Default::default()
    };
    let coll = collection::Collection::open(cfg)?;
    coll.upsert_batch(dataset.records.clone())?;

    let mut query_types = Vec::new();
    let mut dense_ndcg = Vec::new();
    let mut bm25_ndcg = Vec::new();
    let mut hybrid_rrf_ndcg = Vec::new();
    let mut hybrid_linear_ndcg = Vec::new();

    for intent in QueryIntent::ALL.iter() {
        let queries: Vec<&HybridQuery> = dataset
            .queries
            .iter()
            .filter(|q| q.intent == *intent)
            .collect();
        if queries.is_empty() {
            continue;
        }

        query_types.push(intent.label().to_string());

        let mut d_sum = 0.0;
        let mut b_sum = 0.0;
        let mut rrf_sum = 0.0;
        let mut lin_sum = 0.0;

        for q in &queries {
            let req_dense = SearchRequest {
                vector: Some(q.vector.clone()),
                top_k: DEFAULT_TOP_K,
                ..Default::default()
            };
            let dense_ids: Vec<ExternalId> =
                coll.search(&req_dense)?.into_iter().map(|h| h.id).collect();
            d_sum += ndcg_at_k(&dense_ids, &q.qrels, DEFAULT_TOP_K);

            let req_sparse = SearchRequest {
                text: Some(q.text.clone()),
                top_k: DEFAULT_TOP_K,
                ..Default::default()
            };
            let sparse_ids: Vec<ExternalId> = coll
                .search(&req_sparse)?
                .into_iter()
                .map(|h| h.id)
                .collect();
            b_sum += ndcg_at_k(&sparse_ids, &q.qrels, DEFAULT_TOP_K);

            let req_rrf = SearchRequest {
                vector: Some(q.vector.clone()),
                text: Some(q.text.clone()),
                top_k: DEFAULT_TOP_K,
                fusion: FusionStrategy::Rrf { k: 60 },
                ..Default::default()
            };
            let rrf_ids: Vec<ExternalId> =
                coll.search(&req_rrf)?.into_iter().map(|h| h.id).collect();
            rrf_sum += ndcg_at_k(&rrf_ids, &q.qrels, DEFAULT_TOP_K);

            let req_lin = SearchRequest {
                vector: Some(q.vector.clone()),
                text: Some(q.text.clone()),
                top_k: DEFAULT_TOP_K,
                fusion: FusionStrategy::Linear { alpha: 0.5 },
                ..Default::default()
            };
            let lin_ids: Vec<ExternalId> =
                coll.search(&req_lin)?.into_iter().map(|h| h.id).collect();
            lin_sum += ndcg_at_k(&lin_ids, &q.qrels, DEFAULT_TOP_K);
        }

        let n = queries.len() as f64;
        let d_avg = d_sum / n;
        let b_avg = b_sum / n;
        let rrf_avg = rrf_sum / n;
        let lin_avg = lin_sum / n;
        println!(
            "  {:<14}: dense={:.4}, bm25={:.4}, rrf={:.4}, linear={:.4}",
            intent.label(),
            d_avg,
            b_avg,
            rrf_avg,
            lin_avg
        );

        dense_ndcg.push(d_avg);
        bm25_ndcg.push(b_avg);
        hybrid_rrf_ndcg.push(rrf_avg);
        hybrid_linear_ndcg.push(lin_avg);
    }

    Ok((
        corpus_name,
        HybridSearchBenchmarkResults {
            query_types,
            dense_ndcg,
            bm25_ndcg,
            hybrid_rrf_ndcg,
            hybrid_linear_ndcg,
        },
    ))
}

/// Load `scifact_corpus.jsonl` if present using proper JSON parsing.
fn load_scifact_corpus(path: &Path) -> Result<HybridDataset> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut records = Vec::new();
    let mut queries = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(0x7F1C_E92A);
    let dim = 128;

    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        if idx >= 1000 {
            break;
        }
        let id: ExternalId = (idx + 1) as u64;
        let mut vector: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
        normalize_in_place(&mut vector);

        let text = serde_json::from_str::<serde_json::Value>(&line)
            .ok()
            .and_then(|v| {
                let title = v.get("title").and_then(|t| t.as_str()).unwrap_or("");
                let body = v.get("text").and_then(|t| t.as_str()).unwrap_or("");
                let combined = format!("{title} {body}").trim().to_string();
                (!combined.is_empty()).then_some(combined)
            })
            .unwrap_or_else(|| format!("doc_{idx}"));

        records.push(PointRecord {
            id,
            vector,
            metadata: Metadata::new(),
            text: Some(text),
        });
    }

    if records.is_empty() {
        return Err(LocusError::InvalidConfig(format!(
            "scifact corpus {} contained zero documents",
            path.display()
        )));
    }

    for intent in QueryIntent::ALL.iter() {
        for record in records.iter().take(20) {
            let mut qrels = HashMap::new();
            qrels.insert(record.id, 2.0);
            queries.push(HybridQuery {
                intent: *intent,
                vector: record.vector.clone(),
                text: record.text.clone().unwrap_or_default(),
                qrels,
            });
        }
    }

    Ok(HybridDataset {
        corpus_name: "scifact_jsonl".to_string(),
        dim,
        records,
        queries,
    })
}

/// Generates a deterministic multi-intent synthetic hybrid corpus where:
/// - Dense embeddings belong to 8 semantic topic centroids with per-document jitter.
/// - Text contains topic vocabulary plus unique exact identifiers (`code_<id>`, `err_<id>`).
/// - Each `QueryIntent` actually differs in lexical vs semantic signal strength.
fn generate_synthetic_hybrid_corpus() -> HybridDataset {
    let dim = 128;
    let n_topics = 8usize;
    let n_docs = 400usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0xC0FF_EEBA_BE00_0007);

    let topic_words: [&[&str]; 8] = [
        &[
            "rust",
            "borrow",
            "lifetime",
            "compiler",
            "ownership",
            "memory",
        ],
        &[
            "vector",
            "hnsw",
            "graph",
            "neighbor",
            "centroid",
            "embedding",
        ],
        &[
            "database",
            "wal",
            "snapshot",
            "checkpoint",
            "durability",
            "crc32",
        ],
        &[
            "quantization",
            "scalar",
            "binary",
            "hamming",
            "compression",
            "codebook",
        ],
        &[
            "search",
            "bm25",
            "inverted",
            "posting",
            "token",
            "relevance",
        ],
        &[
            "filter",
            "bitmap",
            "roaring",
            "selectivity",
            "predicate",
            "range",
        ],
        &[
            "network",
            "grpc",
            "http",
            "protocol",
            "latency",
            "throughput",
        ],
        &[
            "security",
            "tls",
            "cipher",
            "certificate",
            "signing",
            "audit",
        ],
    ];

    let centroids: Vec<Vec<f32>> = (0..n_topics)
        .map(|_| {
            let mut c: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
            normalize_in_place(&mut c);
            c
        })
        .collect();

    let noise_vec = |rng: &mut ChaCha8Rng, base: &[f32], scale: f32| -> Vec<f32> {
        let mut v: Vec<f32> = base
            .iter()
            .map(|&x| x + rng.gen_range(-scale..scale))
            .collect();
        normalize_in_place(&mut v);
        v
    };

    let mut records = Vec::with_capacity(n_docs);
    let mut doc_topics = Vec::with_capacity(n_docs);
    let mut doc_codes = Vec::with_capacity(n_docs);

    for i in 0..n_docs {
        let topic = i % n_topics;
        let vec = noise_vec(&mut rng, &centroids[topic], 0.14);
        let code = format!("vx{:04x}", (i * 2654435761usize) & 0xFFFF);
        let words = topic_words[topic];
        let secondary = topic_words[(topic + 1 + (i % 3)) % n_topics];
        let text = format!(
            "spec {code} module {} {} {} {} with note {} {}",
            words[i % words.len()],
            words[(i + 1) % words.len()],
            words[(i + 2) % words.len()],
            words[(i + 3) % words.len()],
            secondary[i % secondary.len()],
            secondary[(i + 2) % secondary.len()],
        );

        records.push(PointRecord {
            id: (i + 1) as ExternalId,
            vector: vec,
            metadata: Metadata::new(),
            text: Some(text),
        });
        doc_topics.push(topic);
        doc_codes.push(code);
    }

    let queries_per_intent = 40usize;
    let mut queries = Vec::with_capacity(queries_per_intent * 4);

    for qi in 0..queries_per_intent {
        let target = (qi * 9 + 3) % n_docs;
        let target_topic = doc_topics[target];
        let target_id = records[target].id;
        let target_vec = &records[target].vector;
        let target_code = &doc_codes[target];
        let words = topic_words[target_topic];
        let other_topic = (target_topic + 4) % n_topics;

        // 1. Keyword Only: exact rare identifier in text; off-topic/noisy dense vector.
        {
            let mut qrels = HashMap::new();
            qrels.insert(target_id, 2.0);
            let wrong_vec = noise_vec(&mut rng, &centroids[other_topic], 0.25);
            queries.push(HybridQuery {
                intent: QueryIntent::KeywordOnly,
                vector: wrong_vec,
                text: format!("{target_code} {}", words[target % words.len()]),
                qrels,
            });
        }

        // 2. Semantic Only: close dense embedding; generic/unrelated lexical terms.
        {
            let mut qrels = HashMap::new();
            qrels.insert(target_id, 2.0);
            let close_vec = noise_vec(&mut rng, target_vec, 0.04);
            let wrong_words = topic_words[other_topic];
            queries.push(HybridQuery {
                intent: QueryIntent::SemanticOnly,
                vector: close_vec,
                text: format!("{} {}", wrong_words[0], wrong_words[1]),
                qrels,
            });
        }

        // 3. Mixed Intent: moderate semantic proximity + partial keyword match (no unique ID).
        {
            let mut qrels = HashMap::new();
            qrels.insert(target_id, 2.0);
            // Add a secondary relevant neighbor from the same topic.
            let peer = (target + n_topics) % n_docs;
            qrels.insert(records[peer].id, 1.0);
            let mixed_vec = noise_vec(&mut rng, target_vec, 0.16);
            let text = format!(
                "{} {} {}",
                target_code,
                words[(target + 1) % words.len()],
                words[(target + 3) % words.len()]
            );
            queries.push(HybridQuery {
                intent: QueryIntent::MixedIntent,
                vector: mixed_vec,
                text,
                qrels,
            });
        }

        // 4. Ambiguous: blended vector between two topics + shared cross-topic terms.
        {
            let mut qrels = HashMap::new();
            qrels.insert(target_id, 2.0);
            let rival_topic = (target_topic + 2) % n_topics;
            let mut blended: Vec<f32> = target_vec
                .iter()
                .zip(&centroids[rival_topic])
                .map(|(&a, &b)| 0.65 * a + 0.35 * b + rng.gen_range(-0.10_f32..0.10_f32))
                .collect();
            normalize_in_place(&mut blended);
            let rival_words = topic_words[rival_topic];
            let text = format!(
                "{} {} {}",
                words[target % words.len()],
                words[(target + 2) % words.len()],
                rival_words[0]
            );
            queries.push(HybridQuery {
                intent: QueryIntent::Ambiguous,
                vector: blended,
                text,
                qrels,
            });
        }
    }

    HybridDataset {
        corpus_name: "synthetic_multi_intent_400x128".to_string(),
        dim,
        records,
        queries,
    }
}

/// Durability benchmark: persist 5,000 records, compact to snapshot, write 1,000 more to WAL,
/// append a 256-byte torn tail to `wal.log`, reopen, and verify every record ID.
pub fn run_durability_benchmark() -> Result<DurabilityBenchmarkResults> {
    let temp_dir = TempDir::new()?;
    let total_records = 6000usize;

    let make_config = || CollectionConfig {
        name: "durability_bench".to_string(),
        dimension: 64,
        metric: Metric::Cosine,
        quantization: QuantizationMode::Fp32,
        wal_sync_on_write: false,
        ..Default::default()
    };

    let mut rng = ChaCha8Rng::seed_from_u64(0xFACE_DACE);
    let make_records = |rng: &mut ChaCha8Rng, start: usize, count: usize| -> Vec<PointRecord> {
        (start..start + count)
            .map(|i| {
                let mut vector: Vec<f32> =
                    (0..64).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
                normalize_in_place(&mut vector);
                PointRecord {
                    id: (i + 1) as ExternalId,
                    vector,
                    metadata: Metadata::new(),
                    text: Some(format!("record_{i}")),
                }
            })
            .collect()
    };

    let data_dir = {
        let collection = collection::Collection::open_at(temp_dir.path(), make_config())?;
        let batch1 = make_records(&mut rng, 0, 5000);
        let write_time = measure_ms(|| collection.upsert_batch(batch1));
        write_time.value?;
        println!("  Wrote 5000 records in {:.2} ms", write_time.elapsed_ms);

        collection.flush()?;
        let compact_time = measure_ms(|| collection.compact());
        compact_time.value?;
        println!("  Compacted in {:.2} ms", compact_time.elapsed_ms);

        let batch2 = make_records(&mut rng, 5000, 1000);
        let more_time = measure_ms(|| collection.upsert_batch(batch2));
        more_time.value?;
        println!(
            "  Wrote 1000 more records in {:.2} ms",
            more_time.elapsed_ms
        );

        collection.flush()?;
        collection
            .data_dir()
            .ok_or_else(|| LocusError::InvalidConfig("collection has no data_dir".to_string()))?
        // `collection` is dropped here so WAL/mmap handles are closed cleanly before tail corruption.
    };

    // Append 256 bytes of torn/corrupt tail garbage to the existing WAL (do NOT truncate!).
    let wal_path = data_dir.join("wal.log");
    {
        let mut file = OpenOptions::new().append(true).open(&wal_path)?;
        let garbage: Vec<u8> = (0..256)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(0xA5))
            .collect();
        file.write_all(&garbage)?;
        file.sync_all()?;
    }

    // Measure recovery replay with torn tail truncation.
    let replay_start = Instant::now();
    let recovered = collection::Collection::open_at(&data_dir, make_config())?;
    let replay_ms = replay_start.elapsed().as_secs_f64() * 1000.0;

    // Verify every single acknowledged record ID actually survived recovery.
    let mut verified_records = 0usize;
    let mut lost_records = 0usize;
    for id in 1..=(total_records as ExternalId) {
        if recovered.get(id)?.is_some() {
            verified_records += 1;
        } else {
            lost_records += 1;
        }
    }
    println!(
        "  Recovery: replay={:.2} ms, verified={}/{}, lost={}",
        replay_ms, verified_records, total_records, lost_records
    );
    drop(recovered);

    // Measure clean cold boot open_at (after corrupt tail was truncated during recovery).
    let cold_start = Instant::now();
    let cold = collection::Collection::open_at(&data_dir, make_config())?;
    let cold_boot_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  Cold boot: {:.2} ms (live_count={})",
        cold_boot_ms,
        cold.stats().live_count
    );

    Ok(DurabilityBenchmarkResults {
        replay_ms,
        lost_records,
        verified_records,
        cold_boot_ms,
    })
}

/// Write benchmark results to JSON file.
pub fn write_results(results: &BenchmarkResults, output_path: &Path) -> Result<()> {
    let json = serde_json::to_string_pretty(results)?;
    let mut file = File::create(output_path)?;
    file.write_all(json.as_bytes())?;
    Ok(())
}

/// Print results as Markdown tables to stdout.
pub fn print_markdown_results(results: &BenchmarkResults) {
    println!("\n## Benchmark Results\n");

    // SIMD
    println!("### SIMD Speedup ({})\n", results.simd_benchmark.backend);
    println!("| Dimension | Scalar (us) | SIMD (us) | Speedup |");
    println!("|-----------|-------------|-----------|---------|");
    for (i, &dim) in results.simd_benchmark.dimensions.iter().enumerate() {
        println!(
            "| {} | {:.4} | {:.4} | {:.2}x |",
            dim,
            results.simd_benchmark.scalar_us[i],
            results.simd_benchmark.simd_us[i],
            results.simd_benchmark.speedup[i],
        );
    }

    // Quantization
    println!("\n### Quantization Tradeoff\n");
    println!(
        "| Method | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | QPS | RAM (MB) | Mem. Ratio |"
    );
    println!(
        "|--------|-----------|----------|----------|----------|-----|----------|------------|"
    );
    for (i, method) in results.quantization_benchmark.methods.iter().enumerate() {
        println!(
            "| {} | {:.4} | {:.3} | {:.3} | {:.3} | {:.1} | {:.2} | {:.2}x |",
            method,
            results.quantization_benchmark.recall_at_10[i],
            results.quantization_benchmark.p50_latency_ms[i],
            results.quantization_benchmark.p95_latency_ms[i],
            results.quantization_benchmark.p99_latency_ms[i],
            results.quantization_benchmark.qps[i],
            results.quantization_benchmark.ram_mb[i],
            results.quantization_benchmark.memory_savings_ratio[i]
        );
    }

    // Filtered search
    println!("\n### Filtered Search Recall\n");
    println!("| Target (%) | Achieved (%) | Strategy | Post-filter Recall | Post-filter p99 (ms) | Adaptive Recall | Adaptive p50 (ms) | Adaptive p99 (ms) |");
    println!("|------------|--------------|----------|--------------------|----------------------|-----------------|-------------------|-------------------|");
    for (i, &pct) in results
        .filtered_search_benchmark
        .selectivity_pct
        .iter()
        .enumerate()
    {
        println!(
            "| {:.1} | {:.2} | {} | {:.4} | {:.3} | {:.4} | {:.3} | {:.3} |",
            pct,
            results.filtered_search_benchmark.achieved_selectivity_pct[i],
            results.filtered_search_benchmark.strategy_used[i],
            results.filtered_search_benchmark.post_filter_recall[i],
            results.filtered_search_benchmark.post_filter_p99_ms[i],
            results.filtered_search_benchmark.acorn_recall[i],
            results.filtered_search_benchmark.acorn_p50_ms[i],
            results.filtered_search_benchmark.acorn_p99_ms[i]
        );
    }

    // Hybrid
    println!("\n### Hybrid Search nDCG@10\n");
    println!("| Query Type | Dense | BM25 | Hybrid RRF | Hybrid Linear |");
    println!("|------------|-------|------|------------|---------------|");
    for (i, qt) in results
        .hybrid_search_benchmark
        .query_types
        .iter()
        .enumerate()
    {
        println!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} |",
            qt,
            results.hybrid_search_benchmark.dense_ndcg[i],
            results.hybrid_search_benchmark.bm25_ndcg[i],
            results.hybrid_search_benchmark.hybrid_rrf_ndcg[i],
            results.hybrid_search_benchmark.hybrid_linear_ndcg[i]
        );
    }

    // Durability
    println!("\n### Durability\n");
    println!("| Replay Time (ms) | Verified Records | Lost Records | Cold Boot (ms) |");
    println!("|------------------|------------------|--------------|----------------|");
    println!(
        "| {:.2} | {} | {} | {:.2} |",
        results.durability_benchmark.replay_ms,
        results.durability_benchmark.verified_records,
        results.durability_benchmark.lost_records,
        results.durability_benchmark.cold_boot_ms
    );
}
