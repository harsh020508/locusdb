//! Dataset loaders (`.fvecs`, `.ivecs`, `scifact_corpus.jsonl`) and deterministic generators.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use locusdb_core::simd::{dot_f32, normalize_in_place};
use locusdb_core::{ExternalId, LocusError, Metadata, MetadataValue, Metric, PointRecord, Result};

/// Generates a random unit-normalized vector of given dimension.
fn random_unit_vec(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f32> {
    let mut vec: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>()).collect();
    normalize_in_place(&mut vec);
    vec
}

/// Vector dataset used for quantization and filtered-search benchmarks.
#[derive(Clone, Debug)]
pub struct VectorDataset {
    pub name: String,
    pub dim: usize,
    pub metric: Metric,
    pub records: Vec<PointRecord>,
    pub queries: Vec<Vec<f32>>,
    /// Exact selectivity thresholds for `[0.5%, 2.0%, 10.0%, 50.0%]` via `"rank" < threshold`.
    pub selectivity_thresholds: Vec<(f64, i64)>,
}

/// Intent classification for hybrid retrieval queries.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum QueryIntent {
    KeywordOnly,
    SemanticOnly,
    MixedIntent,
    Ambiguous,
}

impl QueryIntent {
    pub const ALL: [QueryIntent; 4] = [
        QueryIntent::KeywordOnly,
        QueryIntent::SemanticOnly,
        QueryIntent::MixedIntent,
        QueryIntent::Ambiguous,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::KeywordOnly => "Keyword Only",
            Self::SemanticOnly => "Semantic Only",
            Self::MixedIntent => "Mixed Intent",
            Self::Ambiguous => "Ambiguous",
        }
    }
}

/// Single hybrid retrieval query with dense embedding, sparse text, and graded qrels.
#[derive(Clone, Debug)]
pub struct HybridQuery {
    pub intent: QueryIntent,
    pub vector: Vec<f32>,
    pub text: String,
    pub qrels: HashMap<ExternalId, f64>,
}

/// Corpus and multi-intent query set for hybrid search benchmarking.
#[derive(Clone, Debug)]
pub struct HybridDataset {
    pub corpus_name: String,
    pub dim: usize,
    pub records: Vec<PointRecord>,
    pub queries: Vec<HybridQuery>,
}

/// Reads up to `max_vecs` vectors from a Texmex `.fvecs` file (`[dim: i32 LE][vals: f32 LE * dim]`).
pub fn read_fvecs(path: &Path, max_vecs: Option<usize>) -> Result<Vec<Vec<f32>>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut vectors = Vec::new();
    let mut expected_dim: Option<usize> = None;
    let mut dim_buf = [0_u8; 4];

    loop {
        if let Some(limit) = max_vecs {
            if vectors.len() >= limit {
                break;
            }
        }
        match reader.read_exact(&mut dim_buf) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.into()),
        }
        let dim_raw = i32::from_le_bytes(dim_buf);
        if dim_raw <= 0 || dim_raw > 65_536 {
            return Err(LocusError::Serialization(format!(
                "invalid dimension {dim_raw} in {}",
                path.display()
            )));
        }
        let dim = dim_raw as usize;
        if let Some(exp) = expected_dim {
            if dim != exp {
                return Err(LocusError::InvalidDimension {
                    expected: exp,
                    actual: dim,
                });
            }
        } else {
            expected_dim = Some(dim);
        }

        let mut raw_floats = vec![0_u8; dim * 4];
        reader.read_exact(&mut raw_floats)?;
        let vec: Vec<f32> = raw_floats
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        vectors.push(vec);
    }

    if vectors.is_empty() {
        return Err(LocusError::InvalidConfig(format!(
            "fvecs file {} contained zero vectors",
            path.display()
        )));
    }
    Ok(vectors)
}

/// Reads up to `max_rows` integer neighbor lists from a Texmex `.ivecs` file (`[k: i32 LE][ids: i32 LE * k]`).
pub fn read_ivecs(path: &Path, max_rows: Option<usize>) -> Result<Vec<Vec<i32>>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut rows = Vec::new();
    let mut k_buf = [0_u8; 4];

    loop {
        if let Some(limit) = max_rows {
            if rows.len() >= limit {
                break;
            }
        }
        match reader.read_exact(&mut k_buf) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.into()),
        }
        let k_raw = i32::from_le_bytes(k_buf);
        if k_raw <= 0 || k_raw > 65_536 {
            return Err(LocusError::Serialization(format!(
                "invalid ivecs width {k_raw} in {}",
                path.display()
            )));
        }
        let k = k_raw as usize;
        let mut raw_ints = vec![0_u8; k * 4];
        reader.read_exact(&mut raw_ints)?;
        let row: Vec<i32> = raw_ints
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        rows.push(row);
    }
    Ok(rows)
}

/// Loads real SIFT `.fvecs`/`.ivecs` from `data_dir` if present; otherwise generates deterministic
/// clustered vectors with `ChaCha8Rng`.
pub fn load_or_generate_vector_dataset(
    data_dir: Option<&Path>,
    n_vectors: usize,
    n_queries: usize,
    dim: usize,
) -> Result<VectorDataset> {
    if let Some(dir) = data_dir {
        if let Some(ds) = try_load_sift_dataset(dir, n_vectors, n_queries)? {
            return Ok(ds);
        }
    }
    Ok(generate_clustered_dataset(n_vectors, n_queries, dim))
}

fn try_load_sift_dataset(
    dir: &Path,
    max_vectors: usize,
    max_queries: usize,
) -> Result<Option<VectorDataset>> {
    let candidates = [
        (
            "sift_base.fvecs",
            "sift_query.fvecs",
            "sift_groundtruth.ivecs",
        ),
        (
            "sift1M_base.fvecs",
            "sift1M_query.fvecs",
            "sift1M_groundtruth.ivecs",
        ),
        (
            "sift1m_base.fvecs",
            "sift1m_query.fvecs",
            "sift1m_groundtruth.ivecs",
        ),
        (
            "siftsmall_base.fvecs",
            "siftsmall_query.fvecs",
            "siftsmall_groundtruth.ivecs",
        ),
    ];

    for (base_name, query_name, gt_name) in candidates {
        let base_path = dir.join(base_name);
        let query_path = dir.join(query_name);
        if base_path.exists() && query_path.exists() {
            let base_vecs = read_fvecs(&base_path, Some(max_vectors))?;
            let query_vecs = read_fvecs(&query_path, Some(max_queries))?;
            let gt_path = dir.join(gt_name);
            if gt_path.exists() {
                // Validate `.ivecs` groundtruth header when present.
                let _ = read_ivecs(&gt_path, Some(query_vecs.len()))?;
            }

            let actual_dim = base_vecs[0].len();
            for q in &query_vecs {
                if q.len() != actual_dim {
                    return Err(LocusError::InvalidDimension {
                        expected: actual_dim,
                        actual: q.len(),
                    });
                }
            }

            let n = base_vecs.len();
            let name = if n >= 1_000_000 {
                format!("sift1m_{n}x{actual_dim}")
            } else {
                format!("sift_fvecs_{n}x{actual_dim}")
            };

            let cluster_ids: Vec<usize> = base_vecs
                .iter()
                .map(|v| {
                    let mut h = 0usize;
                    for (idx, &x) in v.iter().take(6).enumerate() {
                        if x > 20.0 {
                            h |= 1 << idx;
                        }
                    }
                    h
                })
                .collect();

            let (records, thresholds) =
                attach_correlated_metadata(base_vecs, &cluster_ids, actual_dim, 0x51F7_B34C);

            return Ok(Some(VectorDataset {
                name,
                dim: actual_dim,
                metric: Metric::L2,
                records,
                queries: query_vecs,
                selectivity_thresholds: thresholds,
            }));
        }
    }

    Ok(None)
}

/// Generates deterministic unit-normalized clustered vectors with cluster-correlated metadata.
pub fn generate_clustered_dataset(n_vectors: usize, n_queries: usize, dim: usize) -> VectorDataset {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5645_5844_425F_0007);
    let num_clusters = (n_vectors / 100).clamp(16, 100);

    let centroids: Vec<Vec<f32>> = (0..num_clusters)
        .map(|_| random_unit_vec(&mut rng, dim))
        .collect();

    // Scale noise inversely with sqrt(dim) so signal-to-noise ratio remains constant across dims.
    let noise_scale = 1.15 / (dim as f32).sqrt();
    let mut raw_vectors = Vec::with_capacity(n_vectors);
    let mut cluster_ids = Vec::with_capacity(n_vectors);

    for i in 0..n_vectors {
        let cluster = i % num_clusters;
        let centroid = &centroids[cluster];
        let mut vec: Vec<f32> = centroid
            .iter()
            .map(|&c| c + rng.gen_range(-noise_scale..noise_scale))
            .collect();
        normalize_in_place(&mut vec);
        raw_vectors.push(vec);
        cluster_ids.push(cluster);
    }

    // Generate queries near base points distributed evenly across clusters.
    let query_noise_scale = 0.55 / (dim as f32).sqrt();
    let mut queries = Vec::with_capacity(n_queries);
    for q in 0..n_queries {
        let base_idx = ((q * 37) % n_vectors).min(n_vectors - 1);
        let base = &raw_vectors[base_idx];
        let mut qvec: Vec<f32> = base
            .iter()
            .map(|&x| x + rng.gen_range(-query_noise_scale..query_noise_scale))
            .collect();
        normalize_in_place(&mut qvec);
        queries.push(qvec);
    }

    let (records, thresholds) =
        attach_correlated_metadata(raw_vectors, &cluster_ids, dim, 0xF117_E401);

    VectorDataset {
        name: format!("synthetic_clustered_{n_vectors}x{dim}"),
        dim,
        metric: Metric::Cosine,
        records,
        queries,
        selectivity_thresholds: thresholds,
    }
}

/// Assigns a cluster-correlated integer `"rank"` (`0..N`) so `rank < threshold` achieves exact
/// stratified selectivities while causing naive post-filtering to collapse.
fn attach_correlated_metadata(
    vectors: Vec<Vec<f32>>,
    cluster_ids: &[usize],
    dim: usize,
    seed: u64,
) -> (Vec<PointRecord>, Vec<(f64, i64)>) {
    let n = vectors.len();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let axis = random_unit_vec(&mut rng, dim);

    let mut proj_vals: Vec<f32> = vectors.iter().map(|v| dot_f32(v, &axis)).collect();
    let mean_proj = if n > 0 {
        proj_vals.iter().sum::<f32>() / n as f32
    } else {
        0.0
    };
    let std_proj = if n > 0 {
        let var = proj_vals
            .iter()
            .map(|&p| {
                let d = p - mean_proj;
                d * d
            })
            .sum::<f32>()
            / n as f32;
        var.sqrt().max(1e-6)
    } else {
        1.0
    };

    for p in &mut proj_vals {
        *p = (*p - mean_proj) / std_proj;
    }

    // Combine cluster density skew + spatial projection + slight stochastic mixing so
    // non-matching items dominate local neighborhoods while matching items stay 2-hop reachable.
    let mut keyed: Vec<(f64, usize)> = (0..n)
        .map(|i| {
            let cluster_bias = if cluster_ids[i] % 4 == 0 { 0.0 } else { 0.45 };
            let spatial_bias = (1.0 / (1.0 + (-proj_vals[i] as f64).exp())) * 0.42;
            let jitter = rng.gen::<f64>() * 0.13;
            (cluster_bias + spatial_bias + jitter, i)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let ranked_ids: Vec<usize> = keyed.into_iter().map(|(_, i)| i).collect();

    // Pre-compute exact rank thresholds: records are assigned rank 0..N,
    // so `rank < threshold_count` matches exactly `threshold_count` items.
    let thresholds: Vec<(f64, i64)> = [0.5, 2.0, 10.0, 50.0]
        .iter()
        .map(|&pct| {
            let count = ((pct / 100.0) * n as f64).round().max(1.0) as i64;
            (pct, count.min(n as i64))
        })
        .collect();

    let records: Vec<PointRecord> = ranked_ids
        .into_iter()
        .enumerate()
        .map(|(rank, orig_idx)| {
            let vec = vectors[orig_idx].clone();
            let mut metadata = Metadata::new();
            metadata.insert("rank".to_string(), MetadataValue::Int64(rank as i64));
            metadata.insert(
                "cluster_id".to_string(),
                MetadataValue::Int64(cluster_ids[orig_idx] as i64),
            );
            PointRecord {
                id: (orig_idx as ExternalId) + 1,
                vector: vec,
                metadata,
                text: None,
            }
        })
        .collect();

    (records, thresholds)
}
