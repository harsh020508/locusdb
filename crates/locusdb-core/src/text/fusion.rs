//! Hybrid search result fusion: Reciprocal Rank Fusion (RRF) and Weighted Linear Combination.

use crate::types::{FusionStrategy, InternalId};

/// Fuses dense vector and sparse BM25 results using the specified strategy.
///
/// # Arguments
/// - `dense`: Vector search results as `(id, distance)` where **lower is better**.
/// - `sparse`: BM25 results as `(id, score)` where **higher is better**.
/// - `strategy`: Fusion method (RRF or Linear).
/// - `top_k`: Maximum number of results to return.
///
/// # Returns
/// Fused results as `(id, score)` where **higher is better**, sorted descending.
pub fn fuse_results(
    dense: &[(InternalId, f32)],
    sparse: &[(InternalId, f32)],
    strategy: FusionStrategy,
    top_k: usize,
) -> Vec<(InternalId, f32)> {
    match strategy {
        FusionStrategy::Rrf { k } => rrf_fusion(dense, sparse, k, top_k),
        FusionStrategy::Linear { alpha } => linear_fusion(dense, sparse, alpha, top_k),
    }
}

/// Reciprocal Rank Fusion: score(d) = 1/(k + rank_vec(d)) + 1/(k + rank_bm25(d)).
///
/// Uses 1-based ranking where rank 1 is the best result. Output is higher-is-better.
fn rrf_fusion(
    dense: &[(InternalId, f32)],
    sparse: &[(InternalId, f32)],
    k: usize,
    top_k: usize,
) -> Vec<(InternalId, f32)> {
    use std::collections::HashMap;

    let mut scores: HashMap<InternalId, f32> = HashMap::new();
    let k_f32 = k as f32;

    // Accumulate RRF scores from dense results (1-based rank).
    for (rank, &(id, _dist)) in dense.iter().enumerate() {
        let rrf_score = 1.0 / (k_f32 + (rank + 1) as f32);
        *scores.entry(id).or_insert(0.0) += rrf_score;
    }

    // Accumulate RRF scores from sparse results (1-based rank).
    for (rank, &(id, _score)) in sparse.iter().enumerate() {
        let rrf_score = 1.0 / (k_f32 + (rank + 1) as f32);
        *scores.entry(id).or_insert(0.0) += rrf_score;
    }

    // Sort descending by RRF score (higher is better).
    let mut results: Vec<(InternalId, f32)> = scores.into_iter().collect();
    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    results.truncate(top_k);
    results
}

/// Weighted Linear Combination: alpha * dense_sim + (1 - alpha) * sparse_sim.
///
/// Normalizes dense distances (lower-is-better) to [0, 1] similarity (higher-is-better).
/// Normalizes sparse BM25 scores (higher-is-better) to [0, 1] similarity (higher-is-better).
/// Handles edge cases: empty lists, single result, all equal scores.
fn linear_fusion(
    dense: &[(InternalId, f32)],
    sparse: &[(InternalId, f32)],
    alpha: f32,
    top_k: usize,
) -> Vec<(InternalId, f32)> {
    use std::collections::HashMap;

    let mut scores: HashMap<InternalId, f32> = HashMap::new();

    // Normalize dense distances (lower-is-better) to similarity (higher-is-better).
    if !dense.is_empty() {
        let dense_min = dense.iter().map(|(_, d)| *d).fold(f32::INFINITY, f32::min);
        let dense_max = dense
            .iter()
            .map(|(_, d)| *d)
            .fold(f32::NEG_INFINITY, f32::max);
        let dense_range = dense_max - dense_min;

        for &(id, dist) in dense {
            let sim = if dense_range > 1e-9 {
                // Invert: best (min distance) -> 1.0, worst (max distance) -> 0.0
                1.0 - (dist - dense_min) / dense_range
            } else {
                // All distances equal: assign 1.0
                1.0
            };
            *scores.entry(id).or_insert(0.0) += alpha * sim;
        }
    }

    // Normalize sparse BM25 scores (higher-is-better) to [0, 1] similarity.
    if !sparse.is_empty() {
        let sparse_min = sparse.iter().map(|(_, s)| *s).fold(f32::INFINITY, f32::min);
        let sparse_max = sparse
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max);
        let sparse_range = sparse_max - sparse_min;

        for &(id, score) in sparse {
            let sim = if sparse_range > 1e-9 {
                // Higher BM25 score -> higher similarity
                (score - sparse_min) / sparse_range
            } else {
                // All scores equal: assign 1.0
                1.0
            };
            *scores.entry(id).or_insert(0.0) += (1.0 - alpha) * sim;
        }
    }

    // Sort descending by combined score (higher is better).
    let mut results: Vec<(InternalId, f32)> = scores.into_iter().collect();
    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    results.truncate(top_k);
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_fusion_basic() {
        let dense = vec![(1, 0.1), (2, 0.2), (3, 0.3)]; // lower distance is better
        let sparse = vec![(2, 10.0), (3, 8.0), (4, 6.0)]; // higher BM25 is better

        let results = fuse_results(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 10);

        // ID 2 appears in both, should rank highest
        assert_eq!(results[0].0, 2);
        assert!(results[0].1 > 0.0);

        // All results should have positive scores
        for (_id, score) in &results {
            assert!(*score > 0.0);
        }
    }

    #[test]
    fn rrf_fusion_no_overlap() {
        let dense = vec![(1, 0.1), (2, 0.2)];
        let sparse = vec![(3, 10.0), (4, 8.0)];

        let results = fuse_results(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 10);

        // All 4 IDs should appear
        assert_eq!(results.len(), 4);

        // Top-ranked from each should have similar scores
        let ids: Vec<InternalId> = results.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&1));
        assert!(ids.contains(&2));
        assert!(ids.contains(&3));
        assert!(ids.contains(&4));
    }

    #[test]
    fn linear_fusion_basic() {
        let dense = vec![(1, 0.1), (2, 0.5), (3, 0.9)]; // 1 is closest
        let sparse = vec![(2, 10.0), (3, 5.0), (4, 1.0)]; // 2 has highest BM25

        let results = fuse_results(&dense, &sparse, FusionStrategy::Linear { alpha: 0.5 }, 10);

        // ID 2 appears in both with good ranks, should be near top
        let ids: Vec<InternalId> = results.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&2));

        // No NaN scores
        for (_id, score) in &results {
            assert!(!score.is_nan());
            assert!(*score >= 0.0);
        }
    }

    #[test]
    fn linear_fusion_alpha_extremes() {
        let dense = vec![(1, 0.1), (2, 0.9)];
        let sparse = vec![(3, 10.0), (4, 1.0)];

        // alpha = 1.0: only dense matters
        let results = fuse_results(&dense, &sparse, FusionStrategy::Linear { alpha: 1.0 }, 10);
        assert_eq!(results[0].0, 1); // best dense result

        // alpha = 0.0: only sparse matters
        let results = fuse_results(&dense, &sparse, FusionStrategy::Linear { alpha: 0.0 }, 10);
        assert_eq!(results[0].0, 3); // best sparse result
    }

    #[test]
    fn fusion_empty_inputs() {
        let dense: Vec<(InternalId, f32)> = vec![];
        let sparse = vec![(1, 10.0), (2, 5.0)];

        let results = fuse_results(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 10);
        assert_eq!(results.len(), 2);

        let results = fuse_results(&dense, &sparse, FusionStrategy::Linear { alpha: 0.5 }, 10);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn fusion_single_result() {
        let dense = vec![(1, 0.5)];
        let sparse = vec![(1, 10.0)];

        let results = fuse_results(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1);
        assert!(!results[0].1.is_nan());
    }

    #[test]
    fn fusion_equal_scores() {
        // All dense distances equal
        let dense = vec![(1, 0.5), (2, 0.5), (3, 0.5)];
        let sparse = vec![(1, 10.0), (2, 10.0)];

        let results = fuse_results(&dense, &sparse, FusionStrategy::Linear { alpha: 0.5 }, 10);

        // Should handle gracefully without NaN
        for (_id, score) in &results {
            assert!(!score.is_nan());
        }
    }

    #[test]
    fn fusion_top_k_truncation() {
        let dense = vec![(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4), (5, 0.5)];
        let sparse = vec![(6, 10.0), (7, 9.0), (8, 8.0)];

        let results = fuse_results(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 3);
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn rrf_ranking_order() {
        // Test that RRF properly combines rankings
        let dense = vec![(1, 0.1), (2, 0.2)]; // 1 ranks #1, 2 ranks #2
        let sparse = vec![(2, 10.0), (1, 9.0)]; // 2 ranks #1, 1 ranks #2

        let results = fuse_results(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 10);

        // Both should have equal RRF scores since they appear at symmetrically reversed ranks
        assert_eq!(results[0].1, results[1].1);
    }
}
