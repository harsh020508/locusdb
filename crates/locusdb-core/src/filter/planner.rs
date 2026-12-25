//! Adaptive query planner choosing between unfiltered HNSW, exact bitmap scan, or ACORN filtered HNSW.

use roaring::RoaringBitmap;

use crate::types::DEFAULT_FILTER_EXACT_THRESHOLD;

/// Execution strategy chosen by the adaptive planner based on filter selectivity.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionPlan {
    /// No filter present: standard unfiltered HNSW graph traversal.
    UnfilteredHnsw,
    /// High-selectivity filter (< threshold): bypass graph, exact SIMD scan over candidates.
    ExactBitmapScan {
        candidates: RoaringBitmap,
        selectivity: f32,
    },
    /// Low-selectivity filter (>= threshold): ACORN-1 predicate-aware 2-hop filtered HNSW.
    AcornFilteredHnsw {
        candidates: RoaringBitmap,
        selectivity: f32,
    },
}

/// Adaptive query planner with configurable selectivity threshold.
#[derive(Clone, Debug)]
pub struct AdaptivePlanner {
    /// Selectivity threshold below which exact bitmap scan is preferred (default 0.05 = 5%).
    pub selectivity_threshold: f32,
}

impl Default for AdaptivePlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptivePlanner {
    /// Creates a new planner with the default selectivity threshold (5%).
    pub fn new() -> Self {
        Self {
            selectivity_threshold: DEFAULT_FILTER_EXACT_THRESHOLD,
        }
    }

    /// Creates a planner with a custom selectivity threshold.
    pub fn with_threshold(threshold: f32) -> Self {
        Self {
            selectivity_threshold: threshold.clamp(0.0, 1.0),
        }
    }

    /// Plans execution strategy based on filter presence and selectivity.
    ///
    /// # Arguments
    /// - `candidates`: Optional filtered candidate bitmap from metadata index.
    /// - `total_live`: Total number of live (non-deleted) documents in the collection.
    /// - `top_k`: Number of results requested.
    ///
    /// # Returns
    /// - `UnfilteredHnsw` if no filter is present.
    /// - `ExactBitmapScan` if selectivity is very low (< threshold) or candidate count is tiny.
    /// - `AcornFilteredHnsw` otherwise (moderate/high selectivity, graph traversal is efficient).
    pub fn plan(
        &self,
        candidates: Option<RoaringBitmap>,
        total_live: usize,
        top_k: usize,
    ) -> ExecutionPlan {
        let Some(candidate_bitmap) = candidates else {
            return ExecutionPlan::UnfilteredHnsw;
        };

        let matching = candidate_bitmap.len() as usize;
        if matching == 0 {
            // No matches: return empty ExactBitmapScan
            return ExecutionPlan::ExactBitmapScan {
                candidates: candidate_bitmap,
                selectivity: 0.0,
            };
        }

        let selectivity = if total_live > 0 {
            (matching as f32 / total_live as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Decision rules:
        // 1. Very low selectivity (< threshold): exact scan is faster than graph traversal
        // 2. Very small candidate set (<= top_k * 4 or <= 256): exact scan dominates
        // 3. Otherwise: use ACORN filtered HNSW (in-graph predicate-aware traversal)

        let use_exact_scan = selectivity < self.selectivity_threshold
            || matching <= top_k.saturating_mul(4)
            || matching <= 256;

        if use_exact_scan {
            ExecutionPlan::ExactBitmapScan {
                candidates: candidate_bitmap,
                selectivity,
            }
        } else {
            ExecutionPlan::AcornFilteredHnsw {
                candidates: candidate_bitmap,
                selectivity,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_no_filter() {
        let planner = AdaptivePlanner::new();
        let plan = planner.plan(None, 10000, 10);
        assert_eq!(plan, ExecutionPlan::UnfilteredHnsw);
    }

    #[test]
    fn planner_empty_candidates() {
        let planner = AdaptivePlanner::new();
        let candidates = RoaringBitmap::new();
        let plan = planner.plan(Some(candidates.clone()), 10000, 10);

        match plan {
            ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                assert_eq!(selectivity, 0.0);
            }
            _ => panic!("Expected ExactBitmapScan for empty candidates"),
        }
    }

    #[test]
    fn planner_very_low_selectivity() {
        let planner = AdaptivePlanner::new();
        let mut candidates = RoaringBitmap::new();
        // 1% selectivity (100 out of 10000)
        for i in 0..100 {
            candidates.insert(i);
        }

        let plan = planner.plan(Some(candidates.clone()), 10000, 10);

        match plan {
            ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                assert!((selectivity - 0.01).abs() < 0.001);
            }
            _ => panic!("Expected ExactBitmapScan for 1% selectivity"),
        }
    }

    #[test]
    fn planner_high_selectivity() {
        let planner = AdaptivePlanner::new();
        let mut candidates = RoaringBitmap::new();
        // 20% selectivity (2000 out of 10000)
        for i in 0..2000 {
            candidates.insert(i);
        }

        let plan = planner.plan(Some(candidates.clone()), 10000, 10);

        match plan {
            ExecutionPlan::AcornFilteredHnsw { selectivity, .. } => {
                assert!((selectivity - 0.20).abs() < 0.001);
            }
            _ => panic!("Expected AcornFilteredHnsw for 20% selectivity"),
        }
    }

    #[test]
    fn planner_threshold_boundary() {
        let planner = AdaptivePlanner::with_threshold(0.05);
        let mut candidates = RoaringBitmap::new();

        // Exactly 5% selectivity (500 out of 10000)
        for i in 0..500 {
            candidates.insert(i);
        }

        let plan = planner.plan(Some(candidates.clone()), 10000, 10);

        // At exactly 5%, should use AcornFilteredHnsw (>= threshold)
        match plan {
            ExecutionPlan::AcornFilteredHnsw { selectivity, .. } => {
                assert!((selectivity - 0.05).abs() < 0.001);
            }
            _ => panic!("Expected AcornFilteredHnsw at threshold boundary"),
        }

        // Just below threshold (4.9%)
        let mut candidates_below = RoaringBitmap::new();
        for i in 0..490 {
            candidates_below.insert(i);
        }

        let plan_below = planner.plan(Some(candidates_below), 10000, 10);
        match plan_below {
            ExecutionPlan::ExactBitmapScan { .. } => {}
            _ => panic!("Expected ExactBitmapScan below threshold"),
        }
    }

    #[test]
    fn planner_small_candidate_set() {
        let planner = AdaptivePlanner::new();
        let mut candidates = RoaringBitmap::new();

        // Only 30 candidates (< top_k * 4 = 10 * 4 = 40), even with high selectivity
        for i in 0..30 {
            candidates.insert(i);
        }

        let plan = planner.plan(Some(candidates.clone()), 50, 10);

        match plan {
            ExecutionPlan::ExactBitmapScan { .. } => {}
            _ => panic!("Expected ExactBitmapScan for small candidate set"),
        }
    }

    #[test]
    fn planner_tiny_candidate_set() {
        let planner = AdaptivePlanner::new();
        let mut candidates = RoaringBitmap::new();

        // 200 candidates (< 256 threshold)
        for i in 0..200 {
            candidates.insert(i);
        }

        let plan = planner.plan(Some(candidates.clone()), 100000, 10);

        match plan {
            ExecutionPlan::ExactBitmapScan { .. } => {}
            _ => panic!("Expected ExactBitmapScan for <= 256 candidates"),
        }
    }

    #[test]
    fn planner_custom_threshold() {
        let planner = AdaptivePlanner::with_threshold(0.10); // 10% threshold
        let mut candidates = RoaringBitmap::new();

        // 8% selectivity (800 out of 10000)
        for i in 0..800 {
            candidates.insert(i);
        }

        let plan = planner.plan(Some(candidates.clone()), 10000, 10);

        // 8% < 10% threshold -> ExactBitmapScan
        match plan {
            ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                assert!((selectivity - 0.08).abs() < 0.001);
            }
            _ => panic!("Expected ExactBitmapScan with custom 10% threshold"),
        }
    }

    #[test]
    fn planner_zero_total_live() {
        let planner = AdaptivePlanner::new();
        let mut candidates = RoaringBitmap::new();
        candidates.insert(1);

        let plan = planner.plan(Some(candidates), 0, 10);

        // Should handle gracefully (selectivity = 0.0, triggers ExactBitmapScan)
        match plan {
            ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                assert_eq!(selectivity, 0.0);
            }
            _ => panic!("Expected ExactBitmapScan when total_live is 0"),
        }
    }

    #[test]
    fn planner_selectivity_ranges() {
        let planner = AdaptivePlanner::new();

        let test_cases = vec![
            (10, 10000, 0.001, true),   // 0.1% -> ExactBitmapScan
            (100, 10000, 0.01, true),   // 1% -> ExactBitmapScan
            (500, 10000, 0.05, false),  // 5% -> AcornFilteredHnsw
            (1000, 10000, 0.10, false), // 10% -> AcornFilteredHnsw
            (5000, 10000, 0.50, false), // 50% -> AcornFilteredHnsw
            (9000, 10000, 0.90, false), // 90% -> AcornFilteredHnsw
        ];

        for (matching, total, expected_selectivity, should_be_exact) in test_cases {
            let mut candidates = RoaringBitmap::new();
            for i in 0..matching {
                candidates.insert(i);
            }

            let plan = planner.plan(Some(candidates), total, 10);

            match plan {
                ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                    assert!(
                        should_be_exact,
                        "Expected ExactBitmapScan for {}%",
                        expected_selectivity * 100.0
                    );
                    assert!((selectivity - expected_selectivity).abs() < 0.001);
                }
                ExecutionPlan::AcornFilteredHnsw { selectivity, .. } => {
                    assert!(
                        !should_be_exact,
                        "Expected AcornFilteredHnsw for {}%",
                        expected_selectivity * 100.0
                    );
                    assert!((selectivity - expected_selectivity).abs() < 0.001);
                }
                _ => panic!("Unexpected plan type"),
            }
        }
    }
}
