//! 3-regime cost-based adaptive query planner.
//!
//! Selectivity-driven regime selection:
//! - `< exact_scan_threshold` (default `0.05`): exact SIMD scan over the matching
//!   `RoaringBitmap` (Recall = 1.0).
//! - `[exact_scan_threshold, postfilter_threshold)` (default `0.05..0.35`):
//!   ACORN-1 predicate-aware 2-hop filtered HNSW traversal.
//! - `>= postfilter_threshold` (default `0.35`): fast unfiltered HNSW traversal
//!   with selectivity-scaled oversampling + O(1) RoaringBitmap post-filtering.

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::types::{QuantizationMode, DEFAULT_FILTER_EXACT_THRESHOLD};

/// Default selectivity at/above which oversampled HNSW post-filtering replaces ACORN-1.
pub const DEFAULT_POSTFILTER_THRESHOLD: f32 = 0.35;

/// Upper bound on the effective `ef_search` of the oversampled post-filter regime.
pub const MAX_POSTFILTER_EF: usize = 512;

/// Default HNSW `ef_search` used when [`AdaptivePlanner::plan`] is called without
/// an explicit per-query `ef`.
const DEFAULT_BASE_EF: usize = 64;

/// Execution strategy chosen by the adaptive planner based on filter selectivity.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionPlan {
    /// No filter present: standard unfiltered HNSW graph traversal.
    UnfilteredHnsw,
    /// High-selectivity filter (< exact threshold): bypass graph, exact SIMD scan over candidates.
    ExactBitmapScan {
        candidates: RoaringBitmap,
        selectivity: f32,
    },
    /// Medium-selectivity filter: ACORN-1 predicate-aware 2-hop filtered HNSW.
    AcornFilteredHnsw {
        candidates: RoaringBitmap,
        selectivity: f32,
    },
    /// Low-selectivity filter (>= postfilter threshold): fast unfiltered HNSW with
    /// selectivity-scaled candidate budget followed by O(1) bitmap post-filtering.
    OversampledHnswPostFilter {
        candidates: RoaringBitmap,
        selectivity: f32,
        oversample_k: usize,
        ef_search: usize,
    },
}

impl ExecutionPlan {
    /// Canonical planner name reported by `explain_search` and observability APIs.
    pub const fn plan_name(&self) -> &'static str {
        match self {
            Self::UnfilteredHnsw => "unfiltered_hnsw",
            Self::ExactBitmapScan { .. } => "exact_bitmap_scan",
            Self::AcornFilteredHnsw { .. } => "acorn_1",
            Self::OversampledHnswPostFilter { .. } => "hnsw_oversampled_postfilter",
        }
    }

    /// Returns the filter selectivity associated with this plan (`1.0` for unfiltered).
    pub const fn selectivity(&self) -> f32 {
        match self {
            Self::UnfilteredHnsw => 1.0,
            Self::ExactBitmapScan { selectivity, .. }
            | Self::AcornFilteredHnsw { selectivity, .. }
            | Self::OversampledHnswPostFilter { selectivity, .. } => *selectivity,
        }
    }
}

/// Serializable explanation of the plan chosen for a `SearchRequest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanExplanation {
    /// Primary plan name: `"unfiltered_hnsw"`, `"exact_bitmap_scan"`, `"acorn_1"`,
    /// `"hnsw_oversampled_postfilter"`, `"bm25_only"`, or `"hybrid"`.
    pub plan: String,
    /// Dense-vector sub-plan name (present for vector and hybrid requests).
    pub dense_plan: Option<String>,
    /// Fraction of live points passing the metadata filter (`0.0..=1.0`).
    pub selectivity: f64,
    /// Number of live points passing the metadata filter.
    pub matched_count: usize,
    /// Total number of live points in the collection.
    pub total_live: usize,
    /// Effective `ef_search` used by the selected dense plan.
    pub ef_search: usize,
    /// Configured quantization mode.
    pub quantization: QuantizationMode,
}

/// Computes `(oversample_k, scaled_ef)` for the oversampled post-filter regime.
///
/// The candidate budget scales inversely with selectivity so that enough filtered
/// neighbors survive the bitmap check, while `scaled_ef` is capped at
/// [`MAX_POSTFILTER_EF`] to bound tail latency.
pub fn oversampling_budget(
    selectivity: f32,
    top_k: usize,
    base_ef: usize,
    total_live: usize,
) -> (usize, usize) {
    let s = (selectivity as f64).clamp(f64::MIN_POSITIVE, 1.0);
    let base_ef = base_ef.max(1);

    let oversample_k = ((top_k as f64 / s).ceil() as usize)
        .saturating_mul(3)
        .max(top_k.saturating_mul(4))
        .min(total_live);

    let scaled_ef = ((base_ef as f64 / s).ceil() as usize)
        .max(oversample_k)
        .max(base_ef.saturating_mul(2))
        .min(MAX_POSTFILTER_EF)
        .max(base_ef);

    (oversample_k, scaled_ef)
}

/// 3-regime cost-based adaptive query planner with configurable selectivity cutoffs.
#[derive(Clone, Debug)]
pub struct AdaptivePlanner {
    /// Selectivity cutoff below which exact bitmap scan is preferred (default `0.05`).
    pub selectivity_threshold: f32,
    /// Selectivity cutoff at/above which oversampled HNSW post-filtering is preferred
    /// over ACORN-1 (default `0.35`).
    pub postfilter_threshold: f32,
}

impl Default for AdaptivePlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptivePlanner {
    /// Creates a planner with the default thresholds (`0.05` exact, `0.35` post-filter).
    pub fn new() -> Self {
        Self::with_thresholds(DEFAULT_FILTER_EXACT_THRESHOLD, DEFAULT_POSTFILTER_THRESHOLD)
    }

    /// Creates a planner with a custom exact-scan threshold; the post-filter cutoff
    /// defaults to at least [`DEFAULT_POSTFILTER_THRESHOLD`].
    pub fn with_threshold(threshold: f32) -> Self {
        let exact = threshold.clamp(0.0, 1.0);
        Self::with_thresholds(exact, exact.max(DEFAULT_POSTFILTER_THRESHOLD))
    }

    /// Creates a planner with explicit exact-scan and post-filter cutoffs.
    pub fn with_thresholds(exact_scan_threshold: f32, postfilter_threshold: f32) -> Self {
        let exact_scan_threshold = exact_scan_threshold.clamp(0.0, 1.0);
        let postfilter_threshold = postfilter_threshold.clamp(exact_scan_threshold, 1.0);
        Self {
            selectivity_threshold: exact_scan_threshold,
            postfilter_threshold,
        }
    }

    /// Plans execution strategy using the default base `ef_search` (64).
    pub fn plan(
        &self,
        candidates: Option<RoaringBitmap>,
        total_live: usize,
        top_k: usize,
    ) -> ExecutionPlan {
        self.plan_with_ef(candidates, total_live, top_k, DEFAULT_BASE_EF)
    }

    /// Plans execution strategy with an explicit base `ef_search`.
    ///
    /// # Arguments
    /// - `candidates`: Optional filtered candidate bitmap from metadata index.
    /// - `total_live`: Total number of live (non-deleted) documents in the collection.
    /// - `top_k`: Number of results requested.
    /// - `base_ef`: Configured or per-query `ef_search` before selectivity scaling.
    ///
    /// # Returns
    /// - `UnfilteredHnsw` if no filter is present.
    /// - `ExactBitmapScan` if selectivity is very low or the candidate set is tiny.
    /// - `AcornFilteredHnsw` for moderate selectivity (`0.05..0.35` by default).
    /// - `OversampledHnswPostFilter` for high selectivity (`>= 0.35` by default).
    pub fn plan_with_ef(
        &self,
        candidates: Option<RoaringBitmap>,
        total_live: usize,
        top_k: usize,
        base_ef: usize,
    ) -> ExecutionPlan {
        let Some(candidate_bitmap) = candidates else {
            return ExecutionPlan::UnfilteredHnsw;
        };

        let matching = candidate_bitmap.len() as usize;
        if matching == 0 {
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

        // Regime 1: exact SIMD scan for very selective filters, plus tiny-candidate
        // dominance heuristic in the low/medium regimes.
        let tiny_candidate_set = matching <= top_k.saturating_mul(4) || matching <= 256;
        if selectivity < self.selectivity_threshold
            || (selectivity < self.postfilter_threshold && tiny_candidate_set)
        {
            return ExecutionPlan::ExactBitmapScan {
                candidates: candidate_bitmap,
                selectivity,
            };
        }

        // Regime 3: high selectivity -> fast unfiltered HNSW + bitmap post-filter.
        if selectivity >= self.postfilter_threshold {
            let (oversample_k, ef_search) =
                oversampling_budget(selectivity, top_k, base_ef, total_live);
            return ExecutionPlan::OversampledHnswPostFilter {
                candidates: candidate_bitmap,
                selectivity,
                oversample_k,
                ef_search,
            };
        }

        // Regime 2: medium selectivity -> ACORN-1 predicate-aware graph traversal.
        ExecutionPlan::AcornFilteredHnsw {
            candidates: candidate_bitmap,
            selectivity,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmap_of(range: std::ops::Range<u32>) -> RoaringBitmap {
        range.collect()
    }

    #[test]
    fn planner_no_filter() {
        let planner = AdaptivePlanner::new();
        let plan = planner.plan(None, 10000, 10);
        assert_eq!(plan, ExecutionPlan::UnfilteredHnsw);
        assert_eq!(plan.plan_name(), "unfiltered_hnsw");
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
        let plan = planner.plan(Some(bitmap_of(0..100)), 10000, 10);

        match plan {
            ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                assert!((selectivity - 0.01).abs() < 0.001);
            }
            _ => panic!("Expected ExactBitmapScan for 1% selectivity"),
        }
    }

    #[test]
    fn planner_medium_selectivity() {
        let planner = AdaptivePlanner::new();
        let plan = planner.plan(Some(bitmap_of(0..2000)), 10000, 10);

        match plan {
            ExecutionPlan::AcornFilteredHnsw { selectivity, .. } => {
                assert!((selectivity - 0.20).abs() < 0.001);
            }
            _ => panic!("Expected AcornFilteredHnsw for 20% selectivity"),
        }
    }

    #[test]
    fn planner_threshold_boundary() {
        let planner = AdaptivePlanner::with_thresholds(0.05, 0.35);

        // Exactly 5% -> AcornFilteredHnsw (>= exact threshold)
        let plan = planner.plan(Some(bitmap_of(0..500)), 10000, 10);
        match plan {
            ExecutionPlan::AcornFilteredHnsw { selectivity, .. } => {
                assert!((selectivity - 0.05).abs() < 0.001);
            }
            _ => panic!("Expected AcornFilteredHnsw at exact threshold boundary"),
        }

        // Just below 5% -> ExactBitmapScan
        let plan_below = planner.plan(Some(bitmap_of(0..490)), 10000, 10);
        assert_eq!(plan_below.plan_name(), "exact_bitmap_scan");

        // Exactly 35% -> OversampledHnswPostFilter (>= postfilter threshold)
        let plan_post = planner.plan(Some(bitmap_of(0..3500)), 10000, 10);
        match plan_post {
            ExecutionPlan::OversampledHnswPostFilter {
                selectivity,
                oversample_k,
                ef_search,
                ..
            } => {
                assert!((selectivity - 0.35).abs() < 0.001);
                assert!(oversample_k >= 40);
                assert!(ef_search >= 128);
                assert!(ef_search <= MAX_POSTFILTER_EF);
            }
            _ => panic!("Expected OversampledHnswPostFilter at postfilter threshold"),
        }

        // Just below 35% -> AcornFilteredHnsw
        let plan_below_post = planner.plan(Some(bitmap_of(0..3400)), 10000, 10);
        assert_eq!(plan_below_post.plan_name(), "acorn_1");
    }

    #[test]
    fn planner_small_candidate_set() {
        let planner = AdaptivePlanner::with_thresholds(0.05, 0.90);
        let plan = planner.plan(Some(bitmap_of(0..30)), 50, 10);
        assert_eq!(plan.plan_name(), "exact_bitmap_scan");
    }

    #[test]
    fn planner_tiny_candidate_set() {
        let planner = AdaptivePlanner::new();
        let plan = planner.plan(Some(bitmap_of(0..200)), 100000, 10);
        assert_eq!(plan.plan_name(), "exact_bitmap_scan");
    }

    #[test]
    fn planner_custom_threshold() {
        let planner = AdaptivePlanner::with_threshold(0.10);
        let plan = planner.plan(Some(bitmap_of(0..800)), 10000, 10);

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
        match plan {
            ExecutionPlan::ExactBitmapScan { selectivity, .. } => {
                assert_eq!(selectivity, 0.0);
            }
            _ => panic!("Expected ExactBitmapScan when total_live is 0"),
        }
    }

    #[test]
    fn planner_three_regimes() {
        let planner = AdaptivePlanner::new();

        let test_cases = vec![
            (10, 10000, 0.001, "exact_bitmap_scan"),
            (100, 10000, 0.01, "exact_bitmap_scan"),
            (500, 10000, 0.05, "acorn_1"),
            (1000, 10000, 0.10, "acorn_1"),
            (3400, 10000, 0.34, "acorn_1"),
            (3500, 10000, 0.35, "hnsw_oversampled_postfilter"),
            (5000, 10000, 0.50, "hnsw_oversampled_postfilter"),
            (9000, 10000, 0.90, "hnsw_oversampled_postfilter"),
        ];

        for (matching, total, expected_selectivity, expected_plan) in test_cases {
            let plan = planner.plan(Some(bitmap_of(0..matching)), total, 10);
            assert_eq!(plan.plan_name(), expected_plan);
            assert!((plan.selectivity() - expected_selectivity).abs() < 0.001);
        }
    }

    #[test]
    fn oversampling_budget_scales_with_selectivity() {
        let (k_50, ef_50) = oversampling_budget(0.50, 10, 64, 10000);
        assert_eq!(k_50, 60); // ceil(10 / 0.5) * 3
        assert_eq!(ef_50, 128); // ceil(64 / 0.5)

        let (k_35, ef_35) = oversampling_budget(0.35, 10, 64, 10000);
        assert_eq!(k_35, 87); // ceil(10 / 0.35) * 3
        assert_eq!(ef_35, 183); // ceil(64 / 0.35)

        // Caps respected for tiny selectivity and large base ef.
        let (k_capped, ef_capped) = oversampling_budget(0.35, 10, 1024, 100);
        assert_eq!(k_capped, 87);
        assert_eq!(ef_capped, MAX_POSTFILTER_EF.max(1024));

        let (k_live_capped, _) = oversampling_budget(0.50, 100, 64, 50);
        assert_eq!(k_live_capped, 50);
    }

    #[test]
    fn plan_explanation_serde_roundtrip() {
        let explanation = PlanExplanation {
            plan: "hnsw_oversampled_postfilter".to_string(),
            dense_plan: Some("hnsw_oversampled_postfilter".to_string()),
            selectivity: 0.5,
            matched_count: 500,
            total_live: 1000,
            ef_search: 128,
            quantization: QuantizationMode::Fp32,
        };
        let json = serde_json::to_string(&explanation).unwrap();
        let decoded: PlanExplanation = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.plan, explanation.plan);
        assert_eq!(decoded.dense_plan, explanation.dense_plan);
        assert_eq!(decoded.selectivity, 0.5);
        assert_eq!(decoded.quantization, QuantizationMode::Fp32);
    }
}
