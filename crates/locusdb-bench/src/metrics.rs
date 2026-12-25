//! Evaluation metrics for ANN recall, hybrid ranking quality (nDCG@k), and latency percentiles.

use std::collections::{HashMap, HashSet};

use locusdb_core::ExternalId;

/// Aggregated latency and throughput summary for a query workload.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(dead_code)]
pub struct LatencyStats {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub mean_ms: f64,
    pub qps: f64,
}

/// Computes an interpolated percentile `p` in `[0.0, 100.0]` over a slice already sorted ascending.
#[allow(dead_code)]
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Sorts `latencies_ms` in place and computes `p50`, `p95`, `p99`, `mean`, and `qps`.
#[allow(dead_code)]
pub fn compute_latency_stats(latencies_ms: &mut [f64], total_wall_secs: f64) -> LatencyStats {
    if latencies_ms.is_empty() {
        return LatencyStats::default();
    }
    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = latencies_ms.iter().sum();
    let count = latencies_ms.len() as f64;
    let qps = if total_wall_secs > 0.0 {
        count / total_wall_secs
    } else {
        0.0
    };
    LatencyStats {
        p50_ms: percentile_sorted(latencies_ms, 50.0),
        p95_ms: percentile_sorted(latencies_ms, 95.0),
        p99_ms: percentile_sorted(latencies_ms, 99.0),
        mean_ms: sum / count,
        qps,
    }
}

/// Computes `Recall@k = |approx[:k] ∩ truth[:k]| / min(k, truth.len())`.
///
/// Deduplicates predicted IDs before intersection so repeated IDs cannot inflate recall.
pub fn recall_at_k(truth: &[ExternalId], approx: &[ExternalId], k: usize) -> f64 {
    if k == 0 || truth.is_empty() {
        return 0.0;
    }
    let gold: HashSet<ExternalId> = truth.iter().take(k).copied().collect();
    if gold.is_empty() {
        return 0.0;
    }
    let mut seen = HashSet::with_capacity(k);
    let mut hits = 0usize;
    for &id in approx.iter().take(k) {
        if seen.insert(id) && gold.contains(&id) {
            hits += 1;
        }
    }
    hits as f64 / gold.len() as f64
}

/// Computes `nDCG@k` against graded relevance judgments `qrels`.
///
/// Uses standard exponential gain `2^rel - 1` and `log2(rank + 1)` discount (1-indexed rank).
/// Deduplicates repeated result IDs so duplicates cannot double-count DCG.
pub fn ndcg_at_k(results: &[ExternalId], qrels: &HashMap<ExternalId, f64>, k: usize) -> f64 {
    if k == 0 || qrels.is_empty() {
        return 0.0;
    }

    let mut dcg = 0.0_f64;
    let mut seen = HashSet::with_capacity(k);
    for (idx, &doc_id) in results.iter().take(k).enumerate() {
        if !seen.insert(doc_id) {
            continue;
        }
        if let Some(&rel) = qrels.get(&doc_id) {
            if rel > 0.0 {
                let gain = 2.0_f64.powf(rel) - 1.0;
                let discount = ((idx + 2) as f64).log2();
                dcg += gain / discount;
            }
        }
    }

    let mut ideal_rels: Vec<f64> = qrels.values().copied().filter(|&r| r > 0.0).collect();
    if ideal_rels.is_empty() {
        return 0.0;
    }
    ideal_rels.sort_by(|a, b| b.total_cmp(a));
    let mut idcg = 0.0_f64;
    for (idx, &rel) in ideal_rels.iter().take(k).enumerate() {
        let gain = 2.0_f64.powf(rel) - 1.0;
        let discount = ((idx + 2) as f64).log2();
        idcg += gain / discount;
    }

    if idcg <= 0.0 {
        0.0
    } else {
        (dcg / idcg).clamp(0.0, 1.0)
    }
}

/// Computes the arithmetic mean of a slice of `f64` values (`0.0` if empty).
#[allow(dead_code)]
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_exact_and_partial() {
        let truth = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let approx_full = vec![10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
        assert!((recall_at_k(&truth, &approx_full, 10) - 1.0).abs() < 1e-12);

        let approx_half = vec![1, 2, 3, 4, 5, 99, 98, 97, 96, 95];
        assert!((recall_at_k(&truth, &approx_half, 10) - 0.5).abs() < 1e-12);

        // Duplicates should not inflate recall.
        let approx_dup = vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 2];
        assert!((recall_at_k(&truth, &approx_dup, 10) - 0.2).abs() < 1e-12);
    }

    #[test]
    fn ndcg_perfect_and_partial() {
        let mut qrels = HashMap::new();
        qrels.insert(10, 2.0);
        qrels.insert(20, 1.0);
        qrels.insert(30, 1.0);

        let ideal = vec![10, 20, 30];
        assert!((ndcg_at_k(&ideal, &qrels, 10) - 1.0).abs() < 1e-12);

        let miss_top = vec![99, 10, 20, 30];
        let score = ndcg_at_k(&miss_top, &qrels, 10);
        assert!(score > 0.0 && score < 1.0);
    }

    #[test]
    fn percentiles_interpolated() {
        let mut vals = vec![10.0, 2.0, 8.0, 4.0, 6.0];
        let stats = compute_latency_stats(&mut vals, 1.0);
        assert!((stats.p50_ms - 6.0).abs() < 1e-12);
        assert!((stats.p99_ms - 9.92).abs() < 1e-9);
        assert!((stats.qps - 5.0).abs() < 1e-12);
    }
}
