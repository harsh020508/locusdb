//! Portable scalar fallback distance kernels.
//!
//! All distance functions follow the LocusDB lower-is-better convention:
//! - [`Metric::Cosine`]: `1.0 - dot(a, b) / (||a|| * ||b||)` (`1.0` if either vector has zero norm)
//! - [`Metric::Dot`]: `-dot(a, b)`
//! - [`Metric::L2`]: squared Euclidean distance `sum((a_i - b_i)^2)`

use crate::traits::DistanceKernel;
use crate::types::Metric;

/// Computes the raw dot product of two equal-length `f32` slices.
#[inline]
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let chunks = n / 4;
    let mut sum0 = 0.0_f32;
    let mut sum1 = 0.0_f32;
    let mut sum2 = 0.0_f32;
    let mut sum3 = 0.0_f32;

    for i in 0..chunks {
        let base = i * 4;
        sum0 += a[base] * b[base];
        sum1 += a[base + 1] * b[base + 1];
        sum2 += a[base + 2] * b[base + 2];
        sum3 += a[base + 3] * b[base + 3];
    }

    let mut total = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..n {
        total += a[i] * b[i];
    }
    total
}

/// Computes the squared Euclidean (L2) distance between two equal-length `f32` slices.
#[inline]
pub fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let chunks = n / 4;
    let mut sum0 = 0.0_f32;
    let mut sum1 = 0.0_f32;
    let mut sum2 = 0.0_f32;
    let mut sum3 = 0.0_f32;

    for i in 0..chunks {
        let base = i * 4;
        let d0 = a[base] - b[base];
        let d1 = a[base + 1] - b[base + 1];
        let d2 = a[base + 2] - b[base + 2];
        let d3 = a[base + 3] - b[base + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }

    let mut total = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..n {
        let d = a[i] - b[i];
        total += d * d;
    }
    total
}

/// Computes cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)` in a single pass.
///
/// Returns `1.0` if either vector has zero L2 norm.
#[inline]
pub fn cosine_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;

    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom == 0.0 {
        1.0
    } else {
        1.0 - (dot / denom)
    }
}

/// Computes cosine distance `1.0 - dot(a, b)` assuming both vectors are L2-normalized.
#[inline]
pub fn cosine_distance_normalized_scalar(a: &[f32], b: &[f32]) -> f32 {
    1.0 - dot_scalar(a, b)
}

/// Computes the Euclidean (L2) norm `sqrt(sum(v_i^2))` of a vector.
#[inline]
pub fn l2_norm_scalar(v: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for &x in v {
        sum += x * x;
    }
    sum.sqrt()
}

/// Normalizes `v` to unit L2 length in place. Leaves zero-norm vectors unchanged.
#[inline]
pub fn normalize_in_place_scalar(v: &mut [f32]) {
    let norm = l2_norm_scalar(v);
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Computes the exact dot product of two equal-length `u8` SQ8 code slices.
#[inline]
pub fn dot_sq8_u8_scalar(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "SQ8 vector lengths must match");
    let mut acc = 0_u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += u32::from(x) * u32::from(y);
    }
    acc
}

/// Computes the exact squared L2 distance between two equal-length `u8` SQ8 code slices.
#[inline]
pub fn l2_squared_sq8_u8_scalar(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "SQ8 vector lengths must match");
    let mut acc = 0_u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = i32::from(x) - i32::from(y);
        acc += (d * d) as u32;
    }
    acc
}

/// Computes the Hamming distance between two equal-length 1-bit packed `u64` slices.
#[inline]
pub fn hamming_distance_bq_scalar(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len(), "binary vector lengths must match");
    let mut total = 0_u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        total += (x ^ y).count_ones();
    }
    total
}

/// Portable scalar implementation of [`DistanceKernel`].
#[derive(Copy, Clone, Debug)]
pub struct ScalarKernel {
    metric: Metric,
}

impl ScalarKernel {
    /// Creates a new scalar distance kernel for the given metric.
    #[inline]
    pub const fn new(metric: Metric) -> Self {
        Self { metric }
    }
}

impl DistanceKernel for ScalarKernel {
    #[inline]
    fn name(&self) -> &'static str {
        "scalar"
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            Metric::Cosine => cosine_distance_scalar(a, b),
            Metric::Dot => -dot_scalar(a, b),
            Metric::L2 => l2_squared_scalar(a, b),
        }
    }

    #[inline]
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        dot_scalar(a, b)
    }

    #[inline]
    fn l2_squared(&self, a: &[f32], b: &[f32]) -> f32 {
        l2_squared_scalar(a, b)
    }
}
