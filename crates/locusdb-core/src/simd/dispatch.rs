//! Runtime CPU feature dispatch for SIMD distance kernels.
//!
//! Resolves the fastest available backend once (`avx2_fma`, `neon`, or `scalar`)
//! and exposes both standalone helper functions and [`SimdDistanceKernel`].

use std::sync::OnceLock;

use crate::error::Result;
use crate::traits::DistanceKernel;
use crate::types::Metric;

use super::scalar;

/// Resolved SIMD execution backend.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SimdBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl SimdBackend {
    const fn as_str(self) -> &'static str {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => "avx2_fma",
            #[cfg(target_arch = "aarch64")]
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

#[inline]
fn detect_backend() -> SimdBackend {
    static BACKEND: OnceLock<SimdBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return SimdBackend::Avx2Fma;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            return SimdBackend::Neon;
        }
        #[allow(unreachable_code)]
        SimdBackend::Scalar
    })
}

/// Returns the canonical name of the active runtime-dispatched SIMD backend
/// (`"avx2_fma"`, `"neon"`, or `"scalar"`).
#[inline]
pub fn active_simd_backend() -> &'static str {
    detect_backend().as_str()
}

/// Computes the raw dot product of two equal-length `f32` slices using the best available backend.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    match detect_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified both `avx2` and `fma` CPU features.
            unsafe { super::avx2::dot_avx2(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { super::neon::dot_neon(a, b) }
        }
        SimdBackend::Scalar => scalar::dot_scalar(a, b),
    }
}

/// Computes the squared Euclidean (L2) distance between two equal-length `f32` slices
/// using the best available backend.
#[inline]
pub fn l2_squared_f32(a: &[f32], b: &[f32]) -> f32 {
    match detect_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified both `avx2` and `fma` CPU features.
            unsafe { super::avx2::l2_squared_avx2(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { super::neon::l2_squared_neon(a, b) }
        }
        SimdBackend::Scalar => scalar::l2_squared_scalar(a, b),
    }
}

/// Computes cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)` using the best available backend.
///
/// Returns `1.0` if either vector has zero norm.
#[inline]
pub fn cosine_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    match detect_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified both `avx2` and `fma` CPU features.
            unsafe { super::avx2::cosine_distance_avx2(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { super::neon::cosine_distance_neon(a, b) }
        }
        SimdBackend::Scalar => scalar::cosine_distance_scalar(a, b),
    }
}

/// Computes cosine distance `1.0 - dot(a, b)` assuming both vectors are L2-normalized.
#[inline]
pub fn cosine_distance_normalized_f32(a: &[f32], b: &[f32]) -> f32 {
    1.0 - dot_f32(a, b)
}

/// Computes the Euclidean (L2) norm of `v` using the best available backend.
#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    match detect_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified both `avx2` and `fma` CPU features.
            unsafe { super::avx2::l2_norm_avx2(v) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { super::neon::l2_norm_neon(v) }
        }
        SimdBackend::Scalar => scalar::l2_norm_scalar(v),
    }
}

/// Normalizes `v` to unit L2 length in place. Leaves zero-norm vectors unchanged.
#[inline]
pub fn normalize_in_place(v: &mut [f32]) {
    let norm = l2_norm(v);
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Computes the exact dot product of two equal-length `u8` SQ8 code slices.
#[inline]
pub fn dot_sq8_u8(a: &[u8], b: &[u8]) -> u32 {
    match detect_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified `avx2` (and `fma`).
            unsafe { super::avx2::dot_sq8_u8_avx2(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { super::neon::dot_sq8_u8_neon(a, b) }
        }
        SimdBackend::Scalar => scalar::dot_sq8_u8_scalar(a, b),
    }
}

/// Computes the exact squared L2 distance between two equal-length `u8` SQ8 code slices.
#[inline]
pub fn l2_squared_sq8_u8(a: &[u8], b: &[u8]) -> u32 {
    match detect_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified `avx2` (and `fma`).
            unsafe { super::avx2::l2_squared_sq8_u8_avx2(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { super::neon::l2_squared_sq8_u8_neon(a, b) }
        }
        SimdBackend::Scalar => scalar::l2_squared_sq8_u8_scalar(a, b),
    }
}

/// Computes the Hamming distance between two equal-length 1-bit packed `u64` slices
/// using XOR + `count_ones()` (hardware `POPCNT` when enabled).
#[inline]
pub fn hamming_distance_bq(a: &[u64], b: &[u64]) -> u32 {
    scalar::hamming_distance_bq_scalar(a, b)
}

/// Runtime-dispatched [`DistanceKernel`] implementation.
///
/// Resolves the CPU backend once at construction time to avoid per-call feature checks.
#[derive(Copy, Clone, Debug)]
pub struct SimdDistanceKernel {
    metric: Metric,
    backend: SimdBackend,
}

impl SimdDistanceKernel {
    /// Creates a runtime-dispatched distance kernel for the given metric.
    #[inline]
    pub fn new(metric: Metric) -> Self {
        Self {
            metric,
            backend: detect_backend(),
        }
    }

    /// Creates a kernel explicitly pinned to the portable scalar fallback.
    #[inline]
    pub const fn scalar(metric: Metric) -> Self {
        Self {
            metric,
            backend: SimdBackend::Scalar,
        }
    }

    /// Returns the name of the active backend for this kernel instance.
    #[inline]
    pub const fn backend_name(&self) -> &'static str {
        self.backend.as_str()
    }
}

impl DistanceKernel for SimdDistanceKernel {
    #[inline]
    fn name(&self) -> &'static str {
        self.backend.as_str()
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match (self.backend, self.metric) {
            #[cfg(target_arch = "x86_64")]
            (SimdBackend::Avx2Fma, Metric::Cosine) => unsafe {
                super::avx2::cosine_distance_avx2(a, b)
            },
            #[cfg(target_arch = "x86_64")]
            (SimdBackend::Avx2Fma, Metric::Dot) => unsafe { -super::avx2::dot_avx2(a, b) },
            #[cfg(target_arch = "x86_64")]
            (SimdBackend::Avx2Fma, Metric::L2) => unsafe { super::avx2::l2_squared_avx2(a, b) },

            #[cfg(target_arch = "aarch64")]
            (SimdBackend::Neon, Metric::Cosine) => unsafe {
                super::neon::cosine_distance_neon(a, b)
            },
            #[cfg(target_arch = "aarch64")]
            (SimdBackend::Neon, Metric::Dot) => unsafe { -super::neon::dot_neon(a, b) },
            #[cfg(target_arch = "aarch64")]
            (SimdBackend::Neon, Metric::L2) => unsafe { super::neon::l2_squared_neon(a, b) },

            (SimdBackend::Scalar, Metric::Cosine) => scalar::cosine_distance_scalar(a, b),
            (SimdBackend::Scalar, Metric::Dot) => -scalar::dot_scalar(a, b),
            (SimdBackend::Scalar, Metric::L2) => scalar::l2_squared_scalar(a, b),
        }
    }

    #[inline]
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2Fma => unsafe { super::avx2::dot_avx2(a, b) },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe { super::neon::dot_neon(a, b) },
            SimdBackend::Scalar => scalar::dot_scalar(a, b),
        }
    }

    #[inline]
    fn l2_squared(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2Fma => unsafe { super::avx2::l2_squared_avx2(a, b) },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe { super::neon::l2_squared_neon(a, b) },
            SimdBackend::Scalar => scalar::l2_squared_scalar(a, b),
        }
    }
}

/// Constructs a boxed runtime-dispatched [`DistanceKernel`] for `metric`.
pub fn select_kernel(metric: Metric) -> Result<Box<dyn DistanceKernel>> {
    Ok(Box::new(SimdDistanceKernel::new(metric)))
}
