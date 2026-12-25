//! x86_64 AVX2 + FMA hardware-accelerated distance kernels.
//!
//! All `f32` kernels process 8 lanes per YMM register with 4x loop unrolling
//! (32 floats per iteration) where register pressure permits, and handle
//! arbitrary dimensions cleanly via 8-wide and scalar tail loops.
//!
//! Callers must verify `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
//! before invoking any function in this module.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256, _mm256_add_epi32, _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtepu8_epi16,
    _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_loadu_ps,
    _mm256_madd_epi16, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sub_epi16, _mm256_sub_ps,
    _mm_add_epi32, _mm_add_ps, _mm_add_ss, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_loadu_si128,
    _mm_movehl_ps, _mm_shuffle_epi32, _mm_shuffle_ps, _mm_srli_si128,
};

/// Horizontally sums all 8 `f32` lanes of a 256-bit YMM register.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let low = _mm256_castps256_ps128(v);
    let high = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(low, high);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps(sum64, sum64, 0x1);
    let sum32 = _mm_add_ss(sum64, hi32);
    _mm_cvtss_f32(sum32)
}

/// Horizontally sums all 8 `i32` lanes of a 256-bit YMM register into a `u64`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> u32 {
    let low = _mm256_castsi256_si128_wrapper(v);
    let high = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi32(low, high);
    let hi64 = _mm_srli_si128(sum128, 8);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x1);
    let sum32 = _mm_add_epi32(sum64, hi32);
    _mm_cvtsi128_si32(sum32) as u32
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn _mm256_castsi256_si128_wrapper(
    v: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m128i {
    std::arch::x86_64::_mm256_castsi256_si128(v)
}

/// Computes the raw dot product of two equal-length `f32` slices using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    // 4x unrolled main loop: 32 floats per iteration.
    while i + 32 <= n {
        let a0 = _mm256_loadu_ps(pa.add(i));
        let b0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);

        let a1 = _mm256_loadu_ps(pa.add(i + 8));
        let b1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);

        let a2 = _mm256_loadu_ps(pa.add(i + 16));
        let b2 = _mm256_loadu_ps(pb.add(i + 16));
        acc2 = _mm256_fmadd_ps(a2, b2, acc2);

        let a3 = _mm256_loadu_ps(pa.add(i + 24));
        let b3 = _mm256_loadu_ps(pb.add(i + 24));
        acc3 = _mm256_fmadd_ps(a3, b3, acc3);

        i += 32;
    }

    // 8-float remainder chunks.
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(pa.add(i));
        let b0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }

    let sum_vec = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut total = hsum256_ps(sum_vec);

    // Scalar tail.
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }

    total
}

/// Computes the squared Euclidean (L2) distance between two equal-length `f32` slices
/// using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn l2_squared_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    // 4x unrolled main loop: 32 floats per iteration.
    while i + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
        );
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        let d2 = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
        );
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);

        let d3 = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
        );
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);

        i += 32;
    }

    // 8-float remainder chunks.
    while i + 8 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        i += 8;
    }

    let sum_vec = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut total = hsum256_ps(sum_vec);

    // Scalar tail.
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }

    total
}

/// Computes cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)` in a single pass using AVX2 + FMA.
///
/// Uses 2x unrolling (6 accumulator registers) to keep all accumulators in YMM registers without
/// spilling. Returns `1.0` if either vector has zero L2 norm.
///
/// # Safety
/// Caller must ensure CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn cosine_distance_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut dot0 = _mm256_setzero_ps();
    let mut dot1 = _mm256_setzero_ps();
    let mut na0 = _mm256_setzero_ps();
    let mut na1 = _mm256_setzero_ps();
    let mut nb0 = _mm256_setzero_ps();
    let mut nb1 = _mm256_setzero_ps();

    let mut i = 0;
    // 2x unrolled main loop: 16 floats per iteration.
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(pa.add(i));
        let b0 = _mm256_loadu_ps(pb.add(i));
        dot0 = _mm256_fmadd_ps(a0, b0, dot0);
        na0 = _mm256_fmadd_ps(a0, a0, na0);
        nb0 = _mm256_fmadd_ps(b0, b0, nb0);

        let a1 = _mm256_loadu_ps(pa.add(i + 8));
        let b1 = _mm256_loadu_ps(pb.add(i + 8));
        dot1 = _mm256_fmadd_ps(a1, b1, dot1);
        na1 = _mm256_fmadd_ps(a1, a1, na1);
        nb1 = _mm256_fmadd_ps(b1, b1, nb1);

        i += 16;
    }

    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(pa.add(i));
        let b0 = _mm256_loadu_ps(pb.add(i));
        dot0 = _mm256_fmadd_ps(a0, b0, dot0);
        na0 = _mm256_fmadd_ps(a0, a0, na0);
        nb0 = _mm256_fmadd_ps(b0, b0, nb0);
        i += 8;
    }

    let mut dot = hsum256_ps(_mm256_add_ps(dot0, dot1));
    let mut norm_a = hsum256_ps(_mm256_add_ps(na0, na1));
    let mut norm_b = hsum256_ps(_mm256_add_ps(nb0, nb1));

    while i < n {
        let x = *pa.add(i);
        let y = *pb.add(i);
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
        i += 1;
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom == 0.0 {
        1.0
    } else {
        1.0 - (dot / denom)
    }
}

/// Computes the Euclidean (L2) norm of `v` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn l2_norm_avx2(v: &[f32]) -> f32 {
    let n = v.len();
    let pv = v.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(pv.add(i));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);

        let v1 = _mm256_loadu_ps(pv.add(i + 8));
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);

        let v2 = _mm256_loadu_ps(pv.add(i + 16));
        acc2 = _mm256_fmadd_ps(v2, v2, acc2);

        let v3 = _mm256_loadu_ps(pv.add(i + 24));
        acc3 = _mm256_fmadd_ps(v3, v3, acc3);

        i += 32;
    }

    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(pv.add(i));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        i += 8;
    }

    let sum_vec = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut total = hsum256_ps(sum_vec);

    while i < n {
        let x = *pv.add(i);
        total += x * x;
        i += 1;
    }

    total.sqrt()
}

/// Computes the exact dot product of two equal-length `u8` SQ8 code slices using AVX2.
///
/// Zero-extends 16 unsigned bytes at a time into `i16` lanes and accumulates via
/// `_mm256_madd_epi16`, avoiding signed saturation overflow completely.
///
/// # Safety
/// Caller must ensure CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn dot_sq8_u8_avx2(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "SQ8 vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut total = 0_u32;
    let mut i = 0;

    // Drain i32 accumulators every 8192 * 16 = 131_072 bytes to prevent any i32 overflow.
    // Max contribution per lane per iteration: 2 * 255 * 255 = 130_050;
    // 8192 * 130_050 = 1_065_369_600 < i32::MAX.
    while i + 16 <= n {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let block_end = n.min(i + 131_072);

        while i + 32 <= block_end {
            let va0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pa.add(i).cast()));
            let vb0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pb.add(i).cast()));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));

            let va1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pa.add(i + 16).cast()));
            let vb1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pb.add(i + 16).cast()));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb1));

            i += 32;
        }

        if i + 16 <= block_end {
            let va0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pa.add(i).cast()));
            let vb0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pb.add(i).cast()));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));
            i += 16;
        }

        total = total.wrapping_add(hsum256_epi32(_mm256_add_epi32(acc0, acc1)));
    }

    while i < n {
        total += u32::from(*pa.add(i)) * u32::from(*pb.add(i));
        i += 1;
    }

    total
}

/// Computes the exact squared L2 distance between two equal-length `u8` SQ8 code slices using AVX2.
///
/// # Safety
/// Caller must ensure CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn l2_squared_sq8_u8_avx2(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "SQ8 vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut total = 0_u32;
    let mut i = 0;

    while i + 16 <= n {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let block_end = n.min(i + 131_072);

        while i + 32 <= block_end {
            let va0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pa.add(i).cast()));
            let vb0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pb.add(i).cast()));
            let d0 = _mm256_sub_epi16(va0, vb0);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(d0, d0));

            let va1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pa.add(i + 16).cast()));
            let vb1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pb.add(i + 16).cast()));
            let d1 = _mm256_sub_epi16(va1, vb1);
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(d1, d1));

            i += 32;
        }

        if i + 16 <= block_end {
            let va0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pa.add(i).cast()));
            let vb0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pb.add(i).cast()));
            let d0 = _mm256_sub_epi16(va0, vb0);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(d0, d0));
            i += 16;
        }

        total = total.wrapping_add(hsum256_epi32(_mm256_add_epi32(acc0, acc1)));
    }

    while i < n {
        let d = i32::from(*pa.add(i)) - i32::from(*pb.add(i));
        total += (d * d) as u32;
        i += 1;
    }

    total
}
