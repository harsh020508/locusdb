//! AArch64 NEON hardware-accelerated distance kernels.
//!
//! All `f32` kernels process 4 lanes per NEON register with 4x loop unrolling
//! (16 floats per iteration) and handle arbitrary dimensions cleanly.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    vabsq_s16, vaddq_f32, vaddq_u32, vaddvq_f32, vaddvq_u32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32,
    vget_high_u16, vget_high_u8, vget_low_u16, vget_low_u8, vld1q_f32, vld1q_u8, vmlal_u16,
    vmull_u8, vpaddlq_u16, vreinterpretq_s16_u16, vreinterpretq_u16_s16, vsubl_u8, vsubq_f32,
};

/// Computes the raw dot product of two equal-length `f32` slices using NEON.
///
/// # Safety
/// Caller must run on an AArch64 target with NEON support (mandatory on AArch64).
#[target_feature(enable = "neon")]
pub unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut i = 0;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }

    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }

    let sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut total = vaddvq_f32(sum);

    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }

    total
}

/// Computes the squared Euclidean (L2) distance between two equal-length `f32` slices using NEON.
///
/// # Safety
/// Caller must run on an AArch64 target with NEON support.
#[target_feature(enable = "neon")]
pub unsafe fn l2_squared_neon(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut i = 0;
    while i + 16 <= n {
        let d0 = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc0 = vfmaq_f32(acc0, d0, d0);

        let d1 = vsubq_f32(vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc1 = vfmaq_f32(acc1, d1, d1);

        let d2 = vsubq_f32(vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        acc2 = vfmaq_f32(acc2, d2, d2);

        let d3 = vsubq_f32(vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        acc3 = vfmaq_f32(acc3, d3, d3);

        i += 16;
    }

    while i + 4 <= n {
        let d0 = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc0 = vfmaq_f32(acc0, d0, d0);
        i += 4;
    }

    let sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut total = vaddvq_f32(sum);

    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }

    total
}

/// Computes cosine distance `1.0 - dot(a, b) / (||a|| * ||b||)` in a single pass using NEON.
///
/// # Safety
/// Caller must run on an AArch64 target with NEON support.
#[target_feature(enable = "neon")]
pub unsafe fn cosine_distance_neon(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut dot0 = vdupq_n_f32(0.0);
    let mut dot1 = vdupq_n_f32(0.0);
    let mut na0 = vdupq_n_f32(0.0);
    let mut na1 = vdupq_n_f32(0.0);
    let mut nb0 = vdupq_n_f32(0.0);
    let mut nb1 = vdupq_n_f32(0.0);

    let mut i = 0;
    while i + 8 <= n {
        let a0 = vld1q_f32(pa.add(i));
        let b0 = vld1q_f32(pb.add(i));
        dot0 = vfmaq_f32(dot0, a0, b0);
        na0 = vfmaq_f32(na0, a0, a0);
        nb0 = vfmaq_f32(nb0, b0, b0);

        let a1 = vld1q_f32(pa.add(i + 4));
        let b1 = vld1q_f32(pb.add(i + 4));
        dot1 = vfmaq_f32(dot1, a1, b1);
        na1 = vfmaq_f32(na1, a1, a1);
        nb1 = vfmaq_f32(nb1, b1, b1);

        i += 8;
    }

    while i + 4 <= n {
        let a0 = vld1q_f32(pa.add(i));
        let b0 = vld1q_f32(pb.add(i));
        dot0 = vfmaq_f32(dot0, a0, b0);
        na0 = vfmaq_f32(na0, a0, a0);
        nb0 = vfmaq_f32(nb0, b0, b0);
        i += 4;
    }

    let mut dot = vaddvq_f32(vaddq_f32(dot0, dot1));
    let mut norm_a = vaddvq_f32(vaddq_f32(na0, na1));
    let mut norm_b = vaddvq_f32(vaddq_f32(nb0, nb1));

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

/// Computes the Euclidean (L2) norm of `v` using NEON.
///
/// # Safety
/// Caller must run on an AArch64 target with NEON support.
#[target_feature(enable = "neon")]
pub unsafe fn l2_norm_neon(v: &[f32]) -> f32 {
    let n = v.len();
    let pv = v.as_ptr();

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut i = 0;
    while i + 16 <= n {
        let v0 = vld1q_f32(pv.add(i));
        acc0 = vfmaq_f32(acc0, v0, v0);
        let v1 = vld1q_f32(pv.add(i + 4));
        acc1 = vfmaq_f32(acc1, v1, v1);
        let v2 = vld1q_f32(pv.add(i + 8));
        acc2 = vfmaq_f32(acc2, v2, v2);
        let v3 = vld1q_f32(pv.add(i + 12));
        acc3 = vfmaq_f32(acc3, v3, v3);
        i += 16;
    }

    while i + 4 <= n {
        let v0 = vld1q_f32(pv.add(i));
        acc0 = vfmaq_f32(acc0, v0, v0);
        i += 4;
    }

    let sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut total = vaddvq_f32(sum);

    while i < n {
        let x = *pv.add(i);
        total += x * x;
        i += 1;
    }

    total.sqrt()
}

/// Computes the exact dot product of two equal-length `u8` SQ8 code slices using NEON.
///
/// # Safety
/// Caller must run on an AArch64 target with NEON support.
#[target_feature(enable = "neon")]
pub unsafe fn dot_sq8_u8_neon(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "SQ8 vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc = vdupq_n_u32(0);
    let mut i = 0;

    while i + 16 <= n {
        let va = vld1q_u8(pa.add(i));
        let vb = vld1q_u8(pb.add(i));
        let lo = vmull_u8(vget_low_u8(va), vget_low_u8(vb));
        let hi = vmull_u8(vget_high_u8(va), vget_high_u8(vb));
        acc = vaddq_u32(acc, vaddq_u32(vpaddlq_u16(lo), vpaddlq_u16(hi)));
        i += 16;
    }

    let mut total = vaddvq_u32(acc);
    while i < n {
        total += u32::from(*pa.add(i)) * u32::from(*pb.add(i));
        i += 1;
    }
    total
}

/// Computes the exact squared L2 distance between two equal-length `u8` SQ8 code slices using NEON.
///
/// # Safety
/// Caller must run on an AArch64 target with NEON support.
#[target_feature(enable = "neon")]
pub unsafe fn l2_squared_sq8_u8_neon(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "SQ8 vector lengths must match");
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc = vdupq_n_u32(0);
    let mut i = 0;

    while i + 16 <= n {
        let va = vld1q_u8(pa.add(i));
        let vb = vld1q_u8(pb.add(i));
        let diff_lo = vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(vsubl_u8(
            vget_low_u8(va),
            vget_low_u8(vb),
        ))));
        let diff_hi = vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(vsubl_u8(
            vget_high_u8(va),
            vget_high_u8(vb),
        ))));

        acc = vmlal_u16(acc, vget_low_u16(diff_lo), vget_low_u16(diff_lo));
        acc = vmlal_u16(acc, vget_high_u16(diff_lo), vget_high_u16(diff_lo));
        acc = vmlal_u16(acc, vget_low_u16(diff_hi), vget_low_u16(diff_hi));
        acc = vmlal_u16(acc, vget_high_u16(diff_hi), vget_high_u16(diff_hi));
        i += 16;
    }

    let mut total = vaddvq_u32(acc);
    while i < n {
        let d = i32::from(*pa.add(i)) - i32::from(*pb.add(i));
        total += (d * d) as u32;
        i += 1;
    }
    total
}
