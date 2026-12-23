//! Vector quantization engine: SQ8 (4x compression), 1-bit Binary (32x compression),
//! and oversampled exact FP32 rescoring.

use std::cmp::Ordering;
use std::mem::size_of;
use std::slice;

use crate::error::{LocusError, Result};
use crate::traits::{DistanceKernel, VectorStorage};
use crate::types::{InternalId, Metric};

use super::dispatch::{dot_sq8_u8, hamming_distance_bq, l2_squared_sq8_u8};
use super::slab::{validate_vector, AlignedBuffer, AlignedVectorSlab};

/// Scalar INT8 (SQ8) affine quantizer mapping `f32 -> u8` with `4x` storage reduction.
///
/// Supports both per-dimension bounds (tightest error bound) and uniform global bounds
/// (fastest SIMD integer dot/L2 evaluation).
#[derive(Clone, Debug)]
pub struct Sq8Quantizer {
    dim: usize,
    min: Vec<f32>,
    max: Vec<f32>,
    scale: Vec<f32>,
    inv_scale: Vec<f32>,
    is_uniform: bool,
    uniform_min: f32,
    uniform_scale: f32,
    initialized: bool,
}

impl Sq8Quantizer {
    /// Creates an uncalibrated quantizer ready for online [`Sq8Quantizer::update_bounds`] calls.
    pub fn uncalibrated(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig(
                "SQ8 dimension must be > 0".to_string(),
            ));
        }
        Ok(Self {
            dim,
            min: vec![f32::INFINITY; dim],
            max: vec![f32::NEG_INFINITY; dim],
            scale: vec![0.0; dim],
            inv_scale: vec![0.0; dim],
            is_uniform: false,
            uniform_min: 0.0,
            uniform_scale: 0.0,
            initialized: false,
        })
    }

    /// Creates a uniform (global) quantizer using shared `[min, max]` bounds for every dimension.
    pub fn fit_global(min: f32, max: f32, dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig(
                "SQ8 dimension must be > 0".to_string(),
            ));
        }
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(LocusError::InvalidConfig(format!(
                "invalid global SQ8 bounds: min={min}, max={max}"
            )));
        }
        let range = max - min;
        let (scale, inv_scale) = if range > 0.0 {
            (range / 255.0, 255.0 / range)
        } else {
            (0.0, 0.0)
        };
        Ok(Self {
            dim,
            min: vec![min; dim],
            max: vec![max; dim],
            scale: vec![scale; dim],
            inv_scale: vec![inv_scale; dim],
            is_uniform: true,
            uniform_min: min,
            uniform_scale: scale,
            initialized: true,
        })
    }

    /// Constructs a quantizer directly from explicit per-dimension `min` and `max` arrays.
    pub fn from_bounds(min: Vec<f32>, max: Vec<f32>) -> Result<Self> {
        if min.is_empty() || min.len() != max.len() {
            return Err(LocusError::InvalidConfig(
                "SQ8 min/max bound arrays must be non-empty and equal length".to_string(),
            ));
        }
        let dim = min.len();
        let mut q = Self {
            dim,
            min,
            max,
            scale: vec![0.0; dim],
            inv_scale: vec![0.0; dim],
            is_uniform: false,
            uniform_min: 0.0,
            uniform_scale: 0.0,
            initialized: true,
        };
        for i in 0..dim {
            if !q.min[i].is_finite() || !q.max[i].is_finite() || q.min[i] > q.max[i] {
                return Err(LocusError::InvalidConfig(format!(
                    "invalid SQ8 bounds at dim {i}: min={}, max={}",
                    q.min[i], q.max[i]
                )));
            }
        }
        q.recompute_scales();
        Ok(q)
    }

    /// Calibrates per-dimension min/max bounds from a slice of training vectors.
    pub fn fit(vectors: &[&[f32]]) -> Result<Self> {
        let first = vectors.first().ok_or_else(|| {
            LocusError::InvalidConfig("cannot fit SQ8 quantizer on empty slice".to_string())
        })?;
        let dim = first.len();
        let mut q = Self::uncalibrated(dim)?;
        for &v in vectors {
            q.update_bounds(v)?;
        }
        q.recompute_scales();
        Ok(q)
    }

    /// Calibrates per-dimension min/max bounds from all vectors stored in an [`AlignedVectorSlab`].
    pub fn fit_slab(slab: &AlignedVectorSlab) -> Result<Self> {
        if slab.is_empty() {
            return Err(LocusError::InvalidConfig(
                "cannot fit SQ8 quantizer on empty FP32 slab".to_string(),
            ));
        }
        let mut q = Self::uncalibrated(slab.dim())?;
        for id in 0..(slab.len() as InternalId) {
            if let Some(v) = slab.get_vector(id) {
                q.update_bounds(v)?;
            }
        }
        q.recompute_scales();
        Ok(q)
    }

    /// Expands tracked per-dimension min/max bounds online using `vector`.
    pub fn update_bounds(&mut self, vector: &[f32]) -> Result<()> {
        validate_vector(vector, self.dim)?;
        for i in 0..self.dim {
            let x = vector[i];
            if x < self.min[i] {
                self.min[i] = x;
            }
            if x > self.max[i] {
                self.max[i] = x;
            }
        }
        self.initialized = true;
        self.recompute_scales();
        Ok(())
    }

    fn recompute_scales(&mut self) {
        if !self.initialized {
            return;
        }
        let mut uniform = true;
        let first_min = self.min[0];
        let first_max = self.max[0];
        for i in 0..self.dim {
            let range = self.max[i] - self.min[i];
            if range > 0.0 {
                self.scale[i] = range / 255.0;
                self.inv_scale[i] = 255.0 / range;
            } else {
                self.scale[i] = 0.0;
                self.inv_scale[i] = 0.0;
            }
            if self.min[i] != first_min || self.max[i] != first_max {
                uniform = false;
            }
        }
        self.is_uniform = uniform;
        self.uniform_min = first_min;
        self.uniform_scale = self.scale[0];
    }

    /// Returns the vector dimensionality.
    #[inline]
    pub fn dimension(&self) -> usize {
        self.dim
    }

    /// Returns per-dimension minimum bounds.
    #[inline]
    pub fn min_bounds(&self) -> &[f32] {
        &self.min
    }

    /// Returns per-dimension maximum bounds.
    #[inline]
    pub fn max_bounds(&self) -> &[f32] {
        &self.max
    }

    /// Returns `true` if all dimensions share identical min/max bounds.
    #[inline]
    pub fn is_uniform(&self) -> bool {
        self.is_uniform
    }

    /// Returns the heap footprint of the quantizer's bound tables in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.dim * 4 * size_of::<f32>()
    }

    /// Quantizes an FP32 vector into `out` (`clamp(round((x - min)/(max - min) * 255), 0, 255)`).
    pub fn encode(&self, vector: &[f32], out: &mut [u8]) -> Result<()> {
        validate_vector(vector, self.dim)?;
        if out.len() != self.dim {
            return Err(LocusError::InvalidDimension {
                expected: self.dim,
                actual: out.len(),
            });
        }
        for i in 0..self.dim {
            let scaled = (vector[i] - self.min[i]) * self.inv_scale[i];
            out[i] = scaled.round().clamp(0.0, 255.0) as u8;
        }
        Ok(())
    }

    /// Quantizes an FP32 vector into a newly allocated `Vec<u8>`.
    pub fn encode_vec(&self, vector: &[f32]) -> Result<Vec<u8>> {
        let mut out = vec![0_u8; self.dim];
        self.encode(vector, &mut out)?;
        Ok(out)
    }

    /// Reconstructs approximate FP32 values from SQ8 codes into `out`.
    pub fn decode(&self, codes: &[u8], out: &mut [f32]) -> Result<()> {
        if codes.len() != self.dim || out.len() != self.dim {
            return Err(LocusError::InvalidDimension {
                expected: self.dim,
                actual: if codes.len() != self.dim {
                    codes.len()
                } else {
                    out.len()
                },
            });
        }
        for i in 0..self.dim {
            out[i] = self.min[i] + f32::from(codes[i]) * self.scale[i];
        }
        Ok(())
    }

    /// Reconstructs approximate FP32 values from SQ8 codes into a newly allocated `Vec<f32>`.
    pub fn decode_vec(&self, codes: &[u8]) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; self.dim];
        self.decode(codes, &mut out)?;
        Ok(out)
    }
}

/// Computes symmetric distance between two SQ8 code slices under the given `quantizer` and `metric`.
///
/// Uses SIMD integer kernels (`dot_sq8_u8`, `l2_squared_sq8_u8`) when bounds are uniform,
/// and exact per-dimension affine reconstruction otherwise.
#[inline]
pub fn distance_sq8_codes(a: &[u8], b: &[u8], quantizer: &Sq8Quantizer, metric: Metric) -> f32 {
    assert_eq!(a.len(), quantizer.dim);
    assert_eq!(b.len(), quantizer.dim);

    if quantizer.is_uniform {
        let m = quantizer.uniform_min;
        let s = quantizer.uniform_scale;
        let s2 = s * s;

        match metric {
            Metric::L2 => {
                let int_l2 = l2_squared_sq8_u8(a, b) as f32;
                return int_l2 * s2;
            }
            Metric::Dot => {
                let sum_a: u32 = a.iter().map(|&v| u32::from(v)).sum();
                let sum_b: u32 = b.iter().map(|&v| u32::from(v)).sum();
                let d = quantizer.dim as f32;
                let dot_q = dot_sq8_u8(a, b) as f32;
                let dot = d * m * m + m * s * (sum_a as f32 + sum_b as f32) + s2 * dot_q;
                return -dot;
            }
            Metric::Cosine => {
                let sum_a: u32 = a.iter().map(|&v| u32::from(v)).sum();
                let sum_b: u32 = b.iter().map(|&v| u32::from(v)).sum();
                let d = quantizer.dim as f32;
                let dm2 = d * m * m;
                let ms = m * s;
                let dot_ab = dot_sq8_u8(a, b) as f32;
                let dot_aa = dot_sq8_u8(a, a) as f32;
                let dot_bb = dot_sq8_u8(b, b) as f32;
                let dot = dm2 + ms * (sum_a as f32 + sum_b as f32) + s2 * dot_ab;
                let na = dm2 + 2.0 * ms * sum_a as f32 + s2 * dot_aa;
                let nb = dm2 + 2.0 * ms * sum_b as f32 + s2 * dot_bb;
                let denom = (na * nb).sqrt();
                return if denom == 0.0 {
                    1.0
                } else {
                    1.0 - (dot / denom)
                };
            }
        }
    }

    match metric {
        Metric::L2 => {
            let mut sum = 0.0_f32;
            for i in 0..quantizer.dim {
                let diff = (f32::from(a[i]) - f32::from(b[i])) * quantizer.scale[i];
                sum += diff * diff;
            }
            sum
        }
        Metric::Dot => {
            let mut dot = 0.0_f32;
            for i in 0..quantizer.dim {
                let xa = quantizer.min[i] + f32::from(a[i]) * quantizer.scale[i];
                let xb = quantizer.min[i] + f32::from(b[i]) * quantizer.scale[i];
                dot += xa * xb;
            }
            -dot
        }
        Metric::Cosine => {
            let mut dot = 0.0_f32;
            let mut na = 0.0_f32;
            let mut nb = 0.0_f32;
            for i in 0..quantizer.dim {
                let xa = quantizer.min[i] + f32::from(a[i]) * quantizer.scale[i];
                let xb = quantizer.min[i] + f32::from(b[i]) * quantizer.scale[i];
                dot += xa * xb;
                na += xa * xa;
                nb += xb * xb;
            }
            let denom = (na * nb).sqrt();
            if denom == 0.0 {
                1.0
            } else {
                1.0 - (dot / denom)
            }
        }
    }
}

/// Computes asymmetric distance between an FP32 query vector and a stored SQ8 code slice.
#[inline]
pub fn distance_sq8_asymmetric(
    codes: &[u8],
    query: &[f32],
    quantizer: &Sq8Quantizer,
    metric: Metric,
) -> f32 {
    assert_eq!(codes.len(), quantizer.dim);
    assert_eq!(query.len(), quantizer.dim);

    match metric {
        Metric::L2 => {
            let mut sum = 0.0_f32;
            for i in 0..quantizer.dim {
                let x = quantizer.min[i] + f32::from(codes[i]) * quantizer.scale[i];
                let d = x - query[i];
                sum += d * d;
            }
            sum
        }
        Metric::Dot => {
            let mut dot = 0.0_f32;
            for i in 0..quantizer.dim {
                let x = quantizer.min[i] + f32::from(codes[i]) * quantizer.scale[i];
                dot += x * query[i];
            }
            -dot
        }
        Metric::Cosine => {
            let mut dot = 0.0_f32;
            let mut nx = 0.0_f32;
            let mut nq = 0.0_f32;
            for i in 0..quantizer.dim {
                let x = quantizer.min[i] + f32::from(codes[i]) * quantizer.scale[i];
                let q = query[i];
                dot += x * q;
                nx += x * x;
                nq += q * q;
            }
            let denom = (nx * nq).sqrt();
            if denom == 0.0 {
                1.0
            } else {
                1.0 - (dot / denom)
            }
        }
    }
}

/// Contiguous SQ8 quantized vector slab storing `1` byte per dimension (`4x` vs FP32).
pub struct Sq8VectorSlab {
    quantizer: Sq8Quantizer,
    metric: Metric,
    codes: AlignedBuffer,
    len: usize,
    capacity: usize,
}

impl Sq8VectorSlab {
    /// Creates an empty SQ8 slab with capacity for `capacity` quantized vectors.
    pub fn new(quantizer: Sq8Quantizer, metric: Metric, capacity: usize) -> Result<Self> {
        if capacity > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let bytes = capacity
            .checked_mul(quantizer.dim)
            .ok_or(LocusError::CapacityExceeded {
                max: isize::MAX as usize,
            })?;
        Ok(Self {
            quantizer,
            metric,
            codes: AlignedBuffer::new(bytes)?,
            len: 0,
            capacity,
        })
    }

    /// Calibrates a per-dimension [`Sq8Quantizer`] on `slab` and encodes all stored FP32 vectors.
    pub fn from_fp32_slab(slab: &AlignedVectorSlab) -> Result<Self> {
        let quantizer = Sq8Quantizer::fit_slab(slab)?;
        let mut sq8 = Self::new(quantizer, slab.metric(), slab.len())?;
        for id in 0..(slab.len() as InternalId) {
            if let Some(v) = slab.get_vector(id) {
                sq8.insert(v)?;
            }
        }
        Ok(sq8)
    }

    /// Reconstructs an SQ8 slab from raw contiguous packed code bytes.
    pub fn from_raw_bytes(bytes: &[u8], quantizer: Sq8Quantizer, metric: Metric) -> Result<Self> {
        let dim = quantizer.dim;
        if bytes.len() % dim != 0 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "raw SQ8 slab length {} is not a multiple of dimension {}",
                bytes.len(),
                dim
            )));
        }
        let count = bytes.len() / dim;
        if count > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let mut codes = AlignedBuffer::new(bytes.len())?;
        if !bytes.is_empty() {
            codes.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        Ok(Self {
            quantizer,
            metric,
            codes,
            len: count,
            capacity: count,
        })
    }

    /// Returns a reference to the quantizer parameters.
    #[inline]
    pub fn quantizer(&self) -> &Sq8Quantizer {
        &self.quantizer
    }

    /// Returns the vector dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.quantizer.dim
    }

    /// Returns the distance metric.
    #[inline]
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the number of stored quantized vectors.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no vectors are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the code payload memory footprint (`len * dim` bytes, ~4x smaller than FP32).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.len * self.quantizer.dim
    }

    /// Returns the byte footprint of the quantizer's per-dimension bound tables.
    #[inline]
    pub fn metadata_bytes(&self) -> usize {
        self.quantizer.memory_bytes()
    }

    /// Exposes the contiguous SQ8 code buffer as raw bytes.
    #[inline]
    pub fn as_raw_bytes(&self) -> &[u8] {
        &self.codes.as_slice()[..self.len * self.quantizer.dim]
    }

    /// Quantizes and appends an FP32 vector, returning its dense [`InternalId`].
    pub fn insert(&mut self, vector: &[f32]) -> Result<InternalId> {
        validate_vector(vector, self.quantizer.dim)?;
        if self.len >= u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        if self.len == self.capacity {
            let new_cap = if self.capacity == 0 {
                16
            } else {
                self.capacity
                    .checked_mul(2)
                    .unwrap_or(u32::MAX as usize)
                    .min(u32::MAX as usize)
            };
            let new_bytes =
                new_cap
                    .checked_mul(self.quantizer.dim)
                    .ok_or(LocusError::CapacityExceeded {
                        max: isize::MAX as usize,
                    })?;
            self.codes.grow(new_bytes)?;
            self.capacity = new_cap;
        }
        let id = self.len as InternalId;
        let dim = self.quantizer.dim;
        let offset = self.len * dim;
        self.quantizer
            .encode(vector, &mut self.codes.as_mut_slice()[offset..offset + dim])?;
        self.len += 1;
        Ok(id)
    }

    /// Overwrites an existing SQ8 slot with the quantized representation of `vector`.
    pub fn set(&mut self, id: InternalId, vector: &[f32]) -> Result<()> {
        if id as usize >= self.len {
            return Err(LocusError::InternalIdNotFound(id));
        }
        let dim = self.quantizer.dim;
        let offset = (id as usize) * dim;
        self.quantizer
            .encode(vector, &mut self.codes.as_mut_slice()[offset..offset + dim])
    }

    /// Returns the raw `u8` SQ8 code slice for `id`.
    #[inline]
    pub fn get_codes(&self, id: InternalId) -> Option<&[u8]> {
        let idx = id as usize;
        if idx >= self.len {
            return None;
        }
        let dim = self.quantizer.dim;
        let offset = idx * dim;
        Some(&self.codes.as_slice()[offset..offset + dim])
    }

    /// Computes symmetric approximate distance between two stored SQ8 vectors.
    #[inline]
    pub fn distance_sq8(&self, a: InternalId, b: InternalId) -> Option<f32> {
        let ca = self.get_codes(a)?;
        let cb = self.get_codes(b)?;
        Some(distance_sq8_codes(ca, cb, &self.quantizer, self.metric))
    }

    /// Computes asymmetric approximate distance between stored slot `id` and an FP32 `query`.
    #[inline]
    pub fn distance_sq8_query(&self, id: InternalId, query: &[f32]) -> Option<f32> {
        if query.len() != self.quantizer.dim {
            return None;
        }
        let codes = self.get_codes(id)?;
        Some(distance_sq8_asymmetric(
            codes,
            query,
            &self.quantizer,
            self.metric,
        ))
    }

    /// Scans all stored SQ8 vectors and returns the top-`k` `(id, approx_distance)` candidates
    /// sorted ascending by distance (lower is closer).
    pub fn search_top_k(&self, query: &[f32], k: usize) -> Vec<(InternalId, f32)> {
        if k == 0 || self.len == 0 || query.len() != self.quantizer.dim {
            return Vec::new();
        }
        let mut results: Vec<(InternalId, f32)> = (0..(self.len as InternalId))
            .map(|id| {
                let d = self.distance_sq8_query(id, query).unwrap_or(f32::INFINITY);
                (id, d)
            })
            .collect();
        results.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(k);
        results
    }
}

/// Encodes an FP32 vector into 1-bit sign codes (`x > 0.0 -> 1`, `x <= 0.0 -> 0`).
///
/// Unused trailing bits in the final `u64` word are always cleared to `0`.
pub fn encode_binary(vector: &[f32], out: &mut [u64]) -> Result<()> {
    let expected_words = vector.len().div_ceil(64);
    if out.len() != expected_words {
        return Err(LocusError::InvalidDimension {
            expected: expected_words,
            actual: out.len(),
        });
    }
    for word in out.iter_mut() {
        *word = 0;
    }
    for (i, &val) in vector.iter().enumerate() {
        if val > 0.0 {
            out[i / 64] |= 1_u64 << (i % 64);
        }
    }
    Ok(())
}

/// Encodes an FP32 vector into a newly allocated `Vec<u64>` of 1-bit sign codes.
pub fn encode_binary_vec(vector: &[f32]) -> Vec<u64> {
    let mut out = vec![0_u64; vector.len().div_ceil(64)];
    encode_binary(vector, &mut out).expect("allocated exact word count");
    out
}

/// Decodes 1-bit sign codes back into bipolar `f32` values (`1 -> +1.0`, `0 -> -1.0`).
pub fn decode_binary(codes: &[u64], dim: usize, out: &mut [f32]) -> Result<()> {
    let expected_words = dim.div_ceil(64);
    if codes.len() != expected_words {
        return Err(LocusError::InvalidDimension {
            expected: expected_words,
            actual: codes.len(),
        });
    }
    if out.len() != dim {
        return Err(LocusError::InvalidDimension {
            expected: dim,
            actual: out.len(),
        });
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let bit = (codes[i / 64] >> (i % 64)) & 1;
        *dst = if bit == 1 { 1.0 } else { -1.0 };
    }
    Ok(())
}

/// Contiguous 1-bit Binary Quantization (BQ) slab (`32x` compression vs FP32).
///
/// Each vector occupies `ceil(dim / 64)` `u64` words (`8 * ceil(dim / 64)` bytes).
/// Distance comparisons use XOR + `POPCNT` via [`hamming_distance_bq`].
pub struct BinaryVectorSlab {
    dim: usize,
    words_per_vec: usize,
    bytes_per_vec: usize,
    metric: Metric,
    data: AlignedBuffer,
    len: usize,
    capacity: usize,
}

impl BinaryVectorSlab {
    /// Creates an empty binary quantization slab with capacity for `capacity` vectors.
    pub fn new(dim: usize, metric: Metric, capacity: usize) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig(
                "BQ dimension must be > 0".to_string(),
            ));
        }
        if capacity > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let words_per_vec = dim.div_ceil(64);
        let bytes_per_vec =
            words_per_vec
                .checked_mul(size_of::<u64>())
                .ok_or(LocusError::CapacityExceeded {
                    max: isize::MAX as usize,
                })?;
        let total_bytes =
            capacity
                .checked_mul(bytes_per_vec)
                .ok_or(LocusError::CapacityExceeded {
                    max: isize::MAX as usize,
                })?;

        Ok(Self {
            dim,
            words_per_vec,
            bytes_per_vec,
            metric,
            data: AlignedBuffer::new(total_bytes)?,
            len: 0,
            capacity,
        })
    }

    /// Encodes every FP32 vector in `slab` into a new [`BinaryVectorSlab`].
    pub fn from_fp32_slab(slab: &AlignedVectorSlab) -> Result<Self> {
        let mut bq = Self::new(slab.dim(), slab.metric(), slab.len())?;
        for id in 0..(slab.len() as InternalId) {
            if let Some(v) = slab.get_vector(id) {
                bq.insert(v)?;
            }
        }
        Ok(bq)
    }

    /// Reconstructs a binary slab from raw contiguous little-endian `u64` code bytes.
    pub fn from_raw_bytes(bytes: &[u8], dim: usize, metric: Metric) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig(
                "BQ dimension must be > 0".to_string(),
            ));
        }
        let words_per_vec = dim.div_ceil(64);
        let bytes_per_vec = words_per_vec * size_of::<u64>();
        if bytes.len() % bytes_per_vec != 0 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "raw binary slab length {} is not a multiple of row size {}",
                bytes.len(),
                bytes_per_vec
            )));
        }
        let count = bytes.len() / bytes_per_vec;
        if count > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let mut data = AlignedBuffer::new(bytes.len())?;
        if !bytes.is_empty() {
            data.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        Ok(Self {
            dim,
            words_per_vec,
            bytes_per_vec,
            metric,
            data,
            len: count,
            capacity: count,
        })
    }

    /// Returns the original FP32 vector dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the number of `u64` words stored per vector.
    #[inline]
    pub fn words_per_vec(&self) -> usize {
        self.words_per_vec
    }

    /// Returns the distance metric associated with this slab.
    #[inline]
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the number of stored binary vectors.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no vectors are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the memory footprint in bytes (`len * ceil(dim / 64) * 8`, ~32x smaller than FP32).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.len * self.bytes_per_vec
    }

    /// Exposes the initialized binary codes as raw bytes.
    #[inline]
    pub fn as_raw_bytes(&self) -> &[u8] {
        &self.data.as_slice()[..self.len * self.bytes_per_vec]
    }

    /// Encodes and appends an FP32 vector, returning its dense [`InternalId`].
    pub fn insert(&mut self, vector: &[f32]) -> Result<InternalId> {
        validate_vector(vector, self.dim)?;
        if self.len >= u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        if self.len == self.capacity {
            let new_cap = if self.capacity == 0 {
                16
            } else {
                self.capacity
                    .checked_mul(2)
                    .unwrap_or(u32::MAX as usize)
                    .min(u32::MAX as usize)
            };
            let new_bytes =
                new_cap
                    .checked_mul(self.bytes_per_vec)
                    .ok_or(LocusError::CapacityExceeded {
                        max: isize::MAX as usize,
                    })?;
            self.data.grow(new_bytes)?;
            self.capacity = new_cap;
        }
        let id = self.len as InternalId;
        let offset = self.len * self.bytes_per_vec;
        // SAFETY: `self.data` is 64-byte aligned (hence 8-byte aligned) and `bytes_per_vec` is a
        // multiple of 8, so the slice is properly aligned and in-bounds.
        let dst = unsafe {
            let ptr = self.data.as_mut_ptr().add(offset).cast::<u64>();
            slice::from_raw_parts_mut(ptr, self.words_per_vec)
        };
        encode_binary(vector, dst)?;
        self.len += 1;
        Ok(id)
    }

    /// Overwrites an existing binary slot with the sign-packed encoding of `vector`.
    pub fn set(&mut self, id: InternalId, vector: &[f32]) -> Result<()> {
        if id as usize >= self.len {
            return Err(LocusError::InternalIdNotFound(id));
        }
        validate_vector(vector, self.dim)?;
        let offset = (id as usize) * self.bytes_per_vec;
        // SAFETY: `id < self.len`, buffer is 64-byte aligned, row size is a multiple of 8.
        let dst = unsafe {
            let ptr = self.data.as_mut_ptr().add(offset).cast::<u64>();
            slice::from_raw_parts_mut(ptr, self.words_per_vec)
        };
        encode_binary(vector, dst)
    }

    /// Returns the packed `u64` code slice for `id`.
    #[inline]
    pub fn get_codes(&self, id: InternalId) -> Option<&[u64]> {
        let idx = id as usize;
        if idx >= self.len {
            return None;
        }
        let offset = idx * self.bytes_per_vec;
        // SAFETY: `self.data` is 64-byte aligned (hence 8-byte aligned), `bytes_per_vec` is a
        // multiple of 8, and `offset + self.bytes_per_vec <= self.len * self.bytes_per_vec`.
        unsafe {
            let ptr = self.data.as_ptr().add(offset).cast::<u64>();
            Some(slice::from_raw_parts(ptr, self.words_per_vec))
        }
    }

    /// Computes Hamming distance (`XOR + POPCNT`) between two stored binary vectors.
    #[inline]
    pub fn hamming_distance(&self, a: InternalId, b: InternalId) -> Option<u32> {
        let ca = self.get_codes(a)?;
        let cb = self.get_codes(b)?;
        Some(hamming_distance_bq(ca, cb))
    }

    /// Computes Hamming distance between stored slot `id` and pre-encoded query codes.
    #[inline]
    pub fn hamming_distance_query(&self, id: InternalId, query_codes: &[u64]) -> Option<u32> {
        if query_codes.len() != self.words_per_vec {
            return None;
        }
        let codes = self.get_codes(id)?;
        Some(hamming_distance_bq(codes, query_codes))
    }

    /// Encodes an FP32 query vector and computes its Hamming distance to slot `id`.
    #[inline]
    pub fn hamming_distance_f32(&self, id: InternalId, query: &[f32]) -> Option<u32> {
        if query.len() != self.dim {
            return None;
        }
        let query_codes = encode_binary_vec(query);
        self.hamming_distance_query(id, &query_codes)
    }

    /// Scans all stored binary vectors and returns the top-`k` `(id, hamming_distance)` pairs
    /// sorted ascending by Hamming distance (lower is closer).
    pub fn search_top_k(&self, query: &[f32], k: usize) -> Vec<(InternalId, f32)> {
        if k == 0 || self.len == 0 || query.len() != self.dim {
            return Vec::new();
        }
        let query_codes = encode_binary_vec(query);
        let mut results: Vec<(InternalId, f32)> = (0..(self.len as InternalId))
            .map(|id| {
                let d = self
                    .hamming_distance_query(id, &query_codes)
                    .unwrap_or(u32::MAX);
                (id, d as f32)
            })
            .collect();
        results.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(k);
        results
    }
}

/// Rescores an oversampled list of quantized `(InternalId, approx_distance)` candidates
/// using exact FP32 distances from `storage` and returns the closest `top_k` entries
/// sorted ascending by exact distance (lower is closer).
pub fn rescore_candidates(
    candidates: &[(InternalId, f32)],
    query: &[f32],
    top_k: usize,
    storage: &dyn VectorStorage,
) -> Vec<(InternalId, f32)> {
    if top_k == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut rescored: Vec<(InternalId, f32)> = candidates
        .iter()
        .filter_map(|&(id, _)| storage.distance(id, query).map(|d| (id, d)))
        .collect();
    sort_and_truncate(&mut rescored, top_k);
    rescored
}

/// Rescores quantized candidates using an explicit [`DistanceKernel`] against FP32 vectors
/// fetched from `storage`.
pub fn rescore_candidates_with_kernel(
    candidates: &[(InternalId, f32)],
    query: &[f32],
    top_k: usize,
    storage: &dyn VectorStorage,
    kernel: &dyn DistanceKernel,
) -> Vec<(InternalId, f32)> {
    if top_k == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut rescored: Vec<(InternalId, f32)> = candidates
        .iter()
        .filter_map(|&(id, _)| {
            storage
                .get_fp32(id)
                .filter(|v| v.len() == query.len())
                .map(|v| (id, kernel.distance(v, query)))
        })
        .collect();
    sort_and_truncate(&mut rescored, top_k);
    rescored
}

#[inline]
fn sort_and_truncate(results: &mut Vec<(InternalId, f32)>, top_k: usize) {
    let cmp = |a: &(InternalId, f32), b: &(InternalId, f32)| -> Ordering {
        a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
    };
    if results.len() > top_k {
        results.select_nth_unstable_by(top_k - 1, cmp);
        results.truncate(top_k);
    }
    results.sort_unstable_by(cmp);
}
