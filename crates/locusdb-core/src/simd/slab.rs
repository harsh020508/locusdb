//! 64-byte cache-line aligned contiguous FP32 vector slab.
//!
//! Stores all vectors in a single contiguous heap allocation whose base pointer
//! and row stride are multiples of [`CACHE_LINE_BYTES`] (64 bytes), eliminating
//! per-vector heap allocations and ensuring cache-line / SIMD alignment.

use std::alloc::{alloc_zeroed, dealloc, realloc, Layout};
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::slice;

use crate::error::{LocusError, Result};
use crate::traits::{DistanceKernel, VectorStorage};
use crate::types::{InternalId, Metric, QuantizationMode};

use super::dispatch::{l2_norm, normalize_in_place, SimdDistanceKernel};

/// CPU cache-line alignment in bytes used for vector slab base pointers and FP32 rows.
pub const CACHE_LINE_BYTES: usize = 64;

/// Rounds `value` up to the nearest multiple of `align` (must be a non-zero power of two).
#[inline]
pub(crate) fn align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Contiguous byte buffer guaranteed to be aligned to [`CACHE_LINE_BYTES`].
pub(crate) struct AlignedBuffer {
    ptr: NonNull<u8>,
    capacity: usize,
}

// SAFETY: `AlignedBuffer` uniquely owns its allocation and exposes `&[u8]`/`&mut [u8]`
// strictly following Rust's aliasing rules.
unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocates a zero-initialized buffer of `byte_len` bytes aligned to [`CACHE_LINE_BYTES`].
    pub(crate) fn new(byte_len: usize) -> Result<Self> {
        if byte_len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                capacity: 0,
            });
        }
        let layout = Layout::from_size_align(byte_len, CACHE_LINE_BYTES).map_err(|_| {
            LocusError::CapacityExceeded {
                max: isize::MAX as usize,
            }
        })?;
        // SAFETY: `layout.size() > 0` because `byte_len > 0`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(LocusError::CapacityExceeded {
            max: isize::MAX as usize,
        })?;
        Ok(Self {
            ptr,
            capacity: byte_len,
        })
    }

    /// Grows the buffer to at least `new_byte_len` bytes, zeroing newly added capacity.
    pub(crate) fn grow(&mut self, new_byte_len: usize) -> Result<()> {
        if new_byte_len <= self.capacity {
            return Ok(());
        }
        let new_layout = Layout::from_size_align(new_byte_len, CACHE_LINE_BYTES).map_err(|_| {
            LocusError::CapacityExceeded {
                max: isize::MAX as usize,
            }
        })?;

        let raw = if self.capacity == 0 {
            // SAFETY: `new_layout.size() > 0`.
            unsafe { alloc_zeroed(new_layout) }
        } else {
            let old_layout = Layout::from_size_align(self.capacity, CACHE_LINE_BYTES)
                .expect("existing buffer layout is valid");
            // SAFETY: `self.ptr` was allocated with `old_layout`, and `new_byte_len > self.capacity`.
            unsafe { realloc(self.ptr.as_ptr(), old_layout, new_byte_len) }
        };

        let ptr = NonNull::new(raw).ok_or(LocusError::CapacityExceeded {
            max: isize::MAX as usize,
        })?;

        if self.capacity > 0 {
            // Zero the newly acquired tail so padding bytes remain deterministic.
            let tail_len = new_byte_len - self.capacity;
            // SAFETY: `ptr` owns `new_byte_len` bytes, so `[self.capacity..new_byte_len]` is valid.
            unsafe {
                ptr::write_bytes(ptr.as_ptr().add(self.capacity), 0, tail_len);
            }
        }

        self.ptr = ptr;
        self.capacity = new_byte_len;
        Ok(())
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        if self.capacity == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid for `self.capacity` initialized bytes.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.capacity) }
        }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.capacity == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is uniquely owned and valid for `self.capacity` initialized bytes.
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity) }
        }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if self.capacity > 0 {
            let layout = Layout::from_size_align(self.capacity, CACHE_LINE_BYTES)
                .expect("allocated buffer layout is valid");
            // SAFETY: `self.ptr` was allocated with this exact `layout`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

/// Validates vector length and rejects NaN / infinity entries.
#[inline]
pub(crate) fn validate_vector(vector: &[f32], expected_dim: usize) -> Result<()> {
    if vector.len() != expected_dim {
        return Err(LocusError::InvalidDimension {
            expected: expected_dim,
            actual: vector.len(),
        });
    }
    if let Some((idx, &val)) = vector.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(LocusError::InvalidVector(format!(
            "non-finite value {val} at index {idx}"
        )));
    }
    Ok(())
}

/// Computes the 64-byte padded row stride in bytes for an FP32 vector of length `dim`.
#[inline]
pub(crate) fn fp32_row_stride_bytes(dim: usize) -> Result<usize> {
    let raw = dim
        .checked_mul(size_of::<f32>())
        .ok_or(LocusError::CapacityExceeded {
            max: isize::MAX as usize,
        })?;
    align_up(raw, CACHE_LINE_BYTES).ok_or(LocusError::CapacityExceeded {
        max: isize::MAX as usize,
    })
}

/// Contiguous, 64-byte cache-line aligned FP32 vector slab implementing [`VectorStorage`].
///
/// Every vector row starts at a byte offset that is an exact multiple of [`CACHE_LINE_BYTES`]
/// (`row_stride_bytes = round_up(dim * 4, 64)`), so SIMD loads and cache-line prefetches
/// never straddle rows. Padding floats at the end of each row are kept zeroed.
pub struct AlignedVectorSlab {
    dim: usize,
    row_stride_bytes: usize,
    row_stride_floats: usize,
    metric: Metric,
    normalize_cosine: bool,
    kernel: SimdDistanceKernel,
    buffer: AlignedBuffer,
    len: usize,
    capacity: usize,
}

impl AlignedVectorSlab {
    /// Creates an empty slab with pre-allocated capacity for `capacity` vectors.
    ///
    /// By default vectors are stored verbatim without modifying them on insert.
    /// Use [`AlignedVectorSlab::with_cosine_normalization`] to pre-normalize
    /// inserted vectors for fast `1.0 - dot(a, b)` cosine distance evaluation.
    pub fn new(dim: usize, metric: Metric, capacity: usize) -> Result<Self> {
        Self::with_cosine_normalization(dim, metric, capacity, false)
    }

    /// Creates a slab with optional L2 pre-normalization for [`Metric::Cosine`].
    pub fn with_cosine_normalization(
        dim: usize,
        metric: Metric,
        capacity: usize,
        normalize_cosine: bool,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig(
                "vector dimension must be > 0".to_string(),
            ));
        }
        if capacity > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let row_stride_bytes = fp32_row_stride_bytes(dim)?;
        let total_bytes =
            capacity
                .checked_mul(row_stride_bytes)
                .ok_or(LocusError::CapacityExceeded {
                    max: isize::MAX as usize,
                })?;
        let buffer = AlignedBuffer::new(total_bytes)?;
        let prenorm = normalize_cosine && metric == Metric::Cosine;

        Ok(Self {
            dim,
            row_stride_bytes,
            row_stride_floats: row_stride_bytes / size_of::<f32>(),
            metric,
            normalize_cosine: prenorm,
            kernel: SimdDistanceKernel::new(metric),
            buffer,
            len: 0,
            capacity,
        })
    }

    /// Reconstructs a slab by copying contiguous padded FP32 rows from raw bytes
    /// (for example from an `mmap` snapshot file).
    pub fn from_raw_bytes(
        bytes: &[u8],
        dim: usize,
        metric: Metric,
        prenormalized_cosine: bool,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig(
                "vector dimension must be > 0".to_string(),
            ));
        }
        let row_stride_bytes = fp32_row_stride_bytes(dim)?;
        if bytes.len() % row_stride_bytes != 0 {
            return Err(LocusError::SnapshotCorrupt(format!(
                "raw FP32 slab length {} is not a multiple of row stride {}",
                bytes.len(),
                row_stride_bytes
            )));
        }
        let count = bytes.len() / row_stride_bytes;
        if count > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let mut buffer = AlignedBuffer::new(bytes.len())?;
        if !bytes.is_empty() {
            buffer.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        Ok(Self {
            dim,
            row_stride_bytes,
            row_stride_floats: row_stride_bytes / size_of::<f32>(),
            metric,
            normalize_cosine: prenormalized_cosine && metric == Metric::Cosine,
            kernel: SimdDistanceKernel::new(metric),
            buffer,
            len: count,
            capacity: count,
        })
    }

    /// Returns the fixed vector dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the padded byte stride between consecutive vector rows.
    #[inline]
    pub fn stride_bytes(&self) -> usize {
        self.row_stride_bytes
    }

    /// Returns the padded stride between consecutive vector rows measured in `f32` elements.
    #[inline]
    pub fn stride_floats(&self) -> usize {
        self.row_stride_floats
    }

    /// Returns the number of stored vectors.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no vectors are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the current capacity in number of vectors.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` if cosine pre-normalization is active on this slab.
    #[inline]
    pub fn is_cosine_normalized(&self) -> bool {
        self.normalize_cosine
    }

    /// Returns `true` if the backing buffer and row stride are 64-byte aligned.
    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        let addr = self.buffer.as_ptr() as usize;
        (self.capacity == 0 || addr % CACHE_LINE_BYTES == 0)
            && self.row_stride_bytes % CACHE_LINE_BYTES == 0
    }

    /// Returns the active byte footprint (`len * row_stride_bytes`).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.len * self.row_stride_bytes
    }

    /// Returns the total allocated heap capacity in bytes.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.capacity()
    }

    /// Exposes the initialized portion of the slab as raw padded bytes suitable for snapshots.
    #[inline]
    pub fn as_raw_bytes(&self) -> &[u8] {
        &self.buffer.as_slice()[..self.len * self.row_stride_bytes]
    }

    /// Appends a vector into the next dense [`InternalId`] slot, growing the slab if full.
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
            self.reserve_total(new_cap)?;
        }
        let id = self.len as InternalId;
        self.write_row(id, vector);
        self.len += 1;
        Ok(id)
    }

    /// Returns a zero-copy FP32 slice for `id`, or `None` if out of bounds.
    #[inline]
    pub fn get_vector(&self, id: InternalId) -> Option<&[f32]> {
        let idx = id as usize;
        if idx >= self.len {
            return None;
        }
        let byte_offset = idx * self.row_stride_bytes;
        // SAFETY: `self.buffer` is 64-byte aligned (hence 4-byte aligned), `byte_offset` is a
        // multiple of 64, and `byte_offset + self.dim * 4 <= self.len * self.row_stride_bytes`.
        unsafe {
            let ptr = self.buffer.as_ptr().add(byte_offset).cast::<f32>();
            Some(slice::from_raw_parts(ptr, self.dim))
        }
    }

    /// Ensures the slab can hold at least `total_capacity` vectors.
    pub fn reserve_total(&mut self, total_capacity: usize) -> Result<()> {
        if total_capacity <= self.capacity {
            return Ok(());
        }
        if total_capacity > u32::MAX as usize {
            return Err(LocusError::CapacityExceeded {
                max: u32::MAX as usize,
            });
        }
        let new_bytes = total_capacity.checked_mul(self.row_stride_bytes).ok_or(
            LocusError::CapacityExceeded {
                max: isize::MAX as usize,
            },
        )?;
        self.buffer.grow(new_bytes)?;
        self.capacity = total_capacity;
        Ok(())
    }

    #[inline]
    fn write_row(&mut self, id: InternalId, vector: &[f32]) {
        let byte_offset = (id as usize) * self.row_stride_bytes;
        // SAFETY: caller validated `id < self.capacity` and `vector.len() == self.dim`.
        // Alignment is guaranteed because base and row stride are 64-byte aligned.
        let dst = unsafe {
            let ptr = self.buffer.as_mut_ptr().add(byte_offset).cast::<f32>();
            slice::from_raw_parts_mut(ptr, self.dim)
        };
        dst.copy_from_slice(vector);
        if self.normalize_cosine {
            normalize_in_place(dst);
        }
    }
}

impl VectorStorage for AlignedVectorSlab {
    #[inline]
    fn dimension(&self) -> usize {
        self.dim
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn quantization(&self) -> QuantizationMode {
        QuantizationMode::Fp32
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push(&mut self, vector: &[f32]) -> Result<InternalId> {
        self.insert(vector)
    }

    fn set(&mut self, id: InternalId, vector: &[f32]) -> Result<()> {
        if id as usize >= self.len {
            return Err(LocusError::InternalIdNotFound(id));
        }
        validate_vector(vector, self.dim)?;
        self.write_row(id, vector);
        Ok(())
    }

    #[inline]
    fn get_fp32(&self, id: InternalId) -> Option<&[f32]> {
        self.get_vector(id)
    }

    #[inline]
    fn distance(&self, id: InternalId, query: &[f32]) -> Option<f32> {
        if query.len() != self.dim {
            return None;
        }
        let stored = self.get_vector(id)?;
        if self.normalize_cosine {
            let q_norm = l2_norm(query);
            if q_norm == 0.0 {
                Some(1.0)
            } else {
                Some(1.0 - (self.kernel.dot(stored, query) / q_norm))
            }
        } else {
            Some(self.kernel.distance(stored, query))
        }
    }

    #[inline]
    fn approx_distance(&self, id: InternalId, query: &[f32]) -> Option<f32> {
        self.distance(id, query)
    }

    #[inline]
    fn approx_distance_pair(&self, a: InternalId, b: InternalId) -> Option<f32> {
        let va = self.get_vector(a)?;
        let vb = self.get_vector(b)?;
        if self.normalize_cosine {
            Some(1.0 - self.kernel.dot(va, vb))
        } else {
            Some(self.kernel.distance(va, vb))
        }
    }

    #[inline]
    fn raw_bytes(&self) -> usize {
        self.memory_bytes()
    }

    #[inline]
    fn quantized_bytes(&self) -> usize {
        0
    }
}
