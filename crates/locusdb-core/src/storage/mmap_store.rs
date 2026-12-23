//! Zero-copy `mmap`-backed FP32 vector store implementing [`VectorStorage`].
//!
//! Combines an optional immutable [`MmapSnapshot`] base slab (zero-copy `&[f32]` reads)
//! with an in-memory overlay for appends and in-place overwrites occurring after snapshot open.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::error::{LocusError, Result};
use crate::storage::snapshot::MmapSnapshot;
use crate::traits::VectorStorage;
use crate::types::{InternalId, Metric, QuantizationMode};

/// Read-mostly vector store serving snapshot vectors directly out of an `mmap` page mapping
/// without copying them onto the Rust heap.
pub struct MmapVectorStore {
    dim: usize,
    metric: Metric,
    quant: QuantizationMode,
    snapshot: Option<Arc<MmapSnapshot>>,
    mapped_count: usize,
    /// Vectors appended beyond `mapped_count`.
    overlay: Vec<Vec<f32>>,
    /// In-place updates targeting slots `< mapped_count` so the immutable mmap is untouched.
    overrides: BTreeMap<InternalId, Vec<f32>>,
}

impl MmapVectorStore {
    /// Creates an empty in-memory-backed store with no snapshot attached.
    pub fn new(dim: usize, metric: Metric, quant: QuantizationMode) -> Result<Self> {
        if dim == 0 {
            return Err(LocusError::InvalidConfig("dimension must be > 0".into()));
        }
        Ok(Self {
            dim,
            metric,
            quant,
            snapshot: None,
            mapped_count: 0,
            overlay: Vec::new(),
            overrides: BTreeMap::new(),
        })
    }

    /// Creates a store backed directly by an [`MmapSnapshot`] with zero-copy FP32 access.
    pub fn from_snapshot(snapshot: Arc<MmapSnapshot>) -> Self {
        let header = snapshot.header();
        let dim = header.dim as usize;
        let metric = header.metric;
        let quant = header.quant;
        let mapped_count = header.count as usize;
        Self {
            dim,
            metric,
            quant,
            snapshot: Some(snapshot),
            mapped_count,
            overlay: Vec::new(),
            overrides: BTreeMap::new(),
        }
    }

    /// Returns the number of slots currently backed directly by the `mmap` slab.
    pub fn mapped_count(&self) -> usize {
        self.mapped_count
    }

    /// Returns the number of appended overlay slots not yet compacted into a snapshot.
    pub fn overlay_count(&self) -> usize {
        self.overlay.len()
    }

    /// Returns the number of overridden mapped slots.
    pub fn override_count(&self) -> usize {
        self.overrides.len()
    }

    /// Drops the attached `mmap` reference if held.
    ///
    /// On Windows, releasing all references to the snapshot mapping is required before
    /// unlinking or replacing the underlying `.locus` file.
    pub fn detach_snapshot(&mut self) -> Option<Arc<MmapSnapshot>> {
        self.mapped_count = 0;
        self.snapshot.take()
    }

    fn compute_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            Metric::Cosine => cosine_distance_scalar(a, b),
            Metric::Dot => -dot_scalar(a, b),
            Metric::L2 => l2_squared_scalar(a, b),
        }
    }
}

impl VectorStorage for MmapVectorStore {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn quantization(&self) -> QuantizationMode {
        self.quant
    }

    fn len(&self) -> usize {
        self.mapped_count + self.overlay.len()
    }

    fn push(&mut self, vector: &[f32]) -> Result<InternalId> {
        if vector.len() != self.dim {
            return Err(LocusError::InvalidDimension {
                expected: self.dim,
                actual: vector.len(),
            });
        }
        let next_id = u32::try_from(self.len()).map_err(|_| LocusError::CapacityExceeded {
            max: u32::MAX as usize,
        })?;
        self.overlay.push(vector.to_vec());
        Ok(next_id)
    }

    fn set(&mut self, id: InternalId, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dim {
            return Err(LocusError::InvalidDimension {
                expected: self.dim,
                actual: vector.len(),
            });
        }
        let idx = id as usize;
        if idx < self.mapped_count {
            self.overrides.insert(id, vector.to_vec());
            Ok(())
        } else if let Some(slot) = self.overlay.get_mut(idx - self.mapped_count) {
            slot.copy_from_slice(vector);
            Ok(())
        } else {
            Err(LocusError::InternalIdNotFound(id))
        }
    }

    fn get_fp32(&self, id: InternalId) -> Option<&[f32]> {
        let idx = id as usize;
        if idx < self.mapped_count {
            if let Some(ov) = self.overrides.get(&id) {
                return Some(ov.as_slice());
            }
            return self.snapshot.as_ref()?.get_vector(idx);
        }
        self.overlay.get(idx - self.mapped_count).map(Vec::as_slice)
    }

    fn distance(&self, id: InternalId, query: &[f32]) -> Option<f32> {
        if query.len() != self.dim {
            return None;
        }
        let vec = self.get_fp32(id)?;
        Some(self.compute_distance(vec, query))
    }

    fn approx_distance(&self, id: InternalId, query: &[f32]) -> Option<f32> {
        self.distance(id, query)
    }

    fn approx_distance_pair(&self, a: InternalId, b: InternalId) -> Option<f32> {
        let va = self.get_fp32(a)?;
        let vb = self.get_fp32(b)?;
        Some(self.compute_distance(va, vb))
    }

    fn raw_bytes(&self) -> usize {
        let mapped = self.snapshot.as_ref().map(|s| s.slab_bytes()).unwrap_or(0);
        let overlay = self.overlay.len() * self.dim * std::mem::size_of::<f32>();
        let overrides = self.overrides.len() * self.dim * std::mem::size_of::<f32>();
        mapped + overlay + overrides
    }

    fn quantized_bytes(&self) -> usize {
        0
    }
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

#[inline]
fn cosine_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        1.0
    } else {
        1.0 - (dot / denom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::snapshot::{snapshot_filename, write_snapshot, SnapshotData};
    use crate::types::{Metadata, PointRecord};
    use tempfile::tempdir;

    #[test]
    fn mmap_store_zero_copy_and_overlay() {
        let dir = tempdir().unwrap();
        let snap_path = dir.path().join(snapshot_filename(10));
        let records = vec![
            PointRecord {
                id: 1,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: Metadata::new(),
                text: None,
            },
            PointRecord {
                id: 2,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: Metadata::new(),
                text: None,
            },
        ];
        let data = SnapshotData::from_records(10, 4, Metric::L2, QuantizationMode::Fp32, &records)
            .unwrap();
        write_snapshot(&snap_path, &data).unwrap();

        let snap = Arc::new(MmapSnapshot::open(&snap_path).unwrap());
        let expected_ptr = snap.get_vector(0).unwrap().as_ptr();

        let mut store = MmapVectorStore::from_snapshot(snap);
        assert_eq!(store.len(), 2);
        assert_eq!(store.mapped_count(), 2);
        // Zero-copy pointer equality into the mmap region.
        assert_eq!(store.get_fp32(0).unwrap().as_ptr(), expected_ptr);
        assert_eq!(store.distance(0, &[1.0, 0.0, 0.0, 0.0]), Some(0.0));
        assert_eq!(store.distance(1, &[1.0, 0.0, 0.0, 0.0]), Some(2.0));

        // Append into overlay.
        let id2 = store.push(&[0.0, 0.0, 1.0, 0.0]).unwrap();
        assert_eq!(id2, 2);
        assert_eq!(store.len(), 3);
        assert_eq!(store.overlay_count(), 1);
        assert_eq!(store.get_fp32(2), Some(&[0.0, 0.0, 1.0, 0.0][..]));

        // Override mapped slot without mutating mmap.
        store.set(0, &[0.5, 0.5, 0.0, 0.0]).unwrap();
        assert_eq!(store.override_count(), 1);
        assert_eq!(store.get_fp32(0), Some(&[0.5, 0.5, 0.0, 0.0][..]));
        assert_eq!(store.approx_distance_pair(0, 1), Some(0.5));
        assert!(store.set(99, &[0.0, 0.0, 0.0, 0.0]).is_err());

        // Detach and drop so Windows releases the snapshot file immediately.
        let detached = store.detach_snapshot().unwrap();
        drop(detached);
        std::fs::remove_file(&snap_path).unwrap();
    }
}
