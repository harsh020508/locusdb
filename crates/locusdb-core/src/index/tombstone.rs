//! Tombstone bitset tracking soft-deleted internal slot IDs for HNSW graphs.
//!
//! Wraps [`RoaringBitmap`] for compact memory usage and fast $O(1)$ membership
//! checks during graph traversal and filtered scans. Deleted nodes remain
//! traversable as routing hops so graph connectivity never degrades, while
//! being excluded from returned top-$k$ result heaps.

use std::io::Cursor;

use roaring::RoaringBitmap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::InternalId;

/// Compact set of logically deleted (tombstoned) [`InternalId`]s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TombstoneSet {
    bitmap: RoaringBitmap,
}

impl TombstoneSet {
    /// Creates an empty tombstone set.
    pub fn new() -> Self {
        Self {
            bitmap: RoaringBitmap::new(),
        }
    }

    /// Creates a tombstone set initialized from an existing [`RoaringBitmap`].
    pub fn from_bitmap(bitmap: RoaringBitmap) -> Self {
        Self { bitmap }
    }

    /// Marks `id` as deleted. Returns `true` if it was not already deleted.
    #[inline]
    pub fn mark_deleted(&mut self, id: InternalId) -> bool {
        self.bitmap.insert(id)
    }

    /// Clears the tombstone for `id`. Returns `true` if it was previously deleted.
    #[inline]
    pub fn clear_deleted(&mut self, id: InternalId) -> bool {
        self.bitmap.remove(id)
    }

    /// Returns `true` if `id` is currently marked as deleted.
    #[inline]
    pub fn is_deleted(&self, id: InternalId) -> bool {
        self.bitmap.contains(id)
    }

    /// Returns the number of soft-deleted nodes.
    #[inline]
    pub fn deleted_count(&self) -> usize {
        self.bitmap.len() as usize
    }

    /// Returns `true` if no nodes are currently marked as deleted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bitmap.is_empty()
    }

    /// Returns the fraction of deleted nodes in `[0.0, 1.0]`.
    #[inline]
    pub fn deleted_ratio(&self, total_nodes: usize) -> f32 {
        if total_nodes == 0 {
            return 0.0;
        }
        (self.bitmap.len() as f64 / total_nodes as f64).clamp(0.0, 1.0) as f32
    }

    /// Removes all tombstones.
    pub fn clear(&mut self) {
        self.bitmap.clear();
    }

    /// Exposes the underlying [`RoaringBitmap`] for fast bitmap operations.
    #[inline]
    pub fn bitmap(&self) -> &RoaringBitmap {
        &self.bitmap
    }

    /// Consumes the wrapper and returns the underlying [`RoaringBitmap`].
    pub fn into_bitmap(self) -> RoaringBitmap {
        self.bitmap
    }

    /// Iterates over all deleted [`InternalId`]s in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = InternalId> + '_ {
        self.bitmap.iter()
    }

    /// Estimated heap memory consumed by the bitmap in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.bitmap.serialized_size()
    }

    /// Serializes the bitmap using roaring's portable binary format.
    pub fn to_bytes(&self) -> std::io::Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(self.bitmap.serialized_size());
        self.bitmap.serialize_into(&mut buf)?;
        Ok(buf)
    }

    /// Deserializes a bitmap previously produced by [`TombstoneSet::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> std::io::Result<Self> {
        let bitmap = RoaringBitmap::deserialize_from(Cursor::new(bytes))?;
        Ok(Self { bitmap })
    }
}

impl Serialize for TombstoneSet {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let bytes = self.to_bytes().map_err(serde::ser::Error::custom)?;
        bytes.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TombstoneSet {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        Self::from_bytes(&bytes).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_clear_and_ratio() {
        let mut ts = TombstoneSet::new();
        assert!(ts.is_empty());
        assert_eq!(ts.deleted_count(), 0);
        assert_eq!(ts.deleted_ratio(0), 0.0);
        assert_eq!(ts.deleted_ratio(10), 0.0);

        assert!(ts.mark_deleted(3));
        assert!(!ts.mark_deleted(3));
        assert!(ts.mark_deleted(7));
        assert!(ts.is_deleted(3));
        assert!(ts.is_deleted(7));
        assert!(!ts.is_deleted(4));
        assert_eq!(ts.deleted_count(), 2);
        assert!((ts.deleted_ratio(10) - 0.2).abs() < 1e-6);

        assert!(ts.clear_deleted(3));
        assert!(!ts.clear_deleted(3));
        assert!(!ts.is_deleted(3));
        assert_eq!(ts.deleted_count(), 1);
    }

    #[test]
    fn serde_bincode_and_json_round_trip() {
        let mut ts = TombstoneSet::new();
        for id in [0, 5, 42, 1024, 65_537] {
            ts.mark_deleted(id);
        }

        let bin = bincode::serialize(&ts).unwrap();
        let decoded_bin: TombstoneSet = bincode::deserialize(&bin).unwrap();
        assert_eq!(decoded_bin, ts);

        let json = serde_json::to_string(&ts).unwrap();
        let decoded_json: TombstoneSet = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded_json, ts);
    }
}
