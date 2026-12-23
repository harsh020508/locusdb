//! **WP-5:** Collection orchestrator, LocusDb manager, adaptive query planner,
//! hybrid fusion, and concurrent MRSW operations with automatic compaction.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::RwLock;
use roaring::RoaringBitmap;

use crate::error::{LocusError, Result};
use crate::filter::planner::{AdaptivePlanner, ExecutionPlan, PlanExplanation};
use crate::filter::RoaringMetadataIndex;
use crate::index::{BruteForceIndex, HnswIndex};
use crate::simd::dispatch::SimdDistanceKernel;
use crate::simd::quantizer::{BinaryVectorSlab, Sq8Quantizer, Sq8VectorSlab};
use crate::simd::slab::AlignedVectorSlab;
use crate::storage::{compact_records, recover_state, FsyncMode, WriteAheadLog};
use crate::text::{fuse_results, Bm25Index};
use crate::traits::{DistanceKernel, MetadataIndex, TextIndex, VectorIndex, WalStorage};
use crate::types::{
    CollectionConfig, CollectionStats, ExternalId, InternalId, Lsn, Metadata, PointRecord,
    QuantizationMode, SearchHit, SearchRequest, WalOp,
};

// Automatic compaction triggers when tombstone ratio exceeds 20% and deleted count >= 64
const AUTO_COMPACT_RATIO_THRESHOLD: f32 = 0.20;
const AUTO_COMPACT_MIN_DELETED: usize = 64;

/// Internal state protected by RwLock for MRSW concurrency
struct CollectionInner {
    config: CollectionConfig,
    data_dir: Option<PathBuf>,

    // ID mapping
    id_map: BTreeMap<ExternalId, InternalId>,
    next_internal_id: InternalId,

    // Vector storage (FP32 + quantized)
    fp32_slab: AlignedVectorSlab,
    sq8_slab: Option<Sq8VectorSlab>,
    binary_slab: Option<BinaryVectorSlab>,

    // Indexes
    hnsw: HnswIndex,
    metadata_index: RoaringMetadataIndex,
    text_index: Bm25Index,

    // Live point payloads (metadata and source text) keyed by internal slot
    metadata_store: BTreeMap<InternalId, Metadata>,
    text_store: BTreeMap<InternalId, String>,

    // Tombstones (deleted but not yet compacted)
    tombstones: RoaringBitmap,

    // WAL
    wal: Option<WriteAheadLog>,
    wal_lsn: Lsn,

    // Distance kernel
    kernel: SimdDistanceKernel,

    // Query planner
    planner: AdaptivePlanner,
}

/// Thread-safe collection handle
#[derive(Clone)]
pub struct Collection {
    inner: Arc<RwLock<CollectionInner>>,
}

impl Collection {
    /// Opens a collection in-memory without persistence
    pub fn open(config: CollectionConfig) -> Result<Self> {
        config.validate()?;

        let fp32_slab = AlignedVectorSlab::with_cosine_normalization(
            config.dimension,
            config.metric,
            0,
            config.metric == crate::types::Metric::Cosine,
        )?;

        let hnsw = HnswIndex::new(config.hnsw)?;
        let metadata_index = RoaringMetadataIndex::new();
        let text_index = Bm25Index::new();
        let kernel = SimdDistanceKernel::new(config.metric);
        let planner = AdaptivePlanner::with_threshold(config.filter_exact_threshold);

        let inner = CollectionInner {
            config,
            data_dir: None,
            id_map: BTreeMap::new(),
            next_internal_id: 0,
            fp32_slab,
            sq8_slab: None,
            binary_slab: None,
            hnsw,
            metadata_index,
            text_index,
            metadata_store: BTreeMap::new(),
            text_store: BTreeMap::new(),
            tombstones: RoaringBitmap::new(),
            wal: None,
            wal_lsn: 0,
            kernel,
            planner,
        };

        Ok(Self {
            inner: Arc::new(RwLock::new(inner)),
        })
    }

    /// Opens or creates a collection persisted at the given directory
    pub fn open_at(data_dir: impl AsRef<Path>, config: CollectionConfig) -> Result<Self> {
        config.validate()?;
        let data_dir = data_dir.as_ref();

        // Create directory if it doesn't exist
        fs::create_dir_all(data_dir)?;

        // Check for existing config
        let config_path = data_dir.join("config.json");
        if config_path.exists() {
            let stored_json = fs::read_to_string(&config_path)?;
            let stored_config: CollectionConfig = serde_json::from_str(&stored_json)?;

            // Validate compatibility
            if stored_config.name != config.name {
                return Err(LocusError::InvalidConfig(format!(
                    "config mismatch: stored name '{}', provided '{}'",
                    stored_config.name, config.name
                )));
            }
            if stored_config.dimension != config.dimension {
                return Err(LocusError::InvalidDimension {
                    expected: stored_config.dimension,
                    actual: config.dimension,
                });
            }
            if stored_config.metric != config.metric {
                return Err(LocusError::InvalidConfig(format!(
                    "metric mismatch: stored {:?}, provided {:?}",
                    stored_config.metric, config.metric
                )));
            }
        } else {
            // Write config for new collection
            let config_json = serde_json::to_string_pretty(&config)?;
            fs::write(&config_path, config_json)?;
        }

        // Recover from snapshot + WAL
        let fsync_mode = if config.wal_sync_on_write {
            FsyncMode::EveryWrite
        } else {
            FsyncMode::GroupCommit
        };
        let recovered = recover_state(data_dir, fsync_mode)?;

        let mut fp32_slab = if let Some(ref snap) = recovered.snapshot {
            // Load from snapshot
            let count = snap.header().count as usize;
            let mut slab = AlignedVectorSlab::with_cosine_normalization(
                config.dimension,
                config.metric,
                count,
                config.metric == crate::types::Metric::Cosine,
            )?;

            for row in 0..count {
                let vec = snap.get_vector(row).ok_or_else(|| {
                    LocusError::SnapshotCorrupt(format!("missing vector at row {}", row))
                })?;
                slab.insert(vec)?;
            }
            slab
        } else {
            AlignedVectorSlab::with_cosine_normalization(
                config.dimension,
                config.metric,
                0,
                config.metric == crate::types::Metric::Cosine,
            )?
        };

        let mut id_map = BTreeMap::new();
        let mut metadata_index = RoaringMetadataIndex::new();
        let mut text_index = Bm25Index::new();
        let mut metadata_store = BTreeMap::new();
        let mut text_store = BTreeMap::new();

        // Replay snapshot base
        if let Some(snap) = &recovered.snapshot {
            for row in 0..(snap.header().count as usize) {
                let external_id = snap.external_id(row).ok_or_else(|| {
                    LocusError::SnapshotCorrupt(format!("missing external_id at row {}", row))
                })?;
                let metadata = snap.metadata(row).ok_or_else(|| {
                    LocusError::SnapshotCorrupt(format!("missing metadata at row {}", row))
                })?;
                let text_opt = snap.text(row).ok_or_else(|| {
                    LocusError::SnapshotCorrupt(format!("missing text at row {}", row))
                })?;

                let internal_id = row as InternalId;
                id_map.insert(external_id, internal_id);
                metadata_index.insert(internal_id, metadata)?;
                metadata_store.insert(internal_id, metadata.clone());
                if let Some(text) = text_opt {
                    text_index.index_document(internal_id, text)?;
                    text_store.insert(internal_id, text.to_string());
                }
            }
        }

        let mut next_internal_id = fp32_slab.len() as InternalId;

        // Replay WAL
        for entry in recovered.wal_entries {
            match entry.op {
                WalOp::Insert => {
                    let record: PointRecord = bincode::deserialize(&entry.payload)?;

                    // Handle upsert: remove old slot if exists
                    if let Some(&old_id) = id_map.get(&record.id) {
                        // Don't reuse slot - tombstone the old one
                        metadata_index.remove(old_id)?;
                        metadata_store.remove(&old_id);
                        text_index.remove_document(old_id)?;
                        text_store.remove(&old_id);
                    }

                    // Insert at new slot
                    let internal_id = fp32_slab.insert(&record.vector)?;
                    id_map.insert(record.id, internal_id);
                    metadata_index.insert(internal_id, &record.metadata)?;
                    metadata_store.insert(internal_id, record.metadata.clone());
                    if let Some(ref text) = record.text {
                        text_index.index_document(internal_id, text)?;
                        text_store.insert(internal_id, text.clone());
                    }

                    if internal_id >= next_internal_id {
                        next_internal_id = internal_id + 1;
                    }
                }
                WalOp::Delete => {
                    if entry.payload.len() != 8 {
                        return Err(LocusError::CorruptWal {
                            lsn: entry.lsn,
                            reason: format!(
                                "delete payload length {}, expected 8",
                                entry.payload.len()
                            ),
                        });
                    }
                    let external_id =
                        u64::from_le_bytes(entry.payload[..8].try_into().map_err(|_| {
                            LocusError::CorruptWal {
                                lsn: entry.lsn,
                                reason: "failed to decode delete external_id".to_string(),
                            }
                        })?);

                    if let Some(&internal_id) = id_map.get(&external_id) {
                        id_map.remove(&external_id);
                        metadata_index.remove(internal_id)?;
                        metadata_store.remove(&internal_id);
                        text_index.remove_document(internal_id)?;
                        text_store.remove(&internal_id);
                        // Mark as tombstone for later compaction
                    }
                }
                WalOp::Checkpoint => {
                    // No-op during recovery
                }
            }
        }

        // Rebuild HNSW from recovered state
        let mut hnsw = HnswIndex::new(config.hnsw)?;
        for (&_ext_id, &int_id) in &id_map {
            if let Some(vec) = fp32_slab.get_vector(int_id) {
                hnsw.insert(int_id, vec, &fp32_slab)?;
            }
        }

        let kernel = SimdDistanceKernel::new(config.metric);
        let planner = AdaptivePlanner::with_threshold(config.filter_exact_threshold);

        let wal = recovered.wal;
        let wal_lsn = if let Some(ref snap) = recovered.snapshot {
            snap.header().lsn
        } else {
            0
        };

        let inner = CollectionInner {
            config,
            data_dir: Some(data_dir.to_path_buf()),
            id_map,
            next_internal_id,
            fp32_slab,
            sq8_slab: None,
            binary_slab: None,
            hnsw,
            metadata_index,
            text_index,
            metadata_store,
            text_store,
            tombstones: RoaringBitmap::new(),
            wal: Some(wal),
            wal_lsn,
            kernel,
            planner,
        };

        Ok(Self {
            inner: Arc::new(RwLock::new(inner)),
        })
    }

    /// Returns the collection configuration
    pub fn config(&self) -> CollectionConfig {
        self.inner.read().config.clone()
    }

    /// Returns the collection data directory
    pub fn data_dir(&self) -> Option<PathBuf> {
        self.inner.read().data_dir.clone()
    }

    /// Inserts or updates a single record
    pub fn upsert(&self, record: PointRecord) -> Result<()> {
        let mut inner = self.inner.write();
        inner.upsert_internal(record)?;
        inner.maybe_auto_compact()?;
        Ok(())
    }

    /// Inserts or updates a batch of records with chunked locking
    pub fn upsert_batch(&self, records: Vec<PointRecord>) -> Result<usize> {
        if records.is_empty() {
            return Ok(0);
        }

        // Validate all records first (without holding lock)
        for rec in &records {
            if rec.vector.len() != self.config().dimension {
                return Err(LocusError::InvalidDimension {
                    expected: self.config().dimension,
                    actual: rec.vector.len(),
                });
            }
        }

        // Use rayon for parallel normalization/validation prep (if needed)
        use rayon::prelude::*;
        let prepared: Vec<_> = records
            .into_par_iter()
            .map(|mut rec| {
                // Pre-normalize if cosine
                if self.config().metric == crate::types::Metric::Cosine {
                    crate::simd::dispatch::normalize_in_place(&mut rec.vector);
                }
                rec
            })
            .collect();

        // Batch insert with chunked locking (256 at a time to avoid starving readers)
        const BATCH_CHUNK_SIZE: usize = 256;
        let mut inserted = 0;

        for chunk in prepared.chunks(BATCH_CHUNK_SIZE) {
            let mut inner = self.inner.write();
            for record in chunk {
                inner.upsert_internal(record.clone())?;
                inserted += 1;
            }
            // Release lock between chunks
        }

        // Check auto-compact after entire batch
        {
            let mut inner = self.inner.write();
            inner.maybe_auto_compact()?;
        }

        Ok(inserted)
    }

    /// Deletes a record by external ID
    pub fn delete(&self, external_id: ExternalId) -> Result<bool> {
        let mut inner = self.inner.write();
        let deleted = inner.delete_internal(external_id)?;
        if deleted {
            inner.maybe_auto_compact()?;
        }
        Ok(deleted)
    }

    /// Retrieves a record by external ID
    pub fn get(&self, external_id: ExternalId) -> Result<Option<PointRecord>> {
        let inner = self.inner.read();
        inner.get_internal(external_id)
    }

    /// Executes a search query
    pub fn search(&self, request: &SearchRequest) -> Result<Vec<SearchHit>> {
        let inner = self.inner.read();
        inner.search_internal(request)
    }

    /// Explains the query plan that `search` would select for `request`.
    pub fn explain_search(&self, request: &SearchRequest) -> Result<PlanExplanation> {
        let inner = self.inner.read();
        inner.explain_search_internal(request)
    }

    /// Samples up to `limit.min(1000)` live (non-tombstoned) point records.
    pub fn sample_points(&self, limit: usize) -> Vec<PointRecord> {
        let inner = self.inner.read();
        let limit = limit.min(1000);
        let mut samples = Vec::with_capacity(limit.min(inner.id_map.len()));

        for (&external_id, &internal_id) in &inner.id_map {
            if samples.len() >= limit {
                break;
            }
            if inner.tombstones.contains(internal_id) {
                continue;
            }
            let Some(vector) = inner.fp32_slab.get_vector(internal_id) else {
                continue;
            };
            samples.push(PointRecord {
                id: external_id,
                vector: vector.to_vec(),
                metadata: inner
                    .metadata_store
                    .get(&internal_id)
                    .cloned()
                    .unwrap_or_default(),
                text: inner.text_store.get(&internal_id).cloned(),
            });
        }

        samples
    }

    /// Triggers manual compaction (purges tombstones, rebuilds indexes)
    pub fn compact(&self) -> Result<()> {
        let mut inner = self.inner.write();
        inner.compact_internal()
    }

    /// Flushes WAL to disk
    pub fn flush(&self) -> Result<()> {
        let mut inner = self.inner.write();
        if let Some(ref mut wal) = inner.wal {
            wal.sync()?;
        }
        Ok(())
    }

    /// Returns collection statistics
    pub fn stats(&self) -> CollectionStats {
        let inner = self.inner.read();
        inner.stats_internal()
    }
}

impl CollectionInner {
    fn upsert_internal(&mut self, record: PointRecord) -> Result<()> {
        // Validate
        if record.vector.len() != self.config.dimension {
            return Err(LocusError::InvalidDimension {
                expected: self.config.dimension,
                actual: record.vector.len(),
            });
        }

        // Log to WAL first
        if let Some(ref mut wal) = self.wal {
            let payload = bincode::serialize(&record)?;
            self.wal_lsn = wal.append(WalOp::Insert, &payload)?;
        }

        // Handle upsert: tombstone old slot if exists
        if let Some(&old_internal_id) = self.id_map.get(&record.id) {
            self.tombstones.insert(old_internal_id);
            self.hnsw.delete(old_internal_id)?;
            self.metadata_index.remove(old_internal_id)?;
            self.metadata_store.remove(&old_internal_id);
            self.text_index.remove_document(old_internal_id)?;
            self.text_store.remove(&old_internal_id);
        }

        // Insert new vector
        let internal_id = self.fp32_slab.insert(&record.vector)?;
        self.id_map.insert(record.id, internal_id);

        // Update quantized slabs if enabled
        self.update_quantization(&record.vector, internal_id)?;

        // Insert into HNSW
        self.hnsw
            .insert(internal_id, &record.vector, &self.fp32_slab)?;

        // Index and store metadata
        self.metadata_index.insert(internal_id, &record.metadata)?;
        self.metadata_store.insert(internal_id, record.metadata);

        // Index and store text
        if let Some(ref text) = record.text {
            self.text_index.index_document(internal_id, text)?;
            self.text_store.insert(internal_id, text.clone());
        }

        if internal_id >= self.next_internal_id {
            self.next_internal_id = internal_id + 1;
        }

        Ok(())
    }

    fn update_quantization(&mut self, vector: &[f32], internal_id: InternalId) -> Result<()> {
        match self.config.quantization {
            QuantizationMode::Fp32 => {
                // No quantization needed
            }
            QuantizationMode::Sq8 => {
                if self.sq8_slab.is_none() {
                    // Initialize quantizer
                    let quantizer = Sq8Quantizer::fit_slab(&self.fp32_slab)?;
                    let mut slab = Sq8VectorSlab::new(
                        quantizer,
                        self.config.metric,
                        self.fp32_slab.capacity(),
                    )?;

                    // Encode all existing vectors
                    for id in 0..self.fp32_slab.len() as InternalId {
                        if let Some(vec) = self.fp32_slab.get_vector(id) {
                            slab.insert(vec)?;
                        }
                    }
                    self.sq8_slab = Some(slab);
                } else if let Some(ref mut slab) = self.sq8_slab {
                    // Note: quantizer bounds are immutable after creation,
                    // so we just encode with existing bounds
                    if internal_id as usize >= slab.len() {
                        slab.insert(vector)?;
                    } else {
                        slab.set(internal_id, vector)?;
                    }
                }
            }
            QuantizationMode::Binary => {
                if self.binary_slab.is_none() {
                    let mut slab = BinaryVectorSlab::new(
                        self.config.dimension,
                        self.config.metric,
                        self.fp32_slab.capacity(),
                    )?;

                    // Encode all existing vectors
                    for id in 0..self.fp32_slab.len() as InternalId {
                        if let Some(vec) = self.fp32_slab.get_vector(id) {
                            slab.insert(vec)?;
                        }
                    }
                    self.binary_slab = Some(slab);
                } else if let Some(ref mut slab) = self.binary_slab {
                    if internal_id as usize >= slab.len() {
                        slab.insert(vector)?;
                    } else {
                        slab.set(internal_id, vector)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn delete_internal(&mut self, external_id: ExternalId) -> Result<bool> {
        let Some(&internal_id) = self.id_map.get(&external_id) else {
            return Ok(false);
        };

        // Log to WAL
        if let Some(ref mut wal) = self.wal {
            let payload = external_id.to_le_bytes();
            self.wal_lsn = wal.append(WalOp::Delete, &payload)?;
        }

        // Remove from indexes and payload stores
        self.id_map.remove(&external_id);
        self.hnsw.delete(internal_id)?;
        self.metadata_index.remove(internal_id)?;
        self.metadata_store.remove(&internal_id);
        self.text_index.remove_document(internal_id)?;
        self.text_store.remove(&internal_id);

        // Add to tombstones
        self.tombstones.insert(internal_id);

        Ok(true)
    }

    fn get_internal(&self, external_id: ExternalId) -> Result<Option<PointRecord>> {
        let Some(&internal_id) = self.id_map.get(&external_id) else {
            return Ok(None);
        };

        if self.tombstones.contains(internal_id) {
            return Ok(None);
        }

        let vector = self
            .fp32_slab
            .get_vector(internal_id)
            .ok_or(LocusError::InternalIdNotFound(internal_id))?
            .to_vec();

        // Get stored metadata and source text
        let metadata = self
            .metadata_store
            .get(&internal_id)
            .cloned()
            .unwrap_or_default();
        let text = self.text_store.get(&internal_id).cloned();

        Ok(Some(PointRecord {
            id: external_id,
            vector,
            metadata,
            text,
        }))
    }

    fn live_bitmap(&self) -> RoaringBitmap {
        let mut live = RoaringBitmap::new();
        for &id in self.id_map.values() {
            if !self.tombstones.contains(id) {
                live.insert(id);
            }
        }
        live
    }

    fn explain_search_internal(&self, request: &SearchRequest) -> Result<PlanExplanation> {
        request.validate(self.config.dimension)?;

        let live_bitmap = self.live_bitmap();
        let total_live = live_bitmap.len() as usize;
        let filter_bitmap = if let Some(ref filter) = request.filter {
            self.metadata_index.evaluate(filter)? & &live_bitmap
        } else {
            live_bitmap
        };
        let matched_count = filter_bitmap.len() as usize;
        let selectivity = if total_live > 0 {
            matched_count as f64 / total_live as f64
        } else {
            0.0
        };
        let base_ef = request.ef_search.unwrap_or(self.config.hnsw.ef_search);
        let has_vector = request.vector.is_some();
        let has_text = request.text.is_some();

        let (plan, dense_plan, ef_search) = if !has_vector && has_text {
            ("bm25_only".to_string(), None, base_ef)
        } else {
            let k = if has_vector && has_text {
                request.top_k.saturating_mul(4).max(64)
            } else {
                request.top_k
            };
            let dense = if request.filter.is_some() {
                self.planner
                    .plan_with_ef(Some(filter_bitmap), total_live, k, base_ef)
            } else {
                ExecutionPlan::UnfilteredHnsw
            };
            let dense_name = dense.plan_name().to_string();
            let effective_ef = match dense {
                ExecutionPlan::OversampledHnswPostFilter { ef_search, .. } => ef_search,
                _ => base_ef,
            };
            if has_vector && has_text {
                ("hybrid".to_string(), Some(dense_name), effective_ef)
            } else {
                (dense_name.clone(), Some(dense_name), effective_ef)
            }
        };

        Ok(PlanExplanation {
            plan,
            dense_plan,
            selectivity,
            matched_count,
            total_live,
            ef_search,
            quantization: self.config.quantization,
        })
    }

    fn search_internal(&self, request: &SearchRequest) -> Result<Vec<SearchHit>> {
        request.validate(self.config.dimension)?;

        // Build live bitmap (non-tombstoned)
        let live_bitmap = self.live_bitmap();
        let total_live = live_bitmap.len() as usize;

        // Evaluate filter
        let filter_bitmap = if let Some(ref filter) = request.filter {
            let candidates = self.metadata_index.evaluate(filter)?;
            candidates & &live_bitmap
        } else {
            live_bitmap.clone()
        };

        // Determine query mode
        let has_vector = request.vector.is_some();
        let has_text = request.text.is_some();

        if !has_vector && !has_text {
            return Err(LocusError::InvalidConfig(
                "search request must include at least vector or text".to_string(),
            ));
        }

        if has_vector && !has_text {
            // Vector-only search
            self.search_vector_only(request, &filter_bitmap, total_live)
        } else if !has_vector && has_text {
            // Text-only search
            self.search_text_only(request, &filter_bitmap)
        } else {
            // Hybrid search
            self.search_hybrid(request, &filter_bitmap, total_live)
        }
    }

    fn search_vector_only(
        &self,
        request: &SearchRequest,
        candidates: &RoaringBitmap,
        total_live: usize,
    ) -> Result<Vec<SearchHit>> {
        let query = request.vector.as_ref().unwrap();
        let ef_search = request.ef_search.unwrap_or(self.config.hnsw.ef_search);
        let rescore_factor = request.rescore_factor.unwrap_or(self.config.rescore_factor);

        // Plan execution
        let plan = if request.filter.is_some() {
            self.planner.plan_with_ef(
                Some(candidates.clone()),
                total_live,
                request.top_k,
                ef_search,
            )
        } else {
            ExecutionPlan::UnfilteredHnsw
        };

        let results =
            self.execute_dense_plan(query, &plan, request.top_k, ef_search, rescore_factor)?;

        // Convert to SearchHits with scores
        self.convert_to_search_hits(results, request, true)
    }

    fn rescore_and_truncate(&self, results: &mut Vec<(InternalId, f32)>, query: &[f32], k: usize) {
        if self.config.quantization != QuantizationMode::Fp32 {
            for (id, dist) in results.iter_mut() {
                if let Some(vec) = self.fp32_slab.get_vector(*id) {
                    *dist = self.kernel.distance(vec, query);
                }
            }
            results.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        results.truncate(k);
    }

    fn execute_dense_plan(
        &self,
        query: &[f32],
        plan: &ExecutionPlan,
        k: usize,
        ef_search: usize,
        rescore_factor: usize,
    ) -> Result<Vec<(InternalId, f32)>> {
        match plan {
            ExecutionPlan::UnfilteredHnsw => {
                // Standard HNSW search with oversampling for rescoring
                let k_search = if self.config.quantization != QuantizationMode::Fp32 {
                    k.saturating_mul(rescore_factor)
                } else {
                    k
                };
                let mut results = self
                    .hnsw
                    .search(query, k_search, ef_search, &self.fp32_slab)?;
                self.rescore_and_truncate(&mut results, query, k);
                Ok(results)
            }
            ExecutionPlan::ExactBitmapScan { candidates, .. } => BruteForceIndex::scan_bitmap(
                query,
                k,
                candidates,
                &self.fp32_slab,
                &self.kernel,
                self.hnsw.tombstones(),
            ),
            ExecutionPlan::AcornFilteredHnsw { candidates, .. } => {
                // ACORN-1 filtered search with oversampling
                let k_search = if self.config.quantization != QuantizationMode::Fp32 {
                    k.saturating_mul(rescore_factor)
                } else {
                    k
                };
                let mut results = self.hnsw.search_filtered(
                    query,
                    k_search,
                    ef_search,
                    candidates,
                    &self.fp32_slab,
                )?;
                self.rescore_and_truncate(&mut results, query, k);
                Ok(results)
            }
            ExecutionPlan::OversampledHnswPostFilter {
                candidates,
                oversample_k,
                ef_search: scaled_ef,
                ..
            } => {
                // Fast unfiltered HNSW with a selectivity-scaled candidate budget,
                // followed by O(1) RoaringBitmap post-filtering.
                let fetch_k = (*oversample_k).max(k);
                let mut results = self
                    .hnsw
                    .search(query, fetch_k, *scaled_ef, &self.fp32_slab)?;
                results
                    .retain(|(id, _)| candidates.contains(*id) && !self.tombstones.contains(*id));

                // Guarantee full results whenever enough matching documents exist.
                if results.len() < k && (candidates.len() as usize) >= k {
                    return BruteForceIndex::scan_bitmap(
                        query,
                        k,
                        candidates,
                        &self.fp32_slab,
                        &self.kernel,
                        self.hnsw.tombstones(),
                    );
                }

                self.rescore_and_truncate(&mut results, query, k);
                Ok(results)
            }
        }
    }

    fn search_text_only(
        &self,
        request: &SearchRequest,
        candidates: &RoaringBitmap,
    ) -> Result<Vec<SearchHit>> {
        let text = request.text.as_ref().unwrap();
        let allowed = if !candidates.is_empty() {
            Some(candidates)
        } else {
            None
        };

        let results = self.text_index.search(text, request.top_k, allowed)?;

        // Convert to SearchHits (scores already higher-is-better)
        self.convert_to_search_hits(results, request, false)
    }

    fn search_hybrid(
        &self,
        request: &SearchRequest,
        candidates: &RoaringBitmap,
        total_live: usize,
    ) -> Result<Vec<SearchHit>> {
        let query_vec = request.vector.as_ref().unwrap();
        let query_text = request.text.as_ref().unwrap();
        let ef_search = request.ef_search.unwrap_or(self.config.hnsw.ef_search);
        let rescore_factor = request.rescore_factor.unwrap_or(self.config.rescore_factor);

        // Run dense search (oversample)
        let dense_k = request.top_k.saturating_mul(4).max(64);
        let plan = if request.filter.is_some() {
            self.planner
                .plan_with_ef(Some(candidates.clone()), total_live, dense_k, ef_search)
        } else {
            ExecutionPlan::UnfilteredHnsw
        };

        let dense_results =
            self.execute_dense_plan(query_vec, &plan, dense_k, ef_search, rescore_factor)?;

        // Run sparse search (oversample)
        let sparse_k = request.top_k.saturating_mul(4).max(64);
        let allowed = if !candidates.is_empty() {
            Some(candidates)
        } else {
            None
        };
        let sparse_results = self.text_index.search(query_text, sparse_k, allowed)?;

        // Fuse results
        let fused = fuse_results(
            &dense_results,
            &sparse_results,
            request.fusion,
            request.top_k,
        );

        // Convert to SearchHits
        self.convert_to_search_hits(fused, request, false)
    }

    fn convert_to_search_hits(
        &self,
        results: Vec<(InternalId, f32)>,
        request: &SearchRequest,
        convert_distance_to_score: bool,
    ) -> Result<Vec<SearchHit>> {
        let mut hits = Vec::with_capacity(results.len());

        for (internal_id, raw_score) in results {
            // Find external ID
            let external_id = self
                .id_map
                .iter()
                .find(|(_, &id)| id == internal_id)
                .map(|(&ext_id, _)| ext_id)
                .ok_or(LocusError::InternalIdNotFound(internal_id))?;

            // Convert distance to score if needed
            let score = if convert_distance_to_score {
                self.config.metric.distance_to_score(raw_score)
            } else {
                raw_score
            };

            // Optionally include stored metadata and text
            let metadata = if request.include_metadata {
                Some(
                    self.metadata_store
                        .get(&internal_id)
                        .cloned()
                        .unwrap_or_default(),
                )
            } else {
                None
            };

            let text = if request.include_text {
                self.text_store.get(&internal_id).cloned()
            } else {
                None
            };

            hits.push(SearchHit {
                id: external_id,
                internal_id,
                score,
                metadata,
                text,
            });
        }

        Ok(hits)
    }

    fn compact_internal(&mut self) -> Result<()> {
        // Collect live IDs
        let live_ids: Vec<InternalId> = self
            .id_map
            .values()
            .copied()
            .filter(|&id| !self.tombstones.contains(id))
            .collect();

        if self.data_dir.is_some() {
            // Persistent compaction with snapshot
            self.compact_with_snapshot()?;
        } else {
            // In-memory compaction
            self.compact_in_memory(&live_ids)?;
        }

        Ok(())
    }

    fn compact_with_snapshot(&mut self) -> Result<()> {
        let data_dir = self.data_dir.as_ref().ok_or_else(|| {
            LocusError::InvalidConfig("cannot snapshot without data_dir".to_string())
        })?;

        // Collect live records
        let mut live_records = Vec::new();
        for (&ext_id, &int_id) in &self.id_map {
            if !self.tombstones.contains(int_id) {
                if let Some(vec) = self.fp32_slab.get_vector(int_id) {
                    live_records.push(PointRecord {
                        id: ext_id,
                        vector: vec.to_vec(),
                        metadata: self
                            .metadata_store
                            .get(&int_id)
                            .cloned()
                            .unwrap_or_default(),
                        text: self.text_store.get(&int_id).cloned(),
                    });
                }
            }
        }

        // Compact records (writes snapshot + updates manifest)
        let wal = self
            .wal
            .as_mut()
            .ok_or_else(|| LocusError::InvalidConfig("cannot compact without WAL".to_string()))?;

        let _compact_result = compact_records(
            data_dir,
            wal,
            self.config.dimension,
            self.config.metric,
            self.config.quantization,
            &live_records,
            self.tombstones.len() as usize,
            self.wal_lsn,
            Vec::new(), // Empty index blob for now
        )?;

        // Rebuild in-memory state from compacted snapshot
        let mut new_fp32 = AlignedVectorSlab::with_cosine_normalization(
            self.config.dimension,
            self.config.metric,
            live_records.len(),
            self.config.metric == crate::types::Metric::Cosine,
        )?;

        let mut new_id_map = BTreeMap::new();
        let mut new_metadata_index = RoaringMetadataIndex::new();
        let mut new_text_index = Bm25Index::new();
        let mut new_metadata_store = BTreeMap::new();
        let mut new_text_store = BTreeMap::new();
        let mut new_hnsw = HnswIndex::new(self.config.hnsw)?;

        for record in live_records.iter() {
            let internal_id = new_fp32.insert(&record.vector)? as InternalId;
            new_id_map.insert(record.id, internal_id);
            new_metadata_index.insert(internal_id, &record.metadata)?;
            new_metadata_store.insert(internal_id, record.metadata.clone());
            if let Some(ref text) = record.text {
                new_text_index.index_document(internal_id, text)?;
                new_text_store.insert(internal_id, text.clone());
            }
            new_hnsw.insert(internal_id, &record.vector, &new_fp32)?;
        }

        // Swap in new state
        self.fp32_slab = new_fp32;
        self.id_map = new_id_map;
        self.metadata_index = new_metadata_index;
        self.text_index = new_text_index;
        self.metadata_store = new_metadata_store;
        self.text_store = new_text_store;
        self.hnsw = new_hnsw;
        self.tombstones.clear();
        self.next_internal_id = live_records.len() as InternalId;

        // Rebuild quantized slabs
        self.sq8_slab = None;
        self.binary_slab = None;

        // WAL truncation already happened in compact_records

        Ok(())
    }

    fn compact_in_memory(&mut self, live_ids: &[InternalId]) -> Result<()> {
        // Rebuild HNSW
        self.hnsw.rebuild(live_ids, &self.fp32_slab)?;

        // Clear tombstones
        self.tombstones.clear();

        Ok(())
    }

    fn maybe_auto_compact(&mut self) -> Result<()> {
        let total_slots = self.fp32_slab.len();
        let deleted_count = self.tombstones.len() as usize;

        if deleted_count < AUTO_COMPACT_MIN_DELETED {
            return Ok(());
        }

        if total_slots == 0 {
            return Ok(());
        }

        // Only compact persistent collections to avoid overhead
        if self.data_dir.is_none() {
            return Ok(());
        }

        let ratio = deleted_count as f32 / total_slots as f32;
        if ratio > AUTO_COMPACT_RATIO_THRESHOLD {
            self.compact_internal()?;
        }

        Ok(())
    }

    fn stats_internal(&self) -> CollectionStats {
        let total_slots = self.fp32_slab.len();
        let deleted_count = self.tombstones.len() as usize;
        // Count only live entries in id_map (not tombstoned)
        let live_count = self
            .id_map
            .values()
            .filter(|&&id| !self.tombstones.contains(id))
            .count();

        let vector_bytes = self.fp32_slab.memory_bytes();
        let quantized_bytes = match self.config.quantization {
            QuantizationMode::Fp32 => vector_bytes,
            QuantizationMode::Sq8 => self
                .sq8_slab
                .as_ref()
                .map(|s| s.memory_bytes())
                .unwrap_or(0),
            QuantizationMode::Binary => self
                .binary_slab
                .as_ref()
                .map(|s| s.memory_bytes())
                .unwrap_or(0),
        };

        let index_bytes = self.hnsw.memory_bytes()
            + self.metadata_index.memory_bytes()
            + self.text_index.memory_bytes();

        let memory_savings_ratio = if quantized_bytes > 0 {
            vector_bytes as f32 / quantized_bytes as f32
        } else {
            1.0
        };

        CollectionStats {
            name: self.config.name.clone(),
            dimension: self.config.dimension,
            metric: self.config.metric,
            quantization: self.config.quantization,
            live_count,
            deleted_count,
            total_slots,
            wal_lsn: self.wal_lsn,
            vector_bytes,
            quantized_bytes,
            index_bytes,
            memory_savings_ratio,
        }
    }
}

/// Multi-collection database manager
#[derive(Clone)]
pub struct LocusDb {
    data_dir: PathBuf,
    collections: Arc<RwLock<BTreeMap<String, Collection>>>,
}

impl LocusDb {
    /// Opens a LocusDb instance at the given directory
    pub fn open(data_dir: impl AsRef<Path>) -> Result<Self> {
        let data_dir = data_dir.as_ref();
        fs::create_dir_all(data_dir)?;

        // Scan for existing collections
        let mut collections = BTreeMap::new();

        for entry in fs::read_dir(data_dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_dir() {
                let config_path = path.join("config.json");
                if config_path.exists() {
                    let config_json = fs::read_to_string(&config_path)?;
                    let config: CollectionConfig = serde_json::from_str(&config_json)?;

                    // Reopen collection
                    let collection = Collection::open_at(&path, config)?;
                    collections.insert(collection.config().name.clone(), collection);
                }
            }
        }

        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            collections: Arc::new(RwLock::new(collections)),
        })
    }

    /// Returns the database data directory
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Creates a new collection
    pub fn create_collection(&self, config: CollectionConfig) -> Result<Collection> {
        // Validate collection name for path traversal
        validate_collection_name(&config.name)?;

        let mut collections = self.collections.write();

        if collections.contains_key(&config.name) {
            return Err(LocusError::InvalidConfig(format!(
                "collection '{}' already exists",
                config.name
            )));
        }

        let collection_dir = self.data_dir.join(&config.name);
        let collection = Collection::open_at(&collection_dir, config.clone())?;

        collections.insert(config.name.clone(), collection.clone());

        Ok(collection)
    }

    /// Retrieves an existing collection
    pub fn get_collection(&self, name: &str) -> Result<Collection> {
        let collections = self.collections.read();
        collections
            .get(name)
            .cloned()
            .ok_or_else(|| LocusError::InvalidConfig(format!("collection '{}' not found", name)))
    }

    /// Lists all collections
    pub fn list_collections(&self) -> Vec<CollectionStats> {
        let collections = self.collections.read();
        collections.values().map(|c| c.stats()).collect()
    }

    /// Drops a collection (removes from memory and deletes directory)
    pub fn drop_collection(&self, name: &str) -> Result<bool> {
        validate_collection_name(name)?;

        let mut collections = self.collections.write();

        if collections.remove(name).is_none() {
            return Ok(false);
        }

        // Delete directory
        let collection_dir = self.data_dir.join(name);
        if collection_dir.exists() {
            fs::remove_dir_all(&collection_dir)?;
        }

        Ok(true)
    }
}

fn validate_collection_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(LocusError::InvalidConfig(
            "collection name must not be empty".to_string(),
        ));
    }

    // Reject path traversal attempts
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(LocusError::InvalidConfig(format!(
            "invalid collection name '{}': contains path separators or ..",
            name
        )));
    }

    Ok(())
}
