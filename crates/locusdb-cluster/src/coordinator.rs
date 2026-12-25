//! Cluster coordinator implementing partitioned writes, parallel scatter-gather search,
//! global score/RRF/linear merging, replica read preference, and automatic failover.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use locusdb_core::{
    CollectionConfig, ExternalId, FusionStrategy, PointRecord, SearchHit, SearchRequest,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::error::{ClusterError, ErrorBody, Result};
use crate::node::{
    CreateCollectionNodeResponse, DeletePointNodeResponse, DropCollectionNodeResponse,
    NodeStatusResponse, ShardSearchRequest, UpsertBatchNodeResponse,
};
use crate::router::{RouterStrategy, ShardRouter};

/// Network topology for a single logical shard (1 primary + 0..K replicas).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardEndpoint {
    pub shard_id: u32,
    pub primary_url: String,
    #[serde(default)]
    pub replica_urls: Vec<String>,
}

impl ShardEndpoint {
    pub fn new(shard_id: u32, primary_url: impl Into<String>, replica_urls: Vec<String>) -> Self {
        Self {
            shard_id,
            primary_url: primary_url.into().trim_end_matches('/').to_string(),
            replica_urls: replica_urls
                .into_iter()
                .map(|u| u.trim_end_matches('/').to_string())
                .collect(),
        }
    }
}

/// Controls which shard node serves read requests (`get` / `search`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadPreference {
    /// Route all reads to shard primaries.
    PrimaryOnly,
    /// Prefer replicas and automatically fail over to the primary if unhealthy.
    #[default]
    PreferReplica,
    /// Spread reads across primary and replicas with automatic failover.
    RoundRobin,
}

/// Result of a distributed batch upsert across shards.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertBatchResult {
    pub inserted: usize,
    /// High-watermark LSN committed per shard touched by this batch.
    pub lsn_vector: BTreeMap<u32, u64>,
}

/// Result of a single distributed point deletion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteResult {
    pub deleted: bool,
    pub shard_id: u32,
    pub lsn: u64,
}

/// Per-node health report embedded in [`ClusterStatus`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeHealthReport {
    pub url: String,
    pub healthy: bool,
    pub status: Option<NodeStatusResponse>,
    pub error: Option<String>,
}

/// Aggregated status snapshot across all shards and replicas in the cluster.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterStatus {
    pub shard_count: usize,
    pub read_preference: ReadPreference,
    pub shards: Vec<ShardHealthReport>,
}

/// Aggregated health report for one shard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardHealthReport {
    pub shard_id: u32,
    pub primary: NodeHealthReport,
    pub replicas: Vec<NodeHealthReport>,
}

/// Coordinator search request payload supporting optional per-shard `min_lsn` vectors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoordinatorSearchRequest {
    #[serde(flatten)]
    pub request: SearchRequest,
    #[serde(default)]
    pub min_lsn_vector: Option<BTreeMap<u32, u64>>,
}

/// Query string for coordinator `GET /v1/collections/:name/points/:id`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct CoordinatorGetQuery {
    #[serde(default)]
    pub min_lsn: Option<u64>,
}

/// Distributed query coordinator managing shard routing, scatter-gather execution,
/// and replica failover.
pub struct ClusterCoordinator {
    shards: Vec<ShardEndpoint>,
    shard_map: BTreeMap<u32, ShardEndpoint>,
    router: ShardRouter,
    read_preference: ReadPreference,
    client: reqwest::Client,
    rr_counter: AtomicUsize,
}

impl ClusterCoordinator {
    /// Creates a coordinator using Jump Consistent Hash routing.
    pub fn new(shards: Vec<ShardEndpoint>, read_preference: ReadPreference) -> Result<Self> {
        Self::with_strategy(shards, read_preference, RouterStrategy::JumpHash)
    }

    /// Creates a coordinator with the requested routing strategy.
    pub fn with_strategy(
        mut shards: Vec<ShardEndpoint>,
        read_preference: ReadPreference,
        strategy: RouterStrategy,
    ) -> Result<Self> {
        if shards.is_empty() {
            return Err(ClusterError::NoShardsConfigured);
        }
        shards.sort_by_key(|s| s.shard_id);

        let mut shard_map = BTreeMap::new();
        let mut shard_ids = Vec::with_capacity(shards.len());
        for shard in &shards {
            if shard_map.insert(shard.shard_id, shard.clone()).is_some() {
                return Err(ClusterError::InvalidConfig(format!(
                    "duplicate shard_id {} in cluster topology",
                    shard.shard_id
                )));
            }
            shard_ids.push(shard.shard_id);
        }

        let router = ShardRouter::from_strategy(shard_ids, strategy);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(10))
            .build()?;

        Ok(Self {
            shards,
            shard_map,
            router,
            read_preference,
            client,
            rr_counter: AtomicUsize::new(0),
        })
    }

    /// Overrides the routing implementation (e.g., to supply a custom pre-populated ring).
    pub fn with_router(mut self, router: ShardRouter) -> Self {
        self.router = router;
        self
    }

    pub fn shards(&self) -> &[ShardEndpoint] {
        &self.shards
    }

    pub fn router(&self) -> &ShardRouter {
        &self.router
    }

    pub fn read_preference(&self) -> ReadPreference {
        self.read_preference
    }

    /// Resolves the shard endpoint owning `key`.
    pub fn shard_for_key(&self, key: ExternalId) -> Result<&ShardEndpoint> {
        let shard_id = self
            .router
            .shard_for_key(key)
            .ok_or(ClusterError::NoShardsConfigured)?;
        self.shard_map
            .get(&shard_id)
            .ok_or_else(|| ClusterError::ShardUnavailable {
                shard_id,
                reason: "shard_id returned by router missing from topology".to_string(),
            })
    }

    /// Ordered candidate URLs to attempt for reads on `shard`, ending in failover order.
    fn read_candidates(&self, shard: &ShardEndpoint) -> Vec<String> {
        match self.read_preference {
            ReadPreference::PrimaryOnly => vec![shard.primary_url.clone()],
            ReadPreference::PreferReplica => {
                if shard.replica_urls.is_empty() {
                    return vec![shard.primary_url.clone()];
                }
                let start =
                    self.rr_counter.fetch_add(1, Ordering::Relaxed) % shard.replica_urls.len();
                let mut candidates = Vec::with_capacity(shard.replica_urls.len() + 1);
                for offset in 0..shard.replica_urls.len() {
                    candidates.push(
                        shard.replica_urls[(start + offset) % shard.replica_urls.len()].clone(),
                    );
                }
                candidates.push(shard.primary_url.clone());
                candidates
            }
            ReadPreference::RoundRobin => {
                let mut pool = Vec::with_capacity(shard.replica_urls.len() + 1);
                pool.push(shard.primary_url.clone());
                pool.extend(shard.replica_urls.iter().cloned());
                let start = self.rr_counter.fetch_add(1, Ordering::Relaxed) % pool.len();
                let mut candidates = Vec::with_capacity(pool.len());
                for offset in 0..pool.len() {
                    candidates.push(pool[(start + offset) % pool.len()].clone());
                }
                candidates
            }
        }
    }

    /// Broadcasts collection creation to all primary shards in parallel.
    pub async fn create_collection(&self, config: &CollectionConfig) -> Result<BTreeMap<u32, u64>> {
        let mut set = JoinSet::new();
        for shard in &self.shards {
            let client = self.client.clone();
            let shard_id = shard.shard_id;
            let url = format!("{}/internal/collections", shard.primary_url);
            let cfg = config.clone();
            set.spawn(async move {
                let resp = client.post(&url).json(&cfg).send().await?;
                let parsed: CreateCollectionNodeResponse = decode_response(&url, resp).await?;
                Ok::<_, ClusterError>((shard_id, parsed.lsn))
            });
        }

        let mut lsn_vector = BTreeMap::new();
        while let Some(res) = set.join_next().await {
            let (shard_id, lsn) = res??;
            lsn_vector.insert(shard_id, lsn);
        }
        Ok(lsn_vector)
    }

    /// Broadcasts collection drop to all primary shards in parallel.
    pub async fn drop_collection(&self, name: &str) -> Result<BTreeMap<u32, u64>> {
        let mut set = JoinSet::new();
        for shard in &self.shards {
            let client = self.client.clone();
            let shard_id = shard.shard_id;
            let url = format!("{}/internal/collections/{name}", shard.primary_url);
            set.spawn(async move {
                let resp = client.delete(&url).send().await?;
                let parsed: DropCollectionNodeResponse = decode_response(&url, resp).await?;
                Ok::<_, ClusterError>((shard_id, parsed.lsn))
            });
        }

        let mut lsn_vector = BTreeMap::new();
        while let Some(res) = set.join_next().await {
            let (shard_id, lsn) = res??;
            lsn_vector.insert(shard_id, lsn);
        }
        Ok(lsn_vector)
    }

    /// Partitions `points` by consistent hash and fans out per-shard batches in parallel.
    pub async fn upsert_batch(
        &self,
        collection: &str,
        points: Vec<PointRecord>,
    ) -> Result<UpsertBatchResult> {
        if points.is_empty() {
            return Ok(UpsertBatchResult {
                inserted: 0,
                lsn_vector: BTreeMap::new(),
            });
        }

        let mut partitioned: HashMap<u32, Vec<PointRecord>> = HashMap::new();
        for pt in points {
            let shard_id = self
                .router
                .shard_for_key(pt.id)
                .ok_or(ClusterError::NoShardsConfigured)?;
            partitioned.entry(shard_id).or_default().push(pt);
        }

        let mut set = JoinSet::new();
        for (shard_id, batch) in partitioned {
            let shard =
                self.shard_map
                    .get(&shard_id)
                    .ok_or_else(|| ClusterError::ShardUnavailable {
                        shard_id,
                        reason: "shard missing from topology".to_string(),
                    })?;
            let client = self.client.clone();
            let url = format!(
                "{}/internal/collections/{collection}/points/batch",
                shard.primary_url
            );
            set.spawn(async move {
                let resp = client.post(&url).json(&batch).send().await?;
                let parsed: UpsertBatchNodeResponse = decode_response(&url, resp).await?;
                Ok::<_, ClusterError>((shard_id, parsed.inserted, parsed.lsn))
            });
        }

        let mut total_inserted = 0usize;
        let mut lsn_vector = BTreeMap::new();
        while let Some(res) = set.join_next().await {
            let (shard_id, inserted, lsn) = res??;
            total_inserted += inserted;
            lsn_vector.insert(shard_id, lsn);
        }

        Ok(UpsertBatchResult {
            inserted: total_inserted,
            lsn_vector,
        })
    }

    /// Routes a single point deletion in $O(1)$ directly to its owning primary shard.
    pub async fn delete(&self, collection: &str, id: ExternalId) -> Result<DeleteResult> {
        let shard = self.shard_for_key(id)?;
        let url = format!(
            "{}/internal/collections/{collection}/points/{id}",
            shard.primary_url
        );
        let resp = self.client.delete(&url).send().await?;
        let parsed: DeletePointNodeResponse = decode_response(&url, resp).await?;
        Ok(DeleteResult {
            deleted: parsed.deleted,
            shard_id: shard.shard_id,
            lsn: parsed.lsn,
        })
    }

    /// Routes a point lookup in $O(1)$ directly to its owning shard with replica failover.
    pub async fn get(
        &self,
        collection: &str,
        id: ExternalId,
        min_lsn: Option<u64>,
    ) -> Result<Option<PointRecord>> {
        let shard = self.shard_for_key(id)?;
        let candidates = self.read_candidates(shard);
        let mut last_err = None;

        for (idx, base_url) in candidates.iter().enumerate() {
            let url = match min_lsn {
                Some(lsn) => {
                    format!(
                        "{base_url}/internal/collections/{collection}/points/{id}?min_lsn={lsn}"
                    )
                }
                None => format!("{base_url}/internal/collections/{collection}/points/{id}"),
            };

            let result = match self.client.get(&url).send().await {
                Ok(resp) if resp.status() == StatusCode::NOT_FOUND => return Ok(None),
                Ok(resp) => decode_response::<PointRecord>(&url, resp).await.map(Some),
                Err(err) => Err(ClusterError::Http(err)),
            };

            match result {
                Ok(point) => return Ok(point),
                Err(err) if err.is_retryable() && idx + 1 < candidates.len() => {
                    tracing::warn!(
                        shard_id = shard.shard_id,
                        failed_url = %base_url,
                        fallback_url = %candidates[idx + 1],
                        error = %err,
                        "replica read failed; failing over"
                    );
                    last_err = Some(err);
                }
                Err(err) => return Err(err),
            }
        }

        Err(last_err.unwrap_or_else(|| ClusterError::ShardUnavailable {
            shard_id: shard.shard_id,
            reason: "no healthy nodes available".to_string(),
        }))
    }

    /// Executes parallel scatter-gather search across all shards and merges globally.
    ///
    /// For hybrid requests (both `vector` and `text` set), the coordinator gathers global
    /// dense and global sparse candidate lists independently and applies global RRF/Linear
    /// fusion so per-shard rank collisions never distort global ordering.
    pub async fn search(
        &self,
        collection: &str,
        request: &SearchRequest,
        min_lsn_vector: Option<&BTreeMap<u32, u64>>,
    ) -> Result<Vec<SearchHit>> {
        if request.vector.is_some() && request.text.is_some() {
            let candidate_k = request.top_k.saturating_mul(4).max(64);
            let dense_req = SearchRequest {
                vector: request.vector.clone(),
                text: None,
                top_k: candidate_k,
                ef_search: request.ef_search,
                filter: request.filter.clone(),
                fusion: request.fusion,
                include_metadata: request.include_metadata,
                include_text: request.include_text,
                rescore_factor: request.rescore_factor,
            };
            let sparse_req = SearchRequest {
                vector: None,
                text: request.text.clone(),
                top_k: candidate_k,
                ef_search: request.ef_search,
                filter: request.filter.clone(),
                fusion: request.fusion,
                include_metadata: request.include_metadata,
                include_text: request.include_text,
                rescore_factor: request.rescore_factor,
            };

            let (dense_res, sparse_res) = tokio::join!(
                self.scatter_gather_single(collection, &dense_req, min_lsn_vector),
                self.scatter_gather_single(collection, &sparse_req, min_lsn_vector)
            );
            let dense_hits = dense_res?;
            let sparse_hits = sparse_res?;
            Ok(fuse_global_hits(
                &dense_hits,
                &sparse_hits,
                request.fusion,
                request.top_k,
            ))
        } else {
            self.scatter_gather_single(collection, request, min_lsn_vector)
                .await
        }
    }

    async fn scatter_gather_single(
        &self,
        collection: &str,
        request: &SearchRequest,
        min_lsn_vector: Option<&BTreeMap<u32, u64>>,
    ) -> Result<Vec<SearchHit>> {
        let mut set = JoinSet::new();
        for shard in &self.shards {
            let client = self.client.clone();
            let shard_id = shard.shard_id;
            let candidates = self.read_candidates(shard);
            let collection = collection.to_string();
            let shard_req = ShardSearchRequest {
                request: request.clone(),
                min_lsn: min_lsn_vector.and_then(|m| m.get(&shard_id).copied()),
                timeout_ms: None,
            };

            set.spawn(async move {
                let mut last_err = None;
                for (idx, base_url) in candidates.iter().enumerate() {
                    let url = format!("{base_url}/internal/collections/{collection}/search");
                    let result = match client.post(&url).json(&shard_req).send().await {
                        Ok(resp) => decode_response::<Vec<SearchHit>>(&url, resp).await,
                        Err(err) => Err(ClusterError::Http(err)),
                    };

                    match result {
                        Ok(hits) => return Ok::<_, ClusterError>(hits),
                        Err(err) if err.is_retryable() && idx + 1 < candidates.len() => {
                            tracing::warn!(
                                shard_id,
                                failed_url = %base_url,
                                fallback_url = %candidates[idx + 1],
                                error = %err,
                                "shard search failed; failing over"
                            );
                            last_err = Some(err);
                        }
                        Err(err) => return Err(err),
                    }
                }

                Err(last_err.unwrap_or_else(|| ClusterError::ShardUnavailable {
                    shard_id,
                    reason: "no healthy nodes available".to_string(),
                }))
            });
        }

        let mut all_hits = Vec::new();
        while let Some(res) = set.join_next().await {
            all_hits.extend(res??);
        }

        Ok(merge_hits(all_hits, request.top_k))
    }

    /// Queries `/internal/status` on every primary and replica node across all shards.
    pub async fn cluster_status(&self) -> ClusterStatus {
        let mut shards_report = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let primary = probe_node(&self.client, &shard.primary_url).await;
            let mut set = JoinSet::new();
            for (idx, replica_url) in shard.replica_urls.iter().cloned().enumerate() {
                let client = self.client.clone();
                set.spawn(async move { (idx, probe_node(&client, &replica_url).await) });
            }
            let mut ordered: Vec<(usize, NodeHealthReport)> = Vec::new();
            while let Some(res) = set.join_next().await {
                if let Ok(item) = res {
                    ordered.push(item);
                }
            }
            ordered.sort_by_key(|(idx, _)| *idx);
            let replicas = ordered.into_iter().map(|(_, r)| r).collect();
            shards_report.push(ShardHealthReport {
                shard_id: shard.shard_id,
                primary,
                replicas,
            });
        }

        ClusterStatus {
            shard_count: self.shards.len(),
            read_preference: self.read_preference,
            shards: shards_report,
        }
    }
}

async fn probe_node(client: &reqwest::Client, base_url: &str) -> NodeHealthReport {
    let url = format!("{base_url}/internal/status");
    match client.get(&url).send().await {
        Ok(resp) => match decode_response::<NodeStatusResponse>(&url, resp).await {
            Ok(status) => NodeHealthReport {
                url: base_url.to_string(),
                healthy: true,
                status: Some(status),
                error: None,
            },
            Err(err) => NodeHealthReport {
                url: base_url.to_string(),
                healthy: false,
                status: None,
                error: Some(err.to_string()),
            },
        },
        Err(err) => NodeHealthReport {
            url: base_url.to_string(),
            healthy: false,
            status: None,
            error: Some(err.to_string()),
        },
    }
}

async fn decode_response<T: DeserializeOwned>(url: &str, resp: reqwest::Response) -> Result<T> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp.json::<T>().await?);
    }
    let body_text = resp.text().await.unwrap_or_default();
    let message = serde_json::from_str::<ErrorBody>(&body_text)
        .map(|b| b.error)
        .unwrap_or_else(|_| body_text);
    Err(ClusterError::RemoteError {
        status: status.as_u16(),
        url: url.to_string(),
        message,
    })
}

/// Deduplicates hits by [`ExternalId`] (keeping highest score), sorts descending by
/// score with deterministic ascending-ID tie-breaking, and truncates to `top_k`.
pub fn merge_hits(hits: Vec<SearchHit>, top_k: usize) -> Vec<SearchHit> {
    let mut best_by_id: HashMap<ExternalId, SearchHit> = HashMap::with_capacity(hits.len());
    for hit in hits {
        match best_by_id.get(&hit.id) {
            Some(existing) if existing.score >= hit.score => {}
            _ => {
                best_by_id.insert(hit.id, hit);
            }
        }
    }

    let mut merged: Vec<SearchHit> = best_by_id.into_values().collect();
    merged.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    merged.truncate(top_k);
    merged
}

/// Fuses globally merged dense and sparse hit lists using exact RRF or Linear combination.
pub fn fuse_global_hits(
    dense_hits: &[SearchHit],
    sparse_hits: &[SearchHit],
    strategy: FusionStrategy,
    top_k: usize,
) -> Vec<SearchHit> {
    let mut scores: HashMap<ExternalId, f32> = HashMap::new();
    let mut payload_by_id: HashMap<ExternalId, &SearchHit> = HashMap::new();

    match strategy {
        FusionStrategy::Rrf { k } => {
            let k_f32 = k as f32;
            for (rank, hit) in dense_hits.iter().enumerate() {
                *scores.entry(hit.id).or_insert(0.0) += 1.0 / (k_f32 + (rank + 1) as f32);
                payload_by_id.entry(hit.id).or_insert(hit);
            }
            for (rank, hit) in sparse_hits.iter().enumerate() {
                *scores.entry(hit.id).or_insert(0.0) += 1.0 / (k_f32 + (rank + 1) as f32);
                payload_by_id.entry(hit.id).or_insert(hit);
            }
        }
        FusionStrategy::Linear { alpha } => {
            if !dense_hits.is_empty() {
                let min_s = dense_hits
                    .iter()
                    .map(|h| h.score)
                    .fold(f32::INFINITY, f32::min);
                let max_s = dense_hits
                    .iter()
                    .map(|h| h.score)
                    .fold(f32::NEG_INFINITY, f32::max);
                let range = max_s - min_s;
                for hit in dense_hits {
                    let sim = if range > 1e-9 {
                        (hit.score - min_s) / range
                    } else {
                        1.0
                    };
                    *scores.entry(hit.id).or_insert(0.0) += alpha * sim;
                    payload_by_id.entry(hit.id).or_insert(hit);
                }
            }
            if !sparse_hits.is_empty() {
                let min_s = sparse_hits
                    .iter()
                    .map(|h| h.score)
                    .fold(f32::INFINITY, f32::min);
                let max_s = sparse_hits
                    .iter()
                    .map(|h| h.score)
                    .fold(f32::NEG_INFINITY, f32::max);
                let range = max_s - min_s;
                for hit in sparse_hits {
                    let sim = if range > 1e-9 {
                        (hit.score - min_s) / range
                    } else {
                        1.0
                    };
                    *scores.entry(hit.id).or_insert(0.0) += (1.0 - alpha) * sim;
                    payload_by_id.entry(hit.id).or_insert(hit);
                }
            }
        }
    }

    let mut fused: Vec<SearchHit> = scores
        .into_iter()
        .map(|(id, score)| {
            let src = payload_by_id[&id];
            SearchHit {
                id,
                internal_id: src.internal_id,
                score,
                metadata: src.metadata.clone(),
                text: src.text.clone(),
            }
        })
        .collect();

    fused.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    fused.truncate(top_k);
    fused
}

/// Builds the Axum HTTP [`Router`] exposing the cluster coordinator API.
pub fn coordinator_router(coordinator: Arc<ClusterCoordinator>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/cluster/status", get(status))
        .route("/v1/collections", post(create_collection))
        .route("/v1/collections/:name", delete(drop_collection))
        .route("/v1/collections/:name/points/batch", post(upsert_batch))
        .route(
            "/v1/collections/:name/points/:id",
            get(get_point).delete(delete_point),
        )
        .route("/v1/collections/:name/search", post(search))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(coordinator)
}

#[derive(Serialize)]
struct CoordinatorHealthResponse {
    status: &'static str,
    shard_count: usize,
}

async fn health(State(coord): State<Arc<ClusterCoordinator>>) -> Json<CoordinatorHealthResponse> {
    Json(CoordinatorHealthResponse {
        status: "ok",
        shard_count: coord.shards().len(),
    })
}

async fn status(State(coord): State<Arc<ClusterCoordinator>>) -> Json<ClusterStatus> {
    Json(coord.cluster_status().await)
}

#[derive(Serialize)]
struct CreateCollectionCoordinatorResponse {
    name: String,
    lsn_vector: BTreeMap<u32, u64>,
}

async fn create_collection(
    State(coord): State<Arc<ClusterCoordinator>>,
    Json(config): Json<CollectionConfig>,
) -> Result<(StatusCode, Json<CreateCollectionCoordinatorResponse>)> {
    let name = config.name.clone();
    let lsn_vector = coord.create_collection(&config).await?;
    Ok((
        StatusCode::CREATED,
        Json(CreateCollectionCoordinatorResponse { name, lsn_vector }),
    ))
}

#[derive(Serialize)]
struct DropCollectionCoordinatorResponse {
    name: String,
    lsn_vector: BTreeMap<u32, u64>,
}

async fn drop_collection(
    State(coord): State<Arc<ClusterCoordinator>>,
    Path(name): Path<String>,
) -> Result<Json<DropCollectionCoordinatorResponse>> {
    let lsn_vector = coord.drop_collection(&name).await?;
    Ok(Json(DropCollectionCoordinatorResponse { name, lsn_vector }))
}

async fn upsert_batch(
    State(coord): State<Arc<ClusterCoordinator>>,
    Path(name): Path<String>,
    Json(points): Json<Vec<PointRecord>>,
) -> Result<Json<UpsertBatchResult>> {
    let result = coord.upsert_batch(&name, points).await?;
    Ok(Json(result))
}

async fn get_point(
    State(coord): State<Arc<ClusterCoordinator>>,
    Path((name, id)): Path<(String, ExternalId)>,
    Query(query): Query<CoordinatorGetQuery>,
) -> Result<Json<PointRecord>> {
    match coord.get(&name, id, query.min_lsn).await? {
        Some(record) => Ok(Json(record)),
        None => Err(ClusterError::NotFound(format!(
            "point with external id {id} not found"
        ))),
    }
}

async fn delete_point(
    State(coord): State<Arc<ClusterCoordinator>>,
    Path((name, id)): Path<(String, ExternalId)>,
) -> Result<Json<DeleteResult>> {
    let result = coord.delete(&name, id).await?;
    Ok(Json(result))
}

async fn search(
    State(coord): State<Arc<ClusterCoordinator>>,
    Path(name): Path<String>,
    Json(req): Json<CoordinatorSearchRequest>,
) -> Result<Json<Vec<SearchHit>>> {
    let hits = coord
        .search(&name, &req.request, req.min_lsn_vector.as_ref())
        .await?;
    Ok(Json(hits))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(id: ExternalId, score: f32) -> SearchHit {
        SearchHit {
            id,
            internal_id: id as u32,
            score,
            metadata: None,
            text: None,
        }
    }

    #[test]
    fn merge_hits_dedups_sorts_and_truncates() {
        let merged = merge_hits(
            vec![
                hit(1, 0.5),
                hit(2, 0.9),
                hit(1, 0.7),
                hit(3, 0.9),
                hit(4, 0.2),
            ],
            3,
        );
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].id, 2); // tie with 3 broken by ascending id
        assert_eq!(merged[1].id, 3);
        assert_eq!(merged[2].id, 1);
        assert_eq!(merged[2].score, 0.7);
    }

    #[test]
    fn fuse_global_hits_rrf_combines_global_ranks() {
        let dense = vec![hit(10, 0.95), hit(20, 0.90), hit(30, 0.80)];
        let sparse = vec![hit(20, 12.0), hit(40, 11.0), hit(10, 5.0)];
        let fused = fuse_global_hits(&dense, &sparse, FusionStrategy::Rrf { k: 60 }, 4);
        assert_eq!(fused.len(), 4);
        // 20 is rank 2 dense + rank 1 sparse = 1/62 + 1/61 > 10 (1/61 + 1/63).
        assert_eq!(fused[0].id, 20);
        assert_eq!(fused[1].id, 10);
    }
}
