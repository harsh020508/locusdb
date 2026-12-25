//! Tonic gRPC service for LocusDB using hand-derived [`prost::Message`] types.
//!
//! No `protoc` compiler or `build.rs` is required to build this crate on Windows or CI.
//! Message tags and RPC paths match `proto/locusdb.proto` verbatim.

use std::convert::Infallible;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use locusdb_core::{
    CollectionConfig, CollectionStats, FilterExpr, FusionStrategy, HnswConfig, Metadata, Metric,
    PointRecord, QuantizationMode, SearchHit, SearchRequest,
};
use prost::Message;
use tonic::body::BoxBody;
use tonic::codec::ProstCodec;
use tonic::codegen::{BoxFuture, Service};
use tonic::server::{Grpc, NamedService, UnaryService};
use tonic::{Request, Response, Status};

use crate::error::{api_error_to_status, locus_error_to_status, ApiError};
use crate::AppState;

/// Fully qualified gRPC service name matching `proto/locusdb.proto`.
pub const SERVICE_NAME: &str = "locusdb.LocusDbService";

pub mod paths {
    pub const HEALTH: &str = "/locusdb.LocusDbService/Health";
    pub const CREATE_COLLECTION: &str = "/locusdb.LocusDbService/CreateCollection";
    pub const LIST_COLLECTIONS: &str = "/locusdb.LocusDbService/ListCollections";
    pub const UPSERT_BATCH: &str = "/locusdb.LocusDbService/UpsertBatch";
    pub const SEARCH: &str = "/locusdb.LocusDbService/Search";
    pub const DELETE_POINT: &str = "/locusdb.LocusDbService/DeletePoint";
    pub const GET_STATS: &str = "/locusdb.LocusDbService/GetStats";
    pub const COMPACT: &str = "/locusdb.LocusDbService/Compact";
}

#[derive(Clone, PartialEq, Message)]
pub struct HealthRequest {}

#[derive(Clone, PartialEq, Message)]
pub struct HealthResponse {
    #[prost(string, tag = "1")]
    pub status: String,
    #[prost(string, tag = "2")]
    pub version: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct CreateCollectionRequest {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(uint32, tag = "2")]
    pub dimension: u32,
    #[prost(string, tag = "3")]
    pub metric: String,
    #[prost(string, tag = "4")]
    pub quantization: String,
    #[prost(uint32, optional, tag = "5")]
    pub hnsw_m: Option<u32>,
    #[prost(uint32, optional, tag = "6")]
    pub hnsw_ef_construction: Option<u32>,
    #[prost(uint32, optional, tag = "7")]
    pub hnsw_ef_search: Option<u32>,
    #[prost(uint32, optional, tag = "8")]
    pub rescore_factor: Option<u32>,
    #[prost(float, optional, tag = "9")]
    pub filter_exact_threshold: Option<f32>,
    #[prost(bool, optional, tag = "10")]
    pub wal_sync_on_write: Option<bool>,
}

#[derive(Clone, PartialEq, Message)]
pub struct ListCollectionsRequest {}

#[derive(Clone, PartialEq, Message)]
pub struct ListCollectionsResponse {
    #[prost(message, repeated, tag = "1")]
    pub collections: Vec<CollectionStatsMessage>,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetStatsRequest {
    #[prost(string, tag = "1")]
    pub name: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct CompactRequest {
    #[prost(string, tag = "1")]
    pub name: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct CollectionStatsMessage {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(uint32, tag = "2")]
    pub dimension: u32,
    #[prost(string, tag = "3")]
    pub metric: String,
    #[prost(string, tag = "4")]
    pub quantization: String,
    #[prost(uint64, tag = "5")]
    pub live_count: u64,
    #[prost(uint64, tag = "6")]
    pub deleted_count: u64,
    #[prost(uint64, tag = "7")]
    pub total_slots: u64,
    #[prost(uint64, tag = "8")]
    pub wal_lsn: u64,
    #[prost(uint64, tag = "9")]
    pub vector_bytes: u64,
    #[prost(uint64, tag = "10")]
    pub quantized_bytes: u64,
    #[prost(uint64, tag = "11")]
    pub index_bytes: u64,
    #[prost(float, tag = "12")]
    pub memory_savings_ratio: f32,
}

impl From<CollectionStats> for CollectionStatsMessage {
    fn from(s: CollectionStats) -> Self {
        Self {
            name: s.name,
            dimension: s.dimension as u32,
            metric: s.metric.as_str().to_string(),
            quantization: s.quantization.as_str().to_string(),
            live_count: s.live_count as u64,
            deleted_count: s.deleted_count as u64,
            total_slots: s.total_slots as u64,
            wal_lsn: s.wal_lsn,
            vector_bytes: s.vector_bytes as u64,
            quantized_bytes: s.quantized_bytes as u64,
            index_bytes: s.index_bytes as u64,
            memory_savings_ratio: s.memory_savings_ratio,
        }
    }
}

#[derive(Clone, PartialEq, Message)]
pub struct PointMessage {
    #[prost(uint64, tag = "1")]
    pub id: u64,
    #[prost(float, repeated, tag = "2")]
    pub vector: Vec<f32>,
    #[prost(string, tag = "3")]
    pub metadata_json: String,
    #[prost(string, optional, tag = "4")]
    pub text: Option<String>,
}

#[derive(Clone, PartialEq, Message)]
pub struct UpsertBatchRequest {
    #[prost(string, tag = "1")]
    pub collection: String,
    #[prost(message, repeated, tag = "2")]
    pub points: Vec<PointMessage>,
}

#[derive(Clone, PartialEq, Message)]
pub struct UpsertBatchResponse {
    #[prost(uint64, tag = "1")]
    pub upserted: u64,
}

#[derive(Clone, PartialEq, Message)]
pub struct SearchGrpcRequest {
    #[prost(string, tag = "1")]
    pub collection: String,
    #[prost(float, repeated, tag = "2")]
    pub vector: Vec<f32>,
    #[prost(string, optional, tag = "3")]
    pub text: Option<String>,
    #[prost(uint32, tag = "4")]
    pub top_k: u32,
    #[prost(uint32, optional, tag = "5")]
    pub ef_search: Option<u32>,
    #[prost(string, optional, tag = "6")]
    pub filter_json: Option<String>,
    #[prost(bool, tag = "7")]
    pub include_metadata: bool,
    #[prost(bool, tag = "8")]
    pub include_text: bool,
    #[prost(uint32, optional, tag = "9")]
    pub rescore_factor: Option<u32>,
    #[prost(string, optional, tag = "10")]
    pub fusion_json: Option<String>,
}

#[derive(Clone, PartialEq, Message)]
pub struct SearchHitMessage {
    #[prost(uint64, tag = "1")]
    pub id: u64,
    #[prost(uint32, tag = "2")]
    pub internal_id: u32,
    #[prost(float, tag = "3")]
    pub score: f32,
    #[prost(string, optional, tag = "4")]
    pub metadata_json: Option<String>,
    #[prost(string, optional, tag = "5")]
    pub text: Option<String>,
}

impl SearchHitMessage {
    fn try_from_hit(hit: SearchHit) -> Result<Self, Box<Status>> {
        let metadata_json = match hit.metadata {
            Some(meta) => Some(serde_json::to_string(&meta).map_err(|e| {
                Box::new(Status::internal(format!(
                    "failed to serialize metadata: {e}"
                )))
            })?),
            None => None,
        };
        Ok(Self {
            id: hit.id,
            internal_id: hit.internal_id,
            score: hit.score,
            metadata_json,
            text: hit.text,
        })
    }
}

#[derive(Clone, PartialEq, Message)]
pub struct SearchGrpcResponse {
    #[prost(message, repeated, tag = "1")]
    pub hits: Vec<SearchHitMessage>,
}

#[derive(Clone, PartialEq, Message)]
pub struct DeletePointRequest {
    #[prost(string, tag = "1")]
    pub collection: String,
    #[prost(uint64, tag = "2")]
    pub id: u64,
}

#[derive(Clone, PartialEq, Message)]
pub struct DeletePointResponse {
    #[prost(bool, tag = "1")]
    pub deleted: bool,
}

/// Tonic gRPC service implementation backed by shared [`AppState`].
#[derive(Clone)]
pub struct LocusDbGrpcService {
    state: AppState,
}

impl LocusDbGrpcService {
    pub fn new(state: AppState) -> Self {
        Self { state }
    }

    async fn handle_health(&self, _req: HealthRequest) -> Result<HealthResponse, Box<Status>> {
        Ok(HealthResponse {
            status: "ok".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        })
    }

    async fn handle_create_collection(
        &self,
        req: CreateCollectionRequest,
    ) -> Result<CollectionStatsMessage, Box<Status>> {
        let metric = parse_metric(&req.metric)?;
        let quantization = parse_quantization(&req.quantization)?;
        let mut hnsw = HnswConfig::default();
        if let Some(m) = req.hnsw_m {
            hnsw.m = m as usize;
        }
        if let Some(ef_c) = req.hnsw_ef_construction {
            hnsw.ef_construction = ef_c as usize;
        }
        if let Some(ef_s) = req.hnsw_ef_search {
            hnsw.ef_search = ef_s as usize;
        }

        let defaults = CollectionConfig::default();
        let config = CollectionConfig {
            name: req.name,
            dimension: req.dimension as usize,
            metric,
            quantization,
            hnsw,
            rescore_factor: req
                .rescore_factor
                .map(|v| v as usize)
                .unwrap_or(defaults.rescore_factor),
            filter_exact_threshold: req
                .filter_exact_threshold
                .unwrap_or(defaults.filter_exact_threshold),
            wal_sync_on_write: req.wal_sync_on_write.unwrap_or(defaults.wal_sync_on_write),
        };

        let db = Arc::clone(&self.state.db);
        let stats = tokio::task::spawn_blocking(move || {
            let col = db.create_collection(config)?;
            Ok::<_, locusdb_core::LocusError>(col.stats())
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?
        .map_err(|e| Box::new(locus_error_to_status(e)))?;

        Ok(stats.into())
    }

    async fn handle_list_collections(
        &self,
        _req: ListCollectionsRequest,
    ) -> Result<ListCollectionsResponse, Box<Status>> {
        let db = Arc::clone(&self.state.db);
        let collections = tokio::task::spawn_blocking(move || db.list_collections())
            .await
            .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?;

        Ok(ListCollectionsResponse {
            collections: collections.into_iter().map(Into::into).collect(),
        })
    }

    async fn handle_upsert_batch(
        &self,
        req: UpsertBatchRequest,
    ) -> Result<UpsertBatchResponse, Box<Status>> {
        self.state.metrics.inc_upsert_requests();
        let mut records = Vec::with_capacity(req.points.len());
        for pt in req.points {
            let metadata: Metadata = if pt.metadata_json.trim().is_empty() {
                Metadata::new()
            } else {
                serde_json::from_str(&pt.metadata_json).map_err(|e| {
                    Box::new(Status::invalid_argument(format!(
                        "invalid metadata_json: {e}"
                    )))
                })?
            };
            records.push(PointRecord {
                id: pt.id,
                vector: pt.vector,
                metadata,
                text: pt.text,
            });
        }

        let db = Arc::clone(&self.state.db);
        let collection_name = req.collection;
        let upserted = tokio::task::spawn_blocking(move || {
            let col = db.get_collection(&collection_name)?;
            col.upsert_batch(records)
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?
        .map_err(|e| Box::new(locus_error_to_status(e)))?;

        Ok(UpsertBatchResponse {
            upserted: upserted as u64,
        })
    }

    async fn handle_search(
        &self,
        req: SearchGrpcRequest,
    ) -> Result<SearchGrpcResponse, Box<Status>> {
        self.state.metrics.inc_search_requests();
        let filter: Option<FilterExpr> = match req.filter_json {
            Some(ref raw) if !raw.trim().is_empty() => {
                Some(serde_json::from_str(raw).map_err(|e| {
                    Box::new(Status::invalid_argument(format!(
                        "invalid filter_json: {e}"
                    )))
                })?)
            }
            _ => None,
        };
        let fusion: FusionStrategy = match req.fusion_json {
            Some(ref raw) if !raw.trim().is_empty() => serde_json::from_str(raw).map_err(|e| {
                Box::new(Status::invalid_argument(format!(
                    "invalid fusion_json: {e}"
                )))
            })?,
            _ => FusionStrategy::default(),
        };
        let search_req = SearchRequest {
            vector: if req.vector.is_empty() {
                None
            } else {
                Some(req.vector)
            },
            text: req.text,
            top_k: req.top_k as usize,
            ef_search: req.ef_search.map(|v| v as usize),
            filter,
            fusion,
            include_metadata: req.include_metadata,
            include_text: req.include_text,
            rescore_factor: req.rescore_factor.map(|v| v as usize),
        };

        let start = Instant::now();
        let db = Arc::clone(&self.state.db);
        let collection_name = req.collection;
        let result = tokio::task::spawn_blocking(move || {
            let col = db.get_collection(&collection_name)?;
            col.search(&search_req)
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?;
        self.state.metrics.record_search_latency(start.elapsed());

        let hits = result.map_err(|e| Box::new(locus_error_to_status(e)))?;
        let mut msg_hits = Vec::with_capacity(hits.len());
        for hit in hits {
            msg_hits.push(SearchHitMessage::try_from_hit(hit)?);
        }
        Ok(SearchGrpcResponse { hits: msg_hits })
    }

    async fn handle_delete_point(
        &self,
        req: DeletePointRequest,
    ) -> Result<DeletePointResponse, Box<Status>> {
        let db = Arc::clone(&self.state.db);
        let deleted = tokio::task::spawn_blocking(move || {
            let col = db.get_collection(&req.collection)?;
            col.delete(req.id)
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?
        .map_err(|e| Box::new(locus_error_to_status(e)))?;

        if !deleted {
            return Err(Box::new(api_error_to_status(ApiError::not_found(format!(
                "point with external id {} not found",
                req.id
            )))));
        }

        Ok(DeletePointResponse { deleted })
    }

    async fn handle_get_stats(
        &self,
        req: GetStatsRequest,
    ) -> Result<CollectionStatsMessage, Box<Status>> {
        let db = Arc::clone(&self.state.db);
        let stats = tokio::task::spawn_blocking(move || {
            let col = db.get_collection(&req.name)?;
            Ok::<_, locusdb_core::LocusError>(col.stats())
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?
        .map_err(|e| Box::new(locus_error_to_status(e)))?;

        Ok(stats.into())
    }

    async fn handle_compact(
        &self,
        req: CompactRequest,
    ) -> Result<CollectionStatsMessage, Box<Status>> {
        let db = Arc::clone(&self.state.db);
        let stats = tokio::task::spawn_blocking(move || {
            let col = db.get_collection(&req.name)?;
            col.compact()?;
            Ok::<_, locusdb_core::LocusError>(col.stats())
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("blocking task failed: {e}"))))?
        .map_err(|e| Box::new(locus_error_to_status(e)))?;

        Ok(stats.into())
    }
}

fn parse_metric(raw: &str) -> Result<Metric, Box<Status>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "cosine" => Ok(Metric::Cosine),
        "dot" => Ok(Metric::Dot),
        "l2" => Ok(Metric::L2),
        other => Err(Box::new(Status::invalid_argument(format!(
            "unsupported metric: {other}"
        )))),
    }
}

fn parse_quantization(raw: &str) -> Result<QuantizationMode, Box<Status>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "fp32" => Ok(QuantizationMode::Fp32),
        "sq8" => Ok(QuantizationMode::Sq8),
        "binary" => Ok(QuantizationMode::Binary),
        other => Err(Box::new(Status::invalid_argument(format!(
            "unsupported quantization mode: {other}"
        )))),
    }
}

impl NamedService for LocusDbGrpcService {
    const NAME: &'static str = SERVICE_NAME;
}

macro_rules! dispatch_unary {
    ($self:expr, $req:expr, $handler:ident, $in_ty:ty, $out_ty:ty) => {{
        struct Svc(LocusDbGrpcService);
        impl UnaryService<$in_ty> for Svc {
            type Response = $out_ty;
            type Future = BoxFuture<Response<Self::Response>, Status>;

            fn call(&mut self, request: Request<$in_ty>) -> Self::Future {
                let inner = self.0.clone();
                Box::pin(async move {
                    let result = inner.$handler(request.into_inner()).await;
                    if result.is_err() {
                        inner.state.metrics.inc_errors();
                    }
                    result.map(Response::new).map_err(|s| *s)
                })
            }
        }
        let inner = $self.clone();
        Box::pin(async move {
            let codec: ProstCodec<$out_ty, $in_ty> = ProstCodec::default();
            let mut grpc = Grpc::new(codec);
            let res = grpc.unary(Svc(inner), $req).await;
            Ok(res)
        })
    }};
}

impl Service<http::Request<BoxBody>> for LocusDbGrpcService {
    type Response = http::Response<BoxBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<BoxBody>) -> Self::Future {
        self.state.metrics.inc_requests();
        match req.uri().path() {
            paths::HEALTH => {
                dispatch_unary!(self, req, handle_health, HealthRequest, HealthResponse)
            }
            paths::CREATE_COLLECTION => {
                dispatch_unary!(
                    self,
                    req,
                    handle_create_collection,
                    CreateCollectionRequest,
                    CollectionStatsMessage
                )
            }
            paths::LIST_COLLECTIONS => {
                dispatch_unary!(
                    self,
                    req,
                    handle_list_collections,
                    ListCollectionsRequest,
                    ListCollectionsResponse
                )
            }
            paths::UPSERT_BATCH => {
                dispatch_unary!(
                    self,
                    req,
                    handle_upsert_batch,
                    UpsertBatchRequest,
                    UpsertBatchResponse
                )
            }
            paths::SEARCH => {
                dispatch_unary!(
                    self,
                    req,
                    handle_search,
                    SearchGrpcRequest,
                    SearchGrpcResponse
                )
            }
            paths::DELETE_POINT => {
                dispatch_unary!(
                    self,
                    req,
                    handle_delete_point,
                    DeletePointRequest,
                    DeletePointResponse
                )
            }
            paths::GET_STATS => {
                dispatch_unary!(
                    self,
                    req,
                    handle_get_stats,
                    GetStatsRequest,
                    CollectionStatsMessage
                )
            }
            paths::COMPACT => {
                dispatch_unary!(
                    self,
                    req,
                    handle_compact,
                    CompactRequest,
                    CollectionStatsMessage
                )
            }
            _ => {
                self.state.metrics.inc_errors();
                Box::pin(async move {
                    let status = Status::unimplemented("unknown gRPC method");
                    Ok(status.into_http())
                })
            }
        }
    }
}
