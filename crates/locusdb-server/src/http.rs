//! Axum REST HTTP API for LocusDB.
//!
//! All CPU-bound and filesystem-bound [`LocusDb`] / [`Collection`] operations are
//! offloaded via [`tokio::task::spawn_blocking`] so async I/O workers remain responsive.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Path, Query, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use locusdb_core::filter::planner::PlanExplanation;
use locusdb_core::{
    sql, CollectionConfig, CollectionStats, ExternalId, PointRecord, SearchHit, SearchRequest,
};
use serde::Serialize;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::error::ApiError;
use crate::AppState;

const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";
const STUDIO_HTML: &str = include_str!("../static/studio.html");
const DEFAULT_SAMPLE_LIMIT: usize = 250;
const MAX_SAMPLE_LIMIT: usize = 1000;

/// Builds the Axum [`Router`] with all REST endpoints and observability middleware.
pub fn build_router(state: AppState) -> Router {
    let metrics_state = Arc::clone(&state.metrics);

    Router::new()
        .route("/", get(root_redirect))
        .route("/studio", get(studio_html))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route(
            "/v1/collections",
            get(list_collections).post(create_collection),
        )
        .route("/v1/collections/:name", delete(drop_collection))
        .route("/v1/collections/:name/stats", get(collection_stats))
        .route("/v1/collections/:name/sample", get(sample_points))
        .route("/v1/collections/:name/points/batch", post(upsert_batch))
        .route(
            "/v1/collections/:name/points/:id",
            get(get_point).delete(delete_point),
        )
        .route("/v1/collections/:name/search", post(search))
        .route("/v1/collections/:name/explain", post(explain_search))
        .route("/v1/collections/:name/compact", post(compact))
        .route("/v1/sql", post(sql_query))
        .layer(middleware::from_fn(move |req: Request, next: Next| {
            let m = Arc::clone(&metrics_state);
            async move {
                m.inc_requests();
                let resp = next.run(req).await;
                if resp.status().is_client_error() || resp.status().is_server_error() {
                    m.inc_errors();
                }
                resp
            }
        }))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
}

async fn root_redirect() -> Redirect {
    Redirect::temporary("/studio")
}

async fn studio_html() -> Response {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        STUDIO_HTML,
    )
        .into_response()
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn metrics(State(state): State<AppState>) -> Result<Response, ApiError> {
    let db = Arc::clone(&state.db);
    let collections = tokio::task::spawn_blocking(move || db.list_collections()).await?;
    let body = state.metrics.render_prometheus(&collections);
    Ok(([(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)], body).into_response())
}

async fn list_collections(
    State(state): State<AppState>,
) -> Result<Json<Vec<CollectionStats>>, ApiError> {
    let db = Arc::clone(&state.db);
    let collections = tokio::task::spawn_blocking(move || db.list_collections()).await?;
    Ok(Json(collections))
}

async fn create_collection(
    State(state): State<AppState>,
    Json(config): Json<CollectionConfig>,
) -> Result<(StatusCode, Json<CollectionStats>), ApiError> {
    let db = Arc::clone(&state.db);
    let stats = tokio::task::spawn_blocking(move || {
        let collection = db.create_collection(config)?;
        Ok::<_, locusdb_core::LocusError>(collection.stats())
    })
    .await??;
    Ok((StatusCode::CREATED, Json(stats)))
}

#[derive(Serialize)]
struct DropCollectionResponse {
    deleted: bool,
    name: String,
}

async fn drop_collection(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<DropCollectionResponse>, ApiError> {
    let db = Arc::clone(&state.db);
    let drop_name = name.clone();
    let deleted = tokio::task::spawn_blocking(move || db.drop_collection(&drop_name)).await??;
    if !deleted {
        return Err(ApiError::not_found(format!(
            "collection '{name}' not found"
        )));
    }
    Ok(Json(DropCollectionResponse { deleted, name }))
}

async fn collection_stats(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<CollectionStats>, ApiError> {
    let db = Arc::clone(&state.db);
    let stats = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        Ok::<_, locusdb_core::LocusError>(collection.stats())
    })
    .await??;
    Ok(Json(stats))
}

#[derive(Serialize)]
struct UpsertBatchResponse {
    upserted: usize,
}

async fn upsert_batch(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(points): Json<Vec<PointRecord>>,
) -> Result<Json<UpsertBatchResponse>, ApiError> {
    state.metrics.inc_upsert_requests();
    let db = Arc::clone(&state.db);
    let upserted = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        collection.upsert_batch(points)
    })
    .await??;
    Ok(Json(UpsertBatchResponse { upserted }))
}

async fn get_point(
    State(state): State<AppState>,
    Path((name, id)): Path<(String, ExternalId)>,
) -> Result<Json<PointRecord>, ApiError> {
    let db = Arc::clone(&state.db);
    let point = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        collection.get(id)
    })
    .await??;
    match point {
        Some(record) => Ok(Json(record)),
        None => Err(ApiError::not_found(format!(
            "point with external id {id} not found"
        ))),
    }
}

#[derive(Serialize)]
struct DeletePointResponse {
    deleted: bool,
    id: ExternalId,
}

async fn delete_point(
    State(state): State<AppState>,
    Path((name, id)): Path<(String, ExternalId)>,
) -> Result<Json<DeletePointResponse>, ApiError> {
    let db = Arc::clone(&state.db);
    let deleted = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        collection.delete(id)
    })
    .await??;
    if !deleted {
        return Err(ApiError::not_found(format!(
            "point with external id {id} not found"
        )));
    }
    Ok(Json(DeletePointResponse { deleted, id }))
}

async fn search(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(request): Json<SearchRequest>,
) -> Result<Json<Vec<SearchHit>>, ApiError> {
    state.metrics.inc_search_requests();
    let start = Instant::now();
    let db = Arc::clone(&state.db);
    let result = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        collection.search(&request)
    })
    .await?;
    state.metrics.record_search_latency(start.elapsed());
    let hits = result?;
    Ok(Json(hits))
}

async fn explain_search(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(request): Json<SearchRequest>,
) -> Result<Json<PlanExplanation>, ApiError> {
    let db = Arc::clone(&state.db);
    let explanation = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        collection.explain_search(&request)
    })
    .await??;
    Ok(Json(explanation))
}

#[derive(serde::Deserialize)]
struct SampleQuery {
    limit: Option<usize>,
}

async fn sample_points(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Query(query): Query<SampleQuery>,
) -> Result<Json<Vec<PointRecord>>, ApiError> {
    let limit = query
        .limit
        .unwrap_or(DEFAULT_SAMPLE_LIMIT)
        .min(MAX_SAMPLE_LIMIT);
    let db = Arc::clone(&state.db);
    let points = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        Ok::<_, locusdb_core::LocusError>(collection.sample_points(limit))
    })
    .await??;
    Ok(Json(points))
}

#[derive(Serialize)]
struct CompactResponse {
    status: &'static str,
    stats: CollectionStats,
}

async fn compact(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<CompactResponse>, ApiError> {
    let db = Arc::clone(&state.db);
    let stats = tokio::task::spawn_blocking(move || {
        let collection = db.get_collection(&name)?;
        collection.compact()?;
        Ok::<_, locusdb_core::LocusError>(collection.stats())
    })
    .await??;
    Ok(Json(CompactResponse {
        status: "compacted",
        stats,
    }))
}

#[derive(serde::Deserialize)]
struct SqlRequest {
    query: String,
}

async fn sql_query(
    State(state): State<AppState>,
    Json(req): Json<SqlRequest>,
) -> Result<Json<sql::SqlResult>, ApiError> {
    let db = Arc::clone(&state.db);
    let query = req.query;
    let result = tokio::task::spawn_blocking(move || sql::execute_sql(&db, &query)).await??;
    Ok(Json(result))
}
