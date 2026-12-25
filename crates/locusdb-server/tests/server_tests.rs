use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use http::uri::PathAndQuery;
use locusdb_core::collection::LocusDb;
use locusdb_core::{
    CollectionConfig, CollectionStats, FilterExpr, FusionStrategy, MetadataValue, PointRecord,
    SearchHit, SearchRequest,
};
use locusdb_server::grpc::{
    paths, CollectionStatsMessage, CompactRequest, CreateCollectionRequest, DeletePointRequest,
    DeletePointResponse, GetStatsRequest, HealthRequest, HealthResponse, ListCollectionsRequest,
    ListCollectionsResponse, LocusDbGrpcService, PointMessage, SearchGrpcRequest,
    SearchGrpcResponse, UpsertBatchRequest, UpsertBatchResponse,
};
use locusdb_server::http::build_router;
use locusdb_server::AppState;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::client::Grpc;
use tonic::codec::ProstCodec;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request};

struct TestServer {
    _tempdir: TempDir,
    http_addr: SocketAddr,
    grpc_addr: SocketAddr,
    shutdown_http: Option<oneshot::Sender<()>>,
    shutdown_grpc: Option<oneshot::Sender<()>>,
    client: reqwest::Client,
}

impl TestServer {
    async fn start() -> Self {
        let tempdir = TempDir::new().expect("create tempdir");
        let db = LocusDb::open(tempdir.path()).expect("open LocusDb");
        let state = AppState::new(Arc::new(db));

        // Bind Axum HTTP on ephemeral localhost port.
        let http_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind http listener");
        let http_addr = http_listener.local_addr().expect("http local_addr");
        let (http_tx, http_rx) = oneshot::channel::<()>();
        let router = build_router(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(http_listener, router)
                .with_graceful_shutdown(async move {
                    let _ = http_rx.await;
                })
                .await;
        });

        // Bind Tonic gRPC on ephemeral localhost port.
        let grpc_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind grpc listener");
        let grpc_addr = grpc_listener.local_addr().expect("grpc local_addr");
        let (grpc_tx, grpc_rx) = oneshot::channel::<()>();
        let grpc_service = LocusDbGrpcService::new(state);
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(grpc_service)
                .serve_with_incoming_shutdown(TcpListenerStream::new(grpc_listener), async move {
                    let _ = grpc_rx.await;
                })
                .await;
        });

        Self {
            _tempdir: tempdir,
            http_addr,
            grpc_addr,
            shutdown_http: Some(http_tx),
            shutdown_grpc: Some(grpc_tx),
            client: reqwest::Client::new(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.http_addr, path)
    }

    async fn grpc_channel(&self) -> Channel {
        Endpoint::from_shared(format!("http://{}", self.grpc_addr))
            .expect("valid endpoint")
            .connect()
            .await
            .expect("connect grpc channel")
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_http.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = self.shutdown_grpc.take() {
            let _ = tx.send(());
        }
    }
}

async fn grpc_unary<Req, Resp>(
    channel: Channel,
    path: &'static str,
    req: Req,
) -> Result<Resp, Box<tonic::Status>>
where
    Req: prost::Message + 'static,
    Resp: prost::Message + Default + 'static,
{
    let mut client = Grpc::new(channel);
    client
        .ready()
        .await
        .map_err(|e| Box::new(tonic::Status::unavailable(e.to_string())))?;
    let codec: ProstCodec<Req, Resp> = ProstCodec::default();
    let uri = PathAndQuery::from_static(path);
    client
        .unary(Request::new(req), uri, codec)
        .await
        .map(|r| r.into_inner())
        .map_err(Box::new)
}

fn sample_points() -> Vec<PointRecord> {
    let items = vec![
        (
            1_u64,
            vec![1.0, 0.0, 0.0, 0.0],
            "rust",
            2025_i64,
            "rust hnsw vector search engine",
        ),
        (
            2_u64,
            vec![0.9, 0.1, 0.0, 0.0],
            "rust",
            2026_i64,
            "acorn filtered graph traversal",
        ),
        (
            3_u64,
            vec![0.0, 1.0, 0.0, 0.0],
            "python",
            2025_i64,
            "python machine learning embeddings",
        ),
        (
            4_u64,
            vec![0.0, 0.9, 0.1, 0.0],
            "python",
            2024_i64,
            "bm25 sparse keyword ranking",
        ),
        (
            5_u64,
            vec![0.0, 0.0, 1.0, 0.0],
            "go",
            2026_i64,
            "distributed rpc server metrics",
        ),
        (
            6_u64,
            vec![0.0, 0.0, 0.0, 1.0],
            "rust",
            2023_i64,
            "wal crash recovery crc32",
        ),
    ];

    items
        .into_iter()
        .map(|(id, vector, lang, year, text)| {
            let mut metadata = BTreeMap::new();
            metadata.insert("lang".to_string(), MetadataValue::from(lang));
            metadata.insert("year".to_string(), MetadataValue::from(year));
            PointRecord {
                id,
                vector,
                metadata,
                text: Some(text.to_string()),
            }
        })
        .collect()
}

#[tokio::test]
async fn rest_end_to_end_lifecycle_and_metrics() {
    let server = TestServer::start().await;

    // 1. Health check.
    let health_resp = server
        .client
        .get(server.url("/health"))
        .send()
        .await
        .expect("GET /health");
    assert_eq!(health_resp.status(), reqwest::StatusCode::OK);
    let health: Value = health_resp.json().await.expect("health json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));

    // 2. Create collection + conflict + invalid config checks.
    let mut cfg = CollectionConfig::new("docs", 4);
    cfg.wal_sync_on_write = false;
    let create_resp = server
        .client
        .post(server.url("/v1/collections"))
        .json(&cfg)
        .send()
        .await
        .expect("POST /v1/collections");
    assert_eq!(create_resp.status(), reqwest::StatusCode::CREATED);
    let created_stats: CollectionStats = create_resp.json().await.expect("created stats");
    assert_eq!(created_stats.name, "docs");
    assert_eq!(created_stats.dimension, 4);

    let dup_resp = server
        .client
        .post(server.url("/v1/collections"))
        .json(&cfg)
        .send()
        .await
        .expect("duplicate POST /v1/collections");
    assert_eq!(dup_resp.status(), reqwest::StatusCode::CONFLICT);
    let dup_err: Value = dup_resp.json().await.expect("dup error json");
    assert!(dup_err["error"]
        .as_str()
        .unwrap_or_default()
        .contains("already exists"));

    let bad_cfg = CollectionConfig::new("bad", 0);
    let bad_resp = server
        .client
        .post(server.url("/v1/collections"))
        .json(&bad_cfg)
        .send()
        .await
        .expect("invalid POST /v1/collections");
    assert_eq!(bad_resp.status(), reqwest::StatusCode::BAD_REQUEST);

    // 3. List collections.
    let list_resp = server
        .client
        .get(server.url("/v1/collections"))
        .send()
        .await
        .expect("GET /v1/collections");
    assert_eq!(list_resp.status(), reqwest::StatusCode::OK);
    let collections: Vec<CollectionStats> = list_resp.json().await.expect("list json");
    assert_eq!(collections.len(), 1);
    assert_eq!(collections[0].name, "docs");

    // 4. Batch upsert points.
    let points = sample_points();
    let upsert_resp = server
        .client
        .post(server.url("/v1/collections/docs/points/batch"))
        .json(&points)
        .send()
        .await
        .expect("POST batch upsert");
    assert_eq!(upsert_resp.status(), reqwest::StatusCode::OK);
    let upsert_body: Value = upsert_resp.json().await.expect("upsert json");
    assert_eq!(upsert_body["upserted"], points.len());

    // 5. Get point (found & missing).
    let get_resp = server
        .client
        .get(server.url("/v1/collections/docs/points/1"))
        .send()
        .await
        .expect("GET point 1");
    assert_eq!(get_resp.status(), reqwest::StatusCode::OK);
    let point: PointRecord = get_resp.json().await.expect("point json");
    assert_eq!(point.id, 1);
    assert_eq!(point.vector.len(), 4);

    let missing_resp = server
        .client
        .get(server.url("/v1/collections/docs/points/999"))
        .send()
        .await
        .expect("GET missing point");
    assert_eq!(missing_resp.status(), reqwest::StatusCode::NOT_FOUND);

    // 6. Dense, filtered, sparse BM25, and hybrid searches.
    let dense_req = SearchRequest {
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        top_k: 2,
        ..SearchRequest::default()
    };
    let dense_hits: Vec<SearchHit> = server
        .client
        .post(server.url("/v1/collections/docs/search"))
        .json(&dense_req)
        .send()
        .await
        .expect("dense search")
        .error_for_status()
        .expect("dense status")
        .json()
        .await
        .expect("dense json");
    assert_eq!(dense_hits.len(), 2);
    assert_eq!(dense_hits[0].id, 1);

    let filtered_req = SearchRequest {
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        top_k: 2,
        filter: Some(FilterExpr::eq("lang", "python")),
        ..SearchRequest::default()
    };
    let filtered_hits: Vec<SearchHit> = server
        .client
        .post(server.url("/v1/collections/docs/search"))
        .json(&filtered_req)
        .send()
        .await
        .expect("filtered search")
        .error_for_status()
        .expect("filtered status")
        .json()
        .await
        .expect("filtered json");
    assert!(!filtered_hits.is_empty());
    for hit in &filtered_hits {
        assert!(
            hit.id == 3 || hit.id == 4,
            "unexpected filtered hit id {}",
            hit.id
        );
    }

    let hybrid_req = SearchRequest {
        vector: Some(vec![0.8, 0.2, 0.0, 0.0]),
        text: Some("acorn graph".to_string()),
        top_k: 3,
        filter: Some(FilterExpr::eq("lang", "rust")),
        fusion: FusionStrategy::Rrf { k: 60 },
        ..SearchRequest::default()
    };
    let hybrid_hits: Vec<SearchHit> = server
        .client
        .post(server.url("/v1/collections/docs/search"))
        .json(&hybrid_req)
        .send()
        .await
        .expect("hybrid search")
        .error_for_status()
        .expect("hybrid status")
        .json()
        .await
        .expect("hybrid json");
    assert!(!hybrid_hits.is_empty());
    assert!(hybrid_hits.iter().any(|h| h.id == 2));

    // 7. Delete point (and double-delete returns 404).
    let del_resp = server
        .client
        .delete(server.url("/v1/collections/docs/points/6"))
        .send()
        .await
        .expect("DELETE point 6");
    assert_eq!(del_resp.status(), reqwest::StatusCode::OK);
    let del_body: Value = del_resp.json().await.expect("delete json");
    assert_eq!(del_body, json!({"deleted": true, "id": 6}));

    let del_again = server
        .client
        .delete(server.url("/v1/collections/docs/points/6"))
        .send()
        .await
        .expect("DELETE point 6 again");
    assert_eq!(del_again.status(), reqwest::StatusCode::NOT_FOUND);

    // 8. Stats before compact.
    let stats_before: CollectionStats = server
        .client
        .get(server.url("/v1/collections/docs/stats"))
        .send()
        .await
        .expect("GET stats")
        .error_for_status()
        .expect("stats status")
        .json()
        .await
        .expect("stats json");
    assert_eq!(stats_before.live_count, 5);
    assert_eq!(stats_before.deleted_count, 1);

    // 9. Compact clears tombstones.
    let compact_resp = server
        .client
        .post(server.url("/v1/collections/docs/compact"))
        .send()
        .await
        .expect("POST compact");
    assert_eq!(compact_resp.status(), reqwest::StatusCode::OK);
    let compact_body: Value = compact_resp.json().await.expect("compact json");
    assert_eq!(compact_body["status"], "compacted");
    assert_eq!(compact_body["stats"]["live_count"], 5);
    assert_eq!(compact_body["stats"]["deleted_count"], 0);

    // 10. Prometheus metrics endpoint.
    let metrics_resp = server
        .client
        .get(server.url("/metrics"))
        .send()
        .await
        .expect("GET /metrics");
    assert_eq!(metrics_resp.status(), reqwest::StatusCode::OK);
    let content_type = metrics_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(content_type.starts_with("text/plain"));
    let body = metrics_resp.text().await.expect("metrics text");
    assert!(body.contains("locusdb_requests_total "));
    assert!(body.contains("locusdb_search_requests_total 3"));
    assert!(body.contains("locusdb_upsert_requests_total 1"));
    assert!(body.contains("locusdb_search_latency_ms_avg "));
    assert!(body.contains("locusdb_collection_live_points{collection=\"docs\"} 5"));
    assert!(body.contains("locusdb_collection_deleted_points{collection=\"docs\"} 0"));

    // 11. Drop collection (and second drop returns 404).
    let drop_resp = server
        .client
        .delete(server.url("/v1/collections/docs"))
        .send()
        .await
        .expect("DELETE collection");
    assert_eq!(drop_resp.status(), reqwest::StatusCode::OK);

    let drop_missing = server
        .client
        .delete(server.url("/v1/collections/docs"))
        .send()
        .await
        .expect("DELETE missing collection");
    assert_eq!(drop_missing.status(), reqwest::StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn concurrent_multi_client_search_load() {
    let server = TestServer::start().await;

    let mut cfg = CollectionConfig::new("load_test", 4);
    cfg.wal_sync_on_write = false;
    server
        .client
        .post(server.url("/v1/collections"))
        .json(&cfg)
        .send()
        .await
        .expect("create collection")
        .error_for_status()
        .expect("create status");

    let mut points = Vec::with_capacity(64);
    for i in 0..64_u64 {
        let angle = (i as f32) * 0.1;
        points.push(PointRecord {
            id: i + 1,
            vector: vec![angle.cos(), angle.sin(), 0.1, 0.0],
            metadata: BTreeMap::new(),
            text: Some(format!("document number {i}")),
        });
    }
    server
        .client
        .post(server.url("/v1/collections/load_test/points/batch"))
        .json(&points)
        .send()
        .await
        .expect("batch upsert")
        .error_for_status()
        .expect("upsert status");

    let mut handles = Vec::new();
    for worker in 0..8_usize {
        let client = server.client.clone();
        let url = server.url("/v1/collections/load_test/search");
        handles.push(tokio::spawn(async move {
            for iter in 0..5_usize {
                let angle = ((worker * 5 + iter) as f32) * 0.1;
                let req = SearchRequest {
                    vector: Some(vec![angle.cos(), angle.sin(), 0.1, 0.0]),
                    top_k: 5,
                    ..SearchRequest::default()
                };
                let hits: Vec<SearchHit> = client
                    .post(&url)
                    .json(&req)
                    .send()
                    .await
                    .expect("concurrent search")
                    .error_for_status()
                    .expect("concurrent status")
                    .json()
                    .await
                    .expect("concurrent json");
                assert_eq!(hits.len(), 5);
            }
        }));
    }

    for handle in handles {
        handle.await.expect("worker join");
    }

    let metrics = server
        .client
        .get(server.url("/metrics"))
        .send()
        .await
        .expect("GET /metrics")
        .text()
        .await
        .expect("metrics text");
    assert!(metrics.contains("locusdb_search_requests_total 40"));
}

#[tokio::test]
async fn grpc_all_rpcs_and_error_mapping() {
    let server = TestServer::start().await;
    let channel = server.grpc_channel().await;

    // 1. Health
    let health: HealthResponse = grpc_unary(channel.clone(), paths::HEALTH, HealthRequest {})
        .await
        .expect("gRPC Health");
    assert_eq!(health.status, "ok");
    assert_eq!(health.version, env!("CARGO_PKG_VERSION"));

    // 2. CreateCollection
    let created: CollectionStatsMessage = grpc_unary(
        channel.clone(),
        paths::CREATE_COLLECTION,
        CreateCollectionRequest {
            name: "grpc_docs".to_string(),
            dimension: 4,
            metric: "cosine".to_string(),
            quantization: "fp32".to_string(),
            hnsw_m: Some(16),
            hnsw_ef_construction: Some(100),
            hnsw_ef_search: Some(64),
            rescore_factor: None,
            filter_exact_threshold: None,
            wal_sync_on_write: Some(false),
        },
    )
    .await
    .expect("gRPC CreateCollection");
    assert_eq!(created.name, "grpc_docs");
    assert_eq!(created.dimension, 4);

    // Duplicate -> AlreadyExists
    let dup_err = grpc_unary::<_, CollectionStatsMessage>(
        channel.clone(),
        paths::CREATE_COLLECTION,
        CreateCollectionRequest {
            name: "grpc_docs".to_string(),
            dimension: 4,
            metric: "cosine".to_string(),
            quantization: "fp32".to_string(),
            hnsw_m: None,
            hnsw_ef_construction: None,
            hnsw_ef_search: None,
            rescore_factor: None,
            filter_exact_threshold: None,
            wal_sync_on_write: Some(false),
        },
    )
    .await
    .expect_err("duplicate should fail");
    assert_eq!(dup_err.code(), Code::AlreadyExists);

    // 3. ListCollections
    let listed: ListCollectionsResponse = grpc_unary(
        channel.clone(),
        paths::LIST_COLLECTIONS,
        ListCollectionsRequest {},
    )
    .await
    .expect("gRPC ListCollections");
    assert_eq!(listed.collections.len(), 1);
    assert_eq!(listed.collections[0].name, "grpc_docs");

    // 4. UpsertBatch
    let upserted: UpsertBatchResponse = grpc_unary(
        channel.clone(),
        paths::UPSERT_BATCH,
        UpsertBatchRequest {
            collection: "grpc_docs".to_string(),
            points: vec![
                PointMessage {
                    id: 10,
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata_json: r#"{"lang":{"string":"rust"}}"#.to_string(),
                    text: Some("tonic grpc rust server".to_string()),
                },
                PointMessage {
                    id: 20,
                    vector: vec![0.0, 1.0, 0.0, 0.0],
                    metadata_json: r#"{"lang":{"string":"python"}}"#.to_string(),
                    text: Some("python demo client".to_string()),
                },
            ],
        },
    )
    .await
    .expect("gRPC UpsertBatch");
    assert_eq!(upserted.upserted, 2);

    // 5. Search (filtered + hybrid)
    let filter_json = serde_json::to_string(&FilterExpr::eq("lang", "rust")).expect("filter json");
    let search_resp: SearchGrpcResponse = grpc_unary(
        channel.clone(),
        paths::SEARCH,
        SearchGrpcRequest {
            collection: "grpc_docs".to_string(),
            vector: vec![0.9, 0.1, 0.0, 0.0],
            text: Some("grpc server".to_string()),
            top_k: 2,
            ef_search: Some(32),
            filter_json: Some(filter_json),
            include_metadata: true,
            include_text: false,
            rescore_factor: None,
            fusion_json: None,
        },
    )
    .await
    .expect("gRPC Search");
    assert_eq!(search_resp.hits.len(), 1);
    assert_eq!(search_resp.hits[0].id, 10);

    // Invalid dimension -> InvalidArgument
    let bad_search = grpc_unary::<_, SearchGrpcResponse>(
        channel.clone(),
        paths::SEARCH,
        SearchGrpcRequest {
            collection: "grpc_docs".to_string(),
            vector: vec![1.0, 2.0],
            text: None,
            top_k: 1,
            ef_search: None,
            filter_json: None,
            include_metadata: false,
            include_text: false,
            rescore_factor: None,
            fusion_json: None,
        },
    )
    .await
    .expect_err("wrong dim should fail");
    assert_eq!(bad_search.code(), Code::InvalidArgument);

    // 6. DeletePoint
    let deleted: DeletePointResponse = grpc_unary(
        channel.clone(),
        paths::DELETE_POINT,
        DeletePointRequest {
            collection: "grpc_docs".to_string(),
            id: 20,
        },
    )
    .await
    .expect("gRPC DeletePoint");
    assert!(deleted.deleted);

    let missing_del = grpc_unary::<_, DeletePointResponse>(
        channel.clone(),
        paths::DELETE_POINT,
        DeletePointRequest {
            collection: "grpc_docs".to_string(),
            id: 999,
        },
    )
    .await
    .expect_err("missing delete should fail");
    assert_eq!(missing_del.code(), Code::NotFound);

    // 7. GetStats
    let stats: CollectionStatsMessage = grpc_unary(
        channel.clone(),
        paths::GET_STATS,
        GetStatsRequest {
            name: "grpc_docs".to_string(),
        },
    )
    .await
    .expect("gRPC GetStats");
    assert_eq!(stats.live_count, 1);
    assert_eq!(stats.deleted_count, 1);

    // 8. Compact
    let compacted: CollectionStatsMessage = grpc_unary(
        channel,
        paths::COMPACT,
        CompactRequest {
            name: "grpc_docs".to_string(),
        },
    )
    .await
    .expect("gRPC Compact");
    assert_eq!(compacted.live_count, 1);
    assert_eq!(compacted.deleted_count, 0);
}

#[tokio::test]
async fn rest_sql_endpoint_end_to_end() {
    let server = TestServer::start().await;

    let exec = |query: &str| {
        let client = server.client.clone();
        let url = server.url("/v1/sql");
        let q = query.to_string();
        async move {
            client
                .post(url)
                .json(&json!({"query": q}))
                .send()
                .await
                .expect("POST /v1/sql")
        }
    };

    // Create collection
    let resp = exec("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')").await;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(body["type"], "created");
    assert_eq!(body["name"], "docs");

    // Show collections
    let resp = exec("SHOW COLLECTIONS").await;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(body["type"], "collections");
    assert!(body["names"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "docs"));

    // Insert points via REST batch for convenience
    let points = sample_points();
    let upsert_resp = server
        .client
        .post(server.url("/v1/collections/docs/points/batch"))
        .json(&points)
        .send()
        .await
        .expect("batch upsert");
    assert_eq!(upsert_resp.status(), reqwest::StatusCode::OK);

    // Vector SQL select
    let resp = exec("SELECT id, text FROM docs WHERE lang = 'rust' ORDER BY vector <=> [1.0, 0.0, 0.0, 0.0] LIMIT 5").await;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(body["type"], "rows");
    let rows = body["rows"].as_array().expect("rows array");
    assert!(!rows.is_empty());
    // should include rust docs
    let ids: Vec<i64> = rows
        .iter()
        .filter_map(|r| r["values"]["id"].as_i64())
        .collect();
    assert!(ids.contains(&1) || ids.contains(&2) || ids.contains(&6));

    // Hybrid SQL (text match + vector) with RRF
    let resp = exec("SELECT id FROM docs WHERE text MATCH 'acorn graph' AND lang = 'rust' ORDER BY vector <=> [0.8, 0.2, 0.0, 0.0] LIMIT 3 USING RRF(k=60)").await;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(body["type"], "rows");
    let rows = body["rows"].as_array().expect("rows array");
    assert!(rows.iter().any(|r| r["values"]["id"].as_i64() == Some(2)));

    // Delete via SQL
    let resp = exec("DELETE FROM docs WHERE id = 6").await;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(body["type"], "affected");
    assert_eq!(body["count"], 1);

    // Invalid SQL -> 400
    let resp = exec("SELEC bad FROM docs").await;
    assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.expect("json");
    assert!(!body["error"].as_str().unwrap_or_default().is_empty());

    // Drop collection
    let resp = exec("DROP COLLECTION docs").await;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(body["type"], "dropped");
    assert_eq!(body["name"], "docs");
}

#[tokio::test]
async fn studio_explain_three_regimes_and_sample_endpoints() {
    let server = TestServer::start().await;

    // 1. GET /studio serves embedded HTML.
    let studio_resp = server
        .client
        .get(server.url("/studio"))
        .send()
        .await
        .expect("GET /studio");
    assert_eq!(studio_resp.status(), reqwest::StatusCode::OK);
    let content_type = studio_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(content_type.contains("text/html"));
    let html = studio_resp.text().await.expect("studio html");
    assert!(html.contains("LocusDB Studio"));
    assert!(html.contains("/v1/collections/"));

    // 2. GET / redirects to /studio.
    let no_redirect = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("no redirect client");
    let root_resp = no_redirect
        .get(server.url("/"))
        .send()
        .await
        .expect("GET /");
    assert!(root_resp.status().is_redirection());
    assert_eq!(
        root_resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/studio")
    );

    // 3. Create collection with 1000 points so tiny-candidate heuristic doesn't mask ACORN-1.
    let mut cfg = CollectionConfig::new("planner_demo", 4);
    cfg.wal_sync_on_write = false;
    server
        .client
        .post(server.url("/v1/collections"))
        .json(&cfg)
        .send()
        .await
        .expect("create collection")
        .error_for_status()
        .expect("create status");

    let points: Vec<PointRecord> = (0..1000_u64)
        .map(|i| {
            let mut metadata = BTreeMap::new();
            metadata.insert("bucket".to_string(), MetadataValue::from(i as i64));
            let angle = (i as f32) * 0.01;
            PointRecord {
                id: i + 1,
                vector: vec![angle.cos(), angle.sin(), 0.05, 0.0],
                metadata,
                text: Some(format!("paper number {i} filtered vector search")),
            }
        })
        .collect();
    server
        .client
        .post(server.url("/v1/collections/planner_demo/points/batch"))
        .json(&points)
        .send()
        .await
        .expect("batch upsert")
        .error_for_status()
        .expect("upsert status");

    // 4. GET /sample honors limit query param and returns live points.
    let sample_resp: Vec<PointRecord> = server
        .client
        .get(server.url("/v1/collections/planner_demo/sample?limit=25"))
        .send()
        .await
        .expect("GET /sample")
        .error_for_status()
        .expect("sample status")
        .json()
        .await
        .expect("sample json");
    assert_eq!(sample_resp.len(), 25);

    // 5. POST /explain across unfiltered + all 3 selectivity regimes.
    let explain = |filter: Option<FilterExpr>| {
        let client = server.client.clone();
        let url = server.url("/v1/collections/planner_demo/explain");
        async move {
            let req = SearchRequest {
                vector: Some(vec![1.0, 0.0, 0.05, 0.0]),
                top_k: 10,
                filter,
                ..SearchRequest::default()
            };
            client
                .post(url)
                .json(&req)
                .send()
                .await
                .expect("POST /explain")
                .error_for_status()
                .expect("explain status")
                .json::<Value>()
                .await
                .expect("explain json")
        }
    };

    let unfiltered = explain(None).await;
    assert_eq!(unfiltered["plan"], "unfiltered_hnsw");
    assert_eq!(unfiltered["total_live"], 1000);

    // Regime 1: 2% selectivity -> exact_bitmap_scan
    let exact = explain(Some(FilterExpr::lt("bucket", 20_i64))).await;
    assert_eq!(exact["plan"], "exact_bitmap_scan");
    assert_eq!(exact["matched_count"], 20);

    // Regime 2: 30% selectivity (300 > 256 tiny cutoff) -> acorn_1
    let acorn = explain(Some(FilterExpr::lt("bucket", 300_i64))).await;
    assert_eq!(acorn["plan"], "acorn_1");
    assert_eq!(acorn["matched_count"], 300);

    // Regime 3: 50% selectivity -> hnsw_oversampled_postfilter
    let post = explain(Some(FilterExpr::lt("bucket", 500_i64))).await;
    assert_eq!(post["plan"], "hnsw_oversampled_postfilter");
    assert_eq!(post["matched_count"], 500);
    assert!(post["ef_search"].as_u64().unwrap_or(0) >= 128);
}
