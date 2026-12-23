//! Real multi-node HTTP integration tests for `locusdb-cluster`.

use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use locusdb_cluster::{
    coordinator_router, ClusterCoordinator, ReadPreference, RunningNode, ShardEndpoint, ShardNode,
    ShardNodeConfig, ShardSearchRequest, WalWatermarkResponse,
};
use locusdb_core::collection::LocusDb;
use locusdb_core::{
    CollectionConfig, CollectionStats, ExternalId, FilterExpr, FusionStrategy, HnswConfig,
    Metadata, MetadataValue, Metric, PointRecord, SearchHit, SearchRequest,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::tempdir;
use tokio::net::TcpListener;

fn ephemeral_addr() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

fn collection_cfg(name: &str, dim: usize) -> CollectionConfig {
    CollectionConfig {
        name: name.to_string(),
        dimension: dim,
        metric: Metric::Cosine,
        hnsw: HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 128,
        },
        wal_sync_on_write: false,
        ..CollectionConfig::default()
    }
}

fn generate_points(count: usize, dim: usize, seed: u64) -> Vec<PointRecord> {
    let mut rng = StdRng::seed_from_u64(seed);
    let categories = ["rust", "python", "systems", "database"];
    let vocab = [
        "vector",
        "search",
        "hnsw",
        "acorn",
        "wal",
        "replication",
        "shard",
        "consistent",
        "hash",
        "bm25",
        "hybrid",
        "fusion",
    ];

    (0..count)
        .map(|i| {
            let vector: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
            let mut metadata = Metadata::new();
            metadata.insert(
                "category".to_string(),
                MetadataValue::from(categories[i % categories.len()]),
            );
            metadata.insert(
                "year".to_string(),
                MetadataValue::from(2020_i64 + (i % 7) as i64),
            );
            metadata.insert("seq".to_string(), MetadataValue::from(i as i64));

            // Deterministic rich text corpus with tiered keyword relevance across shards
            // (avoids artificial 30-way BM25 ties while testing distributed IDF + global RRF).
            let text = if i == 0 {
                format!(
                    "distributed {} {} {} {} {} engine doc {i}",
                    vocab[0], vocab[1], vocab[5], vocab[11], vocab[6]
                )
            } else if i % 10 == 0 && i < 100 {
                format!(
                    "distributed {} {} {} {} engine doc {i}",
                    vocab[0], vocab[1], vocab[5], vocab[11]
                )
            } else if i % 10 == 0 {
                format!("distributed {} {} note {i}", vocab[0], vocab[1])
            } else {
                let w1 = vocab[i % vocab.len()];
                let w2 = vocab[(i * 3 + 1) % vocab.len()];
                let w3 = vocab[(i * 5 + 2) % vocab.len()];
                format!("{w1} {w2} {w3} note {i}")
            };

            PointRecord {
                id: (i + 1) as ExternalId,
                vector,
                metadata,
                text: Some(text),
            }
        })
        .collect()
}

async fn spawn_primary(shard_id: u32, dir: &std::path::Path) -> RunningNode {
    let cfg = ShardNodeConfig::primary(format!("primary-{shard_id}"), shard_id, dir);
    let node = ShardNode::open(cfg).unwrap();
    node.spawn(ephemeral_addr()).await.unwrap()
}

async fn spawn_replica(shard_id: u32, primary_url: &str, dir: &std::path::Path) -> RunningNode {
    let mut cfg =
        ShardNodeConfig::replica(format!("replica-{shard_id}"), shard_id, primary_url, dir);
    cfg.poll_interval = Duration::from_millis(20);
    let node = ShardNode::open(cfg).unwrap();
    node.spawn(ephemeral_addr()).await.unwrap()
}

/// Returns a local port guaranteed to be unbound right after the listener is dropped.
async fn dead_local_url() -> String {
    let listener = TcpListener::bind(ephemeral_addr()).await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{addr}")
}

#[tokio::test]
async fn test_three_shard_scatter_gather_and_global_exactness() {
    let tmp = tempdir().unwrap();
    let dim = 32;
    let total_points = 300;
    let col_name = "docs";

    // Spin up 3 independent primary shard servers on ephemeral ports.
    let s0 = spawn_primary(0, &tmp.path().join("shard0")).await;
    let s1 = spawn_primary(1, &tmp.path().join("shard1")).await;
    let s2 = spawn_primary(2, &tmp.path().join("shard2")).await;

    let shards = vec![
        ShardEndpoint::new(0, s0.url(), vec![]),
        ShardEndpoint::new(1, s1.url(), vec![]),
        ShardEndpoint::new(2, s2.url(), vec![]),
    ];
    let coordinator =
        Arc::new(ClusterCoordinator::new(shards, ReadPreference::PrimaryOnly).unwrap());

    // Reference single-node DB for exact ground truth comparison.
    let ref_db = LocusDb::open(tmp.path().join("reference")).unwrap();
    let cfg = collection_cfg(col_name, dim);
    let ref_col = ref_db.create_collection(cfg.clone()).unwrap();

    // Create collection across all 3 shards in parallel.
    let create_lsns = coordinator.create_collection(&cfg).await.unwrap();
    assert_eq!(create_lsns.len(), 3);

    // Ingest 300 points with metadata & text into both cluster and single-node reference.
    let points = generate_points(total_points, dim, 2026_0421);
    ref_col.upsert_batch(points.clone()).unwrap();

    let upsert_res = coordinator
        .upsert_batch(col_name, points.clone())
        .await
        .unwrap();
    assert_eq!(upsert_res.inserted, total_points);
    assert_eq!(upsert_res.lsn_vector.len(), 3);

    // Verify points are genuinely distributed across all 3 shards.
    let client = reqwest::Client::new();
    let mut shard_counts = Vec::new();
    for node in [&s0, &s1, &s2] {
        let stats: CollectionStats = client
            .get(format!(
                "{}/internal/collections/{col_name}/stats",
                node.url()
            ))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            stats.live_count > 50,
            "expected balanced distribution across 3 shards, got {} on {}",
            stats.live_count,
            node.node.node_id()
        );
        shard_counts.push(stats.live_count);
    }
    assert_eq!(shard_counts.iter().sum::<usize>(), total_points);

    // 1. Unfiltered vector search exactness against single-node ground truth.
    let query_vec = points[42].vector.clone();
    let vec_req = SearchRequest {
        vector: Some(query_vec.clone()),
        top_k: 10,
        ef_search: Some(256),
        include_metadata: true,
        include_text: true,
        ..SearchRequest::default()
    };
    let expected_vec = ref_col.search(&vec_req).unwrap();
    let cluster_vec = coordinator.search(col_name, &vec_req, None).await.unwrap();
    assert_eq!(cluster_vec.len(), 10);
    assert_eq!(
        cluster_vec.iter().map(|h| h.id).collect::<Vec<_>>(),
        expected_vec.iter().map(|h| h.id).collect::<Vec<_>>(),
        "unfiltered scatter-gather top-10 IDs must match single-node ground truth"
    );
    for (c, e) in cluster_vec.iter().zip(expected_vec.iter()) {
        assert!(
            (c.score - e.score).abs() < 1e-4,
            "score mismatch for id {}: cluster={} vs ref={}",
            c.id,
            c.score,
            e.score
        );
    }

    // 2. Filtered vector search (category == "rust" && year >= 2023) exactness.
    let filtered_req = SearchRequest {
        vector: Some(query_vec.clone()),
        top_k: 10,
        ef_search: Some(256),
        filter: Some(FilterExpr::and(vec![
            FilterExpr::eq("category", "rust"),
            FilterExpr::gte("year", 2023_i64),
        ])),
        include_metadata: true,
        include_text: true,
        ..SearchRequest::default()
    };
    let expected_filt = ref_col.search(&filtered_req).unwrap();
    let cluster_filt = coordinator
        .search(col_name, &filtered_req, None)
        .await
        .unwrap();
    assert_eq!(cluster_filt.len(), expected_filt.len());
    assert_eq!(
        cluster_filt.iter().map(|h| h.id).collect::<Vec<_>>(),
        expected_filt.iter().map(|h| h.id).collect::<Vec<_>>(),
        "filtered scatter-gather top-10 IDs must match single-node ground truth"
    );

    // 3. Hybrid BM25 + RRF search via coordinator.
    // Note: use a shared vector + high-signal query terms so global rank fusion is verifiable.
    let hybrid_req = SearchRequest {
        vector: Some(points[0].vector.clone()),
        text: Some("distributed vector search replication fusion".to_string()),
        top_k: 10,
        ef_search: Some(256),
        fusion: FusionStrategy::Rrf { k: 60 },
        include_metadata: true,
        include_text: true,
        ..SearchRequest::default()
    };
    let expected_hybrid = ref_col.search(&hybrid_req).unwrap();
    let cluster_hybrid = coordinator
        .search(col_name, &hybrid_req, None)
        .await
        .unwrap();
    assert_eq!(cluster_hybrid.len(), 10);
    // Point 1 (index 0) is exact vector match AND matches all 5 BM25 query terms.
    assert_eq!(cluster_hybrid[0].id, expected_hybrid[0].id);
    assert_eq!(cluster_hybrid[0].id, 1);

    let ref_ids: HashSet<ExternalId> = expected_hybrid.iter().map(|h| h.id).collect();
    let cluster_ids: HashSet<ExternalId> = cluster_hybrid.iter().map(|h| h.id).collect();
    let overlap = ref_ids.intersection(&cluster_ids).count();
    assert!(
        overlap >= 9,
        "expected >= 9/10 hybrid RRF overlap with single-node exact ground truth, got {overlap}/10 (ref={ref_ids:?}, cluster={cluster_ids:?})"
    );
    // Verify strictly non-increasing scores in merged output.
    for pair in cluster_hybrid.windows(2) {
        assert!(pair[0].score >= pair[1].score);
    }

    // 4. Verify coordinator HTTP API end-to-end (`get` + `delete` + `status`).
    let coord_listener = TcpListener::bind(ephemeral_addr()).await.unwrap();
    let coord_addr = coord_listener.local_addr().unwrap();
    let coord_router = coordinator_router(Arc::clone(&coordinator));
    let coord_handle = tokio::spawn(async move {
        axum::serve(coord_listener, coord_router).await.unwrap();
    });

    let got: PointRecord = client
        .get(format!(
            "http://{coord_addr}/v1/collections/{col_name}/points/1"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(got.id, 1);
    assert_eq!(got.text, points[0].text);

    let del_resp = client
        .delete(format!(
            "http://{coord_addr}/v1/collections/{col_name}/points/1"
        ))
        .send()
        .await
        .unwrap();
    assert!(del_resp.status().is_success());
    let after_del = coordinator.get(col_name, 1, None).await.unwrap();
    assert!(after_del.is_none());

    coord_handle.abort();
    s0.shutdown().await;
    s1.shutdown().await;
    s2.shutdown().await;
}

#[tokio::test]
async fn test_primary_replica_async_wal_streaming_and_read_after_write() {
    let tmp = tempdir().unwrap();
    let dim = 16;
    let col_name = "replicated";

    let primary = spawn_primary(0, &tmp.path().join("primary")).await;
    let replica = spawn_replica(0, &primary.url(), &tmp.path().join("replica")).await;
    let client = reqwest::Client::new();

    // 1. Verify replica rejects mutating writes with 409 Conflict.
    let cfg = collection_cfg(col_name, dim);
    let reject_create = client
        .post(format!("{}/internal/collections", replica.url()))
        .json(&cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(reject_create.status(), reqwest::StatusCode::CONFLICT);
    let reject_body: serde_json::Value = reject_create.json().await.unwrap();
    assert_eq!(reject_body["code"], "read_only_replica");

    // 2. Create collection on Primary.
    let create_resp = client
        .post(format!("{}/internal/collections", primary.url()))
        .json(&cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(create_resp.status(), reqwest::StatusCode::CREATED);

    // 3. Write 50 points to Primary.
    let points = generate_points(50, dim, 999);
    let upsert_resp: serde_json::Value = client
        .post(format!(
            "{}/internal/collections/{col_name}/points/batch",
            primary.url()
        ))
        .json(&points)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(upsert_resp["inserted"], 50);

    // Verify replica rejects batch writes too.
    let reject_upsert = client
        .post(format!(
            "{}/internal/collections/{col_name}/points/batch",
            replica.url()
        ))
        .json(&points[..1])
        .send()
        .await
        .unwrap();
    assert_eq!(reject_upsert.status(), reqwest::StatusCode::CONFLICT);

    // 4. Delete 5 points on Primary (IDs 1..=5).
    let mut final_lsn = 0u64;
    for id in 1..=5u64 {
        let del: serde_json::Value = client
            .delete(format!(
                "{}/internal/collections/{col_name}/points/{id}",
                primary.url()
            ))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(del["deleted"], true);
        final_lsn = del["lsn"].as_u64().unwrap();
    }
    // 1 create + 50 upserts + 5 deletes = 56 committed LSNs.
    assert_eq!(final_lsn, 56);

    // 5. Read-after-write: wait for `final_lsn` on Replica via `wait_for_lsn`.
    let applied = replica
        .node
        .wait_for_lsn(final_lsn, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(applied, final_lsn);

    // Verify exact watermark & zero replication lag.
    let watermark: WalWatermarkResponse = client
        .get(format!("{}/internal/wal/watermark", replica.url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(watermark.current_lsn, final_lsn);
    assert_eq!(watermark.primary_lsn, Some(final_lsn));
    assert_eq!(watermark.replication_lag, Some(0));

    // Verify exact live count == 45 on Replica.
    let replica_stats: CollectionStats = client
        .get(format!(
            "{}/internal/collections/{col_name}/stats?min_lsn={final_lsn}",
            replica.url()
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(replica_stats.live_count, 45);

    // Verify deleted points return 404 on Replica, surviving points have exact metadata & text.
    for id in 1..=5u64 {
        let resp = client
            .get(format!(
                "{}/internal/collections/{col_name}/points/{id}?min_lsn={final_lsn}",
                replica.url()
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
    }

    for point in &points[5..] {
        let rep_point: PointRecord = client
            .get(format!(
                "{}/internal/collections/{col_name}/points/{}?min_lsn={final_lsn}",
                replica.url(),
                point.id
            ))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(rep_point.id, point.id);
        assert_eq!(rep_point.metadata, point.metadata);
        assert_eq!(rep_point.text, point.text);
    }

    // Verify Replica serves search queries directly (with min_lsn).
    let search_req = ShardSearchRequest {
        request: SearchRequest {
            vector: Some(points[10].vector.clone()),
            top_k: 5,
            include_metadata: true,
            include_text: true,
            ..SearchRequest::default()
        },
        min_lsn: Some(final_lsn),
        timeout_ms: Some(2000),
    };
    let hits: Vec<SearchHit> = client
        .post(format!(
            "{}/internal/collections/{col_name}/search",
            replica.url()
        ))
        .json(&search_req)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hits.len(), 5);
    assert_eq!(hits[0].id, points[10].id);
    assert_eq!(hits[0].text, points[10].text);

    replica.shutdown().await;
    primary.shutdown().await;
}

#[tokio::test]
async fn test_replica_failover_to_primary() {
    let tmp = tempdir().unwrap();
    let dim = 16;
    let col_name = "failover_docs";

    let primary = spawn_primary(0, &tmp.path().join("primary")).await;
    let dead_replica = dead_local_url().await;

    let coordinator = ClusterCoordinator::new(
        vec![ShardEndpoint::new(0, primary.url(), vec![dead_replica])],
        ReadPreference::PreferReplica,
    )
    .unwrap();

    let cfg = collection_cfg(col_name, dim);
    let create_lsns = coordinator.create_collection(&cfg).await.unwrap();
    assert_eq!(create_lsns.get(&0), Some(&1));

    let points = generate_points(25, dim, 777);
    let upsert_res = coordinator
        .upsert_batch(col_name, points.clone())
        .await
        .unwrap();
    assert_eq!(upsert_res.inserted, 25);

    // Search via PreferReplica with dead replica URL must seamlessly fail over to Primary.
    let search_req = SearchRequest {
        vector: Some(points[7].vector.clone()),
        top_k: 5,
        include_metadata: true,
        include_text: true,
        ..SearchRequest::default()
    };
    let mut min_lsn_vec = BTreeMap::new();
    min_lsn_vec.insert(0, *upsert_res.lsn_vector.get(&0).unwrap());

    let hits = coordinator
        .search(col_name, &search_req, Some(&min_lsn_vec))
        .await
        .unwrap();
    assert_eq!(hits.len(), 5);
    assert_eq!(hits[0].id, points[7].id);

    // Point lookup must also seamlessly fail over to Primary.
    let got = coordinator
        .get(col_name, points[7].id, None)
        .await
        .unwrap()
        .expect("point should be returned via failover to primary");
    assert_eq!(got.id, points[7].id);
    assert_eq!(got.metadata, points[7].metadata);

    primary.shutdown().await;
}
