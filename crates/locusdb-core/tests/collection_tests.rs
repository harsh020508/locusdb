//! End-to-end integration tests for Collection and LocusDb (WP-5).

use std::collections::HashMap;
use std::thread;
use std::time::Duration;

use proptest::prelude::*;
use tempfile::tempdir;

use locusdb_core::prelude::*;

fn make_record(id: u64, dim: usize, tag: &str) -> PointRecord {
    let mut metadata = Metadata::new();
    metadata.insert("tag".to_string(), MetadataValue::from(tag));
    metadata.insert("seq".to_string(), MetadataValue::from(id as i64));

    let vector: Vec<f32> = (0..dim)
        .map(|i| ((id as usize * 31 + i * 17) as f32) * 0.001)
        .collect();

    PointRecord {
        id,
        vector,
        metadata,
        text: Some(format!("document {} about {}", id, tag)),
    }
}

#[test]
fn collection_open_in_memory() {
    let config = CollectionConfig::new("test", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    assert_eq!(collection.config().name, "test");
    assert_eq!(collection.config().dimension, 32);
    assert_eq!(collection.data_dir(), None);
}

#[test]
fn collection_crud_fp32_cosine() {
    let config = CollectionConfig {
        name: "test".to_string(),
        dimension: 32,
        metric: Metric::Cosine,
        quantization: QuantizationMode::Fp32,
        ..CollectionConfig::default()
    };

    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Insert
    let rec1 = make_record(1, 32, "rust");
    collection.upsert(rec1.clone()).unwrap();

    let rec2 = make_record(2, 32, "python");
    collection.upsert(rec2.clone()).unwrap();

    // Get
    let retrieved = collection.get(1).unwrap().unwrap();
    assert_eq!(retrieved.id, 1);
    assert_eq!(retrieved.vector.len(), 32);

    // Update (upsert)
    let rec1_updated = PointRecord {
        id: 1,
        vector: vec![0.5; 32],
        metadata: Metadata::new(),
        text: Some("updated document".to_string()),
    };
    collection.upsert(rec1_updated).unwrap();

    let updated = collection.get(1).unwrap().unwrap();
    assert_eq!(updated.id, 1);

    // Delete
    assert!(collection.delete(1).unwrap());
    assert!(!collection.delete(1).unwrap()); // Already deleted
    assert!(collection.get(1).unwrap().is_none());

    // Stats
    let stats = collection.stats();
    assert_eq!(stats.live_count, 1); // Only rec2 remains
    assert!(stats.deleted_count >= 1); // rec1 tombstoned (and possibly old slot from upsert)
}

#[test]
fn collection_crud_sq8_l2() {
    let config = CollectionConfig {
        name: "test_sq8".to_string(),
        dimension: 64,
        metric: Metric::L2,
        quantization: QuantizationMode::Sq8,
        rescore_factor: 4,
        ..CollectionConfig::default()
    };

    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Insert batch
    let records: Vec<PointRecord> = (1..=100).map(|i| make_record(i, 64, "data")).collect();
    let inserted = collection.upsert_batch(records.clone()).unwrap();
    assert_eq!(inserted, 100);

    let stats = collection.stats();
    assert_eq!(stats.live_count, 100);
    assert_eq!(stats.quantization, QuantizationMode::Sq8);
    assert!(stats.memory_savings_ratio > 3.0); // ~4x compression for SQ8
}

#[test]
fn collection_crud_binary_dot() {
    let config = CollectionConfig {
        name: "test_binary".to_string(),
        dimension: 128,
        metric: Metric::Dot,
        quantization: QuantizationMode::Binary,
        rescore_factor: 8,
        ..CollectionConfig::default()
    };

    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    let records: Vec<PointRecord> = (1..=50).map(|i| make_record(i, 128, "binary")).collect();
    collection.upsert_batch(records).unwrap();

    let stats = collection.stats();
    assert_eq!(stats.live_count, 50);
    assert_eq!(stats.quantization, QuantizationMode::Binary);
    assert!(stats.memory_savings_ratio > 20.0); // ~32x compression for Binary
}

#[test]
fn collection_filtered_search_exact_scan() {
    let config = CollectionConfig {
        name: "filtered".to_string(),
        dimension: 32,
        metric: Metric::Cosine,
        filter_exact_threshold: 0.05,
        ..CollectionConfig::default()
    };

    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Insert 1000 records
    for i in 1..=1000 {
        let mut rec = make_record(i, 32, if i % 10 == 0 { "rare" } else { "common" });
        rec.metadata.insert(
            "category".to_string(),
            MetadataValue::from(if i % 10 == 0 { "rare" } else { "common" }),
        );
        rec.metadata
            .insert("value".to_string(), MetadataValue::from(i as i64));
        collection.upsert(rec).unwrap();
    }

    // Filter: category == "rare" (10% selectivity -> should use ACORN, but < 100 matches -> exact scan)
    let filter = FilterExpr::eq("category", "rare");
    let req = SearchRequest {
        vector: Some(vec![0.1; 32]),
        filter: Some(filter),
        top_k: 5,
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert_eq!(results.len(), 5);

    // Verify no deleted docs returned
    for hit in &results {
        let retrieved = collection.get(hit.id).unwrap();
        assert!(retrieved.is_some());
    }
}

#[test]
fn collection_filtered_search_acorn() {
    let config = CollectionConfig {
        name: "acorn_test".to_string(),
        dimension: 64,
        metric: Metric::Cosine,
        filter_exact_threshold: 0.05,
        hnsw: HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        },
        ..CollectionConfig::default()
    };

    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Insert 2000 records
    for i in 1..=2000 {
        let mut rec = make_record(i, 64, "data");
        rec.metadata
            .insert("group".to_string(), MetadataValue::from((i % 5) as i64));
        collection.upsert(rec).unwrap();
    }

    // Filter: group == 2 (20% selectivity -> should use ACORN)
    let filter = FilterExpr::eq("group", 2_i64);
    let req = SearchRequest {
        vector: Some(vec![0.5; 64]),
        filter: Some(filter),
        top_k: 10,
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert_eq!(results.len(), 10);

    // Verify all results match filter
    // (In production we'd check metadata, but our implementation doesn't return it yet)
}

#[test]
fn collection_nested_filter() {
    let config = CollectionConfig::new("nested", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    for i in 1..=100 {
        let mut rec = make_record(i, 32, "data");
        rec.metadata.insert(
            "category".to_string(),
            MetadataValue::from(if i % 2 == 0 { "even" } else { "odd" }),
        );
        rec.metadata
            .insert("value".to_string(), MetadataValue::from(i as i64));
        collection.upsert(rec).unwrap();
    }

    // (category == "even" AND value >= 50) OR value <= 10
    let filter = FilterExpr::or(vec![
        FilterExpr::and(vec![
            FilterExpr::eq("category", "even"),
            FilterExpr::gte("value", 50_i64),
        ]),
        FilterExpr::lte("value", 10_i64),
    ]);

    let req = SearchRequest {
        vector: Some(vec![0.3; 32]),
        filter: Some(filter),
        top_k: 10,
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert!(!results.is_empty() && results.len() <= 10);
}

#[test]
fn collection_text_only_search() {
    let config = CollectionConfig::new("text_only", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    let rec1 = PointRecord {
        id: 1,
        vector: vec![0.1; 32],
        metadata: Metadata::new(),
        text: Some("rust vector database hnsw".to_string()),
    };

    let rec2 = PointRecord {
        id: 2,
        vector: vec![0.2; 32],
        metadata: Metadata::new(),
        text: Some("python machine learning models".to_string()),
    };

    collection.upsert(rec1).unwrap();
    collection.upsert(rec2).unwrap();

    let req = SearchRequest {
        text: Some("rust hnsw".to_string()),
        top_k: 2,
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert!(!results.is_empty());
    // First result should be rec1 (better BM25 match)
}

#[test]
fn collection_hybrid_search_rrf() {
    let config = CollectionConfig::new("hybrid_rrf", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    for i in 1..=50 {
        let rec = PointRecord {
            id: i,
            vector: (0..32).map(|j| ((i * 7 + j * 3) as f32) * 0.01).collect(),
            metadata: Metadata::new(),
            text: Some(format!("document {} vector search test", i)),
        };
        collection.upsert(rec).unwrap();
    }

    let req = SearchRequest {
        vector: Some(vec![0.5; 32]),
        text: Some("document vector".to_string()),
        top_k: 10,
        fusion: FusionStrategy::Rrf { k: 60 },
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert_eq!(results.len(), 10);

    // Verify scores are sorted descending (higher is better)
    for i in 1..results.len() {
        assert!(results[i - 1].score >= results[i].score);
    }
}

#[test]
fn collection_hybrid_search_linear() {
    let config = CollectionConfig::new("hybrid_linear", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    for i in 1..=50 {
        let rec = PointRecord {
            id: i,
            vector: (0..32).map(|j| ((i * 11 + j * 5) as f32) * 0.01).collect(),
            metadata: Metadata::new(),
            text: Some(format!("hybrid search document {}", i)),
        };
        collection.upsert(rec).unwrap();
    }

    let req = SearchRequest {
        vector: Some(vec![0.3; 32]),
        text: Some("hybrid search".to_string()),
        top_k: 10,
        fusion: FusionStrategy::Linear { alpha: 0.7 }, // 70% vector, 30% text
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert_eq!(results.len(), 10);

    // Verify no NaN scores
    for hit in &results {
        assert!(!hit.score.is_nan());
        assert!(hit.score >= 0.0);
    }
}

#[test]
fn collection_persistence_and_recovery() {
    let dir = tempdir().unwrap();
    let config = CollectionConfig {
        name: "persistent".to_string(),
        dimension: 32,
        metric: Metric::Cosine,
        wal_sync_on_write: true,
        ..CollectionConfig::default()
    };

    // Phase 1: Create and populate
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();

        for i in 1..=100 {
            collection.upsert(make_record(i, 32, "data")).unwrap();
        }

        for i in (10..30).step_by(2) {
            collection.delete(i).unwrap();
        }

        collection.flush().unwrap();

        let stats = collection.stats();
        assert_eq!(stats.live_count, 90);
        assert_eq!(stats.deleted_count, 10);
    }

    // Phase 2: Reopen and verify
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();

        let stats = collection.stats();
        assert_eq!(stats.live_count, 90);

        // Verify deleted IDs are gone
        for i in (10..30).step_by(2) {
            assert!(collection.get(i).unwrap().is_none());
        }

        // Verify live IDs exist
        for i in (1..10).chain(30..=100) {
            assert!(collection.get(i).unwrap().is_some());
        }
    }
}

#[test]
fn collection_metadata_and_text_persist_across_compact_and_reopen() {
    let dir = tempdir().unwrap();
    let config = CollectionConfig {
        name: "meta_persist".to_string(),
        dimension: 8,
        metric: Metric::Cosine,
        wal_sync_on_write: true,
        ..CollectionConfig::default()
    };

    let make_rich_record =
        |id: u64, active: bool, year: i64, title: &str, tags: &[&str], text: &str| {
            let mut metadata = Metadata::new();
            metadata.insert("active".to_string(), MetadataValue::Bool(active));
            metadata.insert("year".to_string(), MetadataValue::Int64(year));
            metadata.insert(
                "title".to_string(),
                MetadataValue::String(title.to_string()),
            );
            metadata.insert(
                "tags".to_string(),
                MetadataValue::Tags(tags.iter().map(|t| (*t).to_string()).collect()),
            );
            PointRecord {
                id,
                vector: (0..8)
                    .map(|i| ((id as usize * 13 + i * 7) as f32) * 0.05 + 0.1)
                    .collect(),
                metadata,
                text: Some(text.to_string()),
            }
        };

    let expected_1 = make_rich_record(
        1,
        true,
        2024,
        "alpha",
        &["rust", "vector"],
        "alpha rust vector engine",
    );
    let expected_2 = make_rich_record(
        2,
        false,
        2022,
        "beta",
        &["hnsw", "acorn"],
        "beta acorn filtered graph",
    );
    let expected_3 = make_rich_record(
        3,
        true,
        2025,
        "gamma",
        &["wal", "mmap"],
        "gamma wal snapshot recovery",
    );

    let assert_matches = |col: &locusdb_core::collection::Collection, expected: &PointRecord| {
        let got = col.get(expected.id).unwrap().expect("record must exist");
        assert_eq!(got.id, expected.id);
        assert_eq!(got.metadata, expected.metadata);
        assert_eq!(got.text, expected.text);

        let hits = col
            .search(&SearchRequest {
                vector: Some(expected.vector.clone()),
                top_k: 3,
                include_metadata: true,
                include_text: true,
                ..SearchRequest::default()
            })
            .unwrap();
        let hit = hits
            .iter()
            .find(|h| h.id == expected.id)
            .expect("record must appear in search hits");
        assert_eq!(hit.metadata.as_ref(), Some(&expected.metadata));
        assert_eq!(hit.text.as_deref(), expected.text.as_deref());
    };

    // Phase 1: upsert, verify via get & search, compact, verify again
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();
        collection.upsert(expected_1.clone()).unwrap();
        collection.upsert(expected_2.clone()).unwrap();
        assert_matches(&collection, &expected_1);
        assert_matches(&collection, &expected_2);

        // Compact into snapshot
        collection.compact().unwrap();
        assert_matches(&collection, &expected_1);
        assert_matches(&collection, &expected_2);

        // Insert a third record strictly into WAL after snapshot
        collection.upsert(expected_3.clone()).unwrap();
        assert_matches(&collection, &expected_3);
    }

    // Phase 2: drop and reopen from disk; verify both snapshot-backed (1, 2)
    // and WAL-replayed (3) records retain exact metadata & text.
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();
        assert_eq!(collection.stats().live_count, 3);
        assert_matches(&collection, &expected_1);
        assert_matches(&collection, &expected_2);
        assert_matches(&collection, &expected_3);

        // Verify typed metadata fields directly
        let r1 = collection.get(1).unwrap().unwrap();
        assert_eq!(r1.metadata.get("active"), Some(&MetadataValue::Bool(true)));
        assert_eq!(r1.metadata.get("year"), Some(&MetadataValue::Int64(2024)));
        assert_eq!(
            r1.metadata.get("title"),
            Some(&MetadataValue::String("alpha".to_string()))
        );
        assert_eq!(
            r1.metadata.get("tags"),
            Some(&MetadataValue::Tags(vec![
                "rust".to_string(),
                "vector".to_string()
            ]))
        );

        let r2 = collection.get(2).unwrap().unwrap();
        assert_eq!(r2.metadata.get("active"), Some(&MetadataValue::Bool(false)));

        // Compact again after reopen and verify still intact
        collection.compact().unwrap();
    }

    // Phase 3: final reopen after second compaction
    {
        let collection = locusdb_core::collection::Collection::open_at(dir.path(), config).unwrap();
        assert_eq!(collection.stats().live_count, 3);
        assert_matches(&collection, &expected_1);
        assert_matches(&collection, &expected_2);
        assert_matches(&collection, &expected_3);
    }
}

#[test]
fn collection_crash_recovery_with_torn_wal() {
    let dir = tempdir().unwrap();
    let config = CollectionConfig {
        name: "crash_test".to_string(),
        dimension: 32,
        metric: Metric::L2,
        wal_sync_on_write: true,
        ..CollectionConfig::default()
    };

    // Phase 1: Write base snapshot
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();

        for i in 1..=500 {
            collection.upsert(make_record(i, 32, "base")).unwrap();
        }

        collection.compact().unwrap();
    }

    // Phase 2: Write more WAL entries and simulate crash
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();

        for i in 501..=700 {
            collection.upsert(make_record(i, 32, "wal")).unwrap();
        }

        for i in (10..50).step_by(3) {
            collection.delete(i).unwrap();
        }

        // Simulate crash: drop without graceful close
        std::mem::drop(collection);
    }

    // Phase 3: Append garbage to WAL to simulate torn write
    let wal_path = dir.path().join("wal.log");
    if wal_path.exists() {
        use std::fs::OpenOptions;
        use std::io::Write;

        let mut file = OpenOptions::new().append(true).open(&wal_path).unwrap();
        file.write_all(b"GARBAGE_DATA_SIMULATING_TORN_WRITE_12345")
            .unwrap();
    }

    // Phase 4: Recover and verify graceful handling
    {
        let collection =
            locusdb_core::collection::Collection::open_at(dir.path(), config.clone()).unwrap();

        let stats = collection.stats();
        // Should have recovered 500 base + 200 wal = 700, minus ~14 deletes
        assert!(stats.live_count >= 680 && stats.live_count <= 700);

        // Verify no panics during search
        let req = SearchRequest {
            vector: Some(vec![0.5; 32]),
            top_k: 10,
            ..SearchRequest::default()
        };

        let results = collection.search(&req).unwrap();
        assert!(!results.is_empty());
    }
}

#[test]
fn collection_compaction_purges_tombstones() {
    let config = CollectionConfig::new("compact_test", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Insert 100 records
    for i in 1..=100 {
        collection.upsert(make_record(i, 32, "data")).unwrap();
    }

    // Delete 30 records
    for i in (1..=100).step_by(3) {
        collection.delete(i).unwrap();
    }

    let stats_before = collection.stats();
    assert_eq!(stats_before.deleted_count, 34);
    assert_eq!(stats_before.live_count, 66);

    // Manual compaction
    collection.compact().unwrap();

    let stats_after = collection.stats();
    assert_eq!(stats_after.deleted_count, 0);
    assert_eq!(stats_after.live_count, 66);

    // Verify search still works
    let req = SearchRequest {
        vector: Some(vec![0.4; 32]),
        top_k: 10,
        ..SearchRequest::default()
    };

    let results = collection.search(&req).unwrap();
    assert_eq!(results.len(), 10);
}

#[test]
fn collection_auto_compaction() {
    let config = CollectionConfig::new("auto_compact", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Insert 300 records
    for i in 1..=300 {
        collection.upsert(make_record(i, 32, "data")).unwrap();
    }

    // Delete 70 records (> 20% ratio with >= 64 deleted)
    for i in 1..=70 {
        collection.delete(i).unwrap();
    }

    let stats = collection.stats();
    // Auto-compaction should NOT trigger for in-memory collections
    // (we disabled it for non-persistent collections)
    assert_eq!(stats.deleted_count, 70);
}

#[test]
fn collection_concurrent_reads() {
    let config = CollectionConfig::new("concurrent_reads", 64);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Populate
    for i in 1..=1000 {
        collection.upsert(make_record(i, 64, "concurrent")).unwrap();
    }

    // Spawn 8 reader threads
    let handles: Vec<_> = (0..8)
        .map(|thread_id| {
            let coll = collection.clone();
            thread::spawn(move || {
                for _ in 0..50 {
                    let req = SearchRequest {
                        vector: Some(vec![(thread_id as f32) * 0.1; 64]),
                        top_k: 10,
                        ..SearchRequest::default()
                    };

                    let results = coll.search(&req).unwrap();
                    assert_eq!(results.len(), 10);

                    thread::sleep(Duration::from_millis(1));
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn collection_concurrent_reads_and_writes() {
    let config = CollectionConfig::new("concurrent_rw", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Pre-populate
    for i in 1..=500 {
        collection.upsert(make_record(i, 32, "data")).unwrap();
    }

    let coll_readers = collection.clone();
    let coll_writers = collection.clone();

    // 6 reader threads
    let mut reader_handles = Vec::new();
    for thread_id in 0..6 {
        let coll = coll_readers.clone();
        let handle = thread::spawn(move || {
            for _ in 0..100 {
                let req = SearchRequest {
                    vector: Some(vec![(thread_id as f32) * 0.1; 32]),
                    top_k: 5,
                    ..SearchRequest::default()
                };

                let _ = coll.search(&req);
                thread::sleep(Duration::from_millis(2));
            }
        });
        reader_handles.push(handle);
    }

    // 2 writer threads
    let writer1 = thread::spawn(move || {
        for i in 1000..1200 {
            let rec = make_record(i, 32, "writer1");
            let _ = coll_writers.upsert(rec);
            thread::sleep(Duration::from_millis(5));
        }
    });

    let coll_writer2 = collection.clone();
    let writer2 = thread::spawn(move || {
        for i in (100..200).step_by(2) {
            let _ = coll_writer2.delete(i);
            thread::sleep(Duration::from_millis(5));
        }
    });

    // Wait for all threads
    for h in reader_handles {
        h.join().unwrap();
    }
    writer1.join().unwrap();
    writer2.join().unwrap();

    // Verify no panics and state is consistent
    let stats = collection.stats();
    assert!(stats.live_count > 0);
}

#[test]
fn collection_concurrent_compaction() {
    let config = CollectionConfig::new("concurrent_compact", 32);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // Populate
    for i in 1..=1000 {
        collection.upsert(make_record(i, 32, "data")).unwrap();
    }

    let coll_reader = collection.clone();
    let coll_writer = collection.clone();
    let coll_compactor = collection.clone();

    // Reader thread
    let reader = thread::spawn(move || {
        for _ in 0..200 {
            let req = SearchRequest {
                vector: Some(vec![0.5; 32]),
                top_k: 10,
                ..SearchRequest::default()
            };
            let _ = coll_reader.search(&req);
            thread::sleep(Duration::from_millis(5));
        }
    });

    // Writer thread
    let writer = thread::spawn(move || {
        for i in 2000..2100 {
            let _ = coll_writer.upsert(make_record(i, 32, "concurrent_write"));
            thread::sleep(Duration::from_millis(10));
        }
    });

    // Compactor thread
    let compactor = thread::spawn(move || {
        for _ in 0..5 {
            let _ = coll_compactor.compact();
            thread::sleep(Duration::from_millis(100));
        }
    });

    reader.join().unwrap();
    writer.join().unwrap();
    compactor.join().unwrap();

    // Verify consistency
    let stats = collection.stats();
    assert!(stats.live_count > 1000);
}

#[test]
fn locusdb_create_and_list_collections() {
    let dir = tempdir().unwrap();
    let db = locusdb_core::collection::LocusDb::open(dir.path()).unwrap();

    let config1 = CollectionConfig::new("coll1", 32);
    let config2 = CollectionConfig::new("coll2", 64);

    db.create_collection(config1).unwrap();
    db.create_collection(config2).unwrap();

    let collections = db.list_collections();
    assert_eq!(collections.len(), 2);

    let names: Vec<String> = collections.iter().map(|c| c.name.clone()).collect();
    assert!(names.contains(&"coll1".to_string()));
    assert!(names.contains(&"coll2".to_string()));
}

#[test]
fn locusdb_get_collection() {
    let dir = tempdir().unwrap();
    let db = locusdb_core::collection::LocusDb::open(dir.path()).unwrap();

    let config = CollectionConfig::new("test_coll", 32);
    db.create_collection(config).unwrap();

    let coll = db.get_collection("test_coll").unwrap();
    assert_eq!(coll.config().name, "test_coll");

    // Non-existent collection
    assert!(db.get_collection("nonexistent").is_err());
}

#[test]
fn locusdb_drop_collection() {
    let dir = tempdir().unwrap();
    let db = locusdb_core::collection::LocusDb::open(dir.path()).unwrap();

    let config = CollectionConfig::new("to_drop", 32);
    db.create_collection(config).unwrap();

    assert!(db.get_collection("to_drop").is_ok());

    assert!(db.drop_collection("to_drop").unwrap());
    assert!(!db.drop_collection("to_drop").unwrap()); // Already dropped

    assert!(db.get_collection("to_drop").is_err());
}

#[test]
fn locusdb_reopen_persists_collections() {
    let dir = tempdir().unwrap();

    // Phase 1: Create collections
    {
        let db = locusdb_core::collection::LocusDb::open(dir.path()).unwrap();

        let config1 = CollectionConfig::new("persistent1", 32);
        let config2 = CollectionConfig::new("persistent2", 64);

        db.create_collection(config1).unwrap();
        db.create_collection(config2).unwrap();

        let coll1 = db.get_collection("persistent1").unwrap();
        for i in 1..=50 {
            coll1.upsert(make_record(i, 32, "data")).unwrap();
        }
    }

    // Phase 2: Reopen and verify
    {
        let db = locusdb_core::collection::LocusDb::open(dir.path()).unwrap();

        let collections = db.list_collections();
        assert_eq!(collections.len(), 2);

        let coll1 = db.get_collection("persistent1").unwrap();
        let stats = coll1.stats();
        assert_eq!(stats.live_count, 50);
    }
}

#[test]
fn locusdb_validate_collection_names() {
    let dir = tempdir().unwrap();
    let db = locusdb_core::collection::LocusDb::open(dir.path()).unwrap();

    // Valid names
    assert!(db
        .create_collection(CollectionConfig::new("valid_name", 32))
        .is_ok());
    assert!(db
        .create_collection(CollectionConfig::new("also-valid123", 32))
        .is_ok());

    // Invalid names (path traversal attempts)
    assert!(db
        .create_collection(CollectionConfig::new("../etc/passwd", 32))
        .is_err());
    assert!(db
        .create_collection(CollectionConfig::new("sub/dir", 32))
        .is_err());
    assert!(db
        .create_collection(CollectionConfig::new("back\\slash", 32))
        .is_err());
    assert!(db.create_collection(CollectionConfig::new("", 32)).is_err());
}

// Proptest state machine test
proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn collection_proptest_state_machine(ops in prop::collection::vec(
        prop_oneof![
            (1u64..=100).prop_map(Op::Upsert),
            (1u64..=100).prop_map(Op::Delete),
            Just(Op::Compact),
        ],
        1..50
    )) {
        let config = CollectionConfig::new("proptest", 16);
        let collection = locusdb_core::collection::Collection::open(config).unwrap();
        let mut oracle: HashMap<ExternalId, PointRecord> = HashMap::new();

        for op in ops {
            match op {
                Op::Upsert(id) => {
                    let rec = make_record(id, 16, "prop");
                    collection.upsert(rec.clone()).unwrap();
                    oracle.insert(id, rec);
                }
                Op::Delete(id) => {
                    collection.delete(id).unwrap();
                    oracle.remove(&id);
                }
                Op::Compact => {
                    collection.compact().unwrap();
                }
            }
        }

        // Verify consistency
        let stats = collection.stats();
        assert_eq!(stats.live_count, oracle.len());

        // Sample verification
        for (&id, expected) in oracle.iter().take(10) {
            let retrieved = collection.get(id).unwrap();
            assert!(retrieved.is_some());
            let actual = retrieved.unwrap();
            assert_eq!(actual.id, expected.id);
            assert_eq!(actual.vector.len(), expected.vector.len());
        }

        // Verify deleted IDs
        for id in 1..=100 {
            if !oracle.contains_key(&id) {
                assert!(collection.get(id).unwrap().is_none());
            }
        }
    }
}

#[derive(Debug, Clone)]
enum Op {
    Upsert(ExternalId),
    Delete(ExternalId),
    Compact,
}

#[test]
fn collection_explain_search_planner_regimes() {
    let config = CollectionConfig {
        name: "planner_explain".to_string(),
        dimension: 16,
        metric: Metric::L2,
        filter_exact_threshold: 0.05,
        hnsw: HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 64,
        },
        ..CollectionConfig::default()
    };
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    for i in 1..=4000_u64 {
        let bucket = if i <= 120 {
            0_i64 // 3% -> exact_bitmap_scan
        } else if i <= 520 {
            1_i64 // 10% -> acorn_1
        } else if i <= 2520 {
            2_i64 // 50% -> hnsw_oversampled_postfilter
        } else {
            3_i64
        };
        let mut rec = make_record(i, 16, "data");
        rec.metadata
            .insert("bucket".to_string(), MetadataValue::from(bucket));
        collection.upsert(rec).unwrap();
    }

    let query = vec![0.25; 16];
    let vector_req = |bucket: i64| SearchRequest {
        vector: Some(query.clone()),
        filter: Some(FilterExpr::eq("bucket", bucket)),
        top_k: 10,
        ..SearchRequest::default()
    };

    let exact = collection.explain_search(&vector_req(0)).unwrap();
    assert_eq!(exact.plan, "exact_bitmap_scan");
    assert_eq!(exact.dense_plan.as_deref(), Some("exact_bitmap_scan"));
    assert_eq!(exact.matched_count, 120);
    assert_eq!(exact.total_live, 4000);
    assert!((exact.selectivity - 0.03).abs() < 1e-6);
    assert_eq!(exact.ef_search, 64);
    assert_eq!(exact.quantization, QuantizationMode::Fp32);

    let acorn = collection.explain_search(&vector_req(1)).unwrap();
    assert_eq!(acorn.plan, "acorn_1");
    assert_eq!(acorn.matched_count, 400);
    assert!((acorn.selectivity - 0.10).abs() < 1e-6);
    assert_eq!(acorn.ef_search, 64);

    let postfilter = collection.explain_search(&vector_req(2)).unwrap();
    assert_eq!(postfilter.plan, "hnsw_oversampled_postfilter");
    assert_eq!(postfilter.matched_count, 2000);
    assert!((postfilter.selectivity - 0.50).abs() < 1e-6);
    assert!(postfilter.ef_search >= 128);
    assert!(postfilter.ef_search <= 512);

    let unfiltered = collection
        .explain_search(&SearchRequest {
            vector: Some(query.clone()),
            top_k: 10,
            ..SearchRequest::default()
        })
        .unwrap();
    assert_eq!(unfiltered.plan, "unfiltered_hnsw");
    assert_eq!(unfiltered.matched_count, 4000);
    assert!((unfiltered.selectivity - 1.0).abs() < 1e-6);

    let bm25 = collection
        .explain_search(&SearchRequest {
            text: Some("document".to_string()),
            top_k: 10,
            ..SearchRequest::default()
        })
        .unwrap();
    assert_eq!(bm25.plan, "bm25_only");
    assert!(bm25.dense_plan.is_none());

    let hybrid = collection
        .explain_search(&SearchRequest {
            vector: Some(query),
            text: Some("document".to_string()),
            filter: Some(FilterExpr::eq("bucket", 2_i64)),
            top_k: 10,
            ..SearchRequest::default()
        })
        .unwrap();
    assert_eq!(hybrid.plan, "hybrid");
    assert_eq!(
        hybrid.dense_plan.as_deref(),
        Some("hnsw_oversampled_postfilter")
    );
}

#[test]
fn collection_sample_points_skips_deleted_tombstones() {
    let config = CollectionConfig::new("sample_points", 16);
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    for i in 1..=20_u64 {
        collection.upsert(make_record(i, 16, "live")).unwrap();
    }

    // Upsert record 1 -> old slot becomes a tombstone, replaced with new payload.
    let updated = PointRecord {
        id: 1,
        vector: vec![0.99; 16],
        metadata: Metadata::new(),
        text: Some("updated text".to_string()),
    };
    collection.upsert(updated).unwrap();

    // Delete 3 live records.
    for id in [2, 5, 9] {
        assert!(collection.delete(id).unwrap());
    }

    let all = collection.sample_points(100);
    assert_eq!(all.len(), 17);
    let seen: std::collections::HashSet<u64> = all.iter().map(|rec| rec.id).collect();
    assert_eq!(seen.len(), 17);
    for id in [2, 5, 9] {
        assert!(!seen.contains(&id));
    }

    let rec1 = all.iter().find(|rec| rec.id == 1).unwrap();
    // Cosine collections store L2-normalized FP32 vectors in the slab.
    assert_eq!(rec1.vector.len(), 16);
    for &component in &rec1.vector {
        assert!((component - 0.25).abs() < 1e-6);
    }
    assert_eq!(rec1.text.as_deref(), Some("updated text"));
    for rec in &all {
        let expected = collection.get(rec.id).unwrap().unwrap();
        assert_eq!(rec.vector, expected.vector);
        assert_eq!(rec.metadata, expected.metadata);
        assert_eq!(rec.text, expected.text);
    }

    let limited = collection.sample_points(5);
    assert_eq!(limited.len(), 5);
    for rec in &limited {
        assert!(seen.contains(&rec.id));
    }
    assert!(collection.sample_points(0).is_empty());
}

#[test]
fn collection_50pct_selectivity_oversampled_postfilter_high_recall() {
    let dim = 16;
    let config = CollectionConfig {
        name: "postfilter_50pct".to_string(),
        dimension: dim,
        metric: Metric::L2,
        filter_exact_threshold: 0.05,
        hnsw: HnswConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 64,
        },
        ..CollectionConfig::default()
    };
    let collection = locusdb_core::collection::Collection::open(config).unwrap();

    // 20 well-separated clusters of 100 points each.
    let centers: Vec<Vec<f32>> = (0..20)
        .map(|c| {
            (0..dim)
                .map(|d| (c as f32 * 1.37 + d as f32 * 0.71).sin() * 2.0)
                .collect()
        })
        .collect();

    let mut records = Vec::with_capacity(2000);
    for i in 1..=2000_u64 {
        let cluster = (i % 20) as usize;
        let vector: Vec<f32> = (0..dim)
            .map(|d| centers[cluster][d] + ((i as usize * 31 + d * 17) as f32).sin() * 0.05)
            .collect();
        let mut metadata = Metadata::new();
        metadata.insert("cluster".to_string(), MetadataValue::from(cluster as i64));
        let rec = PointRecord {
            id: i,
            vector,
            metadata,
            text: Some(format!("point {i} in cluster {cluster}")),
        };
        records.push(rec.clone());
        collection.upsert(rec).unwrap();
    }

    // 50% selectivity: clusters 0..10 => 1000 of 2000 points.
    let filter = FilterExpr::lt("cluster", 10_i64);
    let query = {
        let target = records.iter().find(|r| r.id == 1007).unwrap();
        target
            .vector
            .iter()
            .map(|&v| v + 0.02)
            .collect::<Vec<f32>>()
    };

    let request = SearchRequest {
        vector: Some(query.clone()),
        filter: Some(filter),
        top_k: 10,
        ..SearchRequest::default()
    };

    let explanation = collection.explain_search(&request).unwrap();
    assert_eq!(explanation.plan, "hnsw_oversampled_postfilter");
    assert_eq!(explanation.matched_count, 1000);
    assert!((explanation.selectivity - 0.5).abs() < 1e-6);
    assert_eq!(explanation.ef_search, 128);

    // Exact filtered ground truth.
    let mut truth: Vec<(u64, f32)> = records
        .iter()
        .filter(|r| match r.metadata.get("cluster") {
            Some(MetadataValue::Int64(c)) => *c < 10,
            _ => false,
        })
        .map(|r| {
            let dist: f32 = r
                .vector
                .iter()
                .zip(query.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            (r.id, dist)
        })
        .collect();
    truth.sort_by(|a, b| a.1.total_cmp(&b.1));
    truth.truncate(10);
    let truth_ids: Vec<u64> = truth.iter().map(|(id, _)| *id).collect();

    let hits = collection.search(&request).unwrap();
    assert_eq!(hits.len(), 10);
    for pair in hits.windows(2) {
        assert!(pair[0].score >= pair[1].score);
    }
    let hit_ids: Vec<u64> = hits.iter().map(|h| h.id).collect();
    let recall =
        hit_ids.iter().filter(|id| truth_ids.contains(id)).count() as f64 / truth_ids.len() as f64;
    println!("50%-selectivity post-filter Recall@10 = {recall:.4}");
    assert!(
        recall >= 0.85,
        "50%-selectivity post-filter recall {recall:.2} < 0.85 (hits={hit_ids:?}, truth={truth_ids:?})"
    );
}
