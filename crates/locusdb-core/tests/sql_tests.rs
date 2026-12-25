use std::collections::BTreeMap;
use std::fs;

use locusdb_core::sql::{execute_sql, SqlResult, SqlValue};
use locusdb_core::{
    CollectionConfig, LocusDb, MetadataValue, Metric, PointRecord, QuantizationMode,
};

fn meta_str(v: &str) -> MetadataValue {
    MetadataValue::String(v.to_string())
}
fn meta_i(v: i64) -> MetadataValue {
    MetadataValue::Int64(v)
}
fn meta_b(v: bool) -> MetadataValue {
    MetadataValue::Bool(v)
}

fn setup_db(name: &str) -> LocusDb {
    let dir = std::env::temp_dir().join(format!("locusdb_sql_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    LocusDb::open(&dir).unwrap()
}

fn seed_docs(db: &LocusDb) {
    let col = db
        .create_collection(CollectionConfig {
            name: "docs".into(),
            dimension: 3,
            metric: Metric::Cosine,
            quantization: QuantizationMode::Fp32,
            ..CollectionConfig::default()
        })
        .unwrap();
    let rows = vec![
        PointRecord {
            id: 1,
            vector: vec![1.0, 0.0, 0.0],
            metadata: BTreeMap::from([
                ("city".into(), meta_str("Paris")),
                ("score".into(), meta_i(10)),
                ("active".into(), meta_b(true)),
            ]),
            text: Some("rust vector database".into()),
        },
        PointRecord {
            id: 2,
            vector: vec![0.9, 0.1, 0.0],
            metadata: BTreeMap::from([
                ("city".into(), meta_str("Paris")),
                ("score".into(), meta_i(20)),
                ("active".into(), meta_b(true)),
            ]),
            text: Some("hybrid search bm25".into()),
        },
        PointRecord {
            id: 3,
            vector: vec![0.0, 1.0, 0.0],
            metadata: BTreeMap::from([
                ("city".into(), meta_str("Berlin")),
                ("score".into(), meta_i(30)),
                ("active".into(), meta_b(false)),
            ]),
            text: Some("rust systems programming".into()),
        },
        PointRecord {
            id: 4,
            vector: vec![0.0, 0.0, 1.0],
            metadata: BTreeMap::from([
                ("city".into(), meta_str("Tokyo")),
                ("score".into(), meta_i(40)),
                ("active".into(), meta_b(true)),
            ]),
            text: Some("vector graph index".into()),
        },
    ];
    for r in rows {
        col.upsert(r).unwrap();
    }
}

#[test]
fn parse_show_collections() {
    let db = setup_db("show");
    let r = execute_sql(&db, "SHOW COLLECTIONS").unwrap();
    assert_eq!(r, SqlResult::Collections { names: vec![] });
}

#[test]
fn create_and_show_collections() {
    let db = setup_db("create");
    execute_sql(
        &db,
        "CREATE COLLECTION docs (DIM 3, METRIC 'cosine', QUANTIZATION 'fp32')",
    )
    .unwrap();
    let r = execute_sql(&db, "SHOW COLLECTIONS").unwrap();
    assert_eq!(
        r,
        SqlResult::Collections {
            names: vec!["docs".into()]
        }
    );
}

#[test]
fn drop_collection() {
    let db = setup_db("drop");
    execute_sql(
        &db,
        "CREATE COLLECTION docs (DIM 3, METRIC 'cosine', QUANTIZATION 'fp32')",
    )
    .unwrap();
    let r = execute_sql(&db, "DROP COLLECTION docs").unwrap();
    assert_eq!(
        r,
        SqlResult::Dropped {
            name: "docs".into()
        }
    );
}

#[test]
fn select_vector_cosine_order_and_limit() {
    let db = setup_db("cos");
    seed_docs(&db);
    let r = execute_sql(
        &db,
        "SELECT id, score FROM docs ORDER BY vector <=> [1.0, 0.0, 0.0] LIMIT 2",
    )
    .unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].values.get("id"), Some(&SqlValue::Int(1)));
        }
        _ => panic!("expected rows"),
    }
}

#[test]
fn select_vector_l2_operator() {
    let db = setup_db("l2");
    let col = db.create_collection(CollectionConfig::new("v", 2)).unwrap();
    // default metric is cosine; create explicit l2
    drop(col);
    db.drop_collection("v").unwrap();
    let col = db
        .create_collection(CollectionConfig {
            name: "v".into(),
            dimension: 2,
            metric: Metric::L2,
            ..CollectionConfig::default()
        })
        .unwrap();
    col.upsert(PointRecord {
        id: 1,
        vector: vec![0.0, 0.0],
        metadata: BTreeMap::new(),
        text: None,
    })
    .unwrap();
    col.upsert(PointRecord {
        id: 2,
        vector: vec![1.0, 0.0],
        metadata: BTreeMap::new(),
        text: None,
    })
    .unwrap();
    let r = execute_sql(
        &db,
        "SELECT id FROM v ORDER BY vector <-> [0.0, 0.0] LIMIT 1",
    )
    .unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            assert_eq!(rows[0].values.get("id"), Some(&SqlValue::Int(1)))
        }
        _ => panic!("rows"),
    }
}

#[test]
fn where_and_or_precedence() {
    let db = setup_db("prec");
    seed_docs(&db);
    // city = Paris AND score = 10 OR city = Tokyo  => (Paris AND 10) OR Tokyo => ids 1,4
    let r = execute_sql(&db, "SELECT id FROM docs WHERE city = 'Paris' AND score = 10 OR city = 'Tokyo' ORDER BY vector <=> [1,0,0] LIMIT 10").unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            let mut ids: Vec<i64> = rows
                .iter()
                .filter_map(|r| match r.values.get("id") {
                    Some(SqlValue::Int(i)) => Some(*i),
                    _ => None,
                })
                .collect();
            ids.sort();
            assert_eq!(ids, vec![1, 4]);
        }
        _ => panic!("rows"),
    }
}

#[test]
fn where_parentheses_override_precedence() {
    let db = setup_db("paren");
    seed_docs(&db);
    // city = Paris AND (score = 10 OR score = 30) => only id 1
    let r = execute_sql(&db, "SELECT id FROM docs WHERE city = 'Paris' AND (score = 10 OR score = 30) ORDER BY vector <=> [1,0,0] LIMIT 10").unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            let ids: Vec<i64> = rows
                .iter()
                .filter_map(|r| match r.values.get("id") {
                    Some(SqlValue::Int(i)) => Some(*i),
                    _ => None,
                })
                .collect();
            assert_eq!(ids, vec![1]);
        }
        _ => panic!("rows"),
    }
}

#[test]
fn where_in_and_comparisons() {
    let db = setup_db("in");
    seed_docs(&db);
    let r = execute_sql(
        &db,
        "SELECT id FROM docs WHERE score IN (10, 40) ORDER BY vector <=> [1,0,0] LIMIT 10",
    )
    .unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            let mut ids: Vec<i64> = rows
                .iter()
                .filter_map(|r| match r.values.get("id") {
                    Some(SqlValue::Int(i)) => Some(*i),
                    _ => None,
                })
                .collect();
            ids.sort();
            assert_eq!(ids, vec![1, 4]);
        }
        _ => panic!("rows"),
    }
}

#[test]
fn where_ne_and_bool() {
    let db = setup_db("ne");
    seed_docs(&db);
    let r = execute_sql(&db, "SELECT id FROM docs WHERE active = true AND city != 'Paris' ORDER BY vector <=> [1,0,0] LIMIT 10").unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            let ids: Vec<i64> = rows
                .iter()
                .filter_map(|r| match r.values.get("id") {
                    Some(SqlValue::Int(i)) => Some(*i),
                    _ => None,
                })
                .collect();
            assert_eq!(ids, vec![4]);
        }
        _ => panic!("rows"),
    }
}

#[test]
fn text_match_hybrid_rrf() {
    let db = setup_db("rrf");
    seed_docs(&db);
    let r = execute_sql(&db, "SELECT id, text, score FROM docs WHERE text MATCH 'rust' ORDER BY vector <=> [1,0,0] USING RRF(k=60) LIMIT 3").unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            assert!(!rows.is_empty());
            // id 1 has both vector closeness and text 'rust' so should rank high
            assert_eq!(rows[0].values.get("id"), Some(&SqlValue::Int(1)));
            assert!(matches!(
                rows[0].values.get("text"),
                Some(SqlValue::String(_))
            ));
        }
        _ => panic!("rows"),
    }
}

#[test]
fn text_match_hybrid_linear() {
    let db = setup_db("linear");
    seed_docs(&db);
    let r = execute_sql(&db, "SELECT id FROM docs WHERE text MATCH 'rust' ORDER BY vector <=> [1,0,0] USING LINEAR(alpha=0.7) LIMIT 3").unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            assert!(!rows.is_empty());
            assert_eq!(rows[0].values.get("id"), Some(&SqlValue::Int(1)));
        }
        _ => panic!("rows"),
    }
}

#[test]
fn bm25_only_order_by() {
    let db = setup_db("bm25");
    seed_docs(&db);
    let r = execute_sql(
        &db,
        "SELECT id, text FROM docs ORDER BY BM25('hybrid bm25') LIMIT 2",
    )
    .unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            assert!(!rows.is_empty());
            assert_eq!(rows[0].values.get("id"), Some(&SqlValue::Int(2)));
        }
        _ => panic!("rows"),
    }
}

#[test]
fn delete_via_sql() {
    let db = setup_db("del");
    seed_docs(&db);
    let r = execute_sql(&db, "DELETE FROM docs WHERE id = 2").unwrap();
    assert_eq!(r, SqlResult::Affected { count: 1 });
    let r = execute_sql(
        &db,
        "SELECT id FROM docs ORDER BY vector <=> [0.9,0.1,0.0] LIMIT 10",
    )
    .unwrap();
    match r {
        SqlResult::Rows { rows, .. } => {
            let ids: Vec<i64> = rows
                .iter()
                .filter_map(|r| match r.values.get("id") {
                    Some(SqlValue::Int(i)) => Some(*i),
                    _ => None,
                })
                .collect();
            assert!(!ids.contains(&2));
        }
        _ => panic!("rows"),
    }
}

#[test]
fn invalid_sql_reports_location() {
    let db = setup_db("err");
    let err = execute_sql(&db, "SELEC id FROM docs").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("1:"), "error should include line/col: {msg}");
}

#[test]
fn invalid_vector_op_for_metric() {
    let db = setup_db("opmismatch");
    seed_docs(&db);
    // docs is cosine but we use L2 op
    let err = execute_sql(
        &db,
        "SELECT id FROM docs ORDER BY vector <-> [1,0,0] LIMIT 1",
    )
    .unwrap_err();
    assert!(err.to_string().to_lowercase().contains("metric"));
}

#[test]
fn select_star_returns_columns() {
    let db = setup_db("star");
    seed_docs(&db);
    let r = execute_sql(
        &db,
        "SELECT * FROM docs ORDER BY vector <=> [1,0,0] LIMIT 1",
    )
    .unwrap();
    match r {
        SqlResult::Rows { columns, rows } => {
            assert!(columns.contains(&"id".to_string()));
            assert!(columns.contains(&"metadata".to_string()));
            assert_eq!(rows.len(), 1);
        }
        _ => panic!("rows"),
    }
}

#[test]
fn lexer_handles_comments_and_quotes() {
    let db = setup_db("lex");
    seed_docs(&db);
    let r = execute_sql(&db, "SELECT id FROM docs -- comment\nWHERE city = 'Par''is' ORDER BY vector <=> [1,0,0] LIMIT 10").unwrap();
    match r {
        SqlResult::Rows { rows, .. } => assert!(rows.is_empty()),
        _ => panic!("rows"),
    }
}
