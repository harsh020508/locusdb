use crate::collection::LocusDb;
use crate::error::{LocusError, Result};
use crate::sql::ast::*;
use crate::types::{
    CollectionConfig, FilterExpr, FusionStrategy, MetadataValue, Metric, SearchRequest,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SqlResult {
    Collections {
        names: Vec<String>,
    },
    Created {
        name: String,
    },
    Dropped {
        name: String,
    },
    Affected {
        count: usize,
    },
    Rows {
        columns: Vec<String>,
        rows: Vec<SqlRow>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SqlRow {
    pub values: BTreeMap<String, SqlValue>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SqlValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Strings(Vec<String>),
    Vector(Vec<f32>),
    Object(BTreeMap<String, SqlValue>),
}

pub fn execute_sql(db: &LocusDb, query: &str) -> Result<SqlResult> {
    let stmt = crate::sql::parser::parse_sql(query)?;
    execute_statement(db, stmt)
}

fn execute_statement(db: &LocusDb, stmt: Statement) -> Result<SqlResult> {
    match stmt {
        Statement::ShowCollections => {
            let mut names: Vec<String> =
                db.list_collections().into_iter().map(|s| s.name).collect();
            names.sort();
            Ok(SqlResult::Collections { names })
        }
        Statement::CreateCollection(c) => {
            let cfg = CollectionConfig {
                name: c.name.clone(),
                dimension: c.dimension,
                metric: c.metric,
                quantization: c.quantization,
                ..CollectionConfig::default()
            };
            db.create_collection(cfg)?;
            Ok(SqlResult::Created { name: c.name })
        }
        Statement::DropCollection { name } => {
            let dropped = db.drop_collection(&name)?;
            if !dropped {
                return Err(LocusError::InvalidConfig(format!(
                    "collection '{}' not found",
                    name
                )));
            }
            Ok(SqlResult::Dropped { name })
        }
        Statement::Delete { collection, id } => {
            let col = db.get_collection(&collection)?;
            let deleted = col.delete(id)?;
            Ok(SqlResult::Affected {
                count: if deleted { 1 } else { 0 },
            })
        }
        Statement::Select(sel) => execute_select(db, sel),
    }
}

fn execute_select(db: &LocusDb, sel: SelectStmt) -> Result<SqlResult> {
    let col = db.get_collection(&sel.collection)?;
    let limit = sel.limit.unwrap_or(10);
    let mut filter = sel.where_expr.clone();
    let mut query_text: Option<String> = None;
    let mut query_vector: Option<Vec<f32>> = None;

    // ORDER BY
    if let Some(order) = &sel.order_by {
        match order {
            OrderBy::Vector { op, vector } => {
                validate_vector_op(col.config().metric, *op)?;
                query_vector = Some(vector.clone());
            }
            OrderBy::Bm25 { query } => {
                query_text = Some(query.clone());
            }
        }
    }

    // Extract text MATCH marker from WHERE into query_text (and strip from filter).
    if let Some(f) = filter.clone() {
        let (stripped, texts) = extract_text_matches(f);
        if !texts.is_empty() && query_text.is_none() {
            query_text = Some(texts.join(" "));
        }
        if query_text.is_some() {
            filter = stripped;
        }
    }

    // Fusion
    let fusion = match (&sel.fusion, query_vector.as_ref(), query_text.as_ref()) {
        (Some(FusionSpec::Rrf { k }), Some(_), Some(_)) => FusionStrategy::Rrf { k: *k },
        (Some(FusionSpec::Linear { alpha }), Some(_), Some(_)) => {
            FusionStrategy::Linear { alpha: *alpha }
        }
        (Some(FusionSpec::Rrf { k }), _, _) => FusionStrategy::Rrf { k: *k },
        (Some(FusionSpec::Linear { alpha }), _, _) => FusionStrategy::Linear { alpha: *alpha },
        (None, Some(_), Some(_)) => FusionStrategy::Rrf { k: 60 },
        _ => FusionStrategy::default(),
    };

    if query_vector.is_none() && query_text.is_none() {
        return Err(LocusError::InvalidConfig(
            "SELECT requires ORDER BY vector <op> [...] and/or BM25('query') (or WHERE text MATCH '...')".to_string(),
        ));
    }

    let request = SearchRequest {
        vector: query_vector,
        text: query_text,
        top_k: limit,
        ef_search: sel.ef_search,
        filter,
        fusion,
        include_metadata: true,
        include_text: true,
        rescore_factor: None,
    };

    let hits = col.search(&request)?;
    let want_all = sel.columns.iter().any(|c| matches!(c, SelectItem::Star));
    let mut columns: Vec<String> = if want_all {
        vec![
            "id".into(),
            "score".into(),
            "text".into(),
            "metadata".into(),
        ]
    } else {
        sel.columns
            .iter()
            .filter_map(|c| match c {
                SelectItem::Column(n) => Some(n.clone()),
                SelectItem::Star => None,
            })
            .collect()
    };
    if columns.is_empty() {
        columns = vec![
            "id".into(),
            "score".into(),
            "text".into(),
            "metadata".into(),
        ];
    }

    let mut rows = Vec::with_capacity(hits.len());
    for h in hits {
        let mut values = BTreeMap::new();
        for col_name in &columns {
            let key = col_name.to_ascii_lowercase();
            let v = match key.as_str() {
                "id" => SqlValue::Int(h.id as i64),
                "score" | "distance" => SqlValue::Float(h.score as f64),
                "text" => h
                    .text
                    .clone()
                    .map(SqlValue::String)
                    .unwrap_or(SqlValue::Null),
                "metadata" => h
                    .metadata
                    .as_ref()
                    .map(metadata_to_sql)
                    .unwrap_or(SqlValue::Null),
                _ => h
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get(col_name))
                    .map(meta_to_sql)
                    .unwrap_or(SqlValue::Null),
            };
            values.insert(col_name.clone(), v);
        }
        rows.push(SqlRow { values });
    }

    Ok(SqlResult::Rows { columns, rows })
}

fn validate_vector_op(metric: Metric, op: VectorOp) -> Result<()> {
    let ok = matches!(
        (metric, op),
        (Metric::L2, VectorOp::L2)
            | (Metric::Cosine, VectorOp::Cosine)
            | (Metric::Dot, VectorOp::Dot)
    );
    if !ok {
        return Err(LocusError::InvalidConfig(format!(
            "vector operator {:?} does not match collection metric {:?} (use <-> for L2, <=> for cosine, <#> for dot)",
            op, metric
        )));
    }
    Ok(())
}

fn is_text_match_marker(expr: &FilterExpr) -> Option<String> {
    match expr {
        FilterExpr::Eq { field, value } if field == "__text_match__" => {
            if let MetadataValue::String(s) = value {
                Some(s.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_text_matches(expr: FilterExpr) -> (Option<FilterExpr>, Vec<String>) {
    if let Some(q) = is_text_match_marker(&expr) {
        return (None, vec![q]);
    }
    match expr {
        FilterExpr::And(items) => {
            let mut out = Vec::new();
            let mut texts = Vec::new();
            for it in items {
                let (s, mut t) = extract_text_matches(it);
                if let Some(s) = s {
                    out.push(s);
                }
                texts.append(&mut t);
            }
            let rebuilt = match out.len() {
                0 => None,
                1 => Some(out.remove(0)),
                _ => Some(FilterExpr::And(out)),
            };
            (rebuilt, texts)
        }
        FilterExpr::Or(items) => {
            // don't strip from OR (would change semantics); just collect texts
            let mut texts = Vec::new();
            for it in &items {
                texts.extend(collect_text_matches(it));
            }
            (Some(FilterExpr::Or(items)), texts)
        }
        other => (Some(other), Vec::new()),
    }
}

fn collect_text_matches(expr: &FilterExpr) -> Vec<String> {
    if let Some(q) = is_text_match_marker(expr) {
        return vec![q];
    }
    match expr {
        FilterExpr::And(items) | FilterExpr::Or(items) => {
            items.iter().flat_map(collect_text_matches).collect()
        }
        _ => Vec::new(),
    }
}

fn metadata_to_sql(meta: &BTreeMap<String, MetadataValue>) -> SqlValue {
    let mut m = BTreeMap::new();
    for (k, v) in meta {
        m.insert(k.clone(), meta_to_sql(v));
    }
    SqlValue::Object(m)
}

fn meta_to_sql(v: &MetadataValue) -> SqlValue {
    match v {
        MetadataValue::String(s) => SqlValue::String(s.clone()),
        MetadataValue::Int64(i) => SqlValue::Int(*i),
        MetadataValue::Float64(f) => SqlValue::Float(*f),
        MetadataValue::Bool(b) => SqlValue::Bool(*b),
        MetadataValue::Tags(t) => SqlValue::Strings(t.clone()),
    }
}
