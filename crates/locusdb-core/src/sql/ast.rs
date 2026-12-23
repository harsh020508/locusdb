use crate::types::{FilterExpr, Metric, QuantizationMode};

#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    ShowCollections,
    CreateCollection(CreateCollectionStmt),
    DropCollection { name: String },
    Delete { collection: String, id: u64 },
    Select(SelectStmt),
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreateCollectionStmt {
    pub name: String,
    pub dimension: usize,
    pub metric: Metric,
    pub quantization: QuantizationMode,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelectStmt {
    pub columns: Vec<SelectItem>,
    pub collection: String,
    pub where_expr: Option<FilterExpr>,
    pub order_by: Option<OrderBy>,
    pub fusion: Option<FusionSpec>,
    pub limit: Option<usize>,
    pub ef_search: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SelectItem {
    Star,
    Column(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum OrderBy {
    Vector { op: VectorOp, vector: Vec<f32> },
    Bm25 { query: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorOp {
    L2,
    Cosine,
    Dot,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FusionSpec {
    Rrf { k: usize },
    Linear { alpha: f32 },
}
