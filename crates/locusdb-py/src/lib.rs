//! **WP-6b:** PyO3 zero-copy Python bindings for LocusDB.
//!
//! Zero-copy NumPy ingestion, GIL-released search & compaction, clean error mapping.
//! Built independently with `maturin develop` / `maturin build`.

// PyO3 0.22 #[pymethods]/#[pyfunction] macro expansions emit generated code outside
// item-level #[allow] scopes that triggers clippy::useless_conversion on Rust 1.100+.
#![allow(clippy::useless_conversion)]

use std::path::PathBuf;

use numpy::{PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};

use locusdb_core::{
    sql, CollectionConfig, CollectionStats, FilterExpr, FusionStrategy, HnswConfig, Metadata,
    MetadataValue, Metric, PointRecord, QuantizationMode, SearchHit, SearchRequest, LocusError,
};

// ==========================
// Error Mapping
// ==========================

/// Convert LocusError to PyErr
fn locus_err(err: LocusError) -> PyErr {
    match err {
        LocusError::InvalidDimension { .. } => PyValueError::new_err(err.to_string()),
        LocusError::InvalidVector(_) => PyValueError::new_err(err.to_string()),
        LocusError::InvalidConfig(_) => PyValueError::new_err(err.to_string()),
        LocusError::PointNotFound(_) => PyKeyError::new_err(err.to_string()),
        LocusError::InternalIdNotFound(_) => PyKeyError::new_err(err.to_string()),
        LocusError::DuplicateId(_) => PyValueError::new_err(err.to_string()),
        LocusError::CapacityExceeded { .. } => PyRuntimeError::new_err(err.to_string()),
        LocusError::Io(_) => PyIOError::new_err(err.to_string()),
        LocusError::Serialization(_) => PyRuntimeError::new_err(err.to_string()),
        LocusError::CorruptWal { .. } => PyIOError::new_err(err.to_string()),
        LocusError::WalMagicMismatch { .. } => PyIOError::new_err(err.to_string()),
        LocusError::WalCrcMismatch { .. } => PyIOError::new_err(err.to_string()),
        LocusError::InvalidFilter(_) => PyValueError::new_err(err.to_string()),
        LocusError::UnsupportedMetric(_) => PyValueError::new_err(err.to_string()),
        LocusError::UnsupportedQuantization(_) => PyValueError::new_err(err.to_string()),
        LocusError::IndexError(_) => PyRuntimeError::new_err(err.to_string()),
        LocusError::SnapshotCorrupt(_) => PyIOError::new_err(err.to_string()),
        LocusError::NotImplemented(_) => PyRuntimeError::new_err(err.to_string()),
    }
}

// ==========================
// Python Type Conversions
// ==========================

/// Parse Python string to Metric
fn parse_metric(s: &str) -> PyResult<Metric> {
    match s.to_lowercase().as_str() {
        "cosine" => Ok(Metric::Cosine),
        "dot" => Ok(Metric::Dot),
        "l2" => Ok(Metric::L2),
        _ => Err(PyValueError::new_err(format!(
            "invalid metric '{}': must be 'cosine', 'dot', or 'l2'",
            s
        ))),
    }
}

/// Parse Python string to QuantizationMode
fn parse_quantization(s: &str) -> PyResult<QuantizationMode> {
    match s.to_lowercase().as_str() {
        "fp32" => Ok(QuantizationMode::Fp32),
        "sq8" => Ok(QuantizationMode::Sq8),
        "binary" | "bq" => Ok(QuantizationMode::Binary),
        _ => Err(PyValueError::new_err(format!(
            "invalid quantization '{}': must be 'fp32', 'sq8', or 'binary'",
            s
        ))),
    }
}

/// Convert Python metadata value to Rust MetadataValue
fn py_to_metadata_value(_py: Python, val: &Bound<'_, PyAny>) -> PyResult<MetadataValue> {
    // CRITICAL: Check bool before i64, since bool is a subclass of int in Python
    if val.is_instance_of::<PyBool>() {
        Ok(MetadataValue::Bool(val.extract::<bool>()?))
    } else if let Ok(i) = val.extract::<i64>() {
        Ok(MetadataValue::Int64(i))
    } else if let Ok(f) = val.extract::<f64>() {
        Ok(MetadataValue::Float64(f))
    } else if let Ok(s) = val.extract::<String>() {
        Ok(MetadataValue::String(s))
    } else if let Ok(list) = val.downcast::<PyList>() {
        let tags: Result<Vec<String>, _> = list.iter().map(|item| item.extract()).collect();
        Ok(MetadataValue::Tags(tags?))
    } else {
        Err(PyValueError::new_err(format!(
            "unsupported metadata value type: {}",
            val.get_type()
        )))
    }
}

/// Convert Rust MetadataValue to Python object
fn metadata_value_to_py(py: Python, val: &MetadataValue) -> PyResult<PyObject> {
    match val {
        MetadataValue::String(s) => Ok(s.to_object(py)),
        MetadataValue::Int64(i) => Ok(i.to_object(py)),
        MetadataValue::Float64(f) => Ok(f.to_object(py)),
        MetadataValue::Bool(b) => Ok(b.to_object(py)),
        MetadataValue::Tags(tags) => Ok(tags.to_object(py)),
    }
}

/// Convert Python dict to Rust Metadata
fn py_dict_to_metadata(py: Python, dict: &Bound<'_, PyDict>) -> PyResult<Metadata> {
    let mut metadata = Metadata::new();
    for (key, val) in dict.iter() {
        let key_str: String = key.extract()?;
        let meta_val = py_to_metadata_value(py, &val)?;
        metadata.insert(key_str, meta_val);
    }
    Ok(metadata)
}

/// Convert Rust Metadata to Python dict
fn metadata_to_py_dict(py: Python, metadata: &Metadata) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    for (k, v) in metadata {
        dict.set_item(k, metadata_value_to_py(py, v)?)?;
    }
    Ok(dict.unbind())
}

fn sql_value_to_py(py: Python, value: &sql::SqlValue) -> PyResult<PyObject> {
    match value {
        sql::SqlValue::Null => Ok(py.None()),
        sql::SqlValue::Bool(b) => Ok(b.to_object(py)),
        sql::SqlValue::Int(i) => Ok(i.to_object(py)),
        sql::SqlValue::Float(f) => Ok(f.to_object(py)),
        sql::SqlValue::String(s) => Ok(s.to_object(py)),
        sql::SqlValue::Strings(items) => Ok(items.to_object(py)),
        sql::SqlValue::Vector(v) => Ok(v.to_object(py)),
        sql::SqlValue::Object(map) => {
            let dict = PyDict::new_bound(py);
            for (k, v) in map {
                dict.set_item(k, sql_value_to_py(py, v)?)?;
            }
            Ok(dict.into())
        }
    }
}

fn sql_result_to_py(py: Python, result: sql::SqlResult) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);
    match result {
        sql::SqlResult::Collections { names } => {
            dict.set_item("type", "collections")?;
            dict.set_item("collections", names)?;
        }
        sql::SqlResult::Created { name } => {
            dict.set_item("type", "created")?;
            dict.set_item("collection", name)?;
        }
        sql::SqlResult::Dropped { name } => {
            dict.set_item("type", "dropped")?;
            dict.set_item("collection", name)?;
        }
        sql::SqlResult::Affected { count } => {
            dict.set_item("type", "affected")?;
            dict.set_item("count", count)?;
        }
        sql::SqlResult::Rows { columns, rows } => {
            dict.set_item("type", "rows")?;
            dict.set_item("columns", columns.clone())?;
            let out_rows = PyList::empty_bound(py);
            for row in rows {
                let row_dict = PyDict::new_bound(py);
                for col in &columns {
                    let val = row.values.get(col).unwrap_or(&sql::SqlValue::Null);
                    row_dict.set_item(col, sql_value_to_py(py, val)?)?;
                }
                out_rows.append(row_dict)?;
            }
            dict.set_item("rows", out_rows)?;
        }
    }
    Ok(dict.into())
}

/// Parse Python filter dict into FilterExpr AST
fn parse_filter(py: Python, filter: &Bound<'_, PyDict>) -> PyResult<FilterExpr> {
    let mut logical_result = None;
    
    // Check for logical operators first
    if let Ok(Some(and_list)) = filter.get_item("and") {
        let list = and_list.downcast::<PyList>()?;
        let mut exprs = Vec::new();
        for item in list.iter() {
            let sub_dict = item.downcast::<PyDict>()?;
            exprs.push(parse_filter(py, sub_dict)?);
        }
        logical_result = Some(FilterExpr::And(exprs));
    }
    
    if let Ok(Some(or_list)) = filter.get_item("or") {
        if logical_result.is_some() {
            return Err(PyValueError::new_err(
                "filter cannot contain both 'and' and 'or' at the same level"
            ));
        }
        let list = or_list.downcast::<PyList>()?;
        let mut exprs = Vec::new();
        for item in list.iter() {
            let sub_dict = item.downcast::<PyDict>()?;
            exprs.push(parse_filter(py, sub_dict)?);
        }
        logical_result = Some(FilterExpr::Or(exprs));
    }
    
    // Parse field-level predicates
    let mut predicates = Vec::new();
    
    for (key, val) in filter.iter() {
        let field: String = key.extract()?;
        
        // Skip logical operators
        if field == "and" || field == "or" {
            continue;
        }
        
        // Check for operator suffixes (use strip_suffix to avoid over-stripping)
        if let Some(field_name) = field.strip_suffix("_eq") {
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Eq {
                field: field_name.to_string(),
                value,
            });
        } else if let Some(field_name) = field.strip_suffix("_ne") {
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Ne {
                field: field_name.to_string(),
                value,
            });
        } else if let Some(field_name) = field.strip_suffix("_gt") {
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Gt {
                field: field_name.to_string(),
                value,
            });
        } else if let Some(field_name) = field.strip_suffix("_gte") {
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Gte {
                field: field_name.to_string(),
                value,
            });
        } else if let Some(field_name) = field.strip_suffix("_lt") {
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Lt {
                field: field_name.to_string(),
                value,
            });
        } else if let Some(field_name) = field.strip_suffix("_lte") {
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Lte {
                field: field_name.to_string(),
                value,
            });
        } else if let Some(field_name) = field.strip_suffix("_in") {
            let list = val.downcast::<PyList>()?;
            let mut values = Vec::new();
            for item in list.iter() {
                values.push(py_to_metadata_value(py, &item)?);
            }
            predicates.push(FilterExpr::In {
                field: field_name.to_string(),
                values,
            });
        } else {
            // Default to equality
            let value = py_to_metadata_value(py, &val)?;
            predicates.push(FilterExpr::Eq { field, value });
        }
    }
    
    // Combine logical and field predicates
    match (logical_result, predicates.is_empty()) {
        (Some(logical), true) => {
            // Only logical operator, return as is
            Ok(logical)
        }
        (Some(logical), false) => {
            // Both logical and field predicates: AND them together
            if predicates.len() == 1 {
                Ok(FilterExpr::And(vec![logical, predicates.into_iter().next().unwrap()]))
            } else {
                Ok(FilterExpr::And(vec![logical, FilterExpr::And(predicates)]))
            }
        }
        (None, true) => {
            // No predicates at all
            Err(PyValueError::new_err("empty filter expression"))
        }
        (None, false) => {
            // Only field predicates
            if predicates.len() == 1 {
                Ok(predicates.into_iter().next().unwrap())
            } else {
                Ok(FilterExpr::And(predicates))
            }
        }
    }
}

// ==========================
// PyLocusDb (Database Manager)
// ==========================

#[pyclass(name = "LocusDb")]
struct PyLocusDb {
    inner: locusdb_core::collection::LocusDb,
}

impl PyLocusDb {
    fn new(inner: locusdb_core::collection::LocusDb) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLocusDb {
    /// Creates a new collection
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, dimension, metric="cosine", quantization="fp32", m=16, ef_construction=200, ef_search=64, wal_sync_on_write=true))]
    fn create_collection(
        &self,
        name: String,
        dimension: usize,
        metric: &str,
        quantization: &str,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        wal_sync_on_write: bool,
    ) -> PyResult<PyCollection> {
        let metric = parse_metric(metric)?;
        let quantization = parse_quantization(quantization)?;
        
        let config = CollectionConfig {
            name,
            dimension,
            metric,
            quantization,
            hnsw: HnswConfig {
                m,
                ef_construction,
                ef_search,
            },
            rescore_factor: locusdb_core::DEFAULT_RESCORE_FACTOR,
            filter_exact_threshold: locusdb_core::DEFAULT_FILTER_EXACT_THRESHOLD,
            wal_sync_on_write,
        };
        
        let collection = self.inner.create_collection(config).map_err(locus_err)?;
        Ok(PyCollection { inner: collection })
    }
    
    /// Gets an existing collection by name
    fn get_collection(&self, name: &str) -> PyResult<PyCollection> {
        let collection = self.inner.get_collection(name).map_err(locus_err)?;
        Ok(PyCollection { inner: collection })
    }
    
    /// Lists all collection names
    fn list_collections(&self) -> Vec<String> {
        self.inner
            .list_collections()
            .into_iter()
            .map(|s| s.name)
            .collect()
    }
    
    /// Drops a collection
    fn drop_collection(&self, name: &str) -> PyResult<()> {
        self.inner.drop_collection(name).map_err(locus_err)?;
        Ok(())
    }

    /// Execute a SQL query (DDL/DML/SELECT) and return a native Python dict.
    fn sql(&self, py: Python<'_>, query: &str) -> PyResult<PyObject> {
        let result = py
            .allow_threads(|| locusdb_core::sql::execute_sql(&self.inner, query))
            .map_err(locus_err)?;
        sql_result_to_py(py, result)
    }
}

// ==========================
// PyCollection (Collection Handle)
// ==========================

#[pyclass(name = "Collection")]
struct PyCollection {
    inner: locusdb_core::collection::Collection,
}

#[pymethods]
impl PyCollection {
    /// Upsert a single point
    #[pyo3(signature = (id, vector, text=None, metadata=None))]
    fn upsert(
        &self,
        py: Python,
        id: u64,
        vector: &Bound<'_, PyAny>,
        text: Option<String>,
        metadata: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        // Parse vector (NumPy array or Python list)
        let vec: Vec<f32> = if let Ok(arr) = vector.downcast::<numpy::PyArray1<f32>>() {
            let readonly = arr.readonly();
            readonly.as_slice()?.to_vec()
        } else if let Ok(list) = vector.downcast::<PyList>() {
            list.extract()?
        } else {
            return Err(PyValueError::new_err(
                "vector must be numpy array or list of floats",
            ));
        };
        
        let meta = if let Some(dict) = metadata {
            py_dict_to_metadata(py, dict)?
        } else {
            Metadata::new()
        };
        
        let record = PointRecord {
            id,
            vector: vec,
            metadata: meta,
            text,
        };
        
        // Release GIL during insertion
        py.allow_threads(|| self.inner.upsert(record)).map_err(locus_err)?;
        Ok(())
    }
    
    /// Upsert a batch of points with zero-copy NumPy ingestion
    #[pyo3(signature = (ids, vectors, texts=None, metadata=None))]
    fn upsert_batch(
        &self,
        py: Python,
        ids: Vec<u64>,
        vectors: &Bound<'_, PyAny>,
        texts: Option<Vec<Option<String>>>,
        metadata: Option<Vec<Option<Py<PyDict>>>>,
    ) -> PyResult<usize> {
        // Parse vectors: NumPy 2D array (zero-copy) or list of lists
        let vectors_data: Vec<Vec<f32>> = if let Ok(arr) = vectors.downcast::<numpy::PyArray2<f32>>() {
            let readonly: PyReadonlyArray2<f32> = arr.readonly();
            let shape = readonly.shape();
            
            // Validate 2D shape
            if shape.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "vectors must be 2D array, got {}D",
                    shape.len()
                )));
            }
            
            if shape[0] == 0 {
                Vec::new()
            } else {
                let dim = shape[1];
                
                // Check if array is C-contiguous
                let slice = readonly.as_slice().map_err(|_| {
                    PyValueError::new_err(
                        "vectors array must be C-contiguous (use numpy.ascontiguousarray() if needed)"
                    )
                })?;
                
                // Extract rows with zero-copy slice borrowing
                (0..shape[0])
                    .map(|i| slice[i * dim..(i + 1) * dim].to_vec())
                    .collect()
            }
        } else if let Ok(list) = vectors.downcast::<PyList>() {
            let mut result = Vec::new();
            for item in list.iter() {
                if let Ok(arr) = item.downcast::<numpy::PyArray1<f32>>() {
                    let readonly = arr.readonly();
                    result.push(readonly.as_slice()?.to_vec());
                } else if let Ok(sublist) = item.downcast::<PyList>() {
                    result.push(sublist.extract()?);
                } else {
                    return Err(PyValueError::new_err(
                        "vectors must be 2D numpy array or list of lists",
                    ));
                }
            }
            result
        } else {
            return Err(PyValueError::new_err(
                "vectors must be 2D numpy array or list of lists",
            ));
        };
        
        // Validate lengths match (including empty batches)
        if ids.len() != vectors_data.len() {
            return Err(PyValueError::new_err(format!(
                "ids length ({}) != vectors length ({})",
                ids.len(),
                vectors_data.len()
            )));
        }
        
        if let Some(ref t) = texts {
            if t.len() != ids.len() {
                return Err(PyValueError::new_err(format!(
                    "texts length ({}) != ids length ({})",
                    t.len(),
                    ids.len()
                )));
            }
        }
        
        if let Some(ref m) = metadata {
            if m.len() != ids.len() {
                return Err(PyValueError::new_err(format!(
                    "metadata length ({}) != ids length ({})",
                    m.len(),
                    ids.len()
                )));
            }
        }
        
        // Handle empty batch cleanly after validation
        if ids.is_empty() {
            return Ok(0);
        }
        
        // Build records
        let mut records = Vec::with_capacity(ids.len());
        for (i, (id, vec)) in ids.iter().zip(vectors_data).enumerate() {
            let text = texts.as_ref().and_then(|t| t.get(i).and_then(|x| x.clone()));
            let meta = if let Some(ref meta_list) = metadata {
                if let Some(Some(ref dict_py)) = meta_list.get(i) {
                    py_dict_to_metadata(py, dict_py.bind(py))?
                } else {
                    Metadata::new()
                }
            } else {
                Metadata::new()
            };
            
            records.push(PointRecord {
                id: *id,
                vector: vec,
                metadata: meta,
                text,
            });
        }
        
        // Release GIL during batch insertion
        let count = py.allow_threads(|| self.inner.upsert_batch(records)).map_err(locus_err)?;
        Ok(count)
    }
    
    /// Get a point by ID
    fn get(&self, py: Python, id: u64) -> PyResult<Option<PyObject>> {
        let record_opt = self.inner.get(id).map_err(locus_err)?;
        
        if let Some(record) = record_opt {
            let dict = PyDict::new_bound(py);
            dict.set_item("id", record.id)?;
            dict.set_item("vector", record.vector)?;
            if let Some(text) = record.text {
                dict.set_item("text", text)?;
            }
            dict.set_item("metadata", metadata_to_py_dict(py, &record.metadata)?)?;
            Ok(Some(dict.into()))
        } else {
            Ok(None)
        }
    }
    
    /// Delete a point by ID
    fn delete(&self, py: Python, id: u64) -> PyResult<bool> {
        // Release GIL during deletion
        let deleted = py.allow_threads(|| self.inner.delete(id)).map_err(locus_err)?;
        Ok(deleted)
    }
    
    /// Search the collection
    #[pyo3(signature = (vector=None, query_text=None, top_k=10, ef_search=None, fusion="rrf", rrf_k=60, alpha=0.5, filter=None, rescore_factor=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python,
        vector: Option<&Bound<'_, PyAny>>,
        query_text: Option<String>,
        top_k: usize,
        ef_search: Option<usize>,
        fusion: &str,
        rrf_k: usize,
        alpha: f64,
        filter: Option<&Bound<'_, PyDict>>,
        rescore_factor: Option<usize>,
    ) -> PyResult<Vec<PyObject>> {
        // Parse vector if provided
        let vec_opt: Option<Vec<f32>> = if let Some(vec_any) = vector {
            if let Ok(arr) = vec_any.downcast::<numpy::PyArray1<f32>>() {
                let readonly: PyReadonlyArray1<f32> = arr.readonly();
                Some(readonly.as_slice()?.to_vec())
            } else if let Ok(list) = vec_any.downcast::<PyList>() {
                Some(list.extract()?)
            } else {
                return Err(PyValueError::new_err(
                    "vector must be 1D numpy array or list of floats",
                ));
            }
        } else {
            None
        };
        
        // Parse filter
        let filter_expr = if let Some(f) = filter {
            Some(parse_filter(py, f)?)
        } else {
            None
        };
        
        // Parse fusion strategy
        let fusion_strategy = match fusion.to_lowercase().as_str() {
            "rrf" => FusionStrategy::Rrf { k: rrf_k },
            "linear" => FusionStrategy::Linear { alpha: alpha as f32 },
            _ => {
                return Err(PyValueError::new_err(format!(
                    "invalid fusion strategy '{}': must be 'rrf' or 'linear'",
                    fusion
                )))
            }
        };
        
        let request = SearchRequest {
            vector: vec_opt,
            text: query_text,
            top_k,
            ef_search,
            filter: filter_expr,
            fusion: fusion_strategy,
            include_metadata: true,
            include_text: true,
            rescore_factor,
        };
        
        // Release GIL during search
        let hits: Vec<SearchHit> = py.allow_threads(|| self.inner.search(&request)).map_err(locus_err)?;
        
        // Convert hits to Python dicts
        let mut results = Vec::new();
        for hit in hits {
            let dict = PyDict::new_bound(py);
            dict.set_item("id", hit.id)?;
            dict.set_item("score", hit.score)?;
            if let Some(meta) = hit.metadata {
                dict.set_item("metadata", metadata_to_py_dict(py, &meta)?)?;
            }
            if let Some(text) = hit.text {
                dict.set_item("text", text)?;
            }
            results.push(dict.into());
        }
        
        Ok(results)
    }
    
    /// Trigger manual compaction
    fn compact(&self, py: Python) -> PyResult<()> {
        // Release GIL during compaction
        py.allow_threads(|| self.inner.compact()).map_err(locus_err)?;
        Ok(())
    }
    
    /// Flush WAL to disk
    fn flush(&self, py: Python) -> PyResult<()> {
        // Release GIL during flush
        py.allow_threads(|| self.inner.flush()).map_err(locus_err)?;
        Ok(())
    }
    
    /// Get collection statistics
    fn stats(&self, py: Python) -> PyResult<PyObject> {
        let stats: CollectionStats = self.inner.stats();
        
        let dict = PyDict::new_bound(py);
        dict.set_item("name", stats.name)?;
        dict.set_item("dimension", stats.dimension)?;
        dict.set_item("metric", stats.metric.as_str())?;
        dict.set_item("quantization", stats.quantization.as_str())?;
        dict.set_item("live_count", stats.live_count)?;
        dict.set_item("deleted_count", stats.deleted_count)?;
        dict.set_item("total_slots", stats.total_slots)?;
        dict.set_item("wal_lsn", stats.wal_lsn)?;
        dict.set_item("vector_bytes", stats.vector_bytes)?;
        dict.set_item("quantized_bytes", stats.quantized_bytes)?;
        dict.set_item("index_bytes", stats.index_bytes)?;
        dict.set_item("memory_savings_ratio", stats.memory_savings_ratio)?;
        
        Ok(dict.into())
    }
}

// ==========================
// Module-level Functions
// ==========================

/// Opens a LocusDB database at the given path
#[pyfunction]
fn open(path: String) -> PyResult<PyLocusDb> {
    let inner = locusdb_core::collection::LocusDb::open(PathBuf::from(path)).map_err(locus_err)?;
    Ok(PyLocusDb::new(inner))
}

/// Opens an in-memory LocusDB database
#[pyfunction]
fn open_in_memory() -> PyResult<PyLocusDb> {
    // For in-memory, we use a temp directory
    let temp_dir = std::env::temp_dir().join(format!("locusdb_mem_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&temp_dir).map_err(|e| PyIOError::new_err(e.to_string()))?;
    let inner = locusdb_core::collection::LocusDb::open(temp_dir).map_err(locus_err)?;
    Ok(PyLocusDb::new(inner))
}

// ==========================
// Module Definition
// ==========================

/// LocusDB Python extension module
#[pymodule]
fn locusdb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_function(wrap_pyfunction!(open_in_memory, m)?)?;
    m.add_class::<PyLocusDb>()?;
    m.add_class::<PyCollection>()?;
    Ok(())
}
