//! RoaringBitmap-based metadata inverted index with O(1) equality and O(log N) range queries.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use roaring::RoaringBitmap;

use crate::error::{LocusError, Result};
use crate::traits::MetadataIndex;
use crate::types::{FilterExpr, InternalId, Metadata, MetadataValue};

/// Wrapper for f64 that implements Ord using total ordering (handles NaN consistently).
#[derive(Debug, Clone, Copy, PartialEq)]
struct OrderedF64(f64);

impl OrderedF64 {
    fn new(val: f64) -> Self {
        Self(val)
    }
}

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// RoaringBitmap metadata inverted index supporting fast filtering and boolean AST evaluation.
#[derive(Clone, Debug)]
pub struct RoaringMetadataIndex {
    /// Universe of all indexed document IDs.
    all_docs: RoaringBitmap,
    /// String field indexes: field -> value -> bitmap.
    string_index: HashMap<String, HashMap<String, RoaringBitmap>>,
    /// Boolean field indexes: field -> value -> bitmap.
    bool_index: HashMap<String, HashMap<bool, RoaringBitmap>>,
    /// Tags field indexes: field -> tag -> bitmap (each tag is indexed separately).
    tags_index: HashMap<String, HashMap<String, RoaringBitmap>>,
    /// Int64 field range indexes: field -> sorted map (value -> bitmap).
    int64_index: HashMap<String, BTreeMap<i64, RoaringBitmap>>,
    /// Float64 field range indexes: field -> sorted map (ordered value -> bitmap).
    float64_index: HashMap<String, BTreeMap<OrderedF64, RoaringBitmap>>,
}

impl Default for RoaringMetadataIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl RoaringMetadataIndex {
    /// Creates a new empty metadata index.
    pub fn new() -> Self {
        Self {
            all_docs: RoaringBitmap::new(),
            string_index: HashMap::new(),
            bool_index: HashMap::new(),
            tags_index: HashMap::new(),
            int64_index: HashMap::new(),
            float64_index: HashMap::new(),
        }
    }

    /// Removes all metadata entries for a given ID (used before upsert).
    fn remove_internal(&mut self, id: InternalId) {
        // Remove from all_docs
        self.all_docs.remove(id);

        // Remove from string indexes
        for field_map in self.string_index.values_mut() {
            for bitmap in field_map.values_mut() {
                bitmap.remove(id);
            }
        }

        // Remove from bool indexes
        for field_map in self.bool_index.values_mut() {
            for bitmap in field_map.values_mut() {
                bitmap.remove(id);
            }
        }

        // Remove from tags indexes
        for field_map in self.tags_index.values_mut() {
            for bitmap in field_map.values_mut() {
                bitmap.remove(id);
            }
        }

        // Remove from int64 indexes
        for field_map in self.int64_index.values_mut() {
            for bitmap in field_map.values_mut() {
                bitmap.remove(id);
            }
        }

        // Remove from float64 indexes
        for field_map in self.float64_index.values_mut() {
            for bitmap in field_map.values_mut() {
                bitmap.remove(id);
            }
        }
    }

    /// Evaluates comparison operators for numeric fields.
    fn evaluate_int64_comparison(
        &self,
        field: &str,
        op: ComparisonOp,
        value: i64,
    ) -> RoaringBitmap {
        let Some(field_map) = self.int64_index.get(field) else {
            return RoaringBitmap::new();
        };

        let mut result = RoaringBitmap::new();

        match op {
            ComparisonOp::Eq => {
                if let Some(bitmap) = field_map.get(&value) {
                    result = bitmap.clone();
                }
            }
            ComparisonOp::Gt => {
                for (_k, bitmap) in field_map.range((value + 1)..) {
                    result |= bitmap;
                }
            }
            ComparisonOp::Gte => {
                for (_k, bitmap) in field_map.range(value..) {
                    result |= bitmap;
                }
            }
            ComparisonOp::Lt => {
                for (_k, bitmap) in field_map.range(..value) {
                    result |= bitmap;
                }
            }
            ComparisonOp::Lte => {
                for (_k, bitmap) in field_map.range(..=value) {
                    result |= bitmap;
                }
            }
        }

        result
    }

    /// Evaluates comparison operators for float64 fields.
    fn evaluate_float64_comparison(
        &self,
        field: &str,
        op: ComparisonOp,
        value: f64,
    ) -> RoaringBitmap {
        let Some(field_map) = self.float64_index.get(field) else {
            return RoaringBitmap::new();
        };

        let ordered_val = OrderedF64::new(value);
        let mut result = RoaringBitmap::new();

        match op {
            ComparisonOp::Eq => {
                if let Some(bitmap) = field_map.get(&ordered_val) {
                    result = bitmap.clone();
                }
            }
            ComparisonOp::Gt => {
                // Find next value > ordered_val
                for (_k, bitmap) in field_map.range((
                    std::ops::Bound::Excluded(ordered_val),
                    std::ops::Bound::Unbounded,
                )) {
                    result |= bitmap;
                }
            }
            ComparisonOp::Gte => {
                for (_k, bitmap) in field_map.range(ordered_val..) {
                    result |= bitmap;
                }
            }
            ComparisonOp::Lt => {
                for (_k, bitmap) in field_map.range(..ordered_val) {
                    result |= bitmap;
                }
            }
            ComparisonOp::Lte => {
                for (_k, bitmap) in field_map.range(..=ordered_val) {
                    result |= bitmap;
                }
            }
        }

        result
    }
}

#[derive(Copy, Clone)]
enum ComparisonOp {
    Eq,
    Gt,
    Gte,
    Lt,
    Lte,
}

impl MetadataIndex for RoaringMetadataIndex {
    fn insert(&mut self, id: InternalId, metadata: &Metadata) -> Result<()> {
        // Remove old entries first (upsert behavior).
        self.remove_internal(id);

        // Add to all_docs universe.
        self.all_docs.insert(id);

        // Index each field.
        for (field, value) in metadata {
            match value {
                MetadataValue::String(s) => {
                    self.string_index
                        .entry(field.clone())
                        .or_default()
                        .entry(s.clone())
                        .or_default()
                        .insert(id);
                }
                MetadataValue::Int64(i) => {
                    self.int64_index
                        .entry(field.clone())
                        .or_default()
                        .entry(*i)
                        .or_default()
                        .insert(id);
                }
                MetadataValue::Float64(f) => {
                    self.float64_index
                        .entry(field.clone())
                        .or_default()
                        .entry(OrderedF64::new(*f))
                        .or_default()
                        .insert(id);
                }
                MetadataValue::Bool(b) => {
                    self.bool_index
                        .entry(field.clone())
                        .or_default()
                        .entry(*b)
                        .or_default()
                        .insert(id);
                }
                MetadataValue::Tags(tags) => {
                    let field_map = self.tags_index.entry(field.clone()).or_default();
                    for tag in tags {
                        field_map.entry(tag.clone()).or_default().insert(id);
                    }
                }
            }
        }

        Ok(())
    }

    fn remove(&mut self, id: InternalId) -> Result<bool> {
        let was_present = self.all_docs.contains(id);
        if was_present {
            self.remove_internal(id);
        }
        Ok(was_present)
    }

    fn evaluate(&self, expr: &FilterExpr) -> Result<RoaringBitmap> {
        match expr {
            FilterExpr::Eq { field, value } => {
                let bitmap = match value {
                    MetadataValue::String(s) => self
                        .string_index
                        .get(field)
                        .and_then(|m| m.get(s))
                        .cloned()
                        .unwrap_or_default(),
                    MetadataValue::Int64(i) => {
                        self.evaluate_int64_comparison(field, ComparisonOp::Eq, *i)
                    }
                    MetadataValue::Float64(f) => {
                        self.evaluate_float64_comparison(field, ComparisonOp::Eq, *f)
                    }
                    MetadataValue::Bool(b) => self
                        .bool_index
                        .get(field)
                        .and_then(|m| m.get(b))
                        .cloned()
                        .unwrap_or_default(),
                    MetadataValue::Tags(tags) => {
                        // For Tags, Eq checks if the tag set contains the value (treat as single tag lookup)
                        if let Some(tag) = tags.first() {
                            self.tags_index
                                .get(field)
                                .and_then(|m| m.get(tag))
                                .cloned()
                                .unwrap_or_default()
                        } else {
                            RoaringBitmap::new()
                        }
                    }
                };
                Ok(bitmap)
            }
            FilterExpr::Ne { field, value } => {
                let eq_bitmap = self.evaluate(&FilterExpr::Eq {
                    field: field.clone(),
                    value: value.clone(),
                })?;
                Ok(&self.all_docs - &eq_bitmap)
            }
            FilterExpr::Gt { field, value } => {
                let bitmap = match value {
                    MetadataValue::Int64(i) => {
                        self.evaluate_int64_comparison(field, ComparisonOp::Gt, *i)
                    }
                    MetadataValue::Float64(f) => {
                        self.evaluate_float64_comparison(field, ComparisonOp::Gt, *f)
                    }
                    _ => {
                        return Err(LocusError::InvalidFilter(format!(
                            "Gt operator requires numeric value, got {:?}",
                            value
                        )))
                    }
                };
                Ok(bitmap)
            }
            FilterExpr::Gte { field, value } => {
                let bitmap = match value {
                    MetadataValue::Int64(i) => {
                        self.evaluate_int64_comparison(field, ComparisonOp::Gte, *i)
                    }
                    MetadataValue::Float64(f) => {
                        self.evaluate_float64_comparison(field, ComparisonOp::Gte, *f)
                    }
                    _ => {
                        return Err(LocusError::InvalidFilter(format!(
                            "Gte operator requires numeric value, got {:?}",
                            value
                        )))
                    }
                };
                Ok(bitmap)
            }
            FilterExpr::Lt { field, value } => {
                let bitmap = match value {
                    MetadataValue::Int64(i) => {
                        self.evaluate_int64_comparison(field, ComparisonOp::Lt, *i)
                    }
                    MetadataValue::Float64(f) => {
                        self.evaluate_float64_comparison(field, ComparisonOp::Lt, *f)
                    }
                    _ => {
                        return Err(LocusError::InvalidFilter(format!(
                            "Lt operator requires numeric value, got {:?}",
                            value
                        )))
                    }
                };
                Ok(bitmap)
            }
            FilterExpr::Lte { field, value } => {
                let bitmap = match value {
                    MetadataValue::Int64(i) => {
                        self.evaluate_int64_comparison(field, ComparisonOp::Lte, *i)
                    }
                    MetadataValue::Float64(f) => {
                        self.evaluate_float64_comparison(field, ComparisonOp::Lte, *f)
                    }
                    _ => {
                        return Err(LocusError::InvalidFilter(format!(
                            "Lte operator requires numeric value, got {:?}",
                            value
                        )))
                    }
                };
                Ok(bitmap)
            }
            FilterExpr::In { field, values } => {
                let mut result = RoaringBitmap::new();
                for value in values {
                    let bitmap = self.evaluate(&FilterExpr::Eq {
                        field: field.clone(),
                        value: value.clone(),
                    })?;
                    result |= bitmap;
                }
                Ok(result)
            }
            FilterExpr::And(exprs) => {
                if exprs.is_empty() {
                    return Ok(self.all_docs.clone());
                }
                let mut result = self.evaluate(&exprs[0])?;
                for expr in &exprs[1..] {
                    result &= self.evaluate(expr)?;
                }
                Ok(result)
            }
            FilterExpr::Or(exprs) => {
                if exprs.is_empty() {
                    return Ok(RoaringBitmap::new());
                }
                let mut result = RoaringBitmap::new();
                for expr in exprs {
                    result |= self.evaluate(expr)?;
                }
                Ok(result)
            }
        }
    }

    fn all_ids(&self) -> RoaringBitmap {
        self.all_docs.clone()
    }

    fn memory_bytes(&self) -> usize {
        // Rough estimate: sum of bitmap cardinalities * average bytes per entry
        let mut total = 0;
        total += self.all_docs.serialized_size();
        for field_map in self.string_index.values() {
            for bitmap in field_map.values() {
                total += bitmap.serialized_size();
            }
        }
        for field_map in self.bool_index.values() {
            for bitmap in field_map.values() {
                total += bitmap.serialized_size();
            }
        }
        for field_map in self.tags_index.values() {
            for bitmap in field_map.values() {
                total += bitmap.serialized_size();
            }
        }
        for field_map in self.int64_index.values() {
            for bitmap in field_map.values() {
                total += bitmap.serialized_size();
            }
        }
        for field_map in self.float64_index.values() {
            for bitmap in field_map.values() {
                total += bitmap.serialized_size();
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_metadata(fields: &[(&str, MetadataValue)]) -> Metadata {
        fields
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    #[test]
    fn bitmap_index_insert_and_eq() {
        let mut index = RoaringMetadataIndex::new();
        let meta1 = make_metadata(&[("category", MetadataValue::String("rust".to_string()))]);
        let meta2 = make_metadata(&[("category", MetadataValue::String("python".to_string()))]);

        index.insert(1, &meta1).unwrap();
        index.insert(2, &meta2).unwrap();

        let filter = FilterExpr::eq("category", "rust");
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result.contains(1));
    }

    #[test]
    fn bitmap_index_int64_range() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(1, &make_metadata(&[("year", MetadataValue::Int64(2020))]))
            .unwrap();
        index
            .insert(2, &make_metadata(&[("year", MetadataValue::Int64(2022))]))
            .unwrap();
        index
            .insert(3, &make_metadata(&[("year", MetadataValue::Int64(2024))]))
            .unwrap();

        let filter = FilterExpr::gte("year", 2022_i64);
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.contains(2));
        assert!(result.contains(3));

        let filter = FilterExpr::lt("year", 2022_i64);
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result.contains(1));
    }

    #[test]
    fn bitmap_index_float64_range() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(1, &make_metadata(&[("score", MetadataValue::Float64(0.5))]))
            .unwrap();
        index
            .insert(2, &make_metadata(&[("score", MetadataValue::Float64(0.8))]))
            .unwrap();
        index
            .insert(
                3,
                &make_metadata(&[("score", MetadataValue::Float64(0.95))]),
            )
            .unwrap();

        let filter = FilterExpr::gt("score", 0.7_f64);
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.contains(2));
        assert!(result.contains(3));
    }

    #[test]
    fn bitmap_index_bool() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(1, &make_metadata(&[("active", MetadataValue::Bool(true))]))
            .unwrap();
        index
            .insert(2, &make_metadata(&[("active", MetadataValue::Bool(false))]))
            .unwrap();

        let filter = FilterExpr::eq("active", true);
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result.contains(1));
    }

    #[test]
    fn bitmap_index_tags() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[(
                    "tags",
                    MetadataValue::Tags(vec!["rust".to_string(), "hnsw".to_string()]),
                )]),
            )
            .unwrap();
        index
            .insert(
                2,
                &make_metadata(&[("tags", MetadataValue::Tags(vec!["python".to_string()]))]),
            )
            .unwrap();

        let filter = FilterExpr::eq("tags", MetadataValue::Tags(vec!["rust".to_string()]));
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result.contains(1));
    }

    #[test]
    fn bitmap_index_ne() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[("category", MetadataValue::String("rust".to_string()))]),
            )
            .unwrap();
        index
            .insert(
                2,
                &make_metadata(&[("category", MetadataValue::String("python".to_string()))]),
            )
            .unwrap();
        index
            .insert(
                3,
                &make_metadata(&[("other", MetadataValue::String("go".to_string()))]),
            )
            .unwrap();

        let filter = FilterExpr::ne("category", "rust");
        let result = index.evaluate(&filter).unwrap();
        // Should include doc 2 (python) and doc 3 (doesn't have category field)
        assert_eq!(result.len(), 2);
        assert!(result.contains(2));
        assert!(result.contains(3));
    }

    #[test]
    fn bitmap_index_in() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[("lang", MetadataValue::String("rust".to_string()))]),
            )
            .unwrap();
        index
            .insert(
                2,
                &make_metadata(&[("lang", MetadataValue::String("python".to_string()))]),
            )
            .unwrap();
        index
            .insert(
                3,
                &make_metadata(&[("lang", MetadataValue::String("go".to_string()))]),
            )
            .unwrap();

        let filter = FilterExpr::is_in(
            "lang",
            vec![
                MetadataValue::String("rust".to_string()),
                MetadataValue::String("go".to_string()),
            ],
        );
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.contains(1));
        assert!(result.contains(3));
    }

    #[test]
    fn bitmap_index_and() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[
                    ("lang", MetadataValue::String("rust".to_string())),
                    ("year", MetadataValue::Int64(2024)),
                ]),
            )
            .unwrap();
        index
            .insert(
                2,
                &make_metadata(&[
                    ("lang", MetadataValue::String("rust".to_string())),
                    ("year", MetadataValue::Int64(2020)),
                ]),
            )
            .unwrap();

        let filter = FilterExpr::and(vec![
            FilterExpr::eq("lang", "rust"),
            FilterExpr::gte("year", 2024_i64),
        ]);
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result.contains(1));
    }

    #[test]
    fn bitmap_index_or() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[("lang", MetadataValue::String("rust".to_string()))]),
            )
            .unwrap();
        index
            .insert(
                2,
                &make_metadata(&[("lang", MetadataValue::String("python".to_string()))]),
            )
            .unwrap();
        index
            .insert(3, &make_metadata(&[("year", MetadataValue::Int64(2024))]))
            .unwrap();

        let filter = FilterExpr::or(vec![
            FilterExpr::eq("lang", "rust"),
            FilterExpr::gte("year", 2024_i64),
        ]);
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.contains(1));
        assert!(result.contains(3));
    }

    #[test]
    fn bitmap_index_nested_boolean() {
        let mut index = RoaringMetadataIndex::new();
        for i in 1..=10 {
            index
                .insert(
                    i,
                    &make_metadata(&[
                        (
                            "category",
                            MetadataValue::String(
                                if i % 2 == 0 { "even" } else { "odd" }.to_string(),
                            ),
                        ),
                        ("value", MetadataValue::Int64(i as i64)),
                    ]),
                )
                .unwrap();
        }

        // (category == "even" AND value >= 6) OR value == 1
        let filter = FilterExpr::or(vec![
            FilterExpr::and(vec![
                FilterExpr::eq("category", "even"),
                FilterExpr::gte("value", 6_i64),
            ]),
            FilterExpr::eq("value", 1_i64),
        ]);

        let result = index.evaluate(&filter).unwrap();
        // Should match: 6, 8, 10 (even >= 6) and 1 (value == 1)
        assert_eq!(result.len(), 4);
        assert!(result.contains(1));
        assert!(result.contains(6));
        assert!(result.contains(8));
        assert!(result.contains(10));
    }

    #[test]
    fn bitmap_index_upsert() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[("category", MetadataValue::String("old".to_string()))]),
            )
            .unwrap();

        let filter = FilterExpr::eq("category", "old");
        assert_eq!(index.evaluate(&filter).unwrap().len(), 1);

        // Upsert with new metadata
        index
            .insert(
                1,
                &make_metadata(&[("category", MetadataValue::String("new".to_string()))]),
            )
            .unwrap();

        let filter_old = FilterExpr::eq("category", "old");
        assert_eq!(index.evaluate(&filter_old).unwrap().len(), 0);

        let filter_new = FilterExpr::eq("category", "new");
        assert_eq!(index.evaluate(&filter_new).unwrap().len(), 1);
    }

    #[test]
    fn bitmap_index_remove() {
        let mut index = RoaringMetadataIndex::new();
        index
            .insert(
                1,
                &make_metadata(&[("category", MetadataValue::String("rust".to_string()))]),
            )
            .unwrap();
        index
            .insert(
                2,
                &make_metadata(&[("category", MetadataValue::String("rust".to_string()))]),
            )
            .unwrap();

        assert!(index.remove(1).unwrap());
        assert!(!index.remove(1).unwrap()); // Already removed

        let filter = FilterExpr::eq("category", "rust");
        let result = index.evaluate(&filter).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result.contains(2));
    }

    #[test]
    fn bitmap_index_selectivity() {
        let mut index = RoaringMetadataIndex::new();
        for i in 1..=100 {
            index
                .insert(
                    i,
                    &make_metadata(&[(
                        "category",
                        MetadataValue::String(if i <= 5 { "rare" } else { "common" }.to_string()),
                    )]),
                )
                .unwrap();
        }

        let filter_rare = FilterExpr::eq("category", "rare");
        let selectivity_rare = index.selectivity(&filter_rare, 100).unwrap();
        assert!((selectivity_rare - 0.05).abs() < 0.01); // ~5%

        let filter_common = FilterExpr::eq("category", "common");
        let selectivity_common = index.selectivity(&filter_common, 100).unwrap();
        assert!((selectivity_common - 0.95).abs() < 0.01); // ~95%
    }
}
