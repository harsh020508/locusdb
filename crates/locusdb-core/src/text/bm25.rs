//! Okapi BM25 inverted index implementing exact keyword search with optional bitmap filtering.

use std::collections::HashMap;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::text::tokenizer::Tokenizer;
use crate::traits::TextIndex;
use crate::types::InternalId;

/// Term frequency for a single document.
type TermFreq = u32;

/// Posting list entry: (internal_id, term_freq).
type PostingList = HashMap<InternalId, TermFreq>;

/// BM25 inverted index with configurable k1 and b parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bm25Index {
    /// Term -> posting list mapping.
    postings: HashMap<String, PostingList>,
    /// Document ID -> document length (token count).
    doc_lengths: HashMap<InternalId, usize>,
    /// Total number of documents indexed.
    doc_count: usize,
    /// Sum of all document lengths (for avgdl calculation).
    total_doc_length: usize,
    /// BM25 k1 parameter (term saturation).
    k1: f32,
    /// BM25 b parameter (length normalization).
    b: f32,
    /// Tokenizer instance.
    #[serde(skip)]
    tokenizer: Tokenizer,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new()
    }
}

impl Bm25Index {
    /// Creates a new BM25 index with standard parameters (k1=1.2, b=0.75).
    pub fn new() -> Self {
        Self {
            postings: HashMap::new(),
            doc_lengths: HashMap::new(),
            doc_count: 0,
            total_doc_length: 0,
            k1: 1.2,
            b: 0.75,
            tokenizer: Tokenizer::new(),
        }
    }

    /// Creates a BM25 index with custom k1 and b parameters.
    pub fn with_params(k1: f32, b: f32) -> Self {
        Self {
            k1,
            b,
            ..Self::new()
        }
    }

    /// Computes average document length.
    fn avgdl(&self) -> f32 {
        if self.doc_count == 0 {
            return 0.0;
        }
        self.total_doc_length as f32 / self.doc_count as f32
    }

    /// Computes IDF (inverse document frequency) for a term.
    /// Formula: ln((N - df + 0.5) / (df + 0.5) + 1.0)
    fn idf(&self, term: &str) -> f32 {
        let n = self.doc_count as f32;
        let df = self
            .postings
            .get(term)
            .map(|pl| pl.len() as f32)
            .unwrap_or(0.0);
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
    }

    /// Computes BM25 score for a single term in a document.
    fn term_score(&self, term: &str, doc_id: InternalId) -> f32 {
        let tf = self
            .postings
            .get(term)
            .and_then(|pl| pl.get(&doc_id))
            .copied()
            .unwrap_or(0) as f32;

        if tf == 0.0 {
            return 0.0;
        }

        let doc_len = self.doc_lengths.get(&doc_id).copied().unwrap_or(0) as f32;
        let avgdl = self.avgdl();
        let idf = self.idf(term);

        // BM25 formula: IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |D| / avgdl))
        let norm = if avgdl > 0.0 {
            1.0 - self.b + self.b * doc_len / avgdl
        } else {
            1.0
        };
        let numerator = tf * (self.k1 + 1.0);
        let denominator = tf + self.k1 * norm;

        idf * (numerator / denominator)
    }
}

impl TextIndex for Bm25Index {
    fn index_document(&mut self, id: InternalId, text: &str) -> Result<()> {
        // Remove old document if it exists (upsert behavior).
        self.remove_document(id)?;

        let tokens = self.tokenizer.tokenize(text);
        if tokens.is_empty() {
            return Ok(());
        }

        let doc_len = tokens.len();

        // Count term frequencies.
        let mut term_freqs: HashMap<String, TermFreq> = HashMap::new();
        for term in tokens {
            *term_freqs.entry(term).or_insert(0) += 1;
        }

        // Update postings.
        for (term, freq) in term_freqs {
            self.postings.entry(term).or_default().insert(id, freq);
        }

        // Update document metadata.
        self.doc_lengths.insert(id, doc_len);
        self.doc_count += 1;
        self.total_doc_length += doc_len;

        Ok(())
    }

    fn remove_document(&mut self, id: InternalId) -> Result<bool> {
        if let Some(doc_len) = self.doc_lengths.remove(&id) {
            // Remove from all posting lists.
            for posting_list in self.postings.values_mut() {
                posting_list.remove(&id);
            }

            self.doc_count = self.doc_count.saturating_sub(1);
            self.total_doc_length = self.total_doc_length.saturating_sub(doc_len);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn search(
        &self,
        query: &str,
        k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> Result<Vec<(InternalId, f32)>> {
        let query_terms = self.tokenizer.tokenize(query);
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }

        // Collect candidate documents (union of all posting lists for query terms).
        let mut candidates = RoaringBitmap::new();
        for term in &query_terms {
            if let Some(posting_list) = self.postings.get(term) {
                for &doc_id in posting_list.keys() {
                    candidates.insert(doc_id);
                }
            }
        }

        // Apply filter mask if provided.
        if let Some(allowed_set) = allowed {
            candidates &= allowed_set;
        }

        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        // Score all candidates.
        let mut scores: Vec<(InternalId, f32)> = candidates
            .iter()
            .map(|doc_id| {
                let score: f32 = query_terms
                    .iter()
                    .map(|term| self.term_score(term, doc_id))
                    .sum();
                (doc_id, score)
            })
            .collect();

        // Sort descending by score (higher is better).
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Return top k.
        scores.truncate(k);
        Ok(scores)
    }

    fn doc_count(&self) -> usize {
        self.doc_count
    }

    fn memory_bytes(&self) -> usize {
        // Approximate memory: postings + doc_lengths.
        let postings_bytes = self.postings.len() * (32 + 24); // rough HashMap overhead
        let doc_lengths_bytes = self.doc_lengths.len() * 12;
        postings_bytes + doc_lengths_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_insert_and_search() {
        let mut index = Bm25Index::new();
        index.index_document(1, "the quick brown fox").unwrap();
        index.index_document(2, "the lazy dog").unwrap();
        index.index_document(3, "quick brown dogs").unwrap();

        let results = index.search("quick fox", 10, None).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 1); // doc 1 matches both "quick" and "fox"
        assert!(results[0].1 > 0.0);
    }

    #[test]
    fn bm25_upsert() {
        let mut index = Bm25Index::new();
        index.index_document(1, "original text").unwrap();
        assert_eq!(index.doc_count(), 1);

        index.index_document(1, "updated text").unwrap();
        assert_eq!(index.doc_count(), 1); // Should not double-count

        let results = index.search("updated", 10, None).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn bm25_remove() {
        let mut index = Bm25Index::new();
        index.index_document(1, "document one").unwrap();
        index.index_document(2, "document two").unwrap();

        assert!(index.remove_document(1).unwrap());
        assert_eq!(index.doc_count(), 1);

        let results = index.search("document", 10, None).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 2);
    }

    #[test]
    fn bm25_filtered_search() {
        let mut index = Bm25Index::new();
        index.index_document(1, "rust programming").unwrap();
        index.index_document(2, "rust language").unwrap();
        index.index_document(3, "python programming").unwrap();

        let mut allowed = RoaringBitmap::new();
        allowed.insert(1);
        allowed.insert(3);

        let results = index.search("rust", 10, Some(&allowed)).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1); // doc 2 is filtered out
    }

    #[test]
    fn bm25_score_determinism() {
        let mut index = Bm25Index::new();
        index.index_document(1, "hello world").unwrap();
        index.index_document(2, "hello rust world").unwrap();

        let results1 = index.search("hello world", 10, None).unwrap();
        let results2 = index.search("hello world", 10, None).unwrap();

        assert_eq!(results1, results2);
        assert!(results1[0].1 > 0.0);
    }

    #[test]
    fn bm25_idf_calculation() {
        let mut index = Bm25Index::new();
        index.index_document(1, "common word").unwrap();
        index.index_document(2, "common word").unwrap();
        index.index_document(3, "rare term").unwrap();

        // "common" appears in 2/3 docs, "rare" in 1/3 docs
        let idf_common = index.idf("common");
        let idf_rare = index.idf("rare");

        assert!(idf_rare > idf_common, "Rare terms should have higher IDF");
    }

    #[test]
    fn bm25_empty_query() {
        let mut index = Bm25Index::new();
        index.index_document(1, "some text").unwrap();

        let results = index.search("", 10, None).unwrap();
        assert_eq!(results.len(), 0);

        let results = index.search("the and or", 10, None).unwrap(); // all stopwords
        assert_eq!(results.len(), 0);
    }
}
