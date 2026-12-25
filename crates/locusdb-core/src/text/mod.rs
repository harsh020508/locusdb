//! Okapi BM25 inverted text index & RRF/linear hybrid score fusion.
//!
//! Implements full-text search with BM25 scoring and hybrid fusion strategies.

pub mod bm25;
pub mod fusion;
pub mod tokenizer;

pub use bm25::Bm25Index;
pub use fusion::fuse_results;
pub use tokenizer::Tokenizer;
