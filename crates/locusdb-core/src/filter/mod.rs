//! RoaringBitmap metadata inverted index, FilterExpr evaluation, and adaptive query planner.
//!
//! Implements fast metadata filtering and intelligent query execution planning.

pub mod bitmap_index;
pub mod planner;

pub use bitmap_index::RoaringMetadataIndex;
pub use planner::{AdaptivePlanner, ExecutionPlan};
