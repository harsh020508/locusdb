pub mod ast;
pub mod executor;
pub mod lexer;
pub mod parser;

pub use ast::*;
pub use executor::{execute_sql, SqlResult, SqlRow, SqlValue};
pub use parser::parse_sql;

use crate::collection::LocusDb;
use crate::error::Result;

/// Convenience trait exposing `LocusDb::sql(...)` without modifying collection.rs.
pub trait LocusDbSql {
    fn sql(&self, query: &str) -> Result<SqlResult>;
}

impl LocusDbSql for LocusDb {
    fn sql(&self, query: &str) -> Result<SqlResult> {
        execute_sql(self, query)
    }
}
