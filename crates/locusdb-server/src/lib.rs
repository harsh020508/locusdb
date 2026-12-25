//! LocusDB network server library exposing the Axum REST router and Tonic gRPC service.

pub mod error;
pub mod grpc;
pub mod http;
pub mod metrics;

use std::sync::Arc;

use locusdb_core::collection::LocusDb;

use crate::metrics::MetricsState;

/// Shared application state injected into both HTTP and gRPC servers.
#[derive(Clone)]
pub struct AppState {
    pub db: Arc<LocusDb>,
    pub metrics: Arc<MetricsState>,
}

impl AppState {
    /// Creates a new [`AppState`] wrapping the given [`LocusDb`] manager.
    pub fn new(db: Arc<LocusDb>) -> Self {
        Self {
            db,
            metrics: Arc::new(MetricsState::new()),
        }
    }

    /// Flushes WAL buffers for every open collection.
    pub fn flush_all(&self) {
        let collections = self.db.list_collections();
        for stats in collections {
            if let Ok(col) = self.db.get_collection(&stats.name) {
                if let Err(err) = col.flush() {
                    tracing::warn!(collection = %stats.name, error = %err, "failed to flush collection WAL");
                }
            }
        }
    }
}
