//! Unified error type for `locusdb-cluster` with Axum HTTP status mapping.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use locusdb_core::LocusError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// JSON error envelope returned by shard node and coordinator HTTP endpoints.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub code: String,
    pub error: String,
}

/// Errors produced by shard routing, WAL replication, shard HTTP nodes, or the coordinator.
#[derive(Debug, Error)]
pub enum ClusterError {
    /// Underlying `locusdb-core` error.
    #[error(transparent)]
    Core(#[from] LocusError),

    /// Filesystem or network I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// HTTP client transport or decode failure.
    #[error("http client error: {0}")]
    Http(#[from] reqwest::Error),

    /// Blocking or spawned Tokio task failed.
    #[error("task join error: {0}")]
    TaskJoin(#[from] tokio::task::JoinError),

    /// Mutating operation was sent to a read-only replica node.
    #[error("node '{node_id}' is a read-only replica and cannot accept writes")]
    ReadOnlyReplica { node_id: String },

    /// Replica did not reach the requested minimum LSN within the timeout window.
    #[error(
        "replication timeout waiting for lsn >= {required_lsn} (current {current_lsn}) after {timeout_ms}ms"
    )]
    ReplicationTimeout {
        required_lsn: u64,
        current_lsn: u64,
        timeout_ms: u64,
    },

    /// Shard had no healthy primary/replica endpoint available to satisfy a request.
    #[error("shard {shard_id} unavailable: {reason}")]
    ShardUnavailable { shard_id: u32, reason: String },

    /// Coordinator was created or invoked with zero shards configured.
    #[error("no shards configured in cluster topology")]
    NoShardsConfigured,

    /// Remote shard node responded with a non-success HTTP status code.
    #[error("remote error from {url} (status {status}): {message}")]
    RemoteError {
        status: u16,
        url: String,
        message: String,
    },

    /// Invalid cluster, node, or query configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Requested resource (collection or point) does not exist.
    #[error("not found: {0}")]
    NotFound(String),
}

impl ClusterError {
    /// Stable machine-readable error code included in JSON responses.
    pub fn code(&self) -> &'static str {
        match self {
            Self::ReadOnlyReplica { .. } => "read_only_replica",
            Self::ReplicationTimeout { .. } => "replication_timeout",
            Self::ShardUnavailable { .. } => "shard_unavailable",
            Self::NoShardsConfigured => "no_shards_configured",
            Self::RemoteError { .. } => "remote_error",
            Self::InvalidConfig(_) => "invalid_config",
            Self::NotFound(_) => "not_found",
            Self::Core(LocusError::PointNotFound(_) | LocusError::InternalIdNotFound(_)) => {
                "not_found"
            }
            Self::Core(LocusError::DuplicateId(_)) => "conflict",
            Self::Core(LocusError::InvalidConfig(msg)) => {
                let lower = msg.to_ascii_lowercase();
                if lower.contains("not found") {
                    "not_found"
                } else if lower.contains("already exists") {
                    "conflict"
                } else {
                    "invalid_config"
                }
            }
            Self::Core(_) => "core_error",
            Self::Io(_) => "io_error",
            Self::Serialization(_) => "serialization_error",
            Self::Http(_) => "http_error",
            Self::TaskJoin(_) => "internal_error",
        }
    }

    /// HTTP status code corresponding to this error.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::ReadOnlyReplica { .. } => StatusCode::CONFLICT,
            Self::ReplicationTimeout { .. } => StatusCode::GATEWAY_TIMEOUT,
            Self::ShardUnavailable { .. } | Self::NoShardsConfigured => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            Self::RemoteError { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY)
            }
            Self::InvalidConfig(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Core(err) => match err {
                LocusError::PointNotFound(_) | LocusError::InternalIdNotFound(_) => {
                    StatusCode::NOT_FOUND
                }
                LocusError::DuplicateId(_) => StatusCode::CONFLICT,
                LocusError::InvalidConfig(msg) => {
                    let lower = msg.to_ascii_lowercase();
                    if lower.contains("not found") {
                        StatusCode::NOT_FOUND
                    } else if lower.contains("already exists") {
                        StatusCode::CONFLICT
                    } else {
                        StatusCode::BAD_REQUEST
                    }
                }
                LocusError::InvalidDimension { .. }
                | LocusError::InvalidVector(_)
                | LocusError::InvalidFilter(_)
                | LocusError::UnsupportedMetric(_)
                | LocusError::UnsupportedQuantization(_) => StatusCode::BAD_REQUEST,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            },
            Self::Http(_) => StatusCode::BAD_GATEWAY,
            Self::Io(_) | Self::Serialization(_) | Self::TaskJoin(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }
    }

    /// Returns `true` when this error represents a transient transport/server failure
    /// that is safe to retry against another replica or the primary.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Http(_) | Self::ShardUnavailable { .. } | Self::ReplicationTimeout { .. } => true,
            Self::RemoteError { status, .. } => *status == 408 || *status == 429 || *status >= 500,
            _ => false,
        }
    }
}

impl IntoResponse for ClusterError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = ErrorBody {
            code: self.code().to_string(),
            error: self.to_string(),
        };
        (status, Json(body)).into_response()
    }
}

/// Convenience `Result` alias for `locusdb-cluster`.
pub type Result<T> = std::result::Result<T, ClusterError>;
