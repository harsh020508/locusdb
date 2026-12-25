//! Shared error mapping between [`LocusError`], HTTP responses, and gRPC [`tonic::Status`].

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use locusdb_core::LocusError;
use serde::Serialize;
use tonic::Status;

/// JSON error envelope returned by all REST endpoints on failure.
#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub error: String,
}

/// API error type convertible into both Axum HTTP responses and Tonic gRPC statuses.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }

    pub fn status_code(&self) -> StatusCode {
        self.status
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl From<LocusError> for ApiError {
    fn from(err: LocusError) -> Self {
        let message = err.to_string();
        let status = match &err {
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
            LocusError::CapacityExceeded { .. }
            | LocusError::Io(_)
            | LocusError::Serialization(_)
            | LocusError::CorruptWal { .. }
            | LocusError::WalMagicMismatch { .. }
            | LocusError::WalCrcMismatch { .. }
            | LocusError::IndexError(_)
            | LocusError::SnapshotCorrupt(_)
            | LocusError::NotImplemented(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self { status, message }
    }
}

impl From<tokio::task::JoinError> for ApiError {
    fn from(err: tokio::task::JoinError) -> Self {
        Self::internal(format!("blocking task failed: {err}"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorBody {
                error: self.message,
            }),
        )
            .into_response()
    }
}

/// Converts a [`LocusError`] directly into a Tonic gRPC [`Status`].
pub fn locus_error_to_status(err: LocusError) -> Status {
    let api_err = ApiError::from(err);
    api_error_to_status(api_err)
}

/// Converts an [`ApiError`] into a Tonic gRPC [`Status`].
pub fn api_error_to_status(err: ApiError) -> Status {
    match err.status {
        StatusCode::BAD_REQUEST => Status::invalid_argument(err.message),
        StatusCode::NOT_FOUND => Status::not_found(err.message),
        StatusCode::CONFLICT => Status::already_exists(err.message),
        _ => Status::internal(err.message),
    }
}
