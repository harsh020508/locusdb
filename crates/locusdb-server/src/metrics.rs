//! Lock-free atomic metrics state and Prometheus text exposition renderer.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use locusdb_core::CollectionStats;

/// Atomic request and latency counters shared across HTTP and gRPC handlers.
#[derive(Debug, Default)]
pub struct MetricsState {
    requests_total: AtomicU64,
    search_requests_total: AtomicU64,
    upsert_requests_total: AtomicU64,
    errors_total: AtomicU64,
    search_latency_us_total: AtomicU64,
    search_latency_count: AtomicU64,
}

impl MetricsState {
    /// Creates a zero-initialized [`MetricsState`].
    pub fn new() -> Self {
        Self::default()
    }

    pub fn inc_requests(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_search_requests(&self) {
        self.search_requests_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_upsert_requests(&self) {
        self.upsert_requests_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_errors(&self) {
        self.errors_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_search_latency(&self, elapsed: Duration) {
        let micros = elapsed.as_micros().min(u64::MAX as u128) as u64;
        self.search_latency_us_total
            .fetch_add(micros, Ordering::Relaxed);
        self.search_latency_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn requests_total(&self) -> u64 {
        self.requests_total.load(Ordering::Relaxed)
    }

    pub fn search_requests_total(&self) -> u64 {
        self.search_requests_total.load(Ordering::Relaxed)
    }

    pub fn upsert_requests_total(&self) -> u64 {
        self.upsert_requests_total.load(Ordering::Relaxed)
    }

    pub fn errors_total(&self) -> u64 {
        self.errors_total.load(Ordering::Relaxed)
    }

    pub fn search_latency_ms_avg(&self) -> f64 {
        let count = self.search_latency_count.load(Ordering::Relaxed);
        if count == 0 {
            0.0
        } else {
            let total_us = self.search_latency_us_total.load(Ordering::Relaxed);
            (total_us as f64) / (count as f64) / 1000.0
        }
    }

    /// Renders counters and per-collection gauges in Prometheus text format 0.0.4.
    pub fn render_prometheus(&self, collections: &[CollectionStats]) -> String {
        let mut out = String::with_capacity(512 + collections.len() * 128);

        let _ = writeln!(
            out,
            "# HELP locusdb_requests_total Total number of HTTP and gRPC requests handled."
        );
        let _ = writeln!(out, "# TYPE locusdb_requests_total counter");
        let _ = writeln!(out, "locusdb_requests_total {}", self.requests_total());

        let _ = writeln!(
            out,
            "# HELP locusdb_search_requests_total Total number of search requests handled."
        );
        let _ = writeln!(out, "# TYPE locusdb_search_requests_total counter");
        let _ = writeln!(
            out,
            "locusdb_search_requests_total {}",
            self.search_requests_total()
        );

        let _ = writeln!(
            out,
            "# HELP locusdb_upsert_requests_total Total number of batch upsert requests handled."
        );
        let _ = writeln!(out, "# TYPE locusdb_upsert_requests_total counter");
        let _ = writeln!(
            out,
            "locusdb_upsert_requests_total {}",
            self.upsert_requests_total()
        );

        let _ = writeln!(
            out,
            "# HELP locusdb_errors_total Total number of failed requests."
        );
        let _ = writeln!(out, "# TYPE locusdb_errors_total counter");
        let _ = writeln!(out, "locusdb_errors_total {}", self.errors_total());

        let _ = writeln!(
            out,
            "# HELP locusdb_search_latency_ms_avg Average search execution latency in milliseconds."
        );
        let _ = writeln!(out, "# TYPE locusdb_search_latency_ms_avg gauge");
        let _ = writeln!(
            out,
            "locusdb_search_latency_ms_avg {:.6}",
            self.search_latency_ms_avg()
        );

        let _ = writeln!(
            out,
            "# HELP locusdb_collection_live_points Number of active points in each collection."
        );
        let _ = writeln!(out, "# TYPE locusdb_collection_live_points gauge");
        for stats in collections {
            let label = escape_label_value(&stats.name);
            let _ = writeln!(
                out,
                "locusdb_collection_live_points{{collection=\"{label}\"}} {}",
                stats.live_count
            );
        }

        let _ = writeln!(
            out,
            "# HELP locusdb_collection_deleted_points Number of tombstoned points awaiting compaction."
        );
        let _ = writeln!(out, "# TYPE locusdb_collection_deleted_points gauge");
        for stats in collections {
            let label = escape_label_value(&stats.name);
            let _ = writeln!(
                out,
                "locusdb_collection_deleted_points{{collection=\"{label}\"}} {}",
                stats.deleted_count
            );
        }

        out
    }
}

fn escape_label_value(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}
