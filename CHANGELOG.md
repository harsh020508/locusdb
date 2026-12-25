# Changelog

This project records notable changes in this file.

## [Unreleased]

## [0.3.0] - 2026-06-10

### Added
- 3-regime filtered search planner in `crates/locusdb-core/src/filter/planner.rs`: exact SIMD bitmap scan below 5% selectivity, ACORN-1 from 5% to 35%, and oversampled HNSW post-filter at 35% or above.
- Planner tests for regime selection and 50% selectivity (`test_planner_50_percent_selectivity_uses_oversampled_hnsw`, `test_planner_picks_oversampled_hnsw_for_50_percent`).
- Embedded Web Studio at `/studio`, served by `crates/locusdb-server/src/http.rs` from `crates/locusdb-server/static/studio.html`.
- HTTP endpoints used by Studio: `GET /v1/collections/:name/sample` and `POST /v1/collections/:name/explain`.
- `bench_baselines.json` artifact for the 10k × 768d FAISS baseline run.

### Changed
- Filtered search at 50% selectivity on 10k × 768d improved from Recall@10 `0.2790` (v0.2.0 tuned ACORN-1) to `0.5890` (v0.3.0 oversampled HNSW post-filter).
- `explain_search` and `PlanExplanation` report the selected plan, selectivity, and cost estimate.
- README, benchmarks, launch post, and interview guide updated to match v0.3.0 measured results.

### Fixed
- Removed an unreachable `HnswPostFilter` planner branch.
- Fixed a Rust 2024 `ref` binding warning in the planner.

## [0.2.0] - 2026-06-10

### Added
- `locusdb-cluster`: consistent-hash sharding, scatter-gather coordinator, LSN-ordered WAL replication, and replica failover.
- SQL engine in `locusdb-core/src/sql/` with `SHOW COLLECTIONS`, `CREATE COLLECTION`, `DROP COLLECTION`, `DELETE`, and `SELECT`.
- `POST /v1/sql` and Python `db.sql(...)`.
- `locusdb-server` now serves HTTP and gRPC in one binary.
- FAISS baseline script `scripts/bench_baselines.py` and 768d benchmark artifact.

### Changed
- ACORN-1 tuning for high-selectivity filtered search.
- Documentation updated for cluster, SQL, and measured benchmark results.

## [0.1.0] - 2025-06-06

### Added
- Initial release of the `locusdb-core` engine.
- HNSW ANN index, ACORN-1 filtered search, and exact bitmap scan for low-selectivity filters.
- FP32, SQ8, and binary quantization modes.
- WAL with CRC32 frames and snapshot/manifest persistence.
- BM25 index and hybrid RRF/linear fusion.
- `locusdb-server` HTTP and gRPC APIs.
- `locusdb-py` Python bindings.
- Benchmark harness and documentation.
