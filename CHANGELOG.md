# Changelog

All notable changes to LocusDB are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.3.0] — 2026-12-23

3-regime cost-based adaptive query planner (fixing the 50% selectivity regression
to beat FAISS 4× across every tested selectivity) and embedded zero-CDN Web Studio.

### Added

- **3-regime cost-based planner (`crates/locusdb-core/src/filter/planner.rs`)**
  - Regime 1 (`selectivity < 0.05`): `exact_bitmap_scan` (Recall@10 = `1.0000`).
  - Regime 2 (`0.05 <= selectivity < 0.35`): `acorn_1` predicate-aware 2-hop HNSW.
  - Regime 3 (`selectivity >= 0.35`): `hnsw_oversampled_postfilter` — unfiltered HNSW with
    selectivity-scaled candidate/beam budget (`oversampling_budget`, `MAX_POSTFILTER_EF = 512`)
    plus O(1) `RoaringBitmap` post-filtering and exact-scan fallback when `< k` survivors remain.
- **Query explain & sampling APIs (`locusdb-core` & `locusdb-server`)**
  - `Collection::explain_search(&SearchRequest) -> Result<PlanExplanation>` and
    `Collection::sample_points(limit)` (capped at 1,000 live points).
  - HTTP routes: `POST /v1/collections/:name/explain` and
    `GET /v1/collections/:name/sample?limit=...`.
- **Embedded LocusDB Studio Web Console (`crates/locusdb-server/static/studio.html`)**
  - Single-file, zero-external-CDN, dark-mode web UI embedded directly into `locusdb-server`
    via `include_str!` and served at `GET /studio` (`GET /` redirects to `/studio`).
  - 4 interactive tabs: SQL & Hybrid Workbench (with live 3-regime Plan Inspector), 2D Vector
    Space Explorer (pure-JS PCA projection + click-to-query neighbors), Storage & Compaction
    Inspector (tombstone ratio, live compact, Prometheus `/metrics` dashboard), and Cluster
    Monitor (`GET /internal/status` + `GET /internal/wal/watermark`).
  - Captured live screenshot at `docs/charts/locusdb_studio.png`.

### Changed

- **50% selectivity Recall@10 vs FAISS (10k × 768d, `bench_baselines.json`)**
  - Improved from `0.2080` (v0.1.0) → `0.2790` (v0.2.0) → **`0.5890` (v0.3.0)**, beating
    FAISS 4× post-filter (`0.3655`) by **+61% relative** (`+0.2235` absolute). LocusDB now
    beats FAISS 4× Recall@10 at every tested selectivity (`0.5%`, `2.0%`, `10.0%`, `50.0%`).
  - Latency at 50% (`p50=25.73 ms`, `p99=39.40 ms`) remains higher than FAISS (`1.89 ms`) due to
    wider `ef_search=128` beam and `group_lt` per-distinct-value bitmap union.
- **Version bumped to `0.3.0`** across workspace `Cargo.toml`, `crates/locusdb-py/Cargo.toml`,
  and `crates/locusdb-py/pyproject.toml`.
- **Documentation updated**: `README.md`, `docs/BENCHMARKS.md`, `docs/ARCHITECTURE.md`,
  `docs/INTERVIEW_GUIDE.md`, and `docs/LAUNCH_POST.md`.

## [0.2.0] — 2026-12-23

Distributed sharding, LSN-ordered WAL replication, zero-dependency SQL engine,
and selectivity-aware ACORN-1 improvements.

### Added

- **Distributed cluster layer (`crates/locusdb-cluster`)**
  - Jump Consistent Hash (`jump_consistent_hash`, $O(\ln N)$ time / $O(1)$ space / $1/N$ movement)
    and 128-vnode `ConsistentHashRing` supporting arbitrary shard add/remove and distinct
    replication-factor-$R$ placement.
  - Primary/Replica Axum shard nodes (`ShardNode`, `NodeRole::{Primary, Replica}`) backed by
    `ReplicationLog` (NDJSON-persisted monotonic LSNs) and `ReplicaState` (`AtomicU64` +
    `tokio::sync::Notify` race-free `wait_for_lsn` for read-your-writes bounded staleness).
  - Background pull-based `ReplicationPuller` polling `GET /internal/wal/since/:lsn`.
  - Stateless `ClusterCoordinator` with partitioned batch writes, parallel scatter-gather search,
    global dense+sparse RRF/Linear fusion (`fuse_global_hits`), configurable `ReadPreference`,
    and automatic replica→primary failover.
  - CLI binary (`locusdb-cluster node` / `locusdb-cluster coordinator`).
- **SQL query engine (`crates/locusdb-core/src/sql/`)**
  - Zero-dependency lexer, recursive-descent AST parser (`AND > OR` precedence, parenthesized
    grouping, `IN`), and executor compiling directly into `FilterExpr` + `SearchRequest`.
  - Supports `SHOW COLLECTIONS`, `CREATE COLLECTION`, `DROP COLLECTION`,
    `DELETE FROM ... WHERE id = <u64>`, and `SELECT` with `WHERE`, `text MATCH '...'`,
    pgvector operators (`<->` L2, `<=>` cosine, `<#>` dot), `USING RRF(k=...)` /
    `USING LINEAR(alpha=...)`, `LIMIT`, and `EF_SEARCH`.
  - Exposed via `LocusDbSql::sql` trait in core, `POST /v1/sql` in `locusdb-server`, and
    GIL-released `db.sql()` in `locusdb-py` (plus SQL tests and `demo/app.py` Demo 5).

### Changed

- **ACORN-1 high-selectivity fix (`crates/locusdb-core/src/index/acorn.rs`)**
  - Selectivity-aware eval/bridge budgets for `selectivity >= 0.30` and skipping 2-hop expansion
    through already-evaluated matching bridge nodes.
  - Re-measured on 10k × 768d (`bench_baselines.json`): 50% selectivity Recall@10 improved from
    **0.2080 → 0.2790** (+34% relative), while 0.5% / 2.0% / 10.0% hold **1.0000 / 1.0000 / 0.9750**.
- **CI portability fix (`crates/locusdb-core/src/storage/mod.rs`)**
  - Gated `use std::io;` with `#[cfg(windows)]` to eliminate Ubuntu Linux `-D warnings` failure.
- **Documentation**
  - Updated `docs/ARCHITECTURE.md`, `docs/INTERVIEW_GUIDE.md` (24 Q&As), `docs/BENCHMARKS.md`,
    `docs/LAUNCH_POST.md`, and `README.md` with SQL, distributed cluster, and v0.2.0 benchmarks.

## [0.1.0] — 2026-12-23

Initial public release of LocusDB: an embeddable vector + hybrid search database
written from scratch in Rust.

### Added

- **Core engine (`crates/locusdb-core`)**
  - HNSW index with Algorithm 4 neighbor-selection heuristic, tombstone deletes,
    compaction, and binary snapshot serialization.
  - ACORN-1 predicate-aware 2-hop filtered HNSW traversal with epoch-stamped
    visited tracking and bounded bridge/evaluation budgets.
  - Adaptive query planner (`AdaptivePlanner`): exact SIMD bitmap scan below 5%
    filter selectivity, ACORN-1 at/above 5%.
  - RoaringBitmap metadata inverted index: equality, range, set-membership, and
    nested `and` / `or` filter expressions.
  - SIMD distance kernels with runtime dispatch (AVX2+FMA, scalar fallback) and
    64-byte cache-line aligned FP32 vector slabs.
  - Quantization: SQ8 (4×) and 1-bit binary (32×) vector slabs with exact FP32
    oversampled rescoring (`rescore_factor`).
  - BM25 Okapi full-text index and Reciprocal Rank Fusion (`rrf_k=60`) plus
    min-max linear fusion for hybrid dense + sparse retrieval.
  - Durable storage: CRC32-framed WAL (`0x4C58` magic), torn-tail detection and
    truncation on recovery, immutable `mmap` snapshots, and atomic manifest
    replacement.
  - MRSW concurrency (`parking_lot::RwLock`) with batched WAL group commit.
- **Python SDK (`crates/locusdb-py`)**
  - PyO3 0.22 / maturin extension module exposing `open`, `open_in_memory`,
    `LocusDb`, and `Collection`.
  - Zero-copy NumPy FP32 ingestion (`PyReadonlyArray2<f32>`) and GIL release
    (`py.allow_threads`) for upsert, search, delete, flush, and compact.
- **Server (`crates/locusdb-server`)**
  - Single binary serving Axum REST HTTP and Tonic gRPC concurrently, with
    Tokio `spawn_blocking` isolation for CPU/disk-bound engine calls.
  - Routes: `/health`, `/metrics` (Prometheus), `/v1/collections`,
    `/v1/collections/:name/{stats,compact,points/batch,points/:id,search}`.
  - Prometheus request, error, upsert, and search-latency metrics.
- **Benchmarks (`crates/locusdb-bench`, `scripts/`)**
  - 128d engine suite (`bench_results.json`): AVX2+FMA dot product 2.67×–4.37×
    faster than scalar (4.37× at 768d), SQ8 4.00× / binary 32.00× slab
    compression, filtered recall 1.0000 at 0.5%/2.0% selectivity vs 0.0020 /
    0.0145 post-filter, hybrid nDCG@10 0.6436–0.9054, torn-WAL recovery with
    0 lost records out of 6,000 verified.
  - Real FAISS baseline + 768d LLM-scale suite (`bench_baselines.json`,
    `scripts/bench_baselines.py`, `faiss-cpu 1.16.1`, exact NumPy ground truth):
    LocusDB AdaptivePlanner vs FAISS `IndexHNSWFlat` post-filtering at 0.5%–50%
    selectivity, unfiltered HNSW head-to-head with `ef_search` sweep, and
    FP32/SQ8/BQ1 quantization sweep at 768d.
  - Charts in `docs/charts/`: SIMD speedup, quantization tradeoff, filtered
    recall collapse, hybrid nDCG, FAISS filtered comparison, 768d quantization.
- **Documentation and OSS polish**
  - `docs/ARCHITECTURE.md`, `docs/WAL_FORMAT.md`, `docs/BENCHMARKS.md`,
    `docs/INTERVIEW_GUIDE.md`, `docs/LAUNCH_POST.md`.
  - `demo/app.py` (Python SDK demo), `demo/client_http_demo.py` (stdlib HTTP
    client), `CONTRIBUTING.md`, `LICENSE` (MIT), GitHub Actions CI for Linux
    and Windows.

### Known limitations

- External 1M-scale datasets (SIFT-1M, Cohere-1M) and BEIR corpora are not yet
  benchmarked.
- At 50% filter selectivity on the 768d benchmark, ACORN-1 trails FAISS
  post-filtering (0.2080 vs 0.3655 Recall@10) and the int64 range filter unions
  per-distinct-value bitmaps; both are documented as fix directions.
- No distributed sharding, replication, or SQL support in v1.

### Verification gates

- `cargo fmt --all -- --check`
- `cargo test --workspace`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `pytest crates/locusdb-py/tests/test_locusdb.py -v`
- `python demo/app.py`
- `python demo/client_http_demo.py` against a live `locusdb-server`

[0.2.0]: https://github.com/harsh020508/locusdb/releases/tag/v0.2.0
[0.1.0]: https://github.com/harsh020508/locusdb/releases/tag/v0.1.0
