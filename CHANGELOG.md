# Changelog

All notable changes to LocusDB are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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

[0.1.0]: https://github.com/harsh020508/locusdb/releases/tag/v0.1.0
