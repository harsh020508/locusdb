# LocusDB — Final Product Requirements & Multi-Agent Architecture PRD

> **Version:** 1.0 (Locked for WP-0)  
> **Status:** Foundation / Contracts Locked  
> **Stack:** Rust (from scratch — no external HNSW/ANN/BM25 crates) · PyO3 zero-copy Python bindings · Axum/Tonic server

---

## 1. Mission & Problem Statement

Modern vector databases struggle in production due to two compounding engineering bottlenecks:

1. **Low-Selectivity Filtered Search Collapse**  
   Standard pre-filtering runs an expensive post-intersection on an unfiltered graph, collapsing recall or degrading into unbounded traversal when predicates match 0.5%–30% of the corpus. Post-filtering drops recall to near zero on selective queries.
   - **LocusDB Solution:** **ACORN-1 / in-graph 2-hop predicate-aware HNSW traversal** coupled with a **RoaringBitmap adaptive query planner**. When predicate selectivity drops below **5%** (configurable via `CollectionConfig::filter_exact_threshold`), the planner switches directly to exact SIMD-accelerated bitmap scanning. When selectivity is **>= 5%**, it executes predicate-aware HNSW with 2-hop neighbor expansion through filtered-out nodes so graph connectivity stays intact.

2. **HNSW Memory Footprint & p99 Latency Cliff**  
   Keeping full FP32 vectors resident in RAM for millions of embeddings drives 4×–32× higher memory costs and L2/L3 cache thrashing during graph hops, producing severe p99 tail latency spikes.
   - **LocusDB Solution:** **Hand-written AVX2/NEON SIMD distance kernels** paired with **SQ8 scalar quantization (4× compression)** and **1-bit Binary Quantization (32× compression)** for fast in-memory graph traversal, followed by **`mmap`-backed FP32 oversampled rescoring** (`rescore_factor`, default `4×`) to recover high Recall@10.

---

## 2. Core Principles & Constraints

- **From-scratch core:** Zero external HNSW, ANN, vector quantization, or BM25 crates in `locusdb-core`.
- **Allowed foundational crates:** `parking_lot`, `rayon`, `memmap2`, `crc32fast`, `roaring`, `serde`, `serde_json`, `bincode`, `thiserror`, `rand`, `rand_chacha`, `criterion`, `proptest`, `tempfile`.
- **Windows + PyO3 hygiene:** `crates/locusdb-py` is listed in workspace `exclude` so `cargo check --workspace` and `cargo test --workspace` never require a Python linker on developer machines or CI without `maturin`.
- **Strict contract locking:** All cross-work-package types, errors, and traits live in `crates/locusdb-core/src/{error,types,traits}.rs` and remain frozen after WP-0.

---

## 3. Repository Layout

```text
locusdb/
├── Cargo.toml                  # Workspace root (excludes locusdb-py)
├── locusdb_final_prd.md          # This document
├── crates/
│   ├── locusdb-core/             # Core DB library (from scratch)
│   │   └── src/
│   │       ├── lib.rs          # Public exports & prelude
│   │       ├── error.rs        # LocusError & Result<T> (LOCKED)
│   │       ├── types.rs        # IDs, metrics, config, filters, search, WAL types (LOCKED)
│   │       ├── traits.rs       # Subsystem trait contracts (LOCKED)
│   │       ├── simd/mod.rs     # WP-1: AVX2/NEON/scalar kernels + SQ8/Binary quantizers
│   │       ├── storage/mod.rs  # WP-2: CRC32 WAL, mmap FP32 vectors, snapshots
│   │       ├── index/mod.rs    # WP-3: HNSW (Alg 4 pruning, tombstones) + ACORN-1
│   │       ├── text/mod.rs     # WP-4: BM25 inverted index + RRF/linear fusion
│   │       ├── filter/mod.rs   # WP-4: RoaringBitmap metadata index & FilterExpr eval
│   │       └── collection.rs   # WP-5: Collection orchestrator, planner, compaction
│   ├── locusdb-server/           # WP-6a: Axum REST + Tonic gRPC server
│   ├── locusdb-py/               # WP-6b: PyO3 zero-copy Python SDK (maturin)
│   └── locusdb-bench/            # WP-7: Criterion & end-to-end recall/latency harness
```

---

## 4. Subsystem Specifications

### 4.1 Data Model & Distance Metrics (`types.rs`, `traits.rs`)
- **IDs & Log Sequence Numbers:**
  - `InternalId = u32` (dense slab/storage slot index, supports >4B points)
  - `ExternalId = u64` (caller-facing stable identifier)
  - `Lsn = u64` (monotonically increasing WAL sequence number)
- **Metrics (`Metric`):** All `DistanceKernel::distance` implementations return a **lower-is-better** distance value for uniform HNSW ordering:
  - `Cosine`: `1.0 - cos(a, b)` (score = `1.0 - dist`)
  - `Dot`: `-dot(a, b)` (score = `-dist`)
  - `L2`: squared Euclidean `sum((a_i - b_i)^2)` (score = `-dist`)
- **Quantization Modes (`QuantizationMode`):**
  - `Fp32`: full 32-bit floats (`1×`)
  - `Sq8`: per-dimension affine `u8` scalar quantization (`4×` compression)
  - `Binary`: 1-bit sign quantization packed into `u64` words with Hamming POPCNT (`32×` compression)
- **Metadata (`Metadata`):** `BTreeMap<String, MetadataValue>` supporting `String`, `Int64`, `Float64`, `Bool`, and `Tags(Vec<String>)`.
- **Filters (`FilterExpr`):** Composable boolean AST supporting `Eq`, `Ne`, `Gt`, `Gte`, `Lt`, `Lte`, `In`, `And`, `Or`.

### 4.2 SIMD Kernels & Quantization (`WP-1` — `simd/`)
- Runtime feature dispatch (`is_x86_feature_detected!("avx2")` + `fma` on x86_64; NEON on aarch64; portable scalar fallback).
- Unrolled 8-lane/16-lane loops for `dot`, `l2_squared`, and `cosine_distance`.
- SQ8 encoder/decoder and asymmetric/symmetric distance computation.
- 1-bit Binary pack/unpack and hardware POPCNT Hamming distance.
- Target: **>= 4× speedup** over naive scalar baseline on 768-dim and 1536-dim vectors.

### 4.3 Durability, Storage & Compaction (`WP-2` — `storage/`)
- **CRC32-framed Write-Ahead Log (WAL):**
  ```text
  [magic: 2B (0x4C58 "LX")][crc32: 4B][len: 4B][op: 1B][lsn: 8B][payload: len B]
  ```
  - Header length: `WAL_HEADER_LEN = 19` bytes (little-endian).
  - Operations (`WalOp`): `Insert = 1`, `Delete = 2`, `Checkpoint = 3`.
  - Torn-tail recovery: replay validates `magic`, `len` bounds, and `crc32` (over `op || lsn || payload` or full record body as defined by `storage`), halting cleanly at the last valid frame without losing committed entries.
  - Configurable `fsync` policy (`wal_sync_on_write`).
- **Zero-Copy `mmap` Vector Storage & Snapshots:**
  - Append-only FP32 slab mapped via `memmap2::Mmap` / `MmapMut` with page-aligned headers so quantized rescoring reads directly from OS page cache without heap duplication.
  - Atomic snapshot write (write temp file -> `fsync` -> rename) plus WAL truncation before checkpoint `Lsn`.
- **Background Compaction:**
  - Reclaims tombstone-deleted slots when delete ratio crosses threshold, compacts FP32 + quantized stores, rebuilds HNSW graph cleanly, and checkpoints WAL.

### 4.4 HNSW + ACORN-1 Filtered Search (`WP-3` — `index/`)
- Multi-layer navigable small-world graph parameterized by `HnswConfig { m, ef_construction, ef_search }`.
- **Algorithm 4 Heuristic Neighbor Selection:** Maintains long-range angular diversity during graph construction instead of naive closest-k pruning.
- **Tombstone Bitset:** O(1) logical deletion via `RoaringBitmap` (or dense bitset) without breaking graph links until compaction.
- **ACORN-1 Predicate-Aware Traversal:**
  - For filtered queries above the exact-scan selectivity threshold, expands both direct neighbors and **2-hop neighbors** through nodes that fail the filter predicate so traversal bridges disconnected predicate islands.
  - Results only emit nodes present in the allowed `RoaringBitmap` and not marked as tombstones.

### 4.5 BM25 Text Index, RoaringBitmap Filters & Hybrid Fusion (`WP-4` — `text/`, `filter/`)
- **BM25 Inverted Index (`text/`):**
  - Tokenization (lowercase, ASCII alphanumeric splitting, lightweight stopword handling).
  - Okapi BM25 scoring (`k1 = 1.2`, `b = 0.75`) with optional `RoaringBitmap` pre-filter mask.
- **Metadata Inverted Index (`filter/`):**
  - Exact term maps (`String`, `Int64`, `Bool`, `Tags`) backed by `RoaringBitmap`.
  - Ordered range index (`BTreeMap`) for numeric `Gt`, `Gte`, `Lt`, `Lte` predicates.
  - Recursive boolean set algebra (`And` = intersection, `Or` = union, `Ne` = universe difference).
- **Hybrid Fusion (`FusionStrategy`):**
  - `Rrf { k }` (default `k = 60`): `sum(1 / (k + rank_i))` across dense and sparse rankings.
  - `Linear { alpha }`: `alpha * norm_dense + (1 - alpha) * norm_sparse` with min-max normalization.

### 4.6 Collection Orchestrator & Concurrency (`WP-5` — `collection.rs`)
- **MRSW Concurrency:** `parking_lot::RwLock` guards collection state for high read throughput and low-latency writer exclusion.
- **CPU Pool:** `rayon` parallelizes batch inserts, exact bitmap scans, rescoring, and graph rebuilds.
- **Adaptive Query Planner:**
  1. Evaluate `FilterExpr` -> `allowed: RoaringBitmap`.
  2. Compute `selectivity = allowed.len() / live_count`.
  3. If `selectivity < filter_exact_threshold` (default `0.05`) -> **exact SIMD scan** over `allowed`.
  4. Else -> **in-graph ACORN-1 filtered HNSW** with `top_k * rescore_factor` candidates rescored against `mmap` FP32 vectors.
  5. If both `vector` and `text` are supplied -> run BM25 on `allowed` and merge via `FusionStrategy`.
- **Observability:** `CollectionStats` reports live/deleted counts, WAL LSN, FP32 vs quantized byte footprints, index memory, and `memory_savings_ratio`.

### 4.7 Server & Python Bindings (`WP-6a`, `WP-6b`)
- **WP-6a (`crates/locusdb-server`):** Axum REST JSON API + Tonic gRPC service exposing collection lifecycle, upsert/batch upsert, delete, hybrid/filtered search, checkpoint/compact, and health/metrics endpoints.
- **WP-6b (`crates/locusdb-py`):** PyO3 module built with `maturin` supporting zero-copy NumPy `float32` array ingestion and batch search views.

### 4.8 Benchmarking & Proof-of-Work (`WP-7` — `locusdb-bench`)
- Synthetic + real-world embedding workloads (10k, 100k, 1M scale).
- Recall@10 vs brute-force exact search across unfiltered and low-selectivity (1%, 5%, 10%, 25%) filters.
- QPS, p50/p95/p99 latency, SIMD vs scalar microbenchmarks, FP32 vs SQ8 vs Binary memory ratio.

---

## 5. Worker-Agnostic Dependency DAG

```mermaid
flowchart TD
    WP0["WP-0: Foundation, PRD & Locked Contracts"]
    WP1["WP-1: SIMD Kernels & SQ8/Binary Quantization"]
    WP2["WP-2: CRC32 WAL & mmap Storage/Snapshots"]
    WP4["WP-4: BM25 Text Index & RoaringBitmap Filters"]
    WP3["WP-3: HNSW (Alg 4) + ACORN-1 Filtered Search"]
    WP5["WP-5: Collection Orchestrator, Planner & Compaction"]
    WP6A["WP-6a: Axum REST + Tonic gRPC Server"]
    WP6B["WP-6b: PyO3 Zero-Copy Python SDK"]
    WP7["WP-7: Benchmarks & Proof-of-Work"]

    WP0 --> WP1
    WP0 --> WP2
    WP0 --> WP4
    WP1 --> WP3
    WP2 --> WP3
    WP1 --> WP5
    WP2 --> WP5
    WP3 --> WP5
    WP4 --> WP5
    WP5 --> WP6A
    WP5 --> WP6B
    WP6A --> WP7
    WP6B --> WP7
```

---

## 6. Verification Gates

| Gate | Requirement | Command / Evidence |
| :--- | :--- | :--- |
| Build Hygiene | Zero errors & zero warnings across workspace | `cargo check --workspace` |
| Correctness | Unit & property tests pass | `cargo test --workspace` |
| Static Analysis | Zero Clippy warnings | `cargo clippy --workspace --all-targets -- -D warnings` |
| Crash Safety | `SIGKILL` / truncated-tail WAL recovery preserves all committed writes | Integration crash-recovery test in `locusdb-core` |
| Search Quality | Recall@10 >= **95%** on 10k+ vector test set (unfiltered & filtered) | Automated recall test / `locusdb-bench` |
| SIMD Speedup | AVX2/NEON kernel >= **4×** faster than scalar baseline | Criterion microbenchmark in `locusdb-bench` |
| Memory Savings | SQ8 ~**4×**, Binary ~**32×** smaller than FP32 active traversal store | Reported in `CollectionStats` & benchmark output |
