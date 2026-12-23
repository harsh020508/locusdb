# LocusDB Interview Defense Guide

Every claim, file path, symbol name, formula, and benchmark number in this guide is grounded
directly in the current source tree and measured JSON artifacts:
[`bench_results.json`](../bench_results.json) (128d engine suite) and
[`bench_baselines.json`](../bench_baselines.json) (768d LLM-scale & `faiss-cpu 1.16.1` baseline).
Aspirational design ideas that are not yet implemented in code are explicitly called out as
future work.

---

## 1. Elevator Pitches

### 30-Second Recruiter Pitch

> I built **LocusDB**, a concurrent, distributed vector and hybrid search database written from
> scratch in Rust, with a PyO3 Python SDK, an Axum HTTP + Tonic gRPC server, a hand-written
> pgvector-style SQL engine, and a sharded cluster layer. It solves two core production
> bottlenecks: **filtered ANN recall collapse**—holding **1.0000 Recall@10** at 0.5%–2%
> selectivity and **0.9750** at 10% on 10k × 768d vectors where FAISS 4× post-filtering
> collapses to **0.0225–0.3005**—and **memory/latency efficiency**, with AVX2+FMA SIMD kernels
> (**4.37× faster** than scalar at 768d) and SQ8/1-bit quantization slabs (**4× and 32×**
> compression), backed by a CRC32-framed WAL, consistent-hash sharding, and LSN-ordered
> primary-replica streaming.

### 3-Minute Hiring Manager Deep-Dive Script

1. **Problem & Framing (25s):** Most vector databases look great on unfiltered ANN benchmarks,
   then break on two real workloads: **metadata-filtered search** (where naive post-filtering
   drops recall exponentially with selectivity) and **memory-bound recall at predictable tail
   latency**. I built LocusDB from scratch in Rust to tackle both directly, with zero external
   ANN dependencies.
2. **Core Engine — Storage & SIMD (40s):** Vectors live in a contiguous, 64-byte cache-line
   aligned FP32 slab (`AlignedVectorSlab`) with `row_stride = round_up(dim * 4, 64)`. Distance
   kernels use runtime CPU dispatch (`SimdDistanceKernel` in `simd/dispatch.rs`) over 4×-unrolled
   AVX2+FMA (`dot_avx2`, `l2_squared_avx2`), 2×-unrolled cosine (`cosine_distance_avx2` to avoid
   YMM spills), NEON, and scalar fallbacks. On AMD Ryzen 5 7235HS, `dot_f32` hits **4.37×**
   speedup at 768d (`0.1056 µs` vs `0.4615 µs`).
3. **Filtered ANN — Adaptive Planner + ACORN-1 (45s):** Every metadata predicate evaluates to a
   `RoaringBitmap` (`RoaringMetadataIndex`). `AdaptivePlanner` computes exact selectivity
   `s = |F| / N`. Below **5%** (or `|F| <= max(4 * top_k, 256)`), it skips the graph entirely
   and runs `BruteForceIndex::scan_bitmap` with SIMD kernels for guaranteed **1.0000 Recall@10**
   (`0.006 ms` p99 at 0.5% on 128d; `0.395 ms` p99 / `3,631 QPS` on 768d). Above 5%, it runs
   ACORN-1 predicate-aware 2-hop traversal (`search_layer0_acorn`) with epoch-stamped
   `VisitedPool` trackers (`O(1)` reset). Against FAISS `IndexHNSWFlat` 4× post-filtering on
   10k × 768d, Recall@10 jumps from **0.0225 → 1.0000** (0.5%), **0.0775 → 1.0000** (2%), and
   **0.3005 → 0.9750** (10%).
4. **Quantization, Hybrid, Durability & Concurrency (45s):** Quantization slabs offer SQ8 (4×)
   and 1-bit sign binary codes (32×) with exact FP32 oversampled rescoring. At 768d, BQ1 drops
   the quantized slab from `29.30 MB` to `0.92 MB`, and `rescore_factor=32` reaches **0.8830
   Recall@10**—matching the equal-beam FP32 `ef=320` control. Hybrid search combines dense ANN
   and Okapi BM25 (`k1=1.2, b=0.75`) over the same filter bitmap using Reciprocal Rank Fusion
   (`k=60`). Durability uses a CRC32-framed WAL (`WAL_MAGIC = 0x4C58`) with torn-tail
   truncation and atomic snapshot manifest swaps (including a Windows rollback-safe `.bak`
   swap). Concurrency uses `parking_lot::RwLock` MRSW with 256-record batch chunking + `rayon`
   pre-normalization, Tokio `spawn_blocking` isolation in the server, and PyO3 `py.allow_threads()`
   GIL release in Python. In `v0.2.0`, I added a zero-dependency pgvector-style SQL engine
   (`locusdb-core/src/sql/`, `POST /v1/sql`, `db.sql()`) and a distributed cluster crate
   (`locusdb-cluster/`) with Jump Consistent Hash + 128-vnode Hash Ring sharding, LSN-ordered
   WAL streaming replication (`wait_for_lsn`), global scatter-gather hybrid fusion, and failover.
   In `v0.3.0`, I upgraded to a 3-regime cost-based planner and embedded a zero-CDN dark-mode Web
   Studio at `/studio`.
5. **Honest Trade-Offs & Next Steps (25s):** I also benchmarked against FAISS honestly and
   documented where LocusDB trails: FAISS is faster on raw unfiltered HNSW (`1,708` vs `788 QPS`,
   build `3.4 s` vs `41.5 s` on 10k × 768d), and at **50%** selectivity on 768d with a `group_lt`
   range filter, v0.3.0's 3-regime planner (`hnsw_oversampled_postfilter`) lifted Recall@10 from
   `0.2080 (v0.1.0) → 0.2790 (v0.2.0) → 0.5890 (v0.3.0)`, beating FAISS 4× (`0.3655`) by +61%
   relative (while p99 remains `39.4 ms` vs `1.89 ms` due to `ef=128` + per-value bitmap union).
   Next steps are prefix/interval range bitmaps, true quantized HNSW traversal (today `Collection`
   keeps quantized slabs for stats while traversing `fp32_slab`), and Raft metadata consensus.

---

## 2. Exact Codebase Map (For Live Screen-Share Interviews)

| System Topic | File Path | Key Symbol(s) / Function(s) |
| --- | --- | --- |
| Core types & constants | [`crates/locusdb-core/src/types.rs`](../crates/locusdb-core/src/types.rs) | `WAL_MAGIC` (`0x4C58`), `WAL_HEADER_LEN` (`19`), `DEFAULT_FILTER_EXACT_THRESHOLD` (`0.05`), `DEFAULT_RESCORE_FACTOR` (`4`), `Metric`, `QuantizationMode`, `HnswConfig` |
| Collection & MRSW orchestration | [`crates/locusdb-core/src/collection.rs`](../crates/locusdb-core/src/collection.rs) | `Collection`, `CollectionInner`, `LocusDb`, `upsert_batch` (`BATCH_CHUNK_SIZE = 256` + `rayon`), `maybe_auto_compact` (`0.20` ratio, `>= 64`), `search_internal`, `search_vector_only`, `search_hybrid`, `compact_with_snapshot`, `open_at` |
| HNSW graph index | [`crates/locusdb-core/src/index/hnsw.rs`](../crates/locusdb-core/src/index/hnsw.rs) | `HnswIndex`, `select_neighbors_heuristic` (Algorithm 4), `connect_neighbor`, `greedy_search_layer`, `search_layer`, `search_naive_postfilter`, `layer0_edges`, `upper_nodes`, `ChaCha8Rng` |
| ACORN-1 filtered traversal | [`crates/locusdb-core/src/index/acorn.rs`](../crates/locusdb-core/src/index/acorn.rs) | `AcornConfig`, `VisitedTracker`, `VisitedPool`, `VisitedGuard`, `search_layer0_acorn` |
| Exact bitmap scan & oracle | [`crates/locusdb-core/src/index/brute_force.rs`](../crates/locusdb-core/src/index/brute_force.rs) | `BruteForceIndex::scan_bitmap`, `BruteForceIndex::search_exact`, `OrderedCandidate`, `cmp_distance` |
| Adaptive query planner | [`crates/locusdb-core/src/filter/planner.rs`](../crates/locusdb-core/src/filter/planner.rs) | `AdaptivePlanner::plan`, `ExecutionPlan::{UnfilteredHnsw, ExactBitmapScan, AcornFilteredHnsw}` |
| RoaringBitmap metadata index | [`crates/locusdb-core/src/filter/bitmap_index.rs`](../crates/locusdb-core/src/filter/bitmap_index.rs) | `RoaringMetadataIndex`, `OrderedF64`, `evaluate_int64_comparison`, `evaluate_float64_comparison`, `MetadataIndex::evaluate` |
| AVX2+FMA SIMD kernels | [`crates/locusdb-core/src/simd/avx2.rs`](../crates/locusdb-core/src/simd/avx2.rs) | `dot_avx2`, `l2_squared_avx2`, `cosine_distance_avx2`, `l2_norm_avx2`, `dot_sq8_u8_avx2`, `l2_squared_sq8_u8_avx2`, `hsum256_ps`, `hsum256_epi32` |
| Runtime SIMD dispatch | [`crates/locusdb-core/src/simd/dispatch.rs`](../crates/locusdb-core/src/simd/dispatch.rs) | `detect_backend` (`OnceLock`), `active_simd_backend`, `SimdDistanceKernel`, `dot_f32`, `cosine_distance_f32`, `hamming_distance_bq`, `normalize_in_place` |
| 64-byte aligned vector slab | [`crates/locusdb-core/src/simd/slab.rs`](../crates/locusdb-core/src/simd/slab.rs) | `CACHE_LINE_BYTES` (`64`), `AlignedBuffer`, `fp32_row_stride_bytes`, `AlignedVectorSlab` |
| Quantization (SQ8 & BQ1) | [`crates/locusdb-core/src/simd/quantizer.rs`](../crates/locusdb-core/src/simd/quantizer.rs) | `Sq8Quantizer`, `distance_sq8_codes`, `Sq8VectorSlab`, `encode_binary`, `decode_binary`, `BinaryVectorSlab` |
| CRC32-framed WAL | [`crates/locusdb-core/src/storage/wal.rs`](../crates/locusdb-core/src/storage/wal.rs) | `WAL_MAGIC_BYTES` (`"LX"`), `FsyncMode::{EveryWrite, GroupCommit}`, `TruncationReason`, `compute_frame_crc32`, `encode_frame`, `scan_reader`, `WriteAheadLog::open_with_min_lsn`, `recover` |
| Immutable `mmap` snapshots | [`crates/locusdb-core/src/storage/snapshot.rs`](../crates/locusdb-core/src/storage/snapshot.rs) | `SNAPSHOT_MAGIC` (`"LXSNAP01"`), `SNAPSHOT_HEADER_LEN` (`128`), `SnapshotHeader`, `SnapshotMetaBlob`, `MANIFEST_FILENAME` (`manifest.json`), `MmapSnapshot` |
| Atomic swap (POSIX + Windows) | [`crates/locusdb-core/src/storage/mod.rs`](../crates/locusdb-core/src/storage/mod.rs) | `atomic_replace_file`, `windows_backup_swap`, `sync_dir`, `SLAB_ALIGNMENT` (`64`) |
| Compaction & crash recovery | [`crates/locusdb-core/src/storage/compact.rs`](../crates/locusdb-core/src/storage/compact.rs) | `recover_state`, `compact_records`, `compact_and_checkpoint`, `compact_from_snapshot` |
| Okapi BM25 text index | [`crates/locusdb-core/src/text/bm25.rs`](../crates/locusdb-core/src/text/bm25.rs) | `Bm25Index` (`k1=1.2, b=0.75`), `avgdl`, `idf`, `term_score`, `TextIndex::search` |
| Hybrid fusion (RRF + Linear) | [`crates/locusdb-core/src/text/fusion.rs`](../crates/locusdb-core/src/text/fusion.rs) | `fuse_results`, `rrf_fusion`, `linear_fusion` |
| Axum HTTP server | [`crates/locusdb-server/src/http.rs`](../crates/locusdb-server/src/http.rs) | `build_router`, `spawn_blocking` handlers (`/health`, `/metrics`, `/v1/sql`, `/v1/collections`, `/v1/collections/:name/search`, `/points/batch`, `/points/:id`, `/stats`, `/compact`) |
| Tonic gRPC server | [`crates/locusdb-server/src/grpc.rs`](../crates/locusdb-server/src/grpc.rs) | `SERVICE_NAME` (`locusdb.LocusDbService`), hand-derived `prost::Message` structs (no `protoc`/`build.rs`) |
| Prometheus metrics | [`crates/locusdb-server/src/metrics.rs`](../crates/locusdb-server/src/metrics.rs) | `MetricsState` (lock-free `AtomicU64`, `Ordering::Relaxed`), `render_prometheus` |
| SQL engine API & trait | [`crates/locusdb-core/src/sql/mod.rs`](../crates/locusdb-core/src/sql/mod.rs) | `LocusDbSql::sql`, re-exports `parse_sql`, `execute_sql`, `SqlResult` |
| SQL AST definitions | [`crates/locusdb-core/src/sql/ast.rs`](../crates/locusdb-core/src/sql/ast.rs) | `Statement`, `CreateCollectionStmt`, `SelectStmt`, `OrderBy`, `VectorOp::{L2, Cosine, Dot}`, `FusionSpec::{Rrf, Linear}` |
| SQL lexer | [`crates/locusdb-core/src/sql/lexer.rs`](../crates/locusdb-core/src/sql/lexer.rs) | `lex`, `Token`, `TokenKind` (`L2Op` `<->`, `CosineOp` `<=>`, `DotOp` `<#>`, `--` comments, `''` escapes) |
| SQL recursive-descent parser | [`crates/locusdb-core/src/sql/parser.rs`](../crates/locusdb-core/src/sql/parser.rs) | `parse_sql`, `Parser::{parse_select, parse_or_expr, parse_and_expr, parse_predicate}` |
| SQL planner / executor | [`crates/locusdb-core/src/sql/executor.rs`](../crates/locusdb-core/src/sql/executor.rs) | `execute_sql`, `execute_select`, `validate_vector_op`, `extract_text_matches`, `SqlResult::{Collections, Created, Dropped, Affected, Rows}` |
| Cluster shard routers | [`crates/locusdb-cluster/src/router.rs`](../crates/locusdb-cluster/src/router.rs) | `jump_consistent_hash`, `jump_shard_for_id`, `ConsistentHashRing` (`DEFAULT_VNODES_PER_SHARD = 128`), `ShardRouter`, `RouterStrategy` |
| Cluster WAL replication | [`crates/locusdb-cluster/src/replication.rs`](../crates/locusdb-cluster/src/replication.rs) | `ReplicationLog` (`since`, `wait_for_lsn`), `ReplicaState` (`wait_for_lsn`, `replication_lag`), `ReplicationPuller`, `apply_entry`, `ReplicatedOp` |
| Cluster shard node server | [`crates/locusdb-cluster/src/node.rs`](../crates/locusdb-cluster/src/node.rs) | `NodeRole::{Primary, Replica}`, `ShardNode`, `RunningNode`, `ShardSearchRequest` (`/internal/wal/since/:lsn`, `/internal/wal/watermark`, `/internal/status`) |
| Cluster coordinator | [`crates/locusdb-cluster/src/coordinator.rs`](../crates/locusdb-cluster/src/coordinator.rs) | `ClusterCoordinator`, `ReadPreference`, `ShardEndpoint`, `merge_hits`, `fuse_global_hits`, `coordinator_router` |
| Cluster CLI binary | [`crates/locusdb-cluster/src/main.rs`](../crates/locusdb-cluster/src/main.rs) | `Commands::{Node, Coordinator}`, `parse_shard_specs` |
| PyO3 Python bindings | [`crates/locusdb-py/src/lib.rs`](../crates/locusdb-py/src/lib.rs) | `PyLocusDb` (incl. `sql`), `PyCollection`, `parse_filter`, `py_to_metadata_value` (`PyBool` before `i64`), `PyReadonlyArray2<f32>`, `py.allow_threads` |

---

## 3. 24 High-Signal Technical Interview Q&As

### Q1. Why use HNSW Algorithm 4 heuristic pruning (`select_neighbors_heuristic`) instead of keeping the closest `M` neighbors?
Naive closest-`M` selection connects a node to `M` points inside its own dense cluster. On
clustered embeddings (like text or image embeddings), that creates disconnected "islands" and
forces greedy routing to get trapped in local minima.

In [`hnsw.rs`](../crates/locusdb-core/src/index/hnsw.rs) (`select_neighbors_heuristic`), candidates
are popped from a min-heap ordered by distance to `base_id`. A candidate `e` is accepted only if
there is no already-selected neighbor `r` such that `dist(e, r) < dist(e, base_id)` (the relative
neighborhood graph / angular diversity criterion). That forces edges to span different directions
and bridge across clusters. With `keep_pruned_connections = true`, discarded candidates are
backfilled closest-first so nodes never drop below degree `M` or become orphaned.
- **Complexity:** `O(|C| · M)` distance checks per pruned node (called in `insert` and
  `connect_neighbor` when a neighbor's degree exceeds `max_m`; `M_max0 = 2M` on layer 0, `M` on
  upper layers).
- **Level distribution:** `sample_level` uses a seeded `ChaCha8Rng` with
  `l = floor(-ln(u) * ml)` where `ml = 1 / ln(M)` and `u` clamped to `>= f64::MIN_POSITIVE`,
  capped at `MAX_ALLOWED_LEVEL = 63`.

### Q2. Why does HNSW post-filtering collapse mathematically at low selectivity?
If a filter predicate matches a fraction `s = |F| / N` of points uniformly at random and you fetch
only top-`k` unfiltered neighbors:
- Each returned neighbor matches with probability `P(match) = s`.
- Expected matching results = `E[hits] = k · s`.
- At `k = 10`, `s = 0.005` (0.5%): `E[hits] = 0.05` (recall ≈ **0.5%**).
- At `k = 10`, `s = 0.02` (2.0%): `E[hits] = 0.20` (recall ≈ **2.0%**).
- Even worse, **correlated** filters (e.g., `group` correlated with cluster) cause **dead-end
  routing** during graph search: every neighbor of a node in a disallowed cluster fails the
  predicate, so greedy expansion terminates far from the matching region.
- **Measured proof:** On `synthetic_clustered_10000x128`, naive post-filtering collapses to
  **0.0020** (`s = 0.5%`), **0.0145** (`s = 2%`), **0.0775** (`s = 10%`), and **0.4355**
  (`s = 50%`). Against FAISS `IndexHNSWFlat` on `10k × 768d`, top-`k` / 4× post-filtering gets
  **0.0050 / 0.0225** (`s = 0.5%`), **0.0150 / 0.0775** (`s = 2%`), and **0.1065 / 0.3005**
  (`s = 10%`).

### Q3. How does LocusDB's `AdaptivePlanner` + ACORN-1 solve filtered search?
[`AdaptivePlanner::plan`](../crates/locusdb-core/src/filter/planner.rs) inspects the exact
cardinality of the `RoaringBitmap` filter mask against `total_live`:
1. **No filter:** `ExecutionPlan::UnfilteredHnsw`.
2. **Exact SIMD scan (`ExactBitmapScan`):** Chosen when `s < filter_exact_threshold` (default
   `0.05` = 5%), OR `matching <= top_k * 4`, OR `matching <= 256`. It bypasses the HNSW graph and
   calls `BruteForceIndex::scan_bitmap`, scoring only matching live IDs in `O(|F| · d)` with
   guaranteed **1.0000 Recall@10**.
3. **ACORN-1 (`AcornFilteredHnsw`):** Chosen at/above 5% selectivity. Upper layers descend
   greedily over the full graph (predicate-agnostic). On layer 0, `search_layer0_acorn` evaluates
   all matching 1-hop neighbors; when a node is non-matching, `results.len() < ef`, or the 1-hop
   match ratio falls below `one_hop_match_ratio = 0.75`, it expands **2-hop neighbors** through
   non-matching bridge nodes. Bounded budgets (`min_bridge_budget = 256`,
   `eval_budget_multiplier = 12`, scaled by `1 / selectivity`) plus a BFS seed queue and bitmap
   safety net prevent disconnected subgraphs from returning `< k` hits.
- **Measured results:**
  - `10k × 128d`: **1.0000** (`0.5%`, `0.006 ms` p99), **1.0000** (`2%`, `0.039 ms` p99),
    **0.9985** (`10%`, `1.415 ms` p99), **0.9685** (`50%`, `0.202 ms` p99). `p99/p50` stays
    between **1.25 and 2.68**.
  - `10k × 768d` vs FAISS 4×: **1.0000 vs 0.0225** (`0.5%`, `3,631 QPS`), **1.0000 vs 0.0775**
    (`2%`, `1,907 QPS`), **0.9750 vs 0.3005** (`10%`, `333 QPS`).

### Q4. How did LocusDB evolve from losing at 50% selectivity on `10k × 768d` to beating FAISS 4× by +61%? (Debugging Story!)
On `synthetic_clustered_10000x768` at `s = 50%` (5,000 matching vectors), v0.1.0 LocusDB reported
**0.2080 Recall@10** and **24.341 ms p99** vs FAISS 4× post-filter's **0.3655** and **1.039 ms p99**.
Reading the actual code revealed why:
1. **v0.2.0 — ACORN-1 expansion tuning:** With `one_hop_match_ratio = 0.75` at `s = 0.50`, almost
   every node triggered 2-hop bridge expansion (including already-evaluated matching nodes). Adding
   selectivity-aware budgets for `selectivity >= 0.30` and skipping 2-hop expansion through matching
   bridges lifted Recall@10 from **0.2080 → 0.2790** (+34% relative) — better, but still behind
   FAISS 4× (`0.3655`) because ACORN-1's graph work is wasted when half the corpus already passes.
2. **v0.3.0 — 3-regime cost-based planner (`OversampledHnswPostFilter`):** At high selectivity
   (`>= 0.35`, `DEFAULT_POSTFILTER_THRESHOLD`), plain unfiltered HNSW is already dense with valid
   matches. Adding Regime 3 in [`planner.rs`](../crates/locusdb-core/src/filter/planner.rs) —
   unfiltered HNSW with `oversample_k = max(4*k, 3*ceil(k/s))` and `ef_search` scaled inversely
   with `s` (capped at `MAX_POSTFILTER_EF = 512`), followed by `O(1)` `RoaringBitmap`
   post-filtering (and exact-scan fallback if `< k` survivors remain) — jumped 50% selectivity
   Recall@10 from **0.2790 → 0.5890**, beating FAISS 4× (**0.3655**) by **+61% relative**
   (`+183%` over v0.1.0!).
3. **Remaining honest latency tradeoff:** In [`bitmap_index.rs`](../crates/locusdb-core/src/filter/bitmap_index.rs),
   `group_lt` still unions 5,000 per-distinct-value bitmaps per query, so 50% latency is
   `p50 = 25.73 ms / p99 = 39.40 ms` vs FAISS's `1.89 ms`. Interval/prefix range bitmaps in
   `RoaringMetadataIndex` are the clean next latency win.

### Q5. How does the `O(1)`-reset `VisitedPool` work in ACORN-1 and HNSW?
Allocating and zeroing a `Vec<bool>` of size `N` per query is `O(N)` work that dominates latency
at low selectivity or large `N`. In [`acorn.rs`](../crates/locusdb-core/src/index/acorn.rs),
`VisitedTracker` stores `marks: Vec<u32>` and a monotonic `generation: u32`. Resetting simply
increments `generation = generation.wrapping_add(1)` (`O(1)`), and zeroing `marks.fill(0)` only
happens once every `2^32 - 1` (~4.29 billion) queries. `VisitedPool` wraps a `Mutex<Vec<VisitedTracker>>`
and hands out an RAII `VisitedGuard` that returns the tracker on drop, eliminating heap allocation
on steady-state concurrent searches. ACORN-1 acquires two guards per query (`evaluated` and
`bridged`) so each non-matching bridge's adjacency list is scanned at most once.

### Q6. Walk through the AVX2+FMA SIMD kernels, unrolling, and odd-dimension tails.
In [`simd/avx2.rs`](../crates/locusdb-core/src/simd/avx2.rs):
- **`dot_avx2` / `l2_squared_avx2` / `l2_norm_avx2`:** 4 independent `__m256` accumulators
  (`acc0..acc3`), processing **32 `f32` elements per loop iteration** (4 × 8 lanes) with
  `_mm256_fmadd_ps`. Multiple accumulators hide FMA latency (typically 4 cycles on Zen/Haswell) and
  saturate dual FMA execution ports.
- **`cosine_distance_avx2`:** Uses **2× unrolling** (6 YMM accumulators: `dot0/1`, `na0/1`, `nb0/1`)
  because x86-64 only has 16 YMM registers—4× unrolling would need 12 accumulators plus operands and
  risk register spilling to the stack.
- **Arbitrary / odd dimensions:** After the unrolled main loop, an 8-float remainder loop
  (`while i + 8 <= n`) handles full YMM vectors, `hsum256_ps` reduces 8 lanes horizontally, and a
  final scalar tail (`while i < n`) handles the remaining `0..7` floats.
- **SQ8 integer kernels (`dot_sq8_u8_avx2`, `l2_squared_sq8_u8_avx2`):** Zero-extend 16 unsigned
  bytes to `i16` via `_mm256_cvtepu8_epi16`, multiply-add with `_mm256_madd_epi16` into `i32`, and
  drain accumulators every `131_072` bytes (since `8192 × 2 × 255² = 1.065B < i32::MAX`) so signed
  32-bit overflow is impossible.
- **Runtime dispatch:** [`simd/dispatch.rs`](../crates/locusdb-core/src/simd/dispatch.rs) uses a
  `OnceLock<SimdBackend>` to detect `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
  once at process startup (`avx2_fma`, `neon`, or `scalar`). Note: AVX-512 is not currently
  implemented; `hamming_distance_bq` uses XOR + `u64::count_ones()` (`POPCNT`).
- **Measured speedup (`dot_f32` vs `dot_scalar`, Ryzen 5 7235HS):**
  `64d`: **2.67×** | `128d`: **3.45×** | `384d`: **3.87×** | `768d`: **4.37×** (`0.1056` vs
  `0.4615 µs`) | `1536d`: **4.19×**.

### Q7. Why use a 64-byte cache-line aligned `AlignedVectorSlab` instead of `Vec<Vec<f32>>`?
`Vec<Vec<f32>>` scatters vectors across the heap (one allocation + pointer indirection per vector),
causes TLB misses and allocator fragmentation, and breaks cache-line alignment.
In [`simd/slab.rs`](../crates/locusdb-core/src/simd/slab.rs), `AlignedVectorSlab` owns a single
`AlignedBuffer` allocated with `Layout::from_size_align(byte_len, 64)` (`CACHE_LINE_BYTES = 64`).
Every row starts at a 64-byte multiple:
`row_stride_bytes = align_up(dim * 4, 64)`.
Zeroed tail padding keeps bytes deterministic for snapshots and prevents SIMD loads or hardware
prefetchers from straddling two vectors across cache lines. (Note: `avx2.rs` still uses
`_mm256_loadu_ps` safely so standalone unaligned slices also work; on modern x86-64 CPUs, unaligned
loads on aligned addresses carry zero penalty.)

### Q8. Explain SQ8 (4×) vs 1-bit Binary Quantization (32×) and why 768d BQ1 recall jumps so dramatically over 128d.
- **SQ8 (`Sq8Quantizer` / `Sq8VectorSlab`):** Affine per-dimension (or global uniform) mapping
  `q = clamp(round((x - min) / (max - min) * 255), 0, 255)` stored as `u8` → exact **4.00×**
  compression (`4 B → 1 B` per dim). On uniform bounds, `distance_sq8_codes` uses SIMD integer
  `dot_sq8_u8` / `l2_squared_sq8_u8` directly.
- **BQ1 (`encode_binary` / `BinaryVectorSlab`):** 1-bit sign encoding (`x > 0 -> 1`, `x <= 0 -> 0`)
  packed into `ceil(dim / 64)` `u64` words → exact **32.00×** compression (`32 bits → 1 bit` per
  dim). Distance is Hamming distance (`popcount(a ^ b)`).
- **Why 128d BQ1 struggles while 768d BQ1 shines:** By the Johnson-Lindenstrauss / sign-random-
  projection property, the angular estimation variance of Hamming distance decreases as
  `O(1 / dim)`. A 128d vector carries only **128 bits** (16 bytes) of directional signal, whereas a
  768d LLM embedding carries **6× more bits** (96 bytes). Combine that with larger oversampling +
  exact FP32 rescoring:
  - **128d slab scan (`bench_results.json`):** `SQ8` (`4×` rescore) = **1.0000 Recall@10** at
    **4.00×** (`1.22 MB` vs `4.88 MB`); `BQ1` (`8×` rescore, 80 candidates) = **0.4820 Recall@10**
    at **32.00×** (`0.15 MB`, `1,589.2 QPS`, `0.771 ms` p99).
  - **768d `Collection` sweep (`bench_baselines.json`):** `FP32 (ef=64)` = **0.4155** (`774.8 QPS`,
    `29.30 MB`); `SQ8 (rf=4)` = **0.4155** (**788.3 QPS**, `7.32 MB`, **4.00×**); `BQ1 (rf=16)` =
    **0.6835** (`468.5 QPS`, `0.92 MB`, **32.00×**); `BQ1 (rf=32)` = **0.8830** (`300.9 QPS`,
    `0.92 MB`, **32.00×**).
- **Critical honesty note:** In `Collection::search_vector_only`, LocusDB maintains `sq8_slab` and
  `binary_slab` (reported by `stats()['quantized_bytes']`), while HNSW traversal currently scores
  distances against `fp32_slab` and computes `k_search = top_k * rescore_factor` with
  `ef = max(ef_search, k_search)`. That is why `BQ1 (rf=32)` hits `0.8830`—matching the equal-beam
  control `FP32 ref (ef=320)` (`0.8830`, `308.7 QPS`). In an interview, proactively naming this
  control experiment shows rigor rather than hand-waving.

### Q9. Walk through the WAL binary format and torn-write recovery on `SIGKILL`.
In [`storage/wal.rs`](../crates/locusdb-core/src/storage/wal.rs), every frame is little-endian:
```text
[magic: 2B (0x4C, 0x58 "LX")][crc32: 4B LE][payload_len: 4B LE][op_type: 1B][lsn: 8B LE][payload: N B]
```
- Header size: `WAL_HEADER_LEN = 19` bytes; `MAX_PAYLOAD_LEN = 64 MiB` (prevents OOM from a
  corrupted length prefix).
- Checksum: IEEE CRC32 (`crc32fast`) over `[payload_len, op_type, lsn, payload]` (excluding magic
  and crc itself).
- **Crash recovery (`scan_reader` + `WriteAheadLog::open_with_min_lsn`):** Sequentially validates
  7 failure invariants (`TruncationReason`): `TruncatedHeader`, `BadMagic`, `PayloadTooLarge`,
  `TruncatedPayload`, `CrcMismatch`, `InvalidOpcode`, and `NonMonotonicLsn` (`lsn == 0` or
  `lsn <= last_lsn`). At the first invalid frame, it stops, truncates the file via
  `file.set_len(last_good_offset)`, calls `file.sync_data()`, and seeks to `last_good_offset`.
- **Durability modes:** `FsyncMode::EveryWrite` (when `wal_sync_on_write=true`) calls `sync_data()`
  per frame; `FsyncMode::GroupCommit` buffers writes and calls `sync_data()` on explicit `sync()`
  or end of `append_batch`.
- **Measured result:** After writing 5,000 vectors, compacting, writing 1,000 more, and appending
  256 bytes of corrupt tail garbage to `wal.log`, `Collection::open_at` verified **6,000 / 6,000**
  records with **0 lost records** (`replay_ms = 3,651.44 ms`, `cold_boot_ms = 4,058.86 ms`).

### Q10. How do immutable `mmap` snapshots and atomic manifest swaps work—especially on Windows?
In [`storage/snapshot.rs`](../crates/locusdb-core/src/storage/snapshot.rs):
- Each snapshot (`snapshot_<lsn>.locus`) has a **128-byte, 64-byte-aligned header**
  (`SNAPSHOT_MAGIC = "LXSNAP01"`, version, `lsn`, `dim`, `metric`, `quant`, `count`, `row_stride`,
  `vec_offset`, `vec_byte_len`, `meta_offset`, `meta_byte_len`, `total_len`, `payload_crc32`,
  `reserved[32]`, `header_crc32`), followed by the 64-byte-aligned raw FP32 vector slab (zero-copy
  `mmap` via `memmap2`) and a `bincode`-serialized `SnapshotMetaBlob`.
- **Commit ordering (`compact_records` in `compact.rs`):**
  1. Write new snapshot to a temp sibling file and `sync_all`.
  2. Write new `manifest.json` (generation, `checkpoint_lsn`, filename, CRC32) to temp file and
     atomically swap via `atomic_replace_file` — **this is the commit point**.
  3. Only *after* the manifest swap, advance `wal.ensure_min_lsn(checkpoint_lsn)` and call
     `wal.truncate_before(checkpoint_lsn + 1)`.
  4. Unlink the superseded snapshot.
- **Windows wrinkle ([`storage/mod.rs`](../crates/locusdb-core/src/storage/mod.rs)):** Unlike POSIX
  `rename(2)`, Windows cannot always atomically replace an open/existing file (`AlreadyExists` /
  transient `PermissionDenied` from AV scanners or handle teardown). `atomic_replace_file` retries
  up to 5 times with linear backoff (`10 * (attempt + 1)` ms) and falls back to
  `windows_backup_swap`: rename `dst -> dst.bak`, rename `tmp -> dst`, remove `dst.bak`—rolling
  `dst.bak` back to `dst` if the second rename fails. Also, `sync_dir` is a Unix-only call (no-op
  on Windows). `compact_from_snapshot` explicitly drops the `MmapSnapshot` handle before deleting
  the old file because Windows locks memory-mapped files.

### Q11. What happens on `Collection::open_at` recovery today—are HNSW edges loaded or rebuilt?
Being 100% honest: today `compact_with_snapshot` in [`collection.rs`](../crates/locusdb-core/src/collection.rs)
passes an empty `index_blob: Vec::new()` to `compact_records`, and `open_at` replays the snapshot
vectors/metadata/text + WAL deltas and **rebuilds `HnswIndex` in memory** (`for id in id_map { hnsw.insert(...) }`).
That keeps the on-disk format decoupled from internal HNSW layout while keeping `open_at` simple,
at the cost of slower cold boot (`4,058.86 ms` for 6,000 × 64d vectors). `HnswIndex::to_bytes` /
`from_bytes` (`"LXHN"` magic) already exists and is tested, so plugging it into `index_blob` is a
clean next optimization to cut cold boot from seconds to milliseconds.

### Q12. How does LocusDB handle concurrency without corrupting readers or starving them on batch writes?
- **Engine level (`collection.rs`):** `Collection` wraps `Arc<RwLock<CollectionInner>>` using
  `parking_lot::RwLock` (MRSW — multiple concurrent readers, exclusive writer, smaller and faster
  than `std::sync::RwLock`, no poisoning).
- **Batch write fairness (`upsert_batch`):** Validates dimensions *lock-free*, uses
  `rayon::into_par_iter()` to pre-normalize Cosine vectors *lock-free*, then acquires the write lock
  in **chunks of `BATCH_CHUNK_SIZE = 256`** records, releasing the lock between chunks so
  concurrent searches interleave instead of hitting multi-second tail spikes.
- **Server level (`locusdb-server/src/http.rs` & `grpc.rs`):** Every engine call (search, upsert,
  delete, stats, compact) is offloaded via `tokio::task::spawn_blocking`, keeping Tokio's async I/O
  reactor threads unblocked. Metrics in `MetricsState` use lock-free `AtomicU64` with
  `Ordering::Relaxed`.
- **Python SDK (`locusdb-py/src/lib.rs`):** Calls `py.allow_threads(|| ...)` around `upsert`,
  `upsert_batch`, `delete`, `search`, `compact`, and `flush` so Python worker threads run parallel
  Rust searches without contending on the GIL.

### Q13. How does zero-copy NumPy ingestion work in PyO3? What subtle Python type bug did you catch?
- In [`crates/locusdb-py/src/lib.rs`](../crates/locusdb-py/src/lib.rs), `upsert_batch` accepts a
  2D `numpy.ndarray` of `float32` via `PyReadonlyArray2<f32>` and borrows the raw buffer via
  `readonly.as_slice()` (requiring C-contiguous memory; rejects non-contiguous arrays with a clear
  `ValueError` hinting `numpy.ascontiguousarray()`). Search similarly borrows a 1D
  `PyReadonlyArray1<f32>`.
  *(Nuance: rows are currently copied into owned `Vec<f32>` per `PointRecord` before releasing the
  GIL via `py.allow_threads`, so the PyO3 boundary itself avoids per-element Python float boxing
  even though it allocates Rust vectors before moving across threads.)*
- **Subtle bug caught:** In `py_to_metadata_value`, `val.is_instance_of::<PyBool>()` **must** be
  checked *before* `val.extract::<i64>()`, because in Python `bool` is a subclass of `int`
  (`isinstance(True, int) == True`). Checking `i64` first silently coerces booleans into integers
  and breaks `{"active": true}` filters.
- **Filter parsing:** `parse_filter` uses `strip_suffix("_gte")` (etc.) rather than `split('_')`,
  so field names that themselves contain underscores or suffixes are preserved correctly.

### Q14. Why does `locusdb-server` define hand-derived `prost::Message` structs instead of using `build.rs` + `protoc`?
In [`crates/locusdb-server/src/grpc.rs`](../crates/locusdb-server/src/grpc.rs), message tags and
RPC paths (`/locusdb.LocusDbService/*`) match `proto/locusdb.proto` verbatim using
`#[derive(prost::Message)]`. That removes the `protoc` compiler dependency so the workspace builds
cleanly on fresh Windows and CI machines with zero C/protobuf toolchain setup, while remaining
wire-compatible with standard gRPC clients.

### Q15. Explain the Okapi BM25 formula implemented in LocusDB.
In [`text/bm25.rs`](../crates/locusdb-core/src/text/bm25.rs) (`k1 = 1.2`, `b = 0.75`):
$$\text{IDF}(t) = \ln\!\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right)$$
$$\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{\text{tf}(t, D)\cdot (k_1 + 1)}{\text{tf}(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- The `+ 1` inside the log guarantees non-negative IDF even for terms appearing in >50% of docs.
- `k1` controls term-frequency saturation (diminishing returns for repeated words); `b` controls
  document-length normalization against `avgdl`.
- Filtering shares the exact same `RoaringBitmap` (`candidates &= allowed_set`).
- **Honest note:** Current `Bm25Index::search` unions posting lists and scores all matching
  candidates (`O(Σ |PL(t)|)`), rather than using WAND/Block-Max WAND early termination yet.

### Q16. Why prefer Reciprocal Rank Fusion (RRF) over linear min-max score fusion for hybrid search?
In [`text/fusion.rs`](../crates/locusdb-core/src/text/fusion.rs):
- **RRF:** `score(d) = 1 / (k + rank_vec(d)) + 1 / (k + rank_bm25(d))` (1-based ranks, default
  `k = 60`). It is **scale-invariant** and needs no calibration between unbounded BM25 scores and
  bounded cosine distances (`[0, 2]`).
- **Linear (`alpha * dense_sim + (1 - alpha) * sparse_sim`):** Normalizes each list to `[0, 1]`
  using batch min/max. A single outlier BM25 hit or empty/flat score distribution distorts every
  other score in the batch.
- **Measured proof (`synthetic_multi_intent_400x128`):**
  - `Keyword Only`: Dense `0.0000`, BM25 **1.0000**, RRF `0.6436`, Linear `0.7878`.
  - `Semantic Only`: Dense **1.0000**, BM25 `0.0000`, RRF **0.5977**, Linear **0.1476** (4× worse
    than RRF due to score-normalization collapse!).
  - `Mixed Intent`: Dense `0.8396`, BM25 `0.8262`, RRF `0.8262`, Linear `0.8262`.
  - `Ambiguous`: Dense `1.0000`, BM25 `0.3074`, RRF **0.9054**, Linear `1.0000`.

### Q17. How do tombstones and automatic compaction work?
Hard-deleting nodes from an HNSW graph breaks routing paths and requires expensive neighbor repair.
Instead:
- `delete_internal` appends a `WalOp::Delete` frame, removes the ID from `id_map`,
  `metadata_index`, `metadata_store`, `text_index`, and `text_store`, and inserts the internal slot
  into `tombstones` (`RoaringBitmap`) + `HnswIndex`'s `TombstoneSet`.
- Tombstoned nodes **remain routable hops** during `greedy_search_layer` / `search_layer` /
  ACORN-1 bridging, but are **never returned** in results.
- `maybe_auto_compact` triggers `compact_with_snapshot` on persistent collections when
  `deleted_count >= 64` (`AUTO_COMPACT_MIN_DELETED`) AND `deleted_count / total_slots > 0.20`
  (`AUTO_COMPACT_RATIO_THRESHOLD`), rewriting a dense tombstone-free snapshot and truncating the WAL.

### Q18. How does LocusDB compare head-to-head against FAISS? Where does it win and lose?
Measured with [`scripts/bench_baselines.py`](../scripts/bench_baselines.py) against
`faiss-cpu 1.16.1` on `synthetic_clustered_10000x768` (10k × 768d, Cosine, `M=16`,
`efConstruction=200`, `efSearch=64`, exact NumPy ground truth;
[`bench_baselines.json`](../bench_baselines.json)):
- **Where LocusDB wins (filtered search, 0.5%–10% selectivity):**
  - `0.5%`: **1.0000** (`3,631 QPS`, `0.395 ms` p99) vs FAISS 4× **0.0225** (`1,757 QPS`).
  - `2.0%`: **1.0000** (`1,907 QPS`, `0.992 ms` p99) vs FAISS 4× **0.0775** (`1,700 QPS`).
  - `10.0%`: **0.9750** (`333 QPS`, `4.432 ms` p99) vs FAISS 4× **0.3005** (`1,709 QPS`).
- **Where FAISS wins (raw unfiltered speed & build time):**
  - Unfiltered `ef=64`: FAISS `IndexHNSWFlat` builds in **3.43 s** vs **32.46 s** (9.5× faster,
    C++/OpenMP 4 threads) and serves **1,708 QPS** (`0.550 ms` p50) vs **790 QPS** (`1.223 ms` p50),
    though LocusDB had slightly higher Recall@10 (**0.4155 vs 0.3675**; at `ef=512`, **0.9600 vs
    0.9415**).
- **50% selectivity (`s = 50%` on 768d):** LocusDB **`0.5890`** (`hnsw_oversampled_postfilter`,
  up from `0.2080 → 0.2790 → 0.5890`) vs FAISS 4× **`0.3655`** — beats FAISS on recall at every
  tested selectivity, though `39.4 ms` p99 vs `1.89 ms` due to `ef=128` + bitmap union (Q4).
- **Systems differentiator:** FAISS is an in-memory ANN library (no WAL, no crash recovery, no
  metadata bitmaps, no SQL, no distributed sharding/replication, no BM25/RRF hybrid search, no
  HTTP/gRPC server). LocusDB is a durable, distributed, concurrent database engine.

### Q19. Why is `locusdb-py` excluded from the root Cargo workspace?
Because linking a PyO3 `cdylib` extension module requires Python headers and `pythonXY.lib` on
Windows. Excluding `crates/locusdb-py` from the default Cargo workspace keeps `cargo build`,
`cargo test`, and `cargo clippy --workspace` working seamlessly on any Rust toolchain without
requiring a Python linker; `locusdb-py` is built separately via `maturin develop --release`.

### Q20. How would you scale LocusDB from 10k vectors to 100M+ vectors and multi-node deployments?
1. **Memory / SSD tiering (100M × 768d FP32 = ~307 GB):**
   - **On-disk graph (DiskANN / Vamana):** Keep compressed PQ/BQ1 codes in RAM for routing, read
     full FP32 vectors + adjacency lists from NVMe via `io_uring` (Linux) / overlapped I/O (Windows)
     using aligned 4 KB pages.
   - **Product Quantization (PQ) / OPQ:** 16–64× compression with asymmetric distance computation
     (ADC) lookup tables in L1 cache.
   - **True quantized HNSW traversal:** Decouple `HnswIndex` from `fp32_slab` during graph search so
     FP32 vectors don't need to stay resident in RAM at all—only read for final top-`k` rescoring.
2. **Indexing & query speedups:**
   - Parallel HNSW build via sharded/batched insertion or fine-grained per-node locking (closes the
     7.2× build gap vs FAISS OpenMP).
   - Serialize `HnswIndex` (`"LXHN"`) directly into snapshot `index_blob` to eliminate rebuild on
     cold boot.
   - Interval/prefix range bitmaps in `RoaringMetadataIndex` and Block-Max WAND pruning in
     `Bm25Index`.
3. **Horizontal sharding & replication (multi-node):**
   - **Metadata control plane:** Raft (e.g., `openraft`) storing shard placement, schema, and
     epoch/term metadata.
   - **Data plane:** Consistent-hash or tenant-keyed shards (each shard is one self-contained
     LocusDB WAL + snapshot engine). Writes replicate via leader → follower WAL streaming with
     quorum ack; queries scatter-gather top-`k` (or route to a single shard when a tenant filter
     is present) and merge with global RRF/min-heap reduction.

### Q21. Why does LocusDB implement both Jump Consistent Hash and a Virtual-Node Hash Ring? How does minimal key movement ($1/N$) work?
In [`crates/locusdb-cluster/src/router.rs`](../crates/locusdb-cluster/src/router.rs), `ShardRouter` offers both strategies because they solve different operational topologies:
- **Jump Consistent Hash (`jump_consistent_hash` / Lamping & Veach 2014):** Uses a deterministic linear congruential generator driven by the pre-hashed key (`mix_u64` SplitMix64 avalanche) to step across buckets `0..N` in **$O(\ln N)$ time and $O(1)$ memory**—zero ring allocation. At step `j = floor((b + 1) * 2^31 / ((key >> 33) + 1))`, the probability of jumping onto the newly added bucket `N` when growing from `N` to `N+1` is exactly **`1 / (N + 1)`**, and keys **only** move to bucket `N` (never between existing shards). Its limitation is that buckets must be contiguous `0..N-1`; you cannot remove an arbitrary middle shard without renumbering.
- **Virtual-Node Hash Ring (`ConsistentHashRing`, `DEFAULT_VNODES_PER_SHARD = 128`):** Places 128 FNV-1a + SplitMix64 tokens per shard onto a `BTreeMap<u64, u32>`. That costs `O(N · V)` memory and `O(log(N · V))` lookups, but supports **arbitrary shard addition/removal** and **distinct clockwise replica selection** (`replicas_for_key`) for replication factor `R`.
- **Tested guarantees:** Both routers are unit-tested on 10,000 keys for uniformity (chi-squared / max deviation) and minimal remapping (`3→4` JumpHash moves ~25% exclusively to shard 3; `4→5` HashRing moves ~20% exclusively to shard 4 and restores exact mappings on removal).

### Q22. Why does per-shard local RRF break global top-k ranking, and how does `ClusterCoordinator` solve it?
Suppose a hybrid query (`vector` + `text`) fans out to 2 shards, each running RRF locally and returning its local top-`k`:
1. **Uncomparable local ranks:** On Shard 0, document `A` might be dense rank #1 and BM25 rank #1 among weak matches, receiving `1/61 + 1/61 = 0.0328`. On Shard 1, document `B` might be globally stronger on *both* signals, or globally #1 dense (and absent from Shard 1's sparse list because Shard 1 lacks a term), yet rank #2 behind another local doc.
2. **Truncated cross-branch overlap:** If a doc is globally #1 in dense on Shard 0 but #50 in BM25 locally, or vice versa, merging per-shard fused scores corrupts the true global `RRF(d) = 1/(k + global_rank_dense(d)) + 1/(k + global_rank_sparse(d))`.
- **Solution in [`coordinator.rs`](../crates/locusdb-cluster/src/coordinator.rs):** When both `request.vector` and `request.text` are present, `ClusterCoordinator::search` issues **two parallel scatter-gather passes** (`tokio::join!`) with `candidate_k = max(top_k * 4, 64)`—one dense-only, one sparse-only. Each pass globally merges and sorts shard results via `merge_hits` (deduping by `ExternalId` and breaking ties deterministically by ascending ID), and only *then* calls `fuse_global_hits` with exact global `RRF` or `Linear` fusion.

### Q23. How does LSN-ordered async WAL replication achieve read-your-writes without stalling writes synchronously?
Synchronous quorum replication pays cross-network RTT and replica disk flush on every write, killing write throughput and availability when one replica lags. In [`crates/locusdb-cluster/src/replication.rs`](../crates/locusdb-cluster/src/replication.rs) and [`node.rs`](../crates/locusdb-cluster/src/node.rs):
- **Fast primary writes:** Primary appends mutations to `ReplicationLog` (strictly monotonic `lsn: u64`, NDJSON-persisted) and returns immediately with `{ lsn }` (or `lsn_vector: BTreeMap<u32, u64>` for partitioned batches).
- **Async pull loop:** Each replica runs `ReplicationPuller`, polling `GET /internal/wal/since/{applied_lsn}?limit=256`, applying entries idempotently via `spawn_blocking` (`apply_entry`), atomically persisting `replica_state.json`, and advancing `applied_lsn: AtomicU64`.
- **Race-free read-your-writes (`min_lsn`):** Clients pass the returned `min_lsn` (or `min_lsn_vector`) on reads that require seeing their own write. `wait_on_atomic_lsn` registers `let fut = notify.notified(); tokio::pin!(fut); fut.as_mut().enable();` **before** re-checking `atomic.load(Ordering::Acquire) >= min_lsn`. That check-register-recheck pattern prevents lost wakeups between checking the atomic and parking on `tokio::sync::Notify`, delivering bounded-staleness read-your-writes while leaving unrelated readers and all primary writes unblocked. If a replica exceeds `timeout_ms`, it returns `ClusterError::ReplicationTimeout`.

### Q24. How does the zero-dependency hand-written SQL recursive-descent parser compile `WHERE ... AND text MATCH '...' ORDER BY vector <=> [...]` into `FilterExpr` + `SearchRequest`?
Instead of pulling in `sqlparser` or a parser-generator dependency, [`crates/locusdb-core/src/sql/`](../crates/locusdb-core/src/sql/) implements a compact ~850-line compiler:
1. **Lexer (`lexer.rs::lex`):** Scans UTF-8 characters into `Token { kind, line, col }`, recognizing pgvector distance operators (`<->` L2, `<=>` Cosine, `<#>` Dot), comparison operators (`=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`), `--` comments, single-quoted strings with `''` escaping, ints/floats/booleans, and vector brackets `[...]`.
2. **Recursive-descent parser (`parser.rs::parse_sql`):** Parses `SHOW COLLECTIONS`, `CREATE COLLECTION`, `DROP COLLECTION`, `DELETE FROM ... WHERE id = <u64>`, and `SELECT` with flexible clause loops (`WHERE`, `ORDER BY`, `USING RRF(k=...)` / `USING LINEAR(alpha=...)`, `LIMIT`, `EF_SEARCH`). Boolean precedence is encoded directly in the call stack: `parse_or_expr` → `parse_and_expr` → `parse_primary_expr` (parentheses or predicate), so `AND` always binds tighter than `OR`.
3. **Bridging `text MATCH` cleanly (`executor.rs`):** When `parse_predicate` sees `<field> MATCH '...'`, it emits a sentinel `FilterExpr::Eq { field: "__text_match__", value: MetadataValue::String(q) }`. `execute_select` runs `extract_text_matches` to hoist the query text into `SearchRequest::text` and strip the sentinel from `AND` filter trees (preserving `OR` semantics by collecting without stripping). It also calls `validate_vector_op` so using `<->` against a Cosine collection fails immediately with a clear error, defaults dual vector+text queries to `FusionStrategy::Rrf { k: 60 }`, and delegates straight to `Collection::search`—automatically reusing Roaring bitmaps, ACORN-1, SIMD kernels, and BM25.

---

## 4. Tailored Resume Bullets (Copy-Paste Ready)

All numbers below are exact measured values from [`bench_results.json`](../bench_results.json) and
[`bench_baselines.json`](../bench_baselines.json) (AMD Ryzen 5 7235HS, Windows 11, release build).

### SDE / Systems Roles

- Built **LocusDB**, a distributed vector and hybrid search database in Rust (consistent-hash
  sharding + LSN-ordered WAL replication in `locusdb-cluster`, zero-dependency SQL engine, PyO3
  Python SDK, Axum HTTP + Tonic gRPC server, CRC32-framed WAL, `mmap` snapshots, Windows-safe
  atomic manifest swap); verified **0 lost records across 6,000 writes** after a 256-byte torn
  WAL tail (`3,651.44 ms` replay, `4,058.86 ms` cold boot).
- Engineered an adaptive filtered-search planner (`RoaringBitmap` exact SIMD scan `< 5%`
  selectivity, ACORN-1 2-hop predicate-aware HNSW `≥ 5%`) achieving **Recall@10 1.0000 vs 0.0225**
  for FAISS `IndexHNSWFlat` 4× post-filtering at 0.5% selectivity on 10k × 768d (**3,631 QPS**)
  and **0.9750 vs 0.3005** at 10% selectivity (`0.0020 → 1.0000` at 0.5% on 10k × 128d).
- Wrote runtime-dispatched AVX2+FMA SIMD kernels (4×-unrolled dot/L2, 64-byte cache-line aligned
  slabs) hitting **4.37× speedup at 768d** (`0.1056` vs `0.4615 µs`), plus SQ8/1-bit quantization
  slabs with **4.00× and 32.00× memory compression** (`29.30 MB → 0.92 MB` at 10k × 768d).

### AI / ML Infrastructure Roles

- Built a from-scratch Rust retrieval engine combining HNSW/ACORN-1 dense ANN and Okapi BM25 via
  Reciprocal Rank Fusion over shared `RoaringBitmap` filters, with a pgvector-style SQL engine,
  global scatter-gather hybrid fusion across shards, GIL-released PyO3 bindings, and Tokio
  `spawn_blocking` HTTP/gRPC server; sustained **788 QPS SQ8 / 775 QPS FP32** on 10k × 768d
  embeddings (`p99/p50` tail ratio **1.25–2.68** across 128d filtered buckets).
- Benchmarked head-to-head against `faiss-cpu 1.16.1` on 10k × 768d LLM-scale vectors with exact
  NumPy ground truth: raised filtered Recall@10 from **0.0225–0.3005 to 1.0000–0.9750** at
  0.5%–10% selectivity and **`0.2080 → 0.2790 → 0.5890`** at 50% selectivity (beating FAISS 4×
  `0.3655` by +61% relative via a 3-regime planner); shipped an embedded zero-CDN Web Studio (`/studio`).
- Implemented 768d 1-bit binary quantization with oversampled exact FP32 rescoring, cutting the
  quantized vector slab **32.00×** (`29.30 MB → 0.92 MB`) and reaching **0.8830 Recall@10 at
  300.9 QPS** (`rescore_factor=32`), matching an equal-beam FP32 `ef=320` control (`0.8830`).
