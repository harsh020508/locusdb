# LocusDB Architecture

> Status: design reference for the current implementation. Numbers marked **[target]** are
> engineering budgets enforced by CI benchmarks (see [`BENCHMARKS.md`](./BENCHMARKS.md));
> numbers marked **[measured]** are filled in by WP-7.

## 1. Scope

LocusDB is a single-binary, embeddable **vector + hybrid (dense + lexical) search engine** written
from scratch in Rust. It targets the workload that most vector databases handle badly:

| Workload | Typical failure |
| --- | --- |
| Dense ANN over 1M–100M vectors | Memory blow-up (FP32 slabs), p99 latency cliffs during compaction |
| ANN **with metadata filters** at 1–10% selectivity | Recall collapse: HNSW returns candidates that the filter rejects |
| Hybrid dense + BM25 queries | Two round-trips, no principled score fusion |

Design constraints:

- **No external vector index dependency.** HNSW, ACORN-1 traversal, BM25, Roaring bitmaps,
  quantization and the WAL are implemented in this repository.
- **Embedded and server modes share one engine.** Python (PyO3) and the Axum/Tonic server are
  thin adapters over `locusdb-core`; there is no second code path for "server features".
- **Crash-safe by construction.** Every mutation is durable before it is acknowledged.
- **Predictable tail latency.** Bounded write batches, no stop-the-world compaction on the read
  path, and allocation-free query hot loops.

Non-goals (v0.3): multi-writer Raft consensus, distributed transactions, SQL `JOIN`/`GROUP BY`, GPU kernels.

---

## 2. System Architecture

```text
┌──────────────────────────────┐        ┌───────────────────────────────────┐
│  Python SDK (PyO3, maturin)  │        │  Server: Axum (HTTP/JSON + /sql)  │
│  locusdb.LocusDb / Collection│        │          Tonic (gRPC/protobuf)    │
│  GIL released around search  │        │  Tokio multi-threaded runtime     │
└──────────────┬───────────────┘        └────────────────┬──────────────────┘
               │                                          │
               └───────────────┬──────────────────────────┘
                               ▼
                 ┌─────────────────────────────┐
                 │  SQL Engine (optional)      │  ◄── lexer · recursive-descent
                 │  FilterExpr + SearchRequest │      parser · <-->/<=>/<#>
                 └──────────────┬──────────────┘
                                ▼
                 ┌─────────────────────────────┐
                 │  Request layer              │
                 │  validate · auth · limits   │
                 │  deadline propagation       │
                 └──────────────┬──────────────┘
                                ▼
                 ┌─────────────────────────────┐
                 │  Adaptive Query Planner     │  ◄── statistics:
                 │  · filter selectivity est.  │      live_count, bitmap
                 │  · cost model (exact vs ANN)│      cardinality, ef budget
                 │  · ef / oversample budget   │
                 └───────┬─────────────┬───────┘
                         │             │
        dense branch     │             │     lexical branch
                         ▼             ▼
        ┌────────────────────┐   ┌──────────────────────────┐
        │ HNSW / ACORN-1     │   │ BM25 Inverted Index      │
        │ graph traversal    │   │ postings: delta+varint   │
        │ SQ8 / BQ1 codes    │   │ WAND / block-max skipping│
        │ exact SIMD rescan  │   │                          │
        └─────────┬──────────┘   └────────────┬─────────────┘
                  │  top-k (ids, scores)      │  top-k (ids, scores)
                  └────────────┬──────────────┘
                               ▼
                 ┌─────────────────────────────┐
                 │  RRF Hybrid Fusion          │
                 │  Σ wᵢ / (k + rankᵢ), k=60   │
                 │  dedupe · filter · paginate │
                 └──────────────┬──────────────┘
                                ▼
                 ┌─────────────────────────────┐
                 │  Storage & Concurrency      │
                 │  parking_lot::RwLock (MRSW) │
                 │  WAL (group commit)         │
                 │  mmap snapshots (immutable) │
                 └─────────────────────────────┘
```

### 2.1 Crate map

```text
crates/
├── locusdb-core      engine: storage, WAL, HNSW/ACORN, BM25, planner, fusion, SQL
├── locusdb-cluster   distributed sharding, scatter-gather coordinator, WAL replication
├── locusdb-py        PyO3 0.22 bindings (maturin; excluded from default workspace)
├── locusdb-server    Axum HTTP + Tonic gRPC, one binary, shared engine handle
└── locusdb-bench     benchmark + recall harness (Criterion + dataset loaders)
```

`locusdb-core` has **no async runtime dependency**. This is deliberate: it keeps the engine
deterministic, unit-testable with a single thread, and usable from PyO3 without dragging Tokio
into the extension module.

### 2.2 Request lifecycle (read)

1. Adapter parses the request into `SearchRequest` (`vector`, `text`, `top_k`, optional
   `ef_search`, `filter: FilterExpr`, `fusion`, `rescore_factor`, output flags).
2. Planner estimates filter selectivity `s` from Roaring bitmap cardinality (exact for the
   resolved bitmap, no histogram guesswork) and selects a dense strategy.
3. Dense and lexical branches execute **in parallel** on the `rayon` pool.
4. Each branch returns a bounded top-k heap (bounded by `top_k * rescore_factor`).
5. `FusionStrategy` (RRF by default) fuses, the residual predicate is re-checked, results are
   truncated to `top_k`, and metadata/text are attached only if requested.

### 2.3 Request lifecycle (write)

1. Adapter validates the batch (dimension, id length, metadata size) and assigns LSNs.
2. Writer acquires the write lock **once per batch**, not per row.
3. Frames are appended to the WAL, `fsync`'d once per group commit.
4. In-memory structures are updated: slab row, id map, HNSW adjacency (with repair),
   BM25 postings, Roaring tombstone/liveness bitmaps.
5. Write lock is released; readers that were blocked resume.

---

## 3. Data Model and Physical Layout

### 3.1 Logical

```text
Database
└── Collection            (fixed dim, metric, quantization mode)
    ├── Vector  { id, dense[dim], metadata: JSON }
    ├── HNSW graph          (level 0 .. L, M neighbours per node)
    ├── BM25 index          (term -> postings over document ids)
    └── Liveness            (RoaringBitmap: live ids, tombstones)
```

### 3.2 Vector slab

Vectors live in one contiguous `mmap`-backed region — never `Vec<Vec<f32>>`.

```text
row_stride = round_up(dim * 4, 64)          // 64-byte rows, cache-line aligned

base + 0*row_stride   [ f32 × dim .......... padding ]
base + 1*row_stride   [ f32 × dim .......... padding ]
...
```

Properties:

- **O(1) random access**, one cache line for `dim ≤ 16`, `dim/16` lines otherwise.
- **No per-vector allocation**, so no allocator jitter and no fragmentation.
- **SIMD-safe**: 32-byte AVX2 loads and 64-byte cache-line prefetch never straddle rows.
- **Zero-copy snapshots**: the snapshot file *is* the slab; readers map it and search in place.
- **Append-friendly**: growth re-maps with a doubling policy (`capacity *= 2`) off the hot path.

### 3.3 Quantized tiers

Each vector may exist in up to three representations, all with the same row indexing:

| Tier | `QuantizationMode` | Bytes/dim | 1M × 768d | Role |
| --- | --- | --- | --- | --- |
| FP32 (canonical) | `fp32` | 4 | 3.07 GB | Ground truth, exact rescoring, snapshot source |
| SQ8 (scalar, per-dim affine) | `sq8` | 1 | 768 MB | Default search tier, 4× compression |
| Binary / BQ1 (1-bit sign) | `binary` | 1/8 | 96 MB | Candidate generation at 32× compression |

"BQ1" below is shorthand for 1-bit binary quantization; the configuration value is
`quantization = "binary"`. Quantized rows are also 64-byte aligned; SQ8 uses
`row_stride = round_up(dim, 64)`, Binary uses `row_stride = round_up(ceil(dim/8), 64)`.

---

## 4. Bottleneck 1 — Low-Selectivity Filtered Search Collapse

This is the central correctness problem for filtered ANN, and it is a **recall** problem, not a
speed problem.

### 4.1 Why post-filtering fails

HNSW answers a query by beam search: it keeps a candidate list of width `ef`, walks the graph,
and returns the best `k`. Post-filtering runs that search unfiltered and then drops results that
fail the predicate.

Let `s` be the filter selectivity (fraction of the corpus that passes). The number of surviving
results in an `ef`-wide candidate list is `X ~ Binomial(ef, s)`, with

```text
E[X] = ef · s          Var[X] = ef · s · (1 − s)
```

To return `k` results you need `X ≥ k`, so the required width is roughly `ef ≈ k / s`:

| `k` | `s` | `ef` needed (post-filter) | `ef` at default 64 |
| --- | --- | --- | --- |
| 10 | 50% | ~20 | ✅ returns ~32 survivors |
| 10 | 10% | ~100 | ⚠️ returns ~6.4 → short result set |
| 10 | 5% | ~200 | ❌ returns ~3.2 |
| 10 | 1% | ~1000 | ❌ returns ~0.64, and recall@10 ≈ 0 |

Two failure modes compound:

1. **Starvation** — fewer than `k` survivors, so the API returns a short list.
2. **Recall collapse** — the *ranking* is computed over the unfiltered neighbourhood. A vector
   that passes the filter but sits behind a dense cluster of rejected vectors is never reached.
   The result is not "slightly worse recall", it is *systematically* wrong: recall@10 at 1%
   selectivity routinely falls below 0.2 while latency stays flat, which is the worst possible
   failure signature (looks healthy, is wrong).

Raising `ef` to `k/s` restores recall but destroys latency: at `s = 1%`, `ef = 1000` means ~15×
the distance computations and ~10× the graph hops, plus a much larger heap. The tail gets worse
than the mean because the candidate heap no longer fits in L2.

### 4.2 Why naive pre-filtering also fails

The obvious fix — "only visit nodes that pass the filter" — breaks the graph. HNSW's logarithmic
search depends on **connectivity**: long-range edges at upper levels and local edges at level 0.
If 99% of nodes are removed from the traversable set, level-0 subgraphs fragment into islands and
the entry point may have no path to the surviving component. Greedy search then terminates in a
local minimum after a handful of hops.

Measured effect (qualitative, reproduced in the harness): pre-filtered traversal at 1%
selectivity visits ~4× fewer nodes than post-filtering but returns near-random neighbours,
because it is searching a graph that no longer exists.

### 4.3 LocusDB's answer: 3-regime cost-based adaptive strategy selection

The planner (`crates/locusdb-core/src/filter/planner.rs`) resolves the filter to a
`RoaringBitmap` **first**, computes exact selectivity `s = |B| / live_count`, and chooses across
**three** execution regimes with distinct asymptotics. Both thresholds are configurable,
defaulting to **5%** and **35%**.

```text
                       resolve filter -> bitmap B, s = |B| / live_count
                                            │
            ┌───────────────────────────────┼───────────────────────────────┐
            ▼                               ▼                               ▼
     s < 5% (sparse)               5% ≤ s < 35% (mid)              s ≥ 35% (dense)
┌───────────────────────┐   ┌───────────────────────────┐   ┌───────────────────────────┐
│ EXACT SIMD BITMAP SCAN│   │ ACORN-1 FILTERED HNSW     │   │ OVERSAMPLED HNSW POSTFILTER│
│ · Roaring bitmap iter │   │ · predicate bitmask/hop   │   │ · unfiltered HNSW beam    │
│ · gather slab rows    │   │ · 2-hop neighbour expand  │   │ · oversample_k = 3*k/s    │
│ · AVX2/NEON SIMD scan │   │ · non-matches as bridges  │   │ · scaled_ef <= 512        │
│ · exact top-k, R=1.0  │   │ · exact rescore survivors │   │ · O(1) bitmap post-filter │
└───────────────────────┘   └───────────────────────────┘   └───────────────────────────┘
  cost ≈ |B|·d·c_simd         cost ≈ ef·d·c_g·(1+β/√s)        cost ≈ scaled_ef·d·c_graph
```

`Collection::explain_search(&SearchRequest) -> Result<PlanExplanation>` exposes the selected
plan, `dense_plan`, exact `selectivity`, `matched_count`, `total_live`, effective `ef_search`,
and `quantization` mode without mutating state (served via `POST /v1/collections/:name/explain`).

### 4.4 Embedded Web Studio (`/studio`)

`locusdb-server` embeds a zero-external-CDN, single-file dark-mode web console
(`crates/locusdb-server/static/studio.html`) directly into the compiled binary via `include_str!`.
Served at `GET /studio` (`GET /` redirects to `/studio`), it uses:
- `POST /v1/sql` for the SQL & Hybrid Workbench
- `POST /v1/collections/:name/explain` + `POST /v1/collections/:name/search` for the live
  3-regime Plan Inspector
- `GET /v1/collections/:name/sample?limit=...` (backed by `Collection::sample_points`) for the
  pure-JS 2D PCA Vector Space Explorer
- `POST /v1/collections/:name/compact` and `GET /metrics` for Storage/Compaction and Prometheus
  observability
- `GET /internal/status` and `GET /internal/wal/watermark` for optional `locusdb-cluster` node
  inspection

#### Strategy A — exact SIMD bitmap scan (`s < 5%`)

When the predicate is sparse, "just scan the survivors" wins outright: the bitmap is small, the
result is **exact** (recall = 1.0 by construction), and there is no graph to fall off.

Implementation notes:

- Roaring containers are iterated in word-major order; `trailing_zeros` enumerates set bits with
  no branch per candidate.
- Row gathers use the 64-byte row stride, so a candidate's vector is one or two cache lines.
- The kernel is a 4-way unrolled dot product over `f32x8` with a fused L2 variant; the distance
  metric is monomorphized so there is no per-vector match.
- Prefetching is explicit (`_mm_prefetch`) two candidates ahead — random row access is the only
  real cost here, and it is latency-bound, not FLOP-bound.

At `s = 1%` on 1M vectors this touches ~10k rows ≈ 30 MB of FP32 data for 768d; streaming at
~20 GB/s that is ~1.5 ms, and in practice it is L3-resident for smaller `dim`. Compare with
`ef = 1000` post-filtered HNSW: comparable or worse latency, but **worse recall**.

#### Strategy B — ACORN-1 predicate-aware traversal (`s ≥ 5%`)

ACORN-1 keeps the HNSW graph intact and makes the *predicate* part of the traversal. The key
idea, from the ACORN paper (Patel et al., 2024), is that filtering during traversal causes the
connectivity collapse described in §4.2; the fix is to **expand the neighbourhood by two hops**
and filter the expansion, rather than filtering the immediate neighbours.

Per hop, for the current node `u`:

1. Take `N(u)` (level-0 neighbours, `M` of them, `M0 = 2M` at level 0).
2. If `|N(u) ∩ B| < γ·M` (too few predicate-passing neighbours), expand to
   `N₂(u) = ∪_{v ∈ N(u)} N(v)` and filter that set instead. This restores enough passing edges
   to keep the search connected, at the cost of extra distance computations.
3. Score the expansion, push passing nodes into the candidate heap.
4. Rejected nodes are still used for **routing** (they remain in the graph and their edges are
   followed), they are simply never emitted as results.

```text
naive pre-filter (s=1%)            ACORN-1 2-hop (s=1%)
  u ──► (99% pruned)                 u ──► v1 ──► w1 ✓
   │                                  ├──► v2 ──► w2 ✓
   └── 2 reachable nodes              ├──► v3 ──► w3 ✓
       search dies                    └──► v4 ──► w4 ✓
                                      4× edges, still connected
```

The `γ` threshold (internal seed `γ = 0.25`) is the only new knob. `γ = 1` degenerates to plain
pre-filtering; `γ = 0` degenerates to post-filtering. It is an engine-internal constant rather
than a `CollectionConfig` field; the implementation may tune it per collection from the observed
selectivity distribution and degree histogram.

Recall is then recovered by **exact rescoring**: ACORN returns `top_k · rescore_factor` survivors
(`CollectionConfig::rescore_factor`, default 4 via `DEFAULT_RESCORE_FACTOR`, overridable per
query via `SearchRequest::rescore_factor`), whose full-precision rows are gathered from the slab
and rescored with the SIMD kernel before truncation. Approximate scores are never returned to the
user when FP32 is available.

#### The planner's cost model

The planner minimizes expected work subject to a recall floor:

```text
C_exact(s)  = |B| · d · c_simd
C_acorn(s)  = ef(s) · d · c_graph · (1 + β / √s) · (1 + rescore_factor)

ef(s)       = clamp(k / s, ef_min, ef_max)          // only for the post-filter path
choose argmin C over {exact, acorn, post_filter}    // post_filter is kept as a fallback,
                                                   // never selected when s < 10%
```

Constants `c_simd`, `c_graph`, `β` are calibrated once per process by a micro-probe (a 1k-row
scan and a 1k-hop traversal on a synthetic graph) and then adjusted with an EWMA of observed
per-query timings. This keeps the crossover honest across hardware (a laptop with AVX2 and a
server with AVX-512 have different `c_simd`) instead of hard-coding a magic 5%.

The 5% default is the *seed* for the model, and the model is allowed to disagree — but the
strategy is always **exact below 5%**, because at that point exactness is cheaper than the
approximation, and being exact removes an entire class of recall bugs.

### 4.4 Why this is the right decomposition

| Selectivity | Strategy | Recall | Why |
| --- | --- | --- | --- |
| < 5% | Exact SIMD bitmap scan | 1.0 (exact) | Survivor set is small; graph is unnecessary |
| 5–50% | ACORN-1 + exact rescore | ~0.95+ | Graph stays connected; 2-hop expansion costs little |
| > 50% | ACORN-1 (γ rarely triggers) | ~0.98 | Near-unfiltered behaviour, filter is nearly free |

The important property is that the two strategies fail in *different* regimes, so the planner
never has to defend a single strategy across the whole selectivity axis.

---

## 5. Bottleneck 2 — Memory Footprint and the p99 Latency Cliff

### 5.1 Where the memory goes

For 1M × 768d FP32, the raw vectors alone are 3.07 GB. Add HNSW level-0 adjacency
(`M0 = 32` neighbours × 4 B = 128 B/node → 128 MB), ids, and metadata, and a naive design is
~3.4 GB plus allocator overhead. That is the difference between "runs on a 4 GB edge box" and
"needs a 16 GB instance", and it is also the difference between p50 and p99 (see §5.4).

LocusDB's tiering:

```text
                 ingest
                   │
                   ▼
        ┌──────────────────────┐
        │ FP32 canonical slab  │  mmap, 64B rows, source of truth
        └──────────┬───────────┘
                   │ quantize (once, off hot path)
        ┌──────────┴───────────┐
        ▼                      ▼
┌───────────────┐      ┌───────────────┐
│ SQ8 codes     │      │ BQ1 codes     │
│ 4× smaller    │      │ 32× smaller   │
└───────────────┘      └───────────────┘
```

| Config | 1M × 768d resident | Notes |
| --- | --- | --- |
| FP32 only | 3.07 GB | Ground truth, rescoring |
| + SQ8 | 3.84 GB | Search tier; FP32 pages can be `madvise(DONTNEED)` |
| + BQ1 | 3.94 GB | Candidate generation, 96 MB working set |
| BQ1 + SQ8, FP32 on disk | ~0.86 GB | `mmap` + demand paging; rescoring faults in pages |

The last row is the interesting one: with BQ1 candidates and SQ8 verification, the FP32 slab can
stay on disk and be paged in only for the `k · oversample` finalists. Resident set drops below
1 GB for a 3 GB dataset, and because the rescoring access pattern is *sequential-ish within a
small candidate set*, the page faults are bounded and predictable.

### 5.2 SIMD kernels

- **AVX2** (x86-64): `f32x8` dot, L2², cosine (pre-normalized → dot), 4-way unrolled, FMA.
- **AVX-512** when available: `f32x16`, masked tails, no scalar epilogue.
- **NEON** (aarch64): `float32x4_t`, 4-way unrolled, pairwise `vaddvq_f32` reduction.
- **Scalar fallback** for other targets, same trait, selected once via `is_x86_feature_detected!`
  at startup (not per call).
- **SQ8 kernels** use `_mm256_maddubs_epi16`-style integer dot products with a per-row scale and
  bias, accumulated in `i32` and dequantized once per candidate.
- **BQ1 kernels** use XOR + `popcount` (Hamming) on `u64` words; 768d = 12 words = 12 XOR+popcnt
  per candidate, i.e. hundreds of millions of candidates/second/core.

All kernels operate on rows at `row_stride`, so no kernel needs to handle unaligned straddles.

### 5.3 Quantization + oversampled rescoring

The standard recipe, made explicit:

```text
1. candidates = BQ1 Hamming top-(k · rescore_factor)  // 32× compression, ~1 pass over codes
2. verify     = SQ8 distance on candidates            // 4× compression, cheap, accurate
3. finalists  = FP32 exact distance on top-(k · 2)    // mmap-resident or paged in
4. return     = top-k by exact score
```

`rescore_factor` defaults to 4 (BQ1 is noisy) and the planner raises it (e.g. 8) when the
score distribution is low-margin. Because step 3 only touches `2k` rows, the FP32 slab is read
at ~`2k·dim·4` bytes per query — for `k = 10`, 768d, that is 61 KB, i.e. L2-resident.

**Error bound.** SQ8 with per-dimension affine quantization has max per-component error
`(max−min)/510`; for unit-normalized embeddings this keeps cosine error `< 1e-3` in practice,
which is below the score gaps that matter for ranking. BQ1 is *not* used for final ranking,
only for recall-oriented candidate generation, because sign-only codes lose magnitude.

### 5.4 The p99 cliff, and why it disappears

p99 regressions in vector databases usually come from one of five sources. Each is addressed
structurally rather than tuned away:

| Source | Symptom | LocusDB mitigation |
| --- | --- | --- |
| Per-vector allocation | p99 spikes under churn, fragmentation | One slab, `row_stride` addressing, no `Vec<Vec<_>>` |
| Compaction / rebuild | multi-second stalls | Snapshots are immutable `mmap`; deletes are tombstones; rebuild happens into a new generation and is swapped by manifest rename |
| Writer convoy | readers starve or writers starve | Bounded batch locking + write-intent admission control (§6) |
| Page faults on cold data | first-query latency spikes | `MAP_POPULATE` on hot sections, `madvise(WILLNEED)` on the rescoring window |
| Heap growth in query path | GC-like pauses | Query path is allocation-free after warmup; bounded heaps are stack/arena allocated per worker |

The measurable claim: p99/p50 ratio should stay **< 3×** across all selectivity buckets
**[target]**, including during sustained ingest. That ratio, not absolute QPS, is the number the
benchmark harness gates on.

---

## 6. Concurrency Model

### 6.1 Locking

```text
            ┌──────────────────────────────────────────────┐
readers ───►│ parking_lot::RwLock<CollectionState>         │◄─── writer (single)
 (many)     │  · slab handle (immutable during generation) │
            │  · graph (append + local repair)             │
            │  · Roaring liveness / tombstones             │
            │  · BM25 postings                             │
            └──────────────────────────────────────────────┘
```

- **MRSW, single writer.** All mutations funnel through one writer task; this removes the need
  for cross-writer coordination and makes LSN assignment trivially monotonic.
- **`parking_lot::RwLock`** rather than `std`: smaller footprint, no poisoning, adaptive spinning,
  and a fair-ish queue that avoids the classic reader-stampede pathology.
- **Batch-scoped write lock (`collection.rs::upsert_batch`).** Records are validated lock-free,
  pre-normalized in parallel via `rayon::into_par_iter()` for `Metric::Cosine`, and then inserted
  under the `parking_lot::RwLock` write lock in **256-row chunks** (`BATCH_CHUNK_SIZE = 256`).
  Releasing the lock between chunks lets concurrent readers interleave instead of hitting
  multi-second tail spikes; `maybe_auto_compact()` runs once after the full batch completes.
- **No lock held across I/O on batch prep.** Validation and cosine normalization happen before
  acquiring the write lock. WAL `fsync` happens inside `upsert_internal` when
  `wal_sync_on_write` is enabled; snapshot checkpointing writes to a temporary sibling file and
  atomically swaps `manifest.json`.
- **Read path is snapshot-consistent.** Each query holds a read guard over `CollectionInner` for
  the duration of lookup and rescoring, so concurrent writers cannot perturb an in-flight query's
  view. Tombstoned IDs remain routable graph hops and are excluded from emitted results.

### 6.2 Thread pools

```text
Tokio runtime (network, timers, cancellation)
        │  spawn_blocking / dedicated handle
        ▼
rayon pool (CPU-bound search, N = physical cores)
        │
        ├── dense branch  (HNSW/ACORN or bitmap scan)
        └── lexical branch (BM25 WAND)
```

- **Never run search on a Tokio worker.** A 5 ms search would stall the reactor; instead the
  handler awaits a `spawn_blocking` (or a `rayon::spawn` bridged by a oneshot) and the reactor
  keeps accepting connections.
- **Isolated rayon pool** (`ThreadPoolBuilder::new().num_threads(cores).build()`), not the global
  pool, so the engine cannot be starved by unrelated `par_iter` users (including the Python
  extension's host process).
- **Per-query parallelism is bounded.** Single-query parallelism only above `live_count >
  parallel_threshold` (default 50k); below that, intra-query parallelism costs more in
  coordination than it saves. Concurrency across queries is preferred to concurrency within one.
- **Backpressure.** A semaphore limits in-flight queries to `2 × cores`; excess requests queue
  with a deadline rather than thrashing the cache.

### 6.3 PyO3 and the GIL

```rust
// Search never holds the GIL.
py.allow_threads(|| engine.search(&query))
```

- Every engine call that can take >100 µs is wrapped in `allow_threads`, so Python threads and
  `asyncio` loops keep running during a search.
- Results are converted to Python objects **after** re-acquiring the GIL, in one batch, to avoid
  per-row GIL round-trips.
- Ingest accepts buffer-protocol objects (`numpy.ndarray`) and copies straight into the slab,
  avoiding an intermediate `Vec<f32>`; the copy happens with the GIL released.
- PyO3 0.22 extension module built with `maturin` (`crates/locusdb-py`, `requires-python = ">=3.9"`).
  The crate is deliberately excluded from the default Cargo workspace so `cargo build/test
  --workspace` never needs a Python linker; `maturin develop` builds it against the active
  interpreter.

---

## 7. Durability: WAL + Snapshots

Byte-level detail lives in [`WAL_FORMAT.md`](./WAL_FORMAT.md). The architectural contract:

1. **Ack implies durable.** A write returns only after its WAL frame is `fsync`'d.
2. **Group commit.** `WalStorage::append_batch` coalesces concurrent writers into one `fsync`
   per batch (`CollectionConfig::wal_sync_on_write`, default true); throughput scales with
   batch size, not with fsync latency.
3. **Recovery is replay, not repair.** On startup: load the newest valid snapshot, then
   `WalStorage::replay_from(snapshot.lsn + 1)` replays WAL frames with `lsn > snapshot.lsn`.
   A torn tail is detected by CRC32 and truncated — the file is never rewritten in place.
4. **Snapshots are immutable.** A checkpoint writes a new generation (`snapshot.<gen>.locus`),
   fsyncs it, then atomically renames a `MANIFEST` file. Readers holding the old generation keep
   it mapped until they drop it; the old file is unlinked (POSIX) or deleted on last close
   (Windows) after the rename.

The frame wire layout (`WAL_MAGIC = 0x4C58`, `WAL_HEADER_LEN = 19`) and op tags
(`WalOp::Insert = 1`, `WalOp::Delete = 2`, `WalOp::Checkpoint = 3`) are frozen in
`locusdb-core::types`; `WalEntry.payload` is opaque bytes at the storage layer, with the versioned
payload encoding defined in [`WAL_FORMAT.md`](./WAL_FORMAT.md).

```text
startup:
  read MANIFEST ──► snapshot.<gen>.locus ──► mmap ──► validate header/trailer CRC
       │
       └──► wal.<gen>.wal ──► scan frames ──► verify CRC ──► truncate torn tail
                                              └──► replay lsn > snapshot.lsn
```

---

## 8. Hybrid Search and Fusion

Dense and lexical scores are not comparable (cosine similarity in `[-1, 1]` vs unbounded BM25).
When `SearchRequest` carries both `vector` and `text`, `SearchRequest::fusion` selects how the
two rankings are combined:

```text
FusionStrategy::Rrf { k }   (default: k = 60)
    RRF(d) = Σ_i 1 / (k + rank_i(d))                  rank_i is 1-based, over the dense and
                                                      BM25 branches (documents absent from a
                                                      branch contribute 0)

FusionStrategy::Linear { alpha }                      alpha ∈ [0, 1]
    Linear(d) = α · norm(dense(d)) + (1 − α) · norm(bm25(d))
                norm = min-max normalization over that branch's returned candidate window
```

- **RRF is the default** (`k = 60`, the standard TREC constant): it only needs ranks, has one
  interpretable constant, and is robust when the branches disagree about scale.
- **Linear** exists for workloads where score magnitude carries signal. Because `norm` is
  min-max over the returned window, `alpha` is only comparable at a fixed candidate depth.
- Each branch returns `top_k · rescore_factor` candidates (default 4×) so fusion has enough
  overlap to work with; truncating to `top_k` before fusion throws away exactly the documents
  RRF is meant to lift.
- Ties break by dense score, then by ascending external `id` (deterministic output, stable
  pagination).
- Filters apply to both branches *before* fusion when the planner decides they are cheap, and at
  fusion time otherwise. The residual predicate is always re-checked at fusion, so a filter can
  never be bypassed by a branch's approximation.

BM25 itself uses WAND with block-max skipping and the standard `k1 = 1.2`, `b = 0.75` defaults.

---

## 9. SQL Query Engine (`crates/locusdb-core/src/sql/`)

LocusDB embeds a **zero-dependency, hand-written SQL engine** inside `locusdb-core` (exposed via
the `LocusDbSql` trait on `LocusDb`, `POST /v1/sql` in `locusdb-server`, and `db.sql(...)` in
`locusdb-py`). It avoids external parser generators and compiles directly to the native
`FilterExpr` + `SearchRequest` pipeline, so SQL queries automatically inherit the Roaring bitmap
planner, ACORN-1 filtered traversal, SIMD kernels, and BM25/RRF hybrid fusion.

```text
SQL string
   │
   ▼  lexer.rs::lex()          (pgvector ops, -- comments, escaped '', line/col spans)
Vec<Token>
   │
   ▼  parser.rs::parse_sql()   (recursive-descent, AND > OR precedence, parens)
ast::Statement
   │
   ▼  executor.rs::execute_sql()
   ├── SHOW COLLECTIONS | CREATE COLLECTION | DROP COLLECTION | DELETE ... WHERE id = N
   └── SELECT ... FROM <col> [WHERE ...] [ORDER BY ...] [USING ...] [LIMIT N] [EF_SEARCH M]
          │
          ├── validate_vector_op(collection.metric, op)
          ├── extract_text_matches(where_expr) -> SearchRequest.text
          └── Collection::search(&SearchRequest) -> SqlResult::Rows
```

| Module | Responsibilities & Key Symbols |
| --- | --- |
| `sql/mod.rs` | Public re-exports and `LocusDbSql::sql(&self, query: &str)` extension trait |
| `sql/ast.rs` | `Statement`, `CreateCollectionStmt`, `SelectStmt`, `SelectItem`, `OrderBy::{Vector, Bm25}`, `VectorOp::{L2, Cosine, Dot}`, `FusionSpec::{Rrf, Linear}` |
| `sql/lexer.rs` | Hand-written tokenizer (`lex`, `Token`, `TokenKind`) handling `L2Op` (`<->`), `CosineOp` (`<=>`), `DotOp` (`<#>`), comparisons (`=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`), `--` comments, single-quoted strings with `''` escaping, ints, floats, booleans, and brackets |
| `sql/parser.rs` | Recursive-descent parser (`parse_sql`) supporting `SHOW COLLECTIONS`, `CREATE COLLECTION <name> (DIM N, METRIC '...', QUANTIZATION '...')`, `DROP COLLECTION <name>`, `DELETE FROM <col> WHERE id = <u64>`, and `SELECT` with flexible optional clauses (`WHERE`, `ORDER BY`, `USING RRF(k=60)` / `USING LINEAR(alpha=0.7)`, `LIMIT`, `EF_SEARCH`). Enforces `AND` tighter than `OR` with parenthesized grouping and `IN (...)` lists. |
| `sql/executor.rs` | Compiles `Statement::Select` to `SearchRequest`: checks metric-operator compatibility (`<->` L2, `<=>` cosine, `<#>` dot), extracts `text MATCH '...'` sentinel markers (`__text_match__`) into `SearchRequest.text` (stripping them from `AND` filter trees), defaults dual-branch queries to `FusionStrategy::Rrf { k: 60 }`, and projects `id`, `score`/`distance`, `text`, `metadata`, or named metadata keys into `SqlResult::Rows`. |

---

## 10. Distributed Cluster Layer (`crates/locusdb-cluster/`)

`locusdb-cluster` adds horizontal sharding, primary-replica WAL replication, parallel
scatter-gather search, and automatic failover on top of unmodified `locusdb-core` shard instances.
Every shard node runs its own WAL-backed `LocusDb` behind an Axum HTTP server (`ShardNode`), while
stateless `ClusterCoordinator` instances route reads and writes.

```text
                        Client (HTTP /v1/*)
                                │
                                ▼
               ┌─────────────────────────────────┐
               │       ClusterCoordinator        │
               │  ShardRouter (Jump / HashRing)  │
               │  global merge & dense+sparse    │
               │  RRF / Linear fusion            │
               └───────┬─────────────────┬───────┘
                       │ shard 0         │ shard 1
            ┌──────────┴───────┐  ┌──────┴──────────┐
            │ Primary (W/R)    │  │ Primary (W/R)   │
            │ LocusDb + WAL    │  │ LocusDb + WAL   │
            │ ReplicationLog   │  │ ReplicationLog  │
            └──────────┬───────┘  └──────┬──────────┘
         GET /internal/wal/since/{lsn}   │  (async pull loop)
                       ▼                 ▼
            ┌──────────────────┐  ┌─────────────────┐
            │ Replica(s) (R)   │  │ Replica(s) (R)  │
            │ LocusDb          │  │ LocusDb         │
            │ ReplicaState     │  │ ReplicaState    │
            │ (wait_for_lsn)   │  │ (wait_for_lsn)  │
            └──────────────────┘  └─────────────────┘
```

### 10.1 Sharding & Routing (`router.rs`)

`ShardRouter` supports two strategies selected by `RouterStrategy`:

- **Jump Consistent Hash (`jump_consistent_hash` / `jump_shard_for_id`):** Lamping & Veach (2014)
  with SplitMix64 pre-hashing (`mix_u64`). Runs in $O(\ln N)$ time and $O(1)$ memory; growing from
  $N$ to $N+1$ shards moves only $\approx 1/(N+1)$ of keys, exclusively to the new shard $N$.
- **Virtual-Node Hash Ring (`ConsistentHashRing`, `DEFAULT_VNODES_PER_SHARD = 128`):**
  `BTreeMap<u64, u32>` ring using FNV-1a + SplitMix64 (`hash_bytes`). Supports arbitrary shard
  addition/removal and clockwise distinct-replica placement (`replicas_for_key`) for replication
  factor $R$.

### 10.2 LSN-Ordered WAL Streaming Replication (`replication.rs`)

- **Primary side (`ReplicationLog`):** Append-only NDJSON-backed log assigning strictly monotonic
  LSNs (`1, 2, 3, ...`) to `ReplicatedOp::{CreateCollection, DropCollection, Upsert, Delete}`.
  Serves incremental pulls via `GET /internal/wal/since/:lsn?limit=N` (`since()` uses
  `partition_point` for $O(\log L)$ cursor seeks) and watermarks via `GET /internal/wal/watermark`.
- **Replica side (`ReplicationPuller` + `ReplicaState`):** Background Tokio task polls the primary
  (`DEFAULT_POLL_INTERVAL = 50 ms`, `DEFAULT_REPLICATION_BATCH_SIZE = 256`), applies entries
  idempotently inside `spawn_blocking` (`apply_entry`), atomically persists `applied_lsn` to
  `replica_state.json`, and wakes waiting readers.
- **Read-your-writes / bounded staleness (`wait_for_lsn`):** Both `ReplicationLog` and
  `ReplicaState` expose race-free `wait_on_atomic_lsn` using `AtomicU64` + `tokio::sync::Notify`
  (registering `notified().enable()` *before* re-checking the atomic to prevent lost wakeups).
  Writes return per-shard LSNs (`lsn_vector`), which clients pass back as `min_lsn` /
  `min_lsn_vector` on subsequent reads without forcing synchronous write stalls.

### 10.3 Scatter-Gather Search, Global Fusion & Failover (`coordinator.rs`, `node.rs`)

- **Partitioned writes & O(1) point ops:** `upsert_batch` partitions records by consistent hash
  and fans out per-shard batches in parallel via `tokio::task::JoinSet`; `get` and `delete` route
  directly to the owning shard.
- **Global hybrid fusion:** For hybrid queries (both `vector` and `text` set), running RRF locally
  on each shard breaks global top-`k` ranking because per-shard ranks are not comparable across
  different candidate pools. Instead, `ClusterCoordinator::search` executes two parallel
  scatter-gather branches (`tokio::join!`) with `candidate_k = max(top_k * 4, 64)`—one dense-only,
  one sparse-only—merges each globally via `merge_hits`, and then runs `fuse_global_hits` with
  exact global `RRF` or `Linear` fusion.
- **Read preference & failover:** `ReadPreference::{PrimaryOnly, PreferReplica, RoundRobin}`
  orders candidate node URLs per shard. On retryable failures (network errors / remote 5xx),
  `ClusterCoordinator` automatically logs a warning and fails over to the next healthy replica
  and finally to the shard's primary.
- **CLI binary (`main.rs`):** `locusdb-cluster node --role primary|replica ...` and
  `locusdb-cluster coordinator --shards primary+replica1,...`.

---

## 11. Failure Modes and Behaviour

| Failure | Detection | Behaviour |
| --- | --- | --- |
| Torn WAL tail (`SIGKILL` mid-write) | CRC32 mismatch or short frame | Truncate at last valid frame; log the byte range |
| Corrupt WAL mid-file | CRC32 mismatch with valid frames after it | Refuse to start; require `--repair` (truncate at corruption) |
| Corrupt snapshot | Header/trailer CRC mismatch | Fall back to previous generation, then WAL replay |
| Manifest missing | ENOENT | Scan for newest valid `snapshot.*.locus`, rebuild manifest |
| OOM during ingest | allocation failure | Reject batch before WAL append; no partial state |
| Query deadline exceeded | deadline check between hops | Return partial results flagged `partial=true` (or error, configurable) |
| Dimension mismatch | validation | `InvalidArgument`, batch rejected atomically |

---

## 12. Trade-offs

| Decision | Alternative | Why we chose this | Cost we accept |
| --- | --- | --- | --- |
| Single writer, MRSW | Multi-writer with per-row locks | LSN monotonicity, atomic batches, no deadlock surface | Write throughput capped by one core + fsync |
| `parking_lot::RwLock` | Lock-free / epoch reclamation | Far simpler, predictable, no memory reclamation hazard | Read lock is a shared cache line (contention at very high core counts) |
| Immutable `mmap` snapshots | In-place update / LSM | Zero-copy, crash-safe, readers never block on compaction | Write amplification on checkpoint; file-per-generation disk usage |
| Exact scan below 5% | Always ACORN | Recall = 1.0, removes a class of bugs, often faster | Latency grows linearly with `|B|` near the threshold |
| SQ8 + BQ1 tiers | Product quantization | Trivial to implement correctly, no codebook training, fast kernels | PQ has better compression/recall at 8–16 bytes/vector |
| Rank fusion (RRF default, linear option) | Learned / weighted score fusion | No training data, robust across corpora, one parameter; linear escape hatch when score magnitude matters | RRF ignores score margins; linear min-max is window-dependent |
| No async in core | Async engine | Deterministic tests, no runtime in the Python wheel | Adapters must bridge sync/async (`spawn_blocking`) |
| Group-commit `fsync` per batch | `fsync` per row / async WAL | Durability without per-row syscall cost | Up to one batch of writes lost on power failure if the OS lies about flush |

---

## 13. Interview Q&A Reference

**Q: Why not just always use ACORN?**
Because below ~5% selectivity the exact scan is both faster *and* exact. ACORN still pays for
graph traversal and 2-hop expansion; when the survivor set is 10k rows, a linear SIMD scan over
the bitmap beats it and has recall 1.0. The planner picks per query, so we get the best of both.

**Q: How do you know the filter's selectivity before running the query?**
The filter is resolved to a `RoaringBitmap` first (it is a bitmap intersection over per-field
indexes, typically microseconds), so `s = |B| / live_count` is exact, not estimated. The bitmap
is also the input to the exact-scan strategy, so the work is not wasted.

**Q: Isn't holding a read lock for the whole query bad for writer latency?**
Queries are short (sub-millisecond to a few ms) and the writer is batch-scoped, so the lock is
held for one batch application, not one row. Write-intent admission control stops new readers
from jumping the queue, which bounds writer wait to roughly one query duration.

**Q: What happens if the process is `SIGKILL`ed mid-`fsync`?**
The frame may be partially on disk. On restart the CRC32 fails or the frame is short, and the
recovery state machine truncates at the last valid frame boundary. Since a write is only
acknowledged after `fsync` returns, no acknowledged write is lost.

**Q: Why 64-byte row alignment instead of 32?**
64 B is the cache line on both x86-64 and most aarch64 parts. Aligning rows to it means a
candidate's vector never straddles two lines, and AVX-512 (64 B) loads are naturally aligned.
The padding cost is `≤ 63 B` per row, i.e. <2% for `dim ≥ 32`.

**Q: Why is p99/p50 a better gate than mean QPS?**
Mean QPS hides the stalls that users feel. A compaction pause or a lock convoy barely moves the
mean but doubles p99. We gate on the ratio across selectivity buckets and during ingest, which
forces the design (immutable snapshots, batch locks, no query-path allocation) rather than
micro-optimizations.

**Q: How do you keep ACORN recall high without exploding `ef`?**
Two-hop expansion keeps the traversable subgraph connected at low selectivity, and exact FP32
rescoring of `top_k · rescore_factor` survivors (default 4×) fixes ranking. We do not need
`ef = k/s` because we are not relying on the unfiltered candidate list to contain the answers.

**Q: Why RRF by default instead of normalizing scores?**
Min-max or z-score normalization is corpus- and query-dependent and unstable with outliers.
RRF only needs ranks, has one interpretable constant (`k = 60`), and is robust when the two
branches disagree about scale. `FusionStrategy::Linear { alpha }` remains available when score
magnitude carries signal; its min-max normalization is over the returned window, which is why
it is not the default.

**Q: Where does the Python SDK differ from the server?**
Only in transport. Both construct the same `locusdb-core` engine; the Python extension holds the
engine in-process and releases the GIL around calls, the server holds it behind an `Arc` and
bridges to Tokio. Feature parity is enforced by shared integration tests.

**Q: What is the biggest remaining weakness?**
Write throughput: one writer plus `fsync` caps ingest at roughly `batch_size / fsync_latency`
rows/s, and checkpointing rewrites the full slab. A future LSM-style delta segment would fix
both, at the cost of read-path complexity.

---

## 14. Appendix — Defaults

### 12.1 `CollectionConfig` (public contract)

Source of truth: `crates/locusdb-core/src/types.rs`.

| Field | Default | Notes |
| --- | --- | --- |
| `name` | required | non-empty |
| `dimension` | required (> 0) | fixed per collection; 1–4096 supported |
| `metric` | `Cosine` (`cosine`) | `cosine`, `dot` (negative inner product), `l2` (squared) |
| `quantization` | `Fp32` (`fp32`) | `fp32`, `sq8` (4×), `binary` (32×) |
| `hnsw.m` | 16 | level-0 degree `2 * m` |
| `hnsw.ef_construction` | 200 | build-time beam |
| `hnsw.ef_search` | 64 | runtime beam; planner may raise, `SearchRequest` can override |
| `rescore_factor` | 4 (`DEFAULT_RESCORE_FACTOR`) | FP32 rescore oversampling for quantized search |
| `filter_exact_threshold` | 0.05 (`DEFAULT_FILTER_EXACT_THRESHOLD`) | selectivity below which filtered queries use exact SIMD bitmap scan |
| `wal_sync_on_write` | true | `fsync` before acknowledgement; tests may disable |

### 12.2 `SearchRequest` defaults

| Field | Default | Notes |
| --- | --- | --- |
| `top_k` | 10 | `k` in this document |
| `ef_search` | `None` | inherits `hnsw.ef_search` |
| `rescore_factor` | `None` | inherits collection `rescore_factor` |
| `fusion` | `Rrf { k: 60 }` | alternative: `Linear { alpha }` |
| `include_metadata` | true | attach `Metadata` map to hits |
| `include_text` | false | attach source document text to hits |
| `filter` | `None` | `FilterExpr` evaluated to a `RoaringBitmap` |

### 12.3 Engine-internal / target constants (not in `CollectionConfig`)

| Constant | Target default | Notes |
| --- | --- | --- |
| ACORN `γ` | 0.25 | 2-hop expansion trigger; internal seed, tunable |
| Write batch granularity | 1024 rows / 4 MiB | write-lock acquisition scope |
| Intra-query parallelism threshold | 50k live vectors | below this, parallelism is across queries |
| Query backpressure | `2 × cores` | in-flight query semaphore |
| BM25 `k1` / `b` | 1.2 / 0.75 | Okapi defaults |
| WAL frame header | 19 B (`WAL_HEADER_LEN`) | magic `0x4C58` (`WAL_MAGIC`); see [`WAL_FORMAT.md`](./WAL_FORMAT.md) |
