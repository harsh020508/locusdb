# LocusDB Launch Kit — Proof of Work

All numbers below are measured values from [`bench_results.json`](../bench_results.json) and
[`bench_baselines.json`](../bench_baselines.json) (see also [`docs/BENCHMARKS.md`](./BENCHMARKS.md)
and [`README.md`](../README.md)). No number is estimated or invented.

**Test environment:** AMD Ryzen 5 7235HS (4C/8T, AVX2+FMA), 23.7 GiB RAM, Windows 11,
Rust 1.100.1 (`stable-x86_64-pc-windows-gnu`, `--release`).

**Datasets (synthetic, disclosed):**
- `synthetic_clustered_10000x128` — 10,000 vectors, 128d, Cosine, 200 queries
- `synthetic_multi_intent_400x128` — 400 docs, 160 queries
- `synthetic_clustered_10000x768` — 10,000 vectors, 768d, Cosine, 200 queries (FAISS 1.16.1 baseline)

External 1M datasets (SIFT-1M, Cohere-1M) and BEIR are not yet downloaded on this machine.

---

## 1. X (Twitter) Thread — 5 Tweets

### Tweet 1 — Hook / Problem
> I built a vector database in Rust from scratch. It targets the two things that break most vector DBs in production:
> 1. Filtered search recall collapse at low selectivity
> 2. Memory + p99 latency under load
>
> Measured results below. 🧵
>
> **Attach:** `docs/charts/filtered_recall_collapse.png`

### Tweet 2 — Bottleneck #1: Filtered Search Recall Collapse
> The hard problem: post-filtering HNSW collapses when a metadata filter keeps 0.5%–10% of rows.
>
> Measured Recall@10 on 10k × 128d synthetic clustered vectors:
> • 0.5% selectivity: post-filter 0.0020 → LocusDB 1.0000
> • 2.0% selectivity: post-filter 0.0145 → LocusDB 1.0000
> • 10% selectivity: post-filter 0.0775 → LocusDB 0.9985
>
> Now head-to-head vs FAISS `IndexHNSWFlat` (10k × 768d, same HNSW config):
> • 0.5% selectivity: FAISS 4× post-filter 0.0225 → LocusDB 1.0000 (2,301 QPS)
> • 10% selectivity: FAISS 4× post-filter 0.3005 → LocusDB 0.9750
> • 50% selectivity: v0.1.0 0.2080 → v0.2.0 0.2790 → v0.3.0 **0.5890** (beats FAISS 4× 0.3655 by +61%!)
>
> **Attach:** `docs/charts/filtered_recall_collapse.png` and `docs/charts/faiss_filtered_comparison.png`

### Tweet 3 — The Fix: RoaringBitmap Adaptive Planner + ACORN-1
> How LocusDB fixes it:
> • Below 5% selectivity → exact scan over a RoaringBitmap filter bitmap (recall 1.0, p99 0.006 ms at 0.5%, 0.039 ms at 2%)
> • Above 5% → ACORN-1 predicate-aware HNSW with 2-hop expansion + exact rescoring
>
> The planner picks the strategy per query. At 50% selectivity ACORN-1 holds 0.9685 recall vs 0.4355 post-filter (p99 0.202 ms).
>
> **Attach:** `docs/charts/filtered_recall_collapse.png`

### Tweet 4 — Bottleneck #2: SIMD + Quantization for Memory & Latency
> Memory/latency side:
> • AVX2+FMA SIMD vs scalar: 4.37× at 768d (0.1056 µs vs 0.4615 µs); 2.67×–4.37× across 64d–1536d
> • SQ8: 4.00× memory savings (4.88 MB → 1.22 MB), Recall@10 1.0000 with FP32 rescoring
> • Binary: 32.00× savings (0.15 MB), p50 0.644 ms, p99 0.771 ms, 1,589.2 QPS, Recall@10 0.4820 (128d)
> • 768d LLM-scale (10k vectors): BQ1 32× slab (29.30 MB → 0.92 MB), rf=16 Recall@10 0.6835 @ 468.5 QPS; rf=32 Recall@10 0.8830 @ 300.9 QPS — matches FP32 ef=320 (0.8830) at 32× less quantized RAM
> • 768d SQ8 4× slab (7.32 MB): Recall@10 0.4155 @ 788.3 QPS; FP32 ef=64: 0.4155 @ 774.8 QPS
>
> **Attach:** `docs/charts/simd_speedup.png` and `docs/charts/quantization_768d_llm.png`

### Tweet 5 — Hybrid Retrieval + Durability + Repo
> One more thing: dense ANN + BM25 share the same filter bitmaps, with in-process RRF fusion.
> Hybrid nDCG@10 across intent types: RRF 0.6436–0.9054; ambiguous queries 0.9054 vs dense 1.0000 / BM25 0.3074.
> Durability: 256 B torn WAL tail → 0 lost records, 6,000 verified (replay 3,651.44 ms, cold boot 4,058.86 ms).
>
> Code: Rust engine (v0.3.0) with 3-regime cost-based planner, embedded Web Studio (`/studio`), pgvector-style SQL engine, consistent-hash sharding + WAL replication (`locusdb-cluster`), PyO3 Python bindings (maturin, GIL released on search), HTTP + gRPC server. Synthetic benchmarks disclosed.
> https://github.com/harsh020508/locusdb
>
> **Attach:** `docs/charts/hybrid_ndcg.png`

---

## 2. LinkedIn Engineering Post

**Title: Building a vector database that doesn't lose recall when you filter**

Most vector databases work well on unfiltered ANN benchmarks and then fall apart on the two
things real applications ask for: metadata-filtered retrieval and a predictable memory/p99 budget.

I built LocusDB in Rust to attack both directly. It is pre-1.0, and every number below is
measured on `bench_results.json` (10k × 128d synthetic clustered vectors, AMD Ryzen 5 7235HS,
AVX2+FMA, release build; datasets are synthetic and disclosed).

**Problem 1 — Filtered search recall collapse.**
Post-filtering a top-K ANN list fails as selectivity drops. Measured Recall@10 (10k × 128d):

| Selectivity | Post-filter recall | LocusDB recall | LocusDB p99 |
| --- | --- | --- | --- |
| 0.5% | 0.0020 | 1.0000 | 0.006 ms |
| 2.0% | 0.0145 | 1.0000 | 0.039 ms |
| 10.0% | 0.0775 | 0.9985 | 1.415 ms |
| 50.0% | 0.4355 | 0.9685 | 0.202 ms |

The fix is an adaptive query planner: below 5% selectivity it runs an exact SIMD scan over a
RoaringBitmap filter bitmap; above 5% it uses ACORN-1 predicate-aware HNSW with 2-hop expansion
and exact rescoring.

Head-to-head vs FAISS `IndexHNSWFlat` on 10k × 768d (same HNSW config, exact NumPy ground truth):

| Selectivity | LocusDB recall | FAISS top-k | FAISS 4× |
| --- | --- | --- | --- |
| 0.5% | 1.0000 | 0.0050 | 0.0225 |
| 2.0% | 1.0000 | 0.0150 | 0.0775 |
| 10.0% | 0.9750 | 0.1065 | 0.3005 |
| 50.0% | 0.5890 | 0.3530 | 0.3655 |

In v0.3.0, upgrading to a 3-regime cost-based planner (`exact_bitmap_scan` < 5%, `acorn_1`
5%–35%, `hnsw_oversampled_postfilter` ≥ 35%) lifted 50% selectivity Recall@10 from 0.2080
(v0.1.0) → 0.2790 (v0.2.0) → **0.5890 (v0.3.0)**, beating FAISS 4× post-filtering across every
tested selectivity. It also ships with an embedded zero-CDN dark-mode Web Studio at `/studio`.

**Problem 2 — Memory and latency.**
- AVX2+FMA SIMD vs scalar dot product: 4.37× at 768d (0.1056 µs vs 0.4615 µs); 2.67×–4.37×
  across 64d–1536d.
- Quantization (128d): FP32 4.88 MB / p50 1.335 ms / p99 4.376 ms / 625.6 QPS / Recall@10 0.9995;
  SQ8 1.22 MB (4.00×) / Recall@10 1.0000 with FP32 rescoring; Binary 0.15 MB (32.00×) /
  p50 0.644 ms / p99 0.771 ms / 1,589.2 QPS / Recall@10 0.4820.
- Quantization (768d, 10k vectors): SQ8 7.32 MB (4.00×) / 0.4155 Recall@10 / 788.3 QPS;
  BQ1 0.92 MB (32.00×) / rf=16 0.6835 Recall@10 @ 468.5 QPS / rf=32 0.8830 Recall@10 @ 300.9 QPS
  (matches FP32 `ef=320` control at 0.8830, 29.30 MB).
- Unfiltered 10k × 768d HNSW: LocusDB 0.4155 Recall@10 at p50 1.223 ms / 790.2 QPS vs FAISS
  0.3675 at p50 0.550 ms / 1,708.3 QPS; FAISS leads raw unfiltered speed and build time.

**Also in the engine:** hybrid dense + BM25 retrieval with in-process RRF over shared filter
bitmaps (nDCG@10 0.6436–0.9054 across query intents), CRC32-framed WAL with 0 lost records out
of 6,000 verified after a 256 B torn tail, and a PyO3 Python SDK that releases the GIL during
search and ingestion.

LocusDB is written from scratch in Rust with an embedded Python SDK, an HTTP + gRPC server, and an
architecture doc and byte-level WAL spec. External 1M-scale datasets (SIFT-1M, Cohere-1M) and
BEIR are next on the benchmark roadmap.

If you work on AI infrastructure, search, or ML systems, I'd value feedback on the planner cost
model and the ACORN-1 trade-offs.

---

## 3. Resume Bullets

**SDE / Systems roles**

- Built LocusDB, an embeddable vector + hybrid search database in Rust (PyO3 Python bindings with
  GIL release, Axum HTTP + Tonic gRPC server, CRC32-framed WAL and `mmap` snapshots); achieved
  **0 lost records across 6,000 verified writes** after a 256 B torn WAL tail (replay 3,651.44 ms,
  cold boot 4,058.86 ms).
- Designed an adaptive filtered-search planner (RoaringBitmap exact SIMD scan below 5%
  selectivity, ACORN-1 predicate-aware 2-hop HNSW above it): **Recall@10 1.0000 vs 0.0225** for
  FAISS 4× post-filtering at 0.5% selectivity on 10k × 768d, and **0.9750 vs 0.3005** at 10%
  selectivity; also **0.0020 → 1.0000** at 0.5% on 10k × 128d.
- Implemented AVX2+FMA SIMD dot/L2 kernels (single-threaded) reaching **4.37× speedup at 768d**
  (0.1056 µs vs 0.4615 µs) and SQ8 / 1-bit quantization slabs with FP32 rescoring: **4.00× and
  32.00× vector-memory compression** (29.30 MB → 0.92 MB at 10k × 768d).

**AI / ML Infrastructure roles**

- Built a from-scratch vector + hybrid retrieval engine (dense HNSW/ACORN-1 + BM25 with
  Reciprocal Rank Fusion over shared filter bitmaps), plus a zero-dependency SQL engine and
  consistent-hash sharded cluster with WAL replication, exposed as a PyO3 Python SDK and Rust
  HTTP/gRPC binary; measured **788 QPS SQ8 / 775 QPS FP32** on 10k × 768d embeddings.
- Benchmarked against FAISS `IndexHNSWFlat` on 10k × 768d LLM-scale vectors with exact NumPy
  ground truth: at 0.5%–10% filter selectivity LocusDB raises Recall@10 from **0.0225–0.3005 to
  1.0000–0.9750**; at 50% selectivity improved **0.2080 → 0.2790 → 0.5890** (beating FAISS 4×
  `0.3655` by +61% relative via a 3-regime planner) with remaining bitmap-union latency noted.
- Implemented 768d 1-bit binary quantization with oversampled FP32 rescoring: **32.00× smaller
  quantized slab** (0.92 MB vs 29.30 MB) and **0.8830 Recall@10 at 300.9 QPS** with
  `rescore_factor=32`, matching an FP32 `ef=320` control (0.8830) at ~1/32 the quantized memory.
