# LocusDB Launch Kit — Proof of Work

All numbers below are measured values from [`bench_results.json`](../bench_results.json)
(see also [`docs/BENCHMARKS.md`](./BENCHMARKS.md) and [`README.md`](../README.md)).
No number is estimated or invented.

**Test environment:** AMD Ryzen 5 7235HS (4C/8T, AVX2+FMA), 23.7 GiB RAM, Windows 11,
Rust 1.100.1 (`stable-x86_64-pc-windows-gnu`, `--release`).

**Datasets (synthetic, disclosed):**
- `synthetic_clustered_10000x128` — 10,000 vectors, 128d, Cosine, 200 queries
- `synthetic_multi_intent_400x128` — 400 docs, 160 queries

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
> **Attach:** `docs/charts/filtered_recall_collapse.png`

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
> • Binary: 32.00× savings (0.15 MB), p50 0.644 ms, p99 0.771 ms, 1,589.2 QPS, Recall@10 0.4820
> • FP32 baseline: Recall@10 0.9995, p50 1.335 ms, p99 4.376 ms, 625.6 QPS
>
> **Attach:** `docs/charts/simd_speedup.png` (or `docs/charts/quantization_tradeoff.png`)

### Tweet 5 — Hybrid Retrieval + Durability + Repo
> One more thing: dense ANN + BM25 share the same filter bitmaps, with in-process RRF fusion.
> Hybrid nDCG@10 across intent types: RRF 0.6436–0.9054; ambiguous queries 0.9054 vs dense 1.0000 / BM25 0.3074.
> Durability: 256 B torn WAL tail → 0 lost records, 6,000 verified (replay 3,651.44 ms, cold boot 4,058.86 ms).
>
> Code: Rust engine, PyO3 Python bindings (maturin, GIL released on search), HTTP + gRPC server. Pre-1.0, synthetic benchmarks disclosed.
> [add repo link]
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
Post-filtering a top-K ANN list fails as selectivity drops. Measured Recall@10:

| Selectivity | Post-filter recall | LocusDB recall | LocusDB p99 |
| --- | --- | --- | --- |
| 0.5% | 0.0020 | 1.0000 | 0.006 ms |
| 2.0% | 0.0145 | 1.0000 | 0.039 ms |
| 10.0% | 0.0775 | 0.9985 | 1.415 ms |
| 50.0% | 0.4355 | 0.9685 | 0.202 ms |

The fix is an adaptive query planner: below 5% selectivity it runs an exact SIMD scan over a
RoaringBitmap filter bitmap; above 5% it uses ACORN-1 predicate-aware HNSW with 2-hop expansion
and exact rescoring.

**Problem 2 — Memory and latency.**
- AVX2+FMA SIMD vs scalar dot product: 4.37× at 768d (0.1056 µs vs 0.4615 µs); 2.67×–4.37×
  across 64d–1536d.
- Quantization: FP32 4.88 MB / p50 1.335 ms / p99 4.376 ms / 625.6 QPS / Recall@10 0.9995;
  SQ8 1.22 MB (4.00×) / Recall@10 1.0000 with FP32 rescoring; Binary 0.15 MB (32.00×) /
  p50 0.644 ms / p99 0.771 ms / 1,589.2 QPS / Recall@10 0.4820.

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

- Built LocusDB, an embeddable vector + hybrid search database in Rust with PyO3 Python bindings
  (GIL released on search/ingest), HTTP + gRPC server, and CRC32-framed WAL; achieved **0 lost
  records across 6,000 verified writes** after a 256 B torn WAL tail (replay 3,651.44 ms, cold
  boot 4,058.86 ms).
- Designed an adaptive filtered-search planner using RoaringBitmap exact SIMD scans below 5%
  selectivity and ACORN-1 predicate-aware HNSW above it, raising Recall@10 from **0.0020 to
  1.0000 at 0.5% selectivity** and **0.0775 to 0.9985 at 10% selectivity** (p99 0.006 ms and
  1.415 ms) on a 10k × 128d synthetic clustered benchmark versus post-filtering.
- Implemented AVX2+FMA SIMD distance kernels with SQ8 and 1-bit binary quantization plus FP32
  rescoring, reaching **4.37× dot-product speedup at 768d** (0.1056 µs vs 0.4615 µs), **4.00×
  memory compression with 1.0000 Recall@10 (SQ8)**, and **32.00× compression at 1,589.2 QPS
  (binary, p50 0.644 ms)** on the 10k × 128d benchmark.
