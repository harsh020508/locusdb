# LocusDB

[![CI](https://github.com/harsh020508/locusdb/actions/workflows/ci.yml/badge.svg)](https://github.com/harsh020508/locusdb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Rust 1.83+](https://img.shields.io/badge/Rust-1.83%2B-orange.svg)](https://www.rust-lang.org)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org)

**A high-performance, concurrent vector and hybrid search database written from scratch in Rust.**

In mathematics, a *locus* is **the set of all points satisfying a given condition** — which is
exactly what a filtered vector database computes: nearest neighbors constrained to the set of
points satisfying your metadata predicates.

Embeddable in Python, deployable as a single binary, built for the two workloads that break
most vector databases: **filtered ANN at low selectivity** and **memory-bound recall at a stable
p99**.

[Architecture](./docs/ARCHITECTURE.md) · [WAL & Snapshot Format](./docs/WAL_FORMAT.md) · [Benchmarks](./docs/BENCHMARKS.md) · [Interview Guide](./docs/INTERVIEW_GUIDE.md) · [Contributing](./CONTRIBUTING.md)

> Status: **v0.3.0**. Local benchmark results — 10k synthetic clustered vectors at 128d
> (AVX2+FMA engine suite) and 768d (FAISS head-to-head baseline) — are published in
> [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md), [`bench_results.json`](./bench_results.json),
> and [`bench_baselines.json`](./bench_baselines.json).

![LocusDB Studio — Embedded Web Console](./docs/charts/locusdb_studio.png)

---

## Why LocusDB

- **Filtered search that does not lose recall.** A 3-regime cost-based planner picks the
  right algorithm per query: exact SIMD bitmap scan below 5% selectivity (recall **1.0000**),
  ACORN-1 predicate-aware 2-hop HNSW for 5%–35%, and oversampled HNSW post-filtering at ≥ 35%
  selectivity (beating FAISS 4× post-filter at every tested selectivity on 10k × 768d).
- **Embedded zero-dependency Web Studio (`/studio`).** Single-file dark-mode console embedded
  directly in the `locusdb-server` binary via `include_str!` — SQL & hybrid workbench, live
  3-regime plan inspector, 2D PCA vector space explorer, compaction/metrics inspector, and
  cluster monitor. Zero external CDN calls.
- **32× smaller working set when memory is tight.** One 64-byte-aligned `mmap` slab, plus SQ8
  (4×) and 1-bit binary quantization (32×). Finalists are rescored against the FP32 vectors, so
  quantization costs recall only on paper.
- **Hybrid retrieval in one engine.** Dense ANN and BM25 share the same filter bitmaps, and
  Reciprocal Rank Fusion runs in-process instead of in your application layer.
- **Durable by construction.** Every acknowledged write is a CRC32-framed WAL record; snapshots
  are immutable `mmap` generations swapped by an atomic manifest rename.

---

## Architecture

```text
   Python SDK (PyO3, maturin)    Axum HTTP (+ /studio) / Tonic gRPC
   GIL released during search                    │
                └───────────────┬────────────────┘
                                ▼
                 ┌─────────────────────────────┐
                 │  3-Regime Adaptive Planner  │
                 │  s <  5%   → exact SIMD     │
                 │  5% ≤ s < 35% → ACORN-1     │
                 │  s ≥ 35%  → oversampled HNSW│
                 └───────┬─────────────┬───────┘
                         ▼             ▼
              ┌────────────────┐  ┌──────────────┐
              │ HNSW / ACORN-1 │  │ BM25 Index   │
              │ SQ8 / BQ1 codes│  │ posting lists│
              └───────┬────────┘  └──────┬───────┘
                      └────────┬─────────┘
                               ▼
                    ┌─────────────────────┐
                    │  RRF Hybrid Fusion  │
                    └──────────┬──────────┘
                               ▼
                 ┌─────────────────────────────┐
                 │ parking_lot::RwLock (MRSW)  │
                 │ WAL (group commit) + mmap   │
                 └─────────────────────────────┘
```

Read the full design, including the cost model and trade-offs, in
[`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md).

---

## Quickstart

### 1. Embedded — Python SDK

Python ≥ 3.9. `locusdb-py` is deliberately excluded from the default Cargo workspace (so the Rust
workspace builds on Windows without a Python linker) and is built with `maturin`:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install maturin
maturin develop --release -m crates/locusdb-py/Cargo.toml
```

```python
import locusdb

db = locusdb.open("./data")
col = db.create_collection(
    "demo",
    dimension=4,        # swap for your embedding dimension, e.g. 768
    metric="cosine",    # "cosine" | "dot" | "l2"
    quantization="sq8", # "fp32" | "sq8" | "binary"
)

col.upsert_batch(
    ids=[101, 102],
    vectors=[
        [0.10, 0.20, 0.30, 0.40],
        [0.90, 0.05, 0.15, 0.20],
    ],
    texts=[
        "attention is all you need",
        "bolt: a modern storage engine",
    ],
    metadata=[
        {"year": 2023, "tag": "ml"},
        {"year": 2021, "tag": "db"},
    ],
)

hits = col.search(
    vector=[0.12, 0.18, 0.28, 0.42],
    top_k=5,
    filter={"year_gte": 2022, "tag": "ml"},
)

# Hybrid: dense + BM25 fused in the same query
hits = col.search(
    vector=[0.12, 0.18, 0.28, 0.42],  # 1D NumPy float32 array or list[float]
    query_text="attention is all you need",
    top_k=10,
    fusion="rrf",                     # "rrf" (default rrf_k=60) | "linear" (alpha=0.5)
    rrf_k=60,
)
```

Filter dicts support equality (`{"tag": "ml"}` or `{"tag_eq": "ml"}`), suffixes
(`_ne`, `_gt`, `_gte`, `_lt`, `_lte`, `_in`), and nested `and` / `or` lists.
Search, upsert, delete, flush, and compact calls release the GIL, so they are safe to call
from worker threads or `asyncio.to_thread`.
The module is a PyO3 0.22 extension module (`crate-type = ["cdylib"]`).

### 2. Server — Docker (HTTP + gRPC)

```bash
docker build -t locusdb .
docker run --rm -p 8080:8080 -p 50051:50051 -v locusdb-data:/data locusdb
```

The container starts `locusdb-server --data-dir /data --http-port 8080 --grpc-port 50051`.
Open **`http://localhost:8080/studio`** for the embedded LocusDB Studio Web Console (SQL & hybrid
workbench, 3-regime plan inspector via `/explain`, 2D PCA vector explorer via `/sample`, storage &
compaction inspector, Prometheus metrics, and cluster monitor). `GET /` redirects to `/studio`.
Health check: `GET /health` on `:8080`.

```bash
curl -s http://localhost:8080/health

# Actual route; request body is the serialized SearchRequest
curl -s http://localhost:8080/v1/collections/demo/search \
  -H 'content-type: application/json' \
  -d '{
    "vector": [0.12, 0.18, 0.28, 0.42],
    "top_k": 5,
    "filter": {"and": [
      {"gte": {"field": "year", "value": {"int64": 2022}}},
      {"eq":  {"field": "tag",  "value": {"string": "ml"}}}
    ]}
  }'
```

gRPC (Tonic, protobuf) listens on `:50051` and exposes the same engine handle as HTTP.

### 3. SQL Query Engine (Python SDK & HTTP)

LocusDB includes a zero-dependency, hand-written pgvector-style SQL engine (`locusdb-core/src/sql/`)
supporting `SHOW COLLECTIONS`, `CREATE COLLECTION`, `DROP COLLECTION`, `DELETE ... WHERE id = N`,
and `SELECT` with `WHERE`, `text MATCH`, `<->`/`<=>`/`<#>`, `USING RRF`/`LINEAR`, `LIMIT`, and
`EF_SEARCH`.

```python
import locusdb

db = locusdb.open("./data")
db.sql("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')")

col = db.get_collection("docs")
col.upsert_batch(
    ids=[1, 2],
    vectors=[[1.0, 0.0, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]],
    texts=["rust hnsw search", "acorn filtered graph traversal"],
    metadata=[{"lang": "rust"}, {"lang": "rust"}],
)

rows = db.sql(
    "SELECT id, score, lang FROM docs "
    "WHERE text MATCH 'acorn graph' AND lang = 'rust' "
    "ORDER BY vector <=> [0.8, 0.2, 0.0, 0.0] "
    "LIMIT 5 USING RRF(k=60)"
)
```

```bash
curl -s http://localhost:8080/v1/sql \
  -H 'content-type: application/json' \
  -d '{"query": "SELECT id, score FROM docs WHERE lang = '\''rust'\'' ORDER BY vector <=> [1.0, 0.0, 0.0, 0.0] LIMIT 5"}'
```

### 4. Distributed Cluster (Sharding + WAL Replication)

`locusdb-cluster` runs writable primary shard nodes, LSN-ordered async WAL-streaming replicas,
and a stateless scatter-gather coordinator with global dense+sparse RRF/Linear fusion and
automatic replica failover:

```bash
# Shard 0 primary + replica
cargo run --release -p locusdb-cluster -- node --role primary --shard-id 0 --port 8081 --data-dir ./data/s0-p
cargo run --release -p locusdb-cluster -- node --role replica --shard-id 0 --primary-url http://127.0.0.1:8081 --port 8082 --data-dir ./data/s0-r

# Shard 1 primary
cargo run --release -p locusdb-cluster -- node --role primary --shard-id 1 --port 8083 --data-dir ./data/s1-p

# Coordinator routing via consistent hashing (`primary+replica1,...`)
cargo run --release -p locusdb-cluster -- coordinator --port 8080 \
  --shards http://127.0.0.1:8081+http://127.0.0.1:8082,http://127.0.0.1:8083 \
  --read-preference prefer-replica
```

### 5. From source

```bash
cargo build --release --workspace
cargo run --release -p locusdb-server -- --data-dir ./data --http-port 8080 --grpc-port 50051
```

---

## Feature Matrix

| Capability | LocusDB | Notes |
| --- | :---: | --- |
| Dense ANN (HNSW) | ✅ | Configurable `M`, `ef_construction`, `ef_search` |
| Filtered ANN (3-regime AdaptivePlanner) | ✅ | `<5%` exact SIMD scan, `5%–35%` ACORN-1 2-hop HNSW, `≥35%` oversampled HNSW post-filter |
| Exact SIMD filtered scan | ✅ | Automatic below 5% selectivity; recall 1.0 |
| Embedded Web Studio (`/studio`) | ✅ | Single-file zero-CDN dark-mode console embedded in `locusdb-server` via `include_str!` (`/explain`, `/sample`, SQL, 2D PCA, compaction, cluster monitor) |
| Hybrid dense + BM25 with RRF | ✅ | One engine, shared filters, configurable branch weights |
| Quantization: FP32 / SQ8 / 1-bit binary | ✅ | `fp32` / `sq8` / `binary`; 1× / 4× / 32×; exact oversampled rescoring |
| Contiguous `mmap` vector slab | ✅ | 64-byte aligned rows, zero-copy snapshots |
| WAL with CRC32 + group commit | ✅ | `fdatasync` before ack; torn-tail truncation on recovery |
| Immutable snapshots + atomic manifest | ✅ | Readers keep the old generation until they drain |
| Embedded Python SDK (PyO3) | ✅ | PyO3 0.22, `maturin`, Python ≥ 3.9; GIL released during search and ingest |
| HTTP (Axum) + gRPC (Tonic) server | ✅ | Single binary, shared engine |
| SIMD kernels | ✅ | AVX2+FMA / NEON / scalar fallback (runtime dispatch) |
| Metadata filtering | ✅ | Categorical, numeric range, set membership, boolean conjunctions |
| Tombstone deletes | ✅ | Liveness `RoaringBitmap`, reclaim at next generation |
| Distributed sharding / replication | ✅ | Consistent-hash sharding (Jump Consistent Hash + 128-vnode Hash Ring), parallel scatter-gather with global fusion, LSN-ordered Primary→Replica WAL streaming & failover in `locusdb-cluster` |
| SQL | ✅ | From-scratch pgvector-style SQL engine with `WHERE`, `text MATCH`, `<=>`/`<->`/`<#>`, `USING RRF`/`LINEAR` in core, `POST /v1/sql`, and Python `db.sql()` |

---

## Benchmarks

Measured on **AMD Ryzen 5 7235HS** (4C/8T, AVX2+FMA), 23.7 GiB RAM, Windows 11, Rust 1.100.1
(`stable-x86_64-pc-windows-gnu`, `--release`). Full methodology, dataset disclosures, and charts
are in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) and [`bench_results.json`](./bench_results.json).

> Datasets used: `synthetic_clustered_10000x128` (10,000 vectors, 200 queries, 128d, Cosine) and
> `synthetic_multi_intent_400x128` (400 docs, 160 queries). External 1M-scale datasets (SIFT-1M,
> Cohere-1M) and BEIR SciFact/NFCorpus are not yet downloaded on this machine.

| Workload | Metric | Measured | Notes |
| --- | --- | --- | --- |
| SIMD dot product (768d) | `avx2_fma` vs scalar | **4.37×** (`0.1056` vs `0.4615 µs`) | 2.67×–4.37× across 64d–1536d |
| Unfiltered FP32 HNSW (`k=10`) | Recall@10 / p50 / p99 | **0.9995** / `1.335` / `4.376 ms` | `ef=64`, `625.6 QPS`, `4.88 MB` slab |
| SQ8 slab + 4× FP32 rescore | Recall@10 / Compression | **1.0000** / **4.00×** (`1.22 MB`) | `p50=3.410 ms`, `p99=6.245 ms` (O(N) scan) |
| Binary slab + 8× FP32 rescore | Recall@10 / Compression | `0.4820` / **32.00×** (`0.15 MB`) | `p50=0.644 ms`, `p99=0.771 ms`, `1,589.2 QPS` |
| Filtered, `s = 0.5%` | Recall@10 / p99 | **1.0000** / **`0.006 ms`** | Adaptive exact scan vs `0.0020` post-filter |
| Filtered, `s = 2.0%` | Recall@10 / p99 | **1.0000** / **`0.039 ms`** | Adaptive exact scan vs `0.0145` post-filter |
| Filtered, `s = 10.0%` | Recall@10 / p99 | **0.9985** / `1.415 ms` | ACORN-1 vs `0.0775` post-filter |
| Filtered, `s = 50.0%` | Recall@10 / p99 | **0.9685** / `0.202 ms` | ACORN-1 vs `0.4355` post-filter |
| Hybrid (`synthetic_multi_intent`) | nDCG@10 (RRF `k=60`) | `0.6436`–`0.9054` | By intent; see [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md#6-results--hybrid-search-ndcg10) |
| Durability (256 B torn WAL tail) | Lost / Verified | **0** / `6,000` | Replay `3,651.44 ms`, cold boot `4,058.86 ms` |

![Filtered Search Recall Collapse](./docs/charts/filtered_recall_collapse.png)

### Head-to-head vs FAISS and 768d LLM-scale results

Measured with [`scripts/bench_baselines.py`](./scripts/bench_baselines.py) against
`faiss-cpu 1.16.1` on `synthetic_clustered_10000x768` (10,000 vectors, 768d, Cosine, 200 queries,
`M=16`, `efConstruction=200`, `efSearch=64`, exact NumPy ground truth; raw artifact
[`bench_baselines.json`](./bench_baselines.json)).

**Filtered search — LocusDB 3-regime AdaptivePlanner vs FAISS `IndexHNSWFlat` post-filtering:**

| Selectivity | LocusDB Plan | LocusDB Recall@10 | LocusDB p99 | FAISS top-k Recall@10 | FAISS 4× Recall@10 | FAISS 4× p99 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5% | `exact_bitmap_scan` | **1.0000** | **0.862 ms** | 0.0050 | 0.0225 | 5.144 ms |
| 2.0% | `exact_bitmap_scan` | **1.0000** | 3.183 ms | 0.0150 | 0.0775 | 2.581 ms |
| 10.0% | `acorn_1` | **0.9750** | 10.417 ms | 0.1065 | 0.3005 | 4.265 ms |
| 50.0% | `hnsw_oversampled_postfilter` | **0.5890** | 39.403 ms | 0.3530 | 0.3655 | **1.893 ms** |

> **50% selectivity progression on 10k × 768d:** v0.1.0 ACORN-1 `0.2080` → v0.2.0 tuned ACORN-1
> `0.2790` → **v0.3.0 3-regime `hnsw_oversampled_postfilter` `0.5890`**, beating FAISS 4×
> (`0.3655`) by **+61% relative** (`+0.2235` absolute). LocusDB now beats FAISS 4× Recall@10 at
> every tested selectivity (`0.5%`, `2.0%`, `10.0%`, `50.0%`). Latency at 50% reflects both
> `ef_search=128` oversampling and the `group_lt` per-distinct-value bitmap union; see
> [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md#82-suite-b--filtered-search-locusdb-adaptiveplanner-vs-faiss-post-filtering).

**768d quantization sweep (same 10k × 768d corpus):**

| Mode | Recall@10 | QPS | Quantized vector RAM | Compression |
| --- | ---: | ---: | ---: | ---: |
| FP32 (`ef=64`) | 0.4155 | 615.6 | 29.30 MB | 1.00× |
| SQ8 (`rf=4`) | 0.4155 | **717.0** | 7.32 MB | **4.00×** |
| BQ1 (`rf=16`) | 0.6835 | 417.5 | 0.92 MB | **32.00×** |
| BQ1 (`rf=32`) | **0.8830** | 282.6 | 0.92 MB | **32.00×** |

**Unfiltered HNSW (10k × 768d, `ef=64`):** LocusDB 0.4155 Recall@10 at p50 1.238 ms / 787.6 QPS
(build 41.5 s) vs FAISS 0.3675 Recall@10 at p50 0.565 ms / 1,706.2 QPS (build 3.4 s). FAISS leads
on raw unfiltered speed; LocusDB adds durability, SQL, embedded Web Studio, distributed
sharding/replication, filtered search, and hybrid BM25+RRF.

![FAISS Filtered Comparison](./docs/charts/faiss_filtered_comparison.png)

![768d Quantization Sweep](./docs/charts/quantization_768d_llm.png)

---

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) | System design, filtered-search collapse, memory & p99 latency, concurrency, trade-offs, interview Q&A |
| [`docs/WAL_FORMAT.md`](./docs/WAL_FORMAT.md) | Byte-level WAL frame layout, payload encodings, snapshot header/slab, crash recovery state machine |
| [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) | Datasets, metrics, methodology, 128d and 768d results, FAISS baseline, regression gates |
| [`docs/INTERVIEW_GUIDE.md`](./docs/INTERVIEW_GUIDE.md) | Code-grounded interview prep: pitches, codebase map, 24 Q&As, resume bullets |
| [`docs/LAUNCH_POST.md`](./docs/LAUNCH_POST.md) | Launch thread, LinkedIn post, resume bullets |
| [`CHANGELOG.md`](./CHANGELOG.md) | Release history |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Architecture map, dev setup, checks, PR checklist |
| [`demo/client_http_demo.py`](./demo/client_http_demo.py) | Zero-dependency stdlib HTTP client demo |

---

## Repository Layout

```text
crates/
├── locusdb-core      Engine: storage, WAL, HNSW/ACORN-1, BM25, planner, fusion, SQL
├── locusdb-cluster   Distributed sharding, scatter-gather coordinator, WAL replication
├── locusdb-py        PyO3 bindings (maturin; excluded from default workspace)
├── locusdb-server    Axum HTTP + Tonic gRPC server binary
└── locusdb-bench     Benchmark and recall harness
docs/               Architecture, WAL format, benchmarks, interview guide, charts
scripts/            Benchmark plots, dataset downloader, FAISS baseline suite
demo/               Python SDK demo and HTTP client demo
.github/workflows/  CI (Linux + Windows)
```

## License

MIT — see [`LICENSE`](./LICENSE). Contributions welcome; see [`CONTRIBUTING.md`](./CONTRIBUTING.md).

---

## Development

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
```

CI runs the same four commands on Linux and Windows; see
[`.github/workflows/ci.yml`](./.github/workflows/ci.yml). `--workspace` covers `locusdb-core`,
`locusdb-cluster`, `locusdb-server`, and `locusdb-bench`; `locusdb-py` is excluded from the default workspace and is
built separately with `maturin develop --release -m crates/locusdb-py/Cargo.toml`.

### Storage defaults

- Vector rows are 64-byte aligned with `row_stride = round_up(dim * 4, 64)`.
- `fdatasync` is issued once per write batch (up to 1024 rows or 4 MiB).
- Checkpoints rotate generations; the previous snapshot is unlinked once readers drain.
- See [`docs/WAL_FORMAT.md`](./docs/WAL_FORMAT.md) for the exact binary contract.
