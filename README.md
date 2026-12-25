# LocusDB

[![CI](https://github.com/harsh020508/locusdb/actions/workflows/ci.yml/badge.svg)](https://github.com/harsh020508/locusdb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Rust 1.80+](https://img.shields.io/badge/Rust-1.80%2B-orange.svg)](https://www.rust-lang.org)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org)

LocusDB is a vector and hybrid search database written in Rust. It runs as a Python extension, as an HTTP and gRPC server, or as a Rust library.

The name comes from geometry: a locus is the set of points that satisfy a condition. A filtered vector search computes the same thing.

Status: **v0.3.0**. Measured benchmark artifacts: [`bench_results.json`](./bench_results.json), [`bench_baselines.json`](./bench_baselines.json), and [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

![LocusDB Studio](./docs/charts/locusdb_studio.png)

## What it does

- **Filtered ANN search.** A cost-based planner picks one of three paths per query: exact SIMD scan below 5% selectivity, ACORN-1 2-hop HNSW from 5% to 35%, and oversampled HNSW post-filter at 35% or above. On the 10k × 768d filtered benchmark, LocusDB reached Recall@10 `1.0000` at 0.5% and 2.0% selectivity and `0.5890` at 50% selectivity (`0.3655` for FAISS `IndexHNSWFlat` 4× post-filter on the same run).
- **Dense and BM25 search in one engine.** Dense ANN and BM25 use the same filter bitmaps. Hybrid ranking uses Reciprocal Rank Fusion (RRF) or linear fusion.
- **Quantized storage.** Vectors are stored in a 64-byte-aligned `mmap` slab. Modes: `fp32` (1×), `sq8` (4× smaller), `binary` (32× smaller). Quantized searches rescore finalists against FP32 vectors.
- **Durable writes.** Every acknowledged write is a CRC32-framed WAL record. Snapshots are immutable files swapped by an atomic manifest rename.
- **Web Studio.** `locusdb-server` serves a single-file console at `/studio` (`include_str!`), with SQL, search, plan inspection (`/explain`), sample view, metrics, and compaction controls.

## Quick start

### Python SDK

Python 3.9 or newer. `crates/locusdb-py` is excluded from the default Cargo workspace; build it with `maturin`.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install maturin
maturin develop --release -m crates/locusdb-py/Cargo.toml
```

```python
import locusdb

db = locusdb.open("./data")
col = db.create_collection(
    "demo",
    dimension=4,
    metric="cosine",      # "cosine" | "dot" | "l2"
    quantization="sq8",   # "fp32" | "sq8" | "binary"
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

# Hybrid search: dense + BM25
hits = col.search(
    vector=[0.12, 0.18, 0.28, 0.42],
    query_text="attention is all you need",
    top_k=10,
    fusion="rrf",   # "rrf" or "linear"
    rrf_k=60,
)
```

Filter keys support equality (`tag` or `tag_eq`) and suffix operators: `_ne`, `_gt`, `_gte`, `_lt`, `_lte`, `_in`. Nested `and` / `or` lists are supported.

`search`, `upsert_batch`, `delete`, `flush`, and `compact` release the GIL.

### HTTP server

```bash
docker build -t locusdb .
docker run --rm -p 8080:8080 -p 50051:50051 -v locusdb-data:/data locusdb
```

The container runs:

```bash
locusdb-server --data-dir /data --http-port 8080 --grpc-port 50051
```

Open `http://localhost:8080/studio` for the web console. `GET /health` returns service status.

Create a collection and search:

```bash
curl -s http://localhost:8080/v1/collections \
  -H 'content-type: application/json' \
  -d '{"name":"demo","dimension":4,"metric":"Cosine","quantization":"Fp32"}'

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

The HTTP search body uses the Rust `SearchRequest` JSON shape. `fusion` accepts `{"rrf":{"k":60}}` or `{"linear":{"alpha":0.5}}`.

### SQL

The core includes a SQL parser for collection and query operations.

```python
db.sql("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')")

rows = db.sql(
    "SELECT id, score, lang FROM docs "
    "WHERE text MATCH 'acorn graph' AND lang = 'rust' "
    "ORDER BY vector <=> [0.8, 0.2, 0.0, 0.0] "
    "LIMIT 5 USING RRF(k=60)"
)
```

HTTP:

```bash
curl -s http://localhost:8080/v1/sql \
  -H 'content-type: application/json' \
  -d '{"query":"SELECT id, score FROM docs ORDER BY vector <=> [1.0, 0.0, 0.0, 0.0] LIMIT 5"}'
```

Supported statements: `SHOW COLLECTIONS`, `CREATE COLLECTION`, `DROP COLLECTION`, `DELETE ... WHERE id = ...`, and `SELECT` with `WHERE`, `text MATCH`, `ORDER BY vector <->|<=>|<#>`, `USING RRF|LINEAR`, `LIMIT`, and `EF_SEARCH`.

### Cluster

`locusdb-cluster` runs primary and replica shard nodes plus a coordinator.

```bash
# Shard 0 primary
cargo run --release -p locusdb-cluster -- node --role primary --shard-id 0 --port 8081 --data-dir ./data/s0-p
# Shard 0 replica
cargo run --release -p locusdb-cluster -- node --role replica --shard-id 0 --primary-url http://127.0.0.1:8081 --port 8082 --data-dir ./data/s0-r
# Shard 1 primary
cargo run --release -p locusdb-cluster -- node --role primary --shard-id 1 --port 8083 --data-dir ./data/s1-p

# Coordinator
cargo run --release -p locusdb-cluster -- coordinator --port 8080 \
  --shards http://127.0.0.1:8081+http://127.0.0.1:8082,http://127.0.0.1:8083 \
  --read-preference prefer-replica
```

The coordinator routes writes by consistent hash, fans reads out in parallel, and merges results with global RRF or linear fusion.

### Build from source

```bash
cargo build --release --workspace
cargo run --release -p locusdb-server -- --data-dir ./data --http-port 8080 --grpc-port 50051
```

## HTTP routes

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health status |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/studio` | Web console |
| `GET` | `/v1/collections` | List collections |
| `POST` | `/v1/collections` | Create collection |
| `DELETE` | `/v1/collections/:name` | Drop collection |
| `GET` | `/v1/collections/:name/stats` | Collection stats |
| `GET` | `/v1/collections/:name/sample` | Sample points |
| `POST` | `/v1/collections/:name/points/batch` | Upsert points |
| `GET` | `/v1/collections/:name/points/:id` | Get point |
| `DELETE` | `/v1/collections/:name/points/:id` | Delete point |
| `POST` | `/v1/collections/:name/search` | Search |
| `POST` | `/v1/collections/:name/explain` | Explain search plan |
| `POST` | `/v1/collections/:name/compact` | Compact collection |
| `POST` | `/v1/sql` | Run SQL |

## Benchmarks

Measured on AMD Ryzen 5 7235HS (4C/8T, AVX2+FMA), 23.7 GiB RAM, Windows 11, Rust 1.100.1 (`stable-x86_64-pc-windows-gnu`, release). Datasets are synthetic and disclosed in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

| Workload | Result | Notes |
| --- | --- | --- |
| SIMD dot product (768d) | 4.37× over scalar (`0.1056 µs` vs `0.4615 µs`) | AVX2+FMA |
| FP32 HNSW (10k × 128d, `k=10`) | Recall@10 `0.9995`, p99 `4.376 ms` | `ef_search=64` |
| SQ8 (10k × 128d) | Recall@10 `1.0000`, 4.00× smaller vector slab | Exact FP32 rescore |
| Binary (10k × 128d) | Recall@10 `0.4820`, 32.00× smaller vector slab | 128d, 8× oversample |
| Filtered search (10k × 128d, 0.5% selectivity) | Recall@10 `1.0000`, p99 `0.006 ms` | Exact bitmap scan |
| Filtered search (10k × 128d, 50% selectivity) | Recall@10 `0.9685`, p99 `0.202 ms` | ACORN-1 |
| WAL torn-tail recovery | 0 lost records / 6,000 verified | 256 B corrupt tail |

Head-to-head filtered search against `faiss-cpu 1.16.1` on 10k × 768d (`bench_baselines.json`):

| Selectivity | LocusDB plan | LocusDB Recall@10 | FAISS 4× post-filter Recall@10 |
| ---: | --- | ---: | ---: |
| 0.5% | `exact_bitmap_scan` | 1.0000 | 0.0225 |
| 2.0% | `exact_bitmap_scan` | 1.0000 | 0.0775 |
| 10.0% | `acorn_1` | 0.9750 | 0.3005 |
| 50.0% | `hnsw_oversampled_postfilter` | 0.5890 | 0.3655 |

## Repository layout

```text
crates/
  locusdb-core      Engine: storage, WAL, HNSW/ACORN-1, BM25, planner, fusion, SQL
  locusdb-cluster   Sharding, coordinator, WAL replication
  locusdb-py        PyO3 bindings (maturin; excluded from default workspace)
  locusdb-server    Axum HTTP + Tonic gRPC server
  locusdb-bench     Benchmark harness
docs/               Architecture, WAL format, benchmarks, charts
demo/               Python and HTTP demos
scripts/            Benchmark and plot scripts
```

## Documentation

- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — design and trade-offs
- [`docs/WAL_FORMAT.md`](./docs/WAL_FORMAT.md) — WAL and snapshot format
- [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) — benchmark method and results
- [`docs/INTERVIEW_GUIDE.md`](./docs/INTERVIEW_GUIDE.md) — code map and Q&A
- [`CONTRIBUTING.md`](./CONTRIBUTING.md) — development and PR checks
- [`CHANGELOG.md`](./CHANGELOG.md) — release history

## Development

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
```

On Windows without MSVC, use the GNU target: `cargo +stable-x86_64-pc-windows-gnu ...`.

`--workspace` covers `locusdb-core`, `locusdb-cluster`, `locusdb-server`, and `locusdb-bench`. Build `locusdb-py` separately with `maturin`.

## License

MIT. See [`LICENSE`](./LICENSE).
