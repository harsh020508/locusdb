# Launch notes

This file contains measured launch copy for LocusDB v0.3.0. All numbers come from [`../bench_results.json`](../bench_results.json) and [`../bench_baselines.json`](../bench_baselines.json).

## Measured environment

- Machine: AMD Ryzen 5 7235HS (4C/8T, AVX2+FMA), 23.7 GiB RAM, Windows 11
- Toolchain: Rust 1.100.1 (`stable-x86_64-pc-windows-gnu`, release)
- Datasets: `synthetic_clustered_10000x128`, `synthetic_multi_intent_400x128`, `synthetic_clustered_10000x768`
- External datasets not downloaded in this run: SIFT-1M, Cohere-1M, BEIR

## Short announcement

LocusDB is a vector and hybrid search database written in Rust. It includes a filtered ANN planner, WAL durability, SQL, Python bindings, an HTTP/gRPC server, and a cluster crate.

Measured filtered-search results (10k × 768d, FAISS `IndexHNSWFlat` 4× post-filter baseline):

| Selectivity | LocusDB plan | LocusDB Recall@10 | FAISS 4× Recall@10 |
| ---: | --- | ---: | ---: |
| 0.5% | `exact_bitmap_scan` | 1.0000 | 0.0225 |
| 2.0% | `exact_bitmap_scan` | 1.0000 | 0.0775 |
| 10.0% | `acorn_1` | 0.9750 | 0.3005 |
| 50.0% | `hnsw_oversampled_postfilter` | 0.5890 | 0.3655 |

Other measured results:

- SIMD dot product (768d): 4.37× over scalar (`0.1056 µs` vs `0.4615 µs`).
- SQ8: 4.00× smaller vector slab, Recall@10 `1.0000` on the 10k × 128d run.
- Binary: 32.00× smaller vector slab, Recall@10 `0.4820` on 10k × 128d (`8×` oversample).
- WAL torn-tail test: 0 lost records / 6,000 verified after appending a 256 B corrupt tail.

Repository: <https://github.com/harsh020508/locusdb>

## Longer post

### Title

LocusDB: filtered vector search, WAL durability, and hybrid retrieval in Rust

### Body

I built LocusDB, a vector and hybrid search database in Rust. The project focuses on filtered ANN search, predictable storage formats, and a small set of deployable surfaces (Rust core, Python bindings, HTTP/gRPC server, cluster).

The main filtered-search result is the 10k × 768d benchmark against `faiss-cpu 1.16.1` (`IndexHNSWFlat`, same HNSW config, same vectors, exact NumPy ground truth):

| Selectivity | LocusDB plan | LocusDB Recall@10 | LocusDB p99 | FAISS 4× Recall@10 | FAISS 4× p99 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.5% | `exact_bitmap_scan` | 1.0000 | 0.862 ms | 0.0225 | 5.144 ms |
| 2.0% | `exact_bitmap_scan` | 1.0000 | 3.183 ms | 0.0775 | 2.581 ms |
| 10.0% | `acorn_1` | 0.9750 | 10.417 ms | 0.3005 | 4.265 ms |
| 50.0% | `hnsw_oversampled_postfilter` | 0.5890 | 39.403 ms | 0.3655 | 1.893 ms |

The planner selects an execution path by filter selectivity: exact bitmap scan for very selective filters, ACORN-1 for mid selectivity, and oversampled HNSW post-filter for high selectivity.

Storage and retrieval details:

- WAL frames are CRC32-checked. A torn-tail test with a 256 B corrupt tail recovered with 0 lost records out of 6,000 verified.
- Vector storage uses a 64-byte-aligned `mmap` slab. Quantization modes are `fp32`, `sq8`, and `binary`.
- Dense and BM25 search share metadata bitmaps and can be fused with RRF or linear fusion.

The code is MIT-licensed. Benchmarks are synthetic and documented with commands and raw JSON artifacts.

## Resume bullets

- Built LocusDB, a Rust vector and hybrid search engine with HNSW, ACORN-1, SIMD distance kernels, WAL/snapshot storage, BM25, and RRF fusion.
- Implemented a 3-regime filtered-search planner; measured Recall@10 `1.0000` at 0.5%/2.0% selectivity and `0.5890` at 50% on 10k × 768d vs FAISS 4× post-filter `0.3655`.
- Added PyO3 Python bindings, an Axum/Tonic server with an embedded `/studio` console, SQL query support, and a cluster crate with hash routing and WAL replication.
