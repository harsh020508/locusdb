# Contributing to LocusDB

This guide covers local setup, checks, and the layout of the codebase.

## Code layout

| Path | Purpose | Key files |
| --- | --- | --- |
| `crates/locusdb-core` | Engine: storage, indexes, planner, fusion, SQL | `src/types.rs`, `src/collection.rs`, `src/index/hnsw.rs`, `src/index/acorn.rs`, `src/index/brute_force.rs`, `src/filter/planner.rs`, `src/filter/bitmap_index.rs`, `src/simd/dispatch.rs`, `src/storage/wal.rs`, `src/storage/snapshot.rs`, `src/storage/mmap_store.rs`, `src/text/bm25.rs`, `src/text/fusion.rs`, `src/sql/mod.rs` |
| `crates/locusdb-server` | HTTP and gRPC server | `src/main.rs`, `src/http.rs`, `src/grpc.rs`, `src/metrics.rs`, `proto/locusdb.proto` |
| `crates/locusdb-cluster` | Sharding, coordinator, WAL replication | `src/main.rs` |
| `crates/locusdb-py` | PyO3 Python bindings | `src/lib.rs`, `tests/test_locusdb.py`, `pyproject.toml` |
| `crates/locusdb-bench` | Benchmark harness | `src/main.rs`, `src/runner.rs`, `src/datasets.rs` |
| `scripts/` | Benchmarks and plots | `bench_baselines.py`, `plot_benchmarks.py`, `download_datasets.py` |
| `demo/` | Demos | `app.py`, `client_http_demo.py` |
| `docs/` | Design and format docs | `ARCHITECTURE.md`, `WAL_FORMAT.md`, `BENCHMARKS.md`, `INTERVIEW_GUIDE.md` |

`locusdb-py` is excluded from the default Cargo workspace. Build it with `maturin`.

## Local setup

### Linux / macOS

```bash
rustup toolchain install stable
cargo build --workspace
cargo test --workspace

python3 -m venv .venv
source .venv/bin/activate
pip install maturin pytest numpy
maturin develop --release -m crates/locusdb-py/Cargo.toml
pytest crates/locusdb-py/tests/test_locusdb.py -v
```

### Windows

If MSVC `link.exe` is not installed, use the GNU toolchain:

```bash
rustup target add x86_64-pc-windows-gnu
cargo +stable-x86_64-pc-windows-gnu fmt --all -- --check
cargo +stable-x86_64-pc-windows-gnu test --workspace
cargo +stable-x86_64-pc-windows-gnu clippy --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-gnu build --release --workspace

python -m venv crates/locusdb-py/.venv
crates/locusdb-py/.venv/Scripts/python.exe -m pip install maturin pytest numpy
crates/locusdb-py/.venv/Scripts/maturin.exe develop --release -m crates/locusdb-py/Cargo.toml
crates/locusdb-py/.venv/Scripts/pytest.exe crates/locusdb-py/tests/test_locusdb.py -v
```

## Checks before a pull request

Run these commands and make sure they exit with code 0:

```bash
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

If you changed Python bindings:

```bash
pytest crates/locusdb-py/tests/test_locusdb.py -v
python demo/app.py
```

## Benchmarks

Do not edit benchmark numbers by hand. Regenerate artifacts:

```bash
cargo build --release -p locusdb-bench
./target/release/locusdb-bench --vectors 10000 --queries 200 --dim 128 --output bench_results.json
python scripts/plot_benchmarks.py --input bench_results.json
python scripts/bench_baselines.py
```

`bench_baselines.py` requires `faiss-cpu` and `matplotlib`.

## Pull request checklist

- [ ] `cargo fmt --all -- --check` passes.
- [ ] `cargo test --workspace` passes.
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes.
- [ ] Python tests pass if bindings changed.
- [ ] Benchmark numbers changed only with matching regenerated artifacts.
- [ ] Docs updated for changed public APIs, binary formats, or CLI flags.
- [ ] `CHANGELOG.md` updated under `Unreleased` for user-visible changes.

## Code notes

- Keep public items documented with `///` comments.
- Keep 64-byte row alignment and `row_stride` behavior unchanged unless you also update `docs/WAL_FORMAT.md` and snapshot code.
- Back changes to search latency, recall, or memory use with a fresh benchmark run.
