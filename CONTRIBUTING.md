# Contributing to LocusDB

Thanks for your interest in LocusDB. This guide explains the code layout, how to
build and test locally, and what a pull request must satisfy.

## Architecture map

| Crate / directory | Responsibility | Key files |
| --- | --- | --- |
| `crates/locusdb-core` | Storage engine, indexes, planner, fusion | `src/types.rs`, `src/collection.rs`, `src/index/hnsw.rs`, `src/index/acorn.rs`, `src/index/brute_force.rs`, `src/filter/{planner,bitmap_index}.rs`, `src/simd/{dispatch,avx2,quantizer,slab}.rs`, `src/storage/{wal,snapshot,mmap_store,compact}.rs`, `src/text/{bm25,fusion,tokenizer}.rs` |
| `crates/locusdb-server` | Axum REST HTTP + Tonic gRPC server | `src/main.rs`, `src/http.rs`, `src/grpc.rs`, `src/metrics.rs`, `src/error.rs`, `proto/locusdb.proto` |
| `crates/locusdb-py` | PyO3 Python bindings (maturin) | `src/lib.rs`, `tests/test_locusdb.py`, `pyproject.toml` |
| `crates/locusdb-bench` | Rust benchmark and recall harness | `src/main.rs`, `src/runner.rs`, `src/datasets.rs`, `src/metrics.rs` |
| `scripts/` | Python benchmarks and charts | `bench_baselines.py`, `plot_benchmarks.py`, `download_datasets.py` |
| `demo/` | End-user demos | `app.py` (Python SDK), `client_http_demo.py` (stdlib HTTP client) |
| `docs/` | Design, format spec, benchmarks, interview guide | `ARCHITECTURE.md`, `WAL_FORMAT.md`, `BENCHMARKS.md`, `INTERVIEW_GUIDE.md` |

`locusdb-py` is **excluded** from the default Cargo workspace so the Rust
workspace builds without a Python linker. Build it separately with `maturin`.

## Local development setup

### Linux / macOS

```bash
# Rust toolchain (1.83+)
rustup toolchain install stable
cargo build --workspace
cargo test --workspace

# Python SDK (Python 3.9+)
python3 -m venv .venv && source .venv/bin/activate
pip install maturin pytest numpy
maturin develop --release -m crates/locusdb-py/Cargo.toml
pytest crates/locusdb-py/tests/test_locusdb.py -v
```

### Windows

MSVC `link.exe` may not be installed on every machine. If you do not have Visual
Studio Build Tools, use the GNU toolchain:

```bash
rustup target add x86_64-pc-windows-gnu
# Build/test/format/clippy with the GNU toolchain explicitly:
cargo +stable-x86_64-pc-windows-gnu fmt --all -- --check
cargo +stable-x86_64-pc-windows-gnu test --workspace
cargo +stable-x86_64-pc-windows-gnu clippy --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-gnu build --release --workspace

# Python SDK venv
python -m venv crates/locusdb-py/.venv
crates/locusdb-py/.venv/Scripts/python.exe -m pip install maturin pytest numpy
crates/locusdb-py/.venv/Scripts/maturin.exe develop --release -m crates/locusdb-py/Cargo.toml
crates/locusdb-py/.venv/Scripts/pytest.exe crates/locusdb-py/tests/test_locusdb.py -v
```

## Checks before opening a PR

Run all of these and make sure they exit `0`:

```bash
# 1. Formatting
cargo fmt --all -- --check

# 2. Unit + integration tests (core, server, bench)
cargo test --workspace

# 3. Lints — warnings are errors
cargo clippy --workspace --all-targets -- -D warnings

# 4. Python SDK tests (inside the venv with the module built)
pytest crates/locusdb-py/tests/test_locusdb.py -v

# 5. Python demos
python demo/app.py
```

For benchmark-affecting changes, regenerate the real numbers instead of editing
them by hand:

```bash
cargo build --release -p locusdb-bench
./target/release/locusdb-bench --vectors 10000 --queries 200 --dim 128 --output bench_results.json
python scripts/plot_benchmarks.py --input bench_results.json
python scripts/bench_baselines.py   # requires faiss-cpu + matplotlib
```

On Windows without MSVC, prefix the Cargo commands with
`+stable-x86_64-pc-windows-gnu`.

## PR checklist

- [ ] `cargo fmt --all -- --check` passes.
- [ ] `cargo test --workspace` passes (new behavior has a focused test).
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes.
- [ ] `pytest crates/locusdb-py/tests/test_locusdb.py -v` passes if Python
      bindings changed.
- [ ] No benchmark or README number is edited without a matching measured
      artifact (`bench_results.json` or `bench_baselines.json`).
- [ ] Documentation updated for changed public APIs, binary formats, or CLI
      flags (`docs/ARCHITECTURE.md`, `docs/WAL_FORMAT.md`, `docs/BENCHMARKS.md`).
- [ ] `CHANGELOG.md` updated under `Unreleased` for user-visible changes.
- [ ] Commit messages are short and explain **why** the change exists.

## Code style notes

- Keep public items documented (`///` doc comments); `cargo clippy -D warnings`
  runs on all targets.
- Preserve the 64-byte row alignment and `row_stride` contract in the vector
  slab and snapshots; format changes require an update to `docs/WAL_FORMAT.md`.
- Any change to search latency, recall, or memory footprint must be backed by a
  fresh benchmark run.
