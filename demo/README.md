# Python demo

This demo runs a small in-memory corpus through the LocusDB Python SDK.

![LocusDB Studio](../docs/charts/locusdb_studio.png)

## Run it

Build the Python extension from the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install maturin numpy
maturin develop --release -m crates/locusdb-py/Cargo.toml
```

Run the demo:

```bash
python demo/app.py
```

`make py-dev` also builds the extension.

## What the demo does

`demo/app.py`:

1. Creates a temporary database with `locusdb.open(...)`.
2. Creates a collection with `dimension=384`, `metric="cosine"`, and `quantization="sq8"`.
3. Inserts six sample records with `upsert_batch(ids, vectors, texts, metadata)`.
4. Runs vector search, hybrid search (`fusion="rrf"`), filtered search, and direct vector search.

The demo generates synthetic vectors. It does not call an embedding model.

## Python API used by the demo

```python
import locusdb

db = locusdb.open("./data")
col = db.create_collection(
    "documents",
    dimension=384,
    metric="cosine",      # "cosine" | "dot" | "l2"
    quantization="sq8",   # "fp32" | "sq8" | "binary"
)

col.upsert_batch(
    ids=[1, 2],
    vectors=[[0.1] * 384, [0.2] * 384],
    texts=["first document", "second document"],
    metadata=[{"category": "tech"}, {"category": "db"}],
)

results = col.search(
    vector=[0.1] * 384,
    query_text="vector database",
    top_k=10,
    fusion="rrf",         # "rrf" or "linear"
    filter={"category": "tech"},
)
```

Notes:

- `open(path)` opens or creates a database at `path`. Use `locusdb.open_in_memory()` for a temporary in-memory database.
- `create_collection` takes `name`, `dimension`, `metric`, and `quantization`.
- `search` accepts `vector`, `query_text`, or both.
- Filter keys use equality (`field` or `field_eq`) and suffix operators (`_ne`, `_gt`, `_gte`, `_lt`, `_lte`, `_in`). Use `{"and": [...]} ` or `{"or": [...]}` for nested filters.

## HTTP demo

`demo/client_http_demo.py` is a stdlib-only HTTP client demo. Start the server first:

```bash
cargo run --release -p locusdb-server -- --data-dir ./data --http-port 8080 --grpc-port 50051
python demo/client_http_demo.py
```
