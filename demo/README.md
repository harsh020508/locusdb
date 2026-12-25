# LocusDB Python Demo

Interactive demonstration of LocusDB's Python SDK showcasing vector search, hybrid retrieval, and filtered search capabilities.

## Quick Start

### 1. Build Python Bindings

```bash
# From repository root
make py-dev

# Or manually:
cd crates/locusdb-py
maturin develop --release
```

### 2. Run Demo

```bash
python demo/app.py
```

## What the Demo Shows

### 1. **Pure Vector Search**
- Dense embeddings only
- Cosine similarity matching
- Sub-millisecond retrieval

```python
results = collection.search(
    query_text="graph-based indexing algorithms",
    top_k=3
)
```

### 2. **Hybrid Search (Dense + BM25)**
- Combines neural embeddings with keyword matching
- Reciprocal Rank Fusion (RRF) for result merging
- Better quality across diverse query types

```python
results = collection.search(
    query_text="compression techniques",
    top_k=3,
    fusion="rrf"  # Hybrid mode
)
```

### 3. **Filtered Search**
- Metadata constraints (category, year, citations)
- LocusDB's ACORN-1 adaptive planner maintains recall
- No "recall collapse" at high selectivity

```python
results = collection.search(
    query_text="vector search",
    top_k=3,
    filter={
        "category": "databases",
        "year_gte": 2023
    }
)
```

### 4. **Direct Vector Search**
- Use pre-computed embeddings
- Bypass text encoding
- Useful for batch processing pipelines

```python
results = collection.search(
    vector=[0.1, 0.2, ...],  # Your embedding
    top_k=3
)
```

## Sample Corpus

The demo uses a mini systems-engineering/arXiv corpus with 6 papers covering:
- Vector databases
- Graph algorithms (HNSW)
- Compression (product quantization)
- Filtered search
- Hybrid retrieval
- Rust-Python interop

## Python SDK API

### Database Operations

```python
import locusdb

# Open or create database
db = locusdb.open("my_data", create_if_missing=True)

# Create collection
collection = db.create_collection(
    name="documents",
    dimension=384,
    distance="cosine",  # or "euclidean", "dot"
    schema={
        "id": "string",
        "text": "string",
        "category": "string",
        "timestamp": "integer",
    }
)
```

### Indexing

```python
# Upsert single document
collection.upsert({
    "id": "doc_001",
    "text": "LocusDB is a high-performance vector database...",
    "category": "tech",
    "timestamp": 1704067200
})

# Batch upsert
documents = [...]
collection.upsert_batch(documents)
```

### Search

```python
# Text query (auto-embedding)
results = collection.search(
    query_text="machine learning",
    top_k=10
)

# Vector query
results = collection.search(
    vector=embedding_vector,
    top_k=10
)

# Hybrid search
results = collection.search(
    query_text="neural networks",
    top_k=10,
    fusion="rrf"
)

# Filtered search
results = collection.search(
    query_text="databases",
    top_k=10,
    filter={"category": "tech", "timestamp_gte": 1704067200}
)
```

## Production Configuration

For production deployments, configure:

### 1. **Embedding Model**
- Use production-grade models (OpenAI, Cohere, sentence-transformers)
- Match dimension to your model (384, 768, 1536, etc.)

### 2. **HNSW Parameters**
- `ef_construction`: 200-400 (build quality, higher = better recall)
- `M`: 16-32 (graph connectivity, higher = better recall but more memory)

### 3. **Quantization**
- `SQ8`: Scalar quantization (8-bit) - 4× memory reduction, ~0.98 recall
- `BQ`: Binary quantization (1-bit) - 32× memory reduction, ~0.89 recall

### 4. **Server Mode**
- Run `locusdb-server` for HTTP/gRPC APIs
- Use Docker for containerized deployment
- Configure health checks and monitoring

## Running the Server

```bash
# Local
cargo run --release --bin locusdb-server

# Docker
make docker-build
make docker-up

# Access
# HTTP: http://localhost:8080
# gRPC: localhost:50051
# Health: http://localhost:8080/health
```

## Troubleshooting

### ImportError: cannot import name 'locusdb'

```bash
# Rebuild Python bindings
cd crates/locusdb-py
maturin develop --release
```

### "Database locked" or concurrency errors

LocusDB uses MVCC for concurrent reads. Ensure only one writer per collection at a time.

### Poor recall on filtered search

- Check filter selectivity (% of documents matching)
- Verify ACORN-1 planner is enabled (default)
- Consider increasing HNSW `ef_search` parameter

## Next Steps

- **Customize corpus**: Replace `CORPUS` in `app.py` with your data
- **Add embedding model**: Integrate your preferred embedding service
- **Scale up**: Try with 100k+ documents and benchmark
- **Deploy**: Use Docker Compose for production setup
- **Monitor**: Check `/metrics` endpoint for performance stats

## Learn More

- [Main README](../README.md) - Architecture overview
- [Benchmarks](../docs/benchmarks.md) - Performance comparison
- [API Reference](../docs/api.md) - Full API documentation
- [Rust Docs](https://docs.rs/locusdb) - Rust API reference

---

**LocusDB**: High-performance concurrent vector & hybrid search database  
Built with Rust • Zero-copy Python bindings • SIMD-optimized • Production-ready
