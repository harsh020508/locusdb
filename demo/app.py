#!/usr/bin/env python3
"""
LocusDB Interactive Demo

Showcases LocusDB's Python SDK capabilities:
- Collection creation with HNSW config
- Batch upsert of vectors + metadata
- Pure vector search
- Hybrid search (dense + BM25 with RRF fusion)
- Filtered search with metadata constraints

Corpus: Mini systems-engineering/arXiv papers
"""

import sys
from typing import List, Dict, Any

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: NumPy not installed, using plain Python lists", file=sys.stderr)

try:
    import locusdb
    HAS_LOCUSDB = True
except ImportError:
    HAS_LOCUSDB = False
    print("Error: locusdb Python package not installed.", file=sys.stderr)
    print("Build with: cd crates/locusdb-py && maturin develop --release", file=sys.stderr)
    sys.exit(1)


# Sample corpus: systems engineering papers
# Note: In production, you'd use a real embedding model (OpenAI, Cohere, sentence-transformers)
# For demo purposes, we generate synthetic 384-dim vectors
CORPUS = [
    {
        "id": 1,
        "title": "High-Performance Vector Databases",
        "text": "Modern vector databases leverage SIMD instructions and graph-based indexing for sub-millisecond retrieval.",
        "category": "databases",
        "year": 2023,
        "citations": 45
    },
    {
        "id": 2,
        "title": "HNSW: Hierarchical Navigable Small Worlds",
        "text": "HNSW constructs a multi-layer graph structure enabling logarithmic search complexity in high-dimensional spaces.",
        "category": "algorithms",
        "year": 2016,
        "citations": 1203
    },
    {
        "id": 3,
        "title": "Product Quantization for Compression",
        "text": "Product quantization partitions vectors into subspaces and quantizes each independently to reduce memory footprint.",
        "category": "compression",
        "year": 2011,
        "citations": 2847
    },
    {
        "id": 4,
        "title": "Filtered Vector Search at Scale",
        "text": "Post-filtering strategies fail at high selectivity. Adaptive query planning maintains recall under strict metadata constraints.",
        "category": "databases",
        "year": 2024,
        "citations": 12
    },
    {
        "id": 5,
        "title": "Hybrid Retrieval with Dense and Sparse Signals",
        "text": "Combining neural embeddings with BM25 keyword matching improves retrieval quality across diverse query intents.",
        "category": "information_retrieval",
        "year": 2022,
        "citations": 318
    },
    {
        "id": 6,
        "title": "Zero-Copy Python Bindings with PyO3",
        "text": "PyO3 enables efficient Rust-Python interop without serialization overhead, crucial for high-throughput data pipelines.",
        "category": "programming",
        "year": 2023,
        "citations": 89
    },
]


def print_separator(title: str = ""):
    """Print a visual separator."""
    if title:
        print(f"\n{'=' * 70}")
        print(f"  {title}")
        print('=' * 70)
    else:
        print('-' * 70)


def print_results(results: List[Dict[str, Any]], corpus_lookup: Dict[int, Dict], max_results: int = 3):
    """Pretty-print search results."""
    for i, result in enumerate(results[:max_results], 1):
        result_id = result.get('id', -1)
        doc = corpus_lookup.get(result_id, {})
        
        print(f"\n{i}. {doc.get('title', 'N/A')} (score: {result.get('score', 0.0):.4f})")
        print(f"   ID: {result_id}")
        
        metadata = result.get('metadata', {})
        if metadata:
            print(f"   Category: {metadata.get('category', 'N/A')} | Year: {metadata.get('year', 'N/A')} | Citations: {metadata.get('citations', 'N/A')}")
        
        text = result.get('text', doc.get('text', ''))
        if text:
            print(f"   {text[:100]}..." if len(text) > 100 else f"   {text}")


def demo_pure_vector_search(collection, corpus_lookup):
    """Demo 1: Pure vector search."""
    print_separator("Demo 1: Pure Vector Search")
    print("\nQuery: 'graph-based indexing algorithms' (via text)")
    
    results = collection.search(
        query_text="graph-based indexing algorithms",
        top_k=3,
    )
    
    print_results(results, corpus_lookup)
    print("\n✓ Text-only search uses BM25 keyword matching")


def demo_hybrid_search(collection, corpus_lookup, query_vector):
    """Demo 2: Hybrid search with RRF fusion."""
    print_separator("Demo 2: Hybrid Search (Dense + BM25)")
    print("\nQuery vector + text: 'compression techniques'")
    
    results = collection.search(
        vector=query_vector,
        query_text="compression techniques",
        top_k=3,
        fusion="rrf",  # Reciprocal Rank Fusion
        rrf_k=60
    )
    
    print_results(results, corpus_lookup)
    print("\n✓ Hybrid search combines dense embeddings + BM25 sparse matching")


def demo_filtered_search(collection, corpus_lookup):
    """Demo 3: Filtered search with metadata constraints."""
    print_separator("Demo 3: Filtered Search")
    print("\nQuery: 'vector search' WHERE category='databases' AND year >= 2023")
    
    results = collection.search(
        query_text="vector search",
        top_k=3,
        filter={
            "category": "databases",
            "year_gte": 2023
        }
    )
    
    print_results(results, corpus_lookup)
    print("\n✓ LocusDB's ACORN-1 adaptive planner maintains recall under filters")


def demo_pure_vector_with_embedding(collection, corpus_lookup, query_vector):
    """Demo 4: Search with pre-computed embedding vector."""
    print_separator("Demo 4: Direct Vector Search")
    print("\nSearching with a synthetic embedding vector...")
    
    results = collection.search(
        vector=query_vector,
        top_k=3,
    )
    
    print_results(results, corpus_lookup)
    print("\n✓ Direct vector search bypasses text encoding (useful for pre-computed embeddings)")


def generate_synthetic_vectors(n, dim):
    """Generate synthetic embedding vectors for demo purposes."""
    if HAS_NUMPY:
        # Use NumPy for efficiency
        return np.random.randn(n, dim).astype(np.float32)
    else:
        # Fallback to plain Python
        import random
        return [[random.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


def demo_sql(db, corpus_lookup, query_vector):
    """Demo 5: SQL vector & hybrid querying."""
    print_separator("Demo 5: SQL Vector & Hybrid Querying")
    print("\nRunning SQL over the same 'papers' collection via db.sql()...")

    vec_literal = "[" + ", ".join(f"{float(x):.6f}" for x in query_vector) + "]"

    rows = db.sql(
        f"SELECT id, category, year FROM papers WHERE category = 'databases' ORDER BY vector <=> {vec_literal} LIMIT 3"
    )
    print("\nSQL filtered vector results:")
    for row in rows.get("rows", []):
        doc = corpus_lookup.get(row.get("id"), {})
        print(f"  - id={row.get('id')} title={doc.get('title', 'N/A')} category={row.get('category')}")

    hybrid = db.sql(
        f"SELECT id, score FROM papers WHERE text MATCH 'compression' ORDER BY vector <=> {vec_literal} LIMIT 3 USING RRF(k=60)"
    )
    print("\nSQL hybrid (MATCH + vector + RRF) results:")
    for row in hybrid.get("rows", []):
        doc = corpus_lookup.get(row.get("id"), {})
        print(f"  - id={row.get('id')} score={row.get('score'):.4f} title={doc.get('title', 'N/A')}")

    ddl = db.sql("SHOW COLLECTIONS")
    print(f"\nSHOW COLLECTIONS -> {ddl.get('collections')}")
    print("\n✓ SQL parser/executor exposed through Python db.sql() (GIL released)")


def main():
    """Run interactive LocusDB demo."""
    print_separator("LocusDB Python SDK Demo")
    print("\nInitializing LocusDB...")
    
    # Open/create database
    db = locusdb.open("demo_data")
    print("✓ Database opened: demo_data")
    
    # Create collection with HNSW config
    print("\nCreating collection 'papers'...")
    collection = db.create_collection(
        name="papers",
        dimension=384,  # e.g., all-MiniLM-L6-v2 embeddings
        metric="cosine",
        quantization="fp32",
        m=16,
        ef_construction=200,
        ef_search=64,
        wal_sync_on_write=True
    )
    print("✓ Collection created with 384-dim cosine similarity")
    
    # Generate synthetic vectors (in production, use a real embedding model!)
    print(f"\nGenerating synthetic {384}-dim vectors for {len(CORPUS)} documents...")
    vectors = generate_synthetic_vectors(len(CORPUS), 384)
    
    # Prepare batch data
    ids = [doc["id"] for doc in CORPUS]
    texts = [doc["text"] for doc in CORPUS]
    metadata = [
        {
            "category": doc["category"],
            "year": doc["year"],
            "citations": doc["citations"]
        }
        for doc in CORPUS
    ]
    
    # Upsert corpus (zero-copy with NumPy!)
    print(f"Upserting {len(CORPUS)} documents...")
    count = collection.upsert_batch(
        ids=ids,
        vectors=vectors,
        texts=texts,
        metadata=metadata
    )
    print(f"✓ Inserted {count} papers")
    
    # Create lookup dict for display
    corpus_lookup = {doc["id"]: doc for doc in CORPUS}
    
    # Generate a synthetic query vector
    query_vector = generate_synthetic_vectors(1, 384)
    if HAS_NUMPY and isinstance(query_vector, np.ndarray):
        query_vector = query_vector[0]  # Extract first row
    else:
        query_vector = query_vector[0]
    
    # Run demos
    demo_pure_vector_search(collection, corpus_lookup)
    demo_hybrid_search(collection, corpus_lookup, query_vector)
    demo_filtered_search(collection, corpus_lookup)
    demo_pure_vector_with_embedding(collection, corpus_lookup, query_vector)
    demo_sql(db, corpus_lookup, query_vector)
    
    # Show stats
    stats = collection.stats()
    print_separator("Collection Statistics")
    print(f"Name: {stats['name']}")
    print(f"Dimension: {stats['dimension']}")
    print(f"Metric: {stats['metric']}")
    print(f"Quantization: {stats['quantization']}")
    print(f"Live points: {stats['live_count']}")
    print(f"Deleted points: {stats['deleted_count']}")
    print(f"Vector memory: {stats['vector_bytes'] / 1024:.1f} KB")
    print(f"Index memory: {stats['index_bytes'] / 1024:.1f} KB")
    
    # Summary
    print_separator("Demo Complete")
    print("\nLocusDB capabilities demonstrated:")
    print("  ✓ Zero-copy NumPy batch ingestion")
    print("  ✓ Pure vector search (HNSW graph traversal)")
    print("  ✓ Hybrid search (dense + BM25 with RRF fusion)")
    print("  ✓ Filtered search (ACORN-1 adaptive planner)")
    print("  ✓ Direct vector search (pre-computed embeddings)")
    print("  ✓ SQL DDL/DML and vector/hybrid querying (db.sql)")
    print("\nFor production use:")
    print("  • Use real embedding models (e.g., OpenAI, Cohere, sentence-transformers)")
    print("  • Configure HNSW parameters for your scale (ef_construction, m)")
    print("  • Enable quantization (sq8/binary) for memory efficiency")
    print("  • Monitor performance with collection.stats()")
    print('=' * 70 + '\n')


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}", file=sys.stderr)
        sys.exit(1)
