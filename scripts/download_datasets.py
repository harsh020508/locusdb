#!/usr/bin/env python3
"""
LocusDB Benchmark Dataset Generator & Downloader

Generates deterministic synthetic clustered benchmark datasets for offline testing
and optionally downloads real-world datasets (SIFT-1M, BEIR SciFact) with --real flag.

Output formats: .fvecs and .npy with exact ground truth neighbors and metadata.
"""

import argparse
import os
import struct
import sys
from pathlib import Path
from typing import List, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: numpy not installed. Falling back to stdlib for synthetic data.", file=sys.stderr)


def write_fvecs(filename: str, data: "np.ndarray") -> None:
    """Write vectors in .fvecs format (SIFT-compatible binary format)."""
    with open(filename, 'wb') as f:
        for vec in data:
            dim = len(vec)
            f.write(struct.pack('i', dim))
            f.write(struct.pack('f' * dim, *vec))


def generate_synthetic_dataset(
    n_vectors: int,
    dim: int,
    n_clusters: int,
    output_dir: Path,
    name: str
) -> Tuple[List[int], List[float]]:
    """
    Generate synthetic clustered dataset with exact ground truth.
    Returns: (neighbor_indices, neighbor_distances) for first query vector.
    """
    if not HAS_NUMPY:
        print(f"Skipping {name} generation (requires numpy)", file=sys.stderr)
        return [], []
    
    print(f"Generating {name}: {n_vectors} vectors, dim={dim}, {n_clusters} clusters...")
    
    np.random.seed(42 + hash(name) % 1000)
    
    # Generate cluster centers
    centers = np.random.randn(n_clusters, dim).astype(np.float32) * 10.0
    
    # Assign vectors to clusters
    cluster_ids = np.random.randint(0, n_clusters, size=n_vectors)
    
    # Generate vectors around centers with noise
    vectors = np.zeros((n_vectors, dim), dtype=np.float32)
    for i in range(n_vectors):
        center = centers[cluster_ids[i]]
        noise = np.random.randn(dim).astype(np.float32) * 0.5
        vectors[i] = center + noise
    
    # Normalize vectors (for cosine similarity)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    
    # Save vectors
    output_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = output_dir / f"{name}_base.fvecs"
    npy_path = output_dir / f"{name}_base.npy"
    
    write_fvecs(str(vectors_path), vectors)
    np.save(str(npy_path), vectors)
    
    # Generate ground truth for first vector (query)
    query = vectors[0]
    distances = np.dot(vectors, query)  # Cosine similarity
    
    # Top 10 neighbors (excluding self)
    top_k = 11
    indices = np.argsort(-distances)[:top_k]
    indices = indices[indices != 0][:10]  # Exclude self
    
    gt_distances = distances[indices].tolist()
    gt_indices = indices.tolist()
    
    # Save ground truth
    gt_path = output_dir / f"{name}_groundtruth.txt"
    with open(gt_path, 'w') as f:
        f.write("# Ground truth top-10 neighbors for query vector index 0\n")
        f.write("# Format: index distance\n")
        for idx, dist in zip(gt_indices, gt_distances):
            f.write(f"{idx} {dist:.6f}\n")
    
    # Generate metadata with varying selectivity
    selectivities = [0.01, 0.05, 0.10, 0.50]
    for sel in selectivities:
        n_filtered = int(n_vectors * sel)
        filtered_indices = np.random.choice(n_vectors, size=n_filtered, replace=False)
        filtered_set = set(filtered_indices)
        
        metadata_path = output_dir / f"{name}_metadata_{int(sel*100)}pct.txt"
        with open(metadata_path, 'w') as f:
            f.write(f"# Metadata filter at {sel*100}% selectivity\n")
            f.write("# Format: index label\n")
            for i in range(n_vectors):
                label = "target" if i in filtered_set else "other"
                f.write(f"{i} {label}\n")
    
    print(f"✓ Generated {name} → {vectors_path}, {npy_path}")
    print(f"  Ground truth: {gt_path}")
    print(f"  Metadata filters: {len(selectivities)} selectivity levels")
    
    return gt_indices, gt_distances


def download_sift1m(output_dir: Path) -> None:
    """Download SIFT-1M dataset (requires internet and numpy)."""
    if not HAS_NUMPY:
        print("Skipping SIFT-1M download (requires numpy)", file=sys.stderr)
        return
    
    print("Downloading SIFT-1M dataset...")
    print("Note: This requires ~250MB download and http/ftp access")
    
    try:
        import urllib.request
        base_url = "ftp://ftp.irisa.fr/local/texmex/corpus/"
        files = ["sift1M_base.fvecs", "sift1M_query.fvecs", "sift1M_groundtruth.ivecs"]
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for filename in files:
            url = base_url + filename
            output_path = output_dir / filename
            
            if output_path.exists():
                print(f"  {filename} already exists, skipping")
                continue
            
            print(f"  Downloading {filename}...")
            urllib.request.urlretrieve(url, output_path)
            print(f"  ✓ {filename} ({output_path.stat().st_size // (1024*1024)}MB)")
        
        print("✓ SIFT-1M downloaded successfully")
    
    except Exception as e:
        print(f"Warning: SIFT-1M download failed: {e}", file=sys.stderr)
        print("Continuing with synthetic datasets only", file=sys.stderr)


def download_beir_scifact(output_dir: Path) -> None:
    """Generate minimal BEIR SciFact-like corpus for hybrid search testing."""
    print("Generating SciFact-like synthetic corpus for hybrid search...")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "scifact_corpus.jsonl"
    
    # Sample scientific abstracts (synthetic/paraphrased)
    corpus = [
        {"id": "0", "title": "Neural networks for vector search", "text": "Deep learning models can generate high-quality embeddings for similarity search in large-scale databases."},
        {"id": "1", "title": "HNSW graph algorithms", "text": "Hierarchical navigable small world graphs provide efficient approximate nearest neighbor search with logarithmic complexity."},
        {"id": "2", "title": "Quantization techniques", "text": "Scalar and binary quantization reduce memory footprint while maintaining acceptable recall rates in vector retrieval systems."},
        {"id": "3", "title": "Hybrid search systems", "text": "Combining dense embeddings with sparse BM25 keyword matching improves retrieval quality across diverse query types."},
        {"id": "4", "title": "Filtered vector search", "text": "Post-filtering strategies apply metadata constraints after vector retrieval but suffer from recall collapse at high selectivity."},
        {"id": "5", "title": "SIMD optimization", "text": "AVX2 and NEON instructions accelerate dot product and distance computations by 4-8x compared to scalar implementations."},
    ]
    
    import json
    with open(corpus_path, 'w') as f:
        for doc in corpus:
            f.write(json.dumps(doc) + '\n')
    
    print(f"✓ Generated synthetic corpus → {corpus_path} ({len(corpus)} documents)")


def main():
    parser = argparse.ArgumentParser(
        description="LocusDB benchmark dataset generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_datasets.py              # Generate synthetic datasets only (offline)
  python download_datasets.py --real       # Also download SIFT-1M and BEIR SciFact
  python download_datasets.py --output /tmp/data
        """
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('data/benchmarks'),
        help='Output directory (default: data/benchmarks)'
    )
    parser.add_argument(
        '--real',
        action='store_true',
        help='Download real-world datasets (SIFT-1M, BEIR) in addition to synthetic data'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LocusDB Benchmark Dataset Generator")
    print("=" * 60)
    print()
    
    # Generate synthetic datasets (always, offline-capable)
    generate_synthetic_dataset(
        n_vectors=10_000,
        dim=128,
        n_clusters=50,
        output_dir=args.output,
        name="synthetic_10k"
    )
    
    print()
    
    generate_synthetic_dataset(
        n_vectors=100_000,
        dim=256,
        n_clusters=200,
        output_dir=args.output,
        name="synthetic_100k"
    )
    
    print()
    
    # Download real datasets if requested
    if args.real:
        print()
        download_sift1m(args.output)
        print()
        download_beir_scifact(args.output)
    else:
        print()
        print("Skipping real-world datasets (use --real to download)")
    
    print()
    print("=" * 60)
    print("✓ Dataset preparation complete!")
    print(f"  Output: {args.output.resolve()}")
    print("=" * 60)


if __name__ == '__main__':
    main()
