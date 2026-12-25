#!/usr/bin/env python3
"""
LocusDB Benchmark Plotting

Reads JSON benchmark results and generates publication-ready matplotlib charts:
1. simd_speedup.png - Scalar vs AVX2/NEON across dimensions
2. quantization_tradeoff.png - FP32 vs SQ8 vs BQ: Recall@10, p99 latency, RAM
3. filtered_recall_collapse.png - Post-filtering vs Adaptive (Exact / ACORN-1) across selectivities
4. hybrid_ndcg.png - Dense-only vs BM25-only vs Hybrid RRF vs Hybrid Linear

Output: docs/charts/
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("Error: matplotlib and numpy are required. Install with: pip install matplotlib numpy", file=sys.stderr)
    sys.exit(1)


def setup_plot_style():
    """Configure matplotlib style for publication-ready charts."""
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 13,
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
    })


def plot_simd_speedup(data: Dict[str, Any], output_dir: Path):
    """Chart 1: SIMD speedup across dimensions."""
    print("Generating simd_speedup.png...")

    benchmark = data['simd_benchmark']
    dimensions = benchmark['dimensions']
    scalar_times = benchmark['scalar_us']
    simd_times = benchmark['simd_us']
    backend = benchmark.get('backend', 'simd')

    scalar_arr = np.array(scalar_times, dtype=float)
    simd_arr = np.array(simd_times, dtype=float)
    if np.any(simd_arr <= 0) or np.any(scalar_arr <= 0):
        raise ValueError("simd_benchmark contains non-positive timings")
    speedup = np.array(benchmark.get('speedup', scalar_arr / simd_arr), dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Absolute per-dot-product times
    ax1.plot(dimensions, scalar_times, 'o-', label='Scalar', linewidth=2, markersize=6, color='#34495e')
    ax1.plot(dimensions, simd_times, 's-', label=backend.upper(), linewidth=2, markersize=6, color='#e67e22')
    ax1.set_xlabel('Vector Dimension')
    ax1.set_ylabel('Latency per dot product (us)')
    ax1.set_title('Dot Product Latency: Scalar vs SIMD')
    ax1.set_xscale('log', base=2)
    ax1.set_yscale('log')
    ax1.set_xticks(dimensions)
    ax1.set_xticklabels([str(d) for d in dimensions])
    ax1.legend()

    # Speedup ratios
    ax2.plot(dimensions, speedup, 's-', label=f'{backend.upper()} vs Scalar', linewidth=2.2, markersize=6, color='#2ecc71')
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.6, label='1.0x Baseline')
    for x, y in zip(dimensions, speedup):
        ax2.text(x, y * 1.04, f'{y:.2f}x', ha='center', va='bottom', fontsize=8.5)
    ax2.set_xlabel('Vector Dimension')
    ax2.set_ylabel('Speedup (x)')
    ax2.set_title('SIMD Speedup Factor')
    ax2.set_xscale('log', base=2)
    ax2.set_xticks(dimensions)
    ax2.set_xticklabels([str(d) for d in dimensions])
    ax2.set_ylim(0, max(speedup) * 1.22)
    ax2.legend()

    plt.tight_layout()
    output_path = output_dir / 'simd_speedup.png'
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_quantization_tradeoff(data: Dict[str, Any], output_dir: Path):
    """Chart 2: Quantization tradeoff (Recall@10, p99 Latency, Vector Slab RAM)."""
    print("Generating quantization_tradeoff.png...")

    benchmark = data['quantization_benchmark']
    methods = benchmark['methods']
    recall = benchmark['recall_at_10']
    latency_p99 = benchmark['p99_latency_ms']
    ram_mb = benchmark['ram_mb']
    memory_savings = benchmark['memory_savings_ratio']

    if not (len(methods) == len(recall) == len(latency_p99) == len(ram_mb) == len(memory_savings)):
        raise ValueError("quantization_benchmark arrays have mismatched lengths")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    colors = ['#2ecc71', '#3498db', '#e74c3c'][:len(methods)]
    labels = [m.upper() for m in methods]

    # Recall@10
    bars1 = axes[0].bar(labels, recall, color=colors, alpha=0.85, edgecolor='black', linewidth=1.1)
    axes[0].set_ylabel('Recall@10')
    min_r = min(recall)
    low_lim = 0.8 if min_r >= 0.82 else max(0.0, min_r - 0.08)
    axes[0].set_ylim([low_lim, 1.04])
    axes[0].set_title('Search Quality (Recall@10)')
    axes[0].axhline(y=0.95, color='gray', linestyle='--', alpha=0.55)
    for bar, val in zip(bars1, recall):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (1.04 - low_lim) * 0.02,
            f'{val:.3f}',
            ha='center', va='bottom', fontsize=9
        )

    # p99 Latency (ms)
    bars2 = axes[1].bar(labels, latency_p99, color=colors, alpha=0.85, edgecolor='black', linewidth=1.1)
    axes[1].set_ylabel('p99 Latency (ms)')
    axes[1].set_title('Query Tail Latency (p99)')
    max_lat = max(latency_p99)
    min_lat = min(latency_p99)
    axes[1].set_yscale('log')
    axes[1].set_ylim([max(min_lat * 0.4, 1e-4), max_lat * 2.5])
    for bar, val in zip(bars2, latency_p99):
        fmt = f'{val:.3f}' if val < 0.1 else f'{val:.2f}'
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.15,
            f'{fmt} ms',
            ha='center', va='bottom', fontsize=8.5
        )

    # Vector Slab RAM (MB)
    bars3 = axes[2].bar(labels, ram_mb, color=colors, alpha=0.85, edgecolor='black', linewidth=1.1)
    axes[2].set_ylabel('Vector Slab RAM (MB)')
    axes[2].set_title('Memory Footprint & Compression')
    axes[2].set_yscale('log')
    axes[2].set_ylim([max(min(ram_mb) * 0.4, 1e-3), max(ram_mb) * 3.0])
    for bar, val, ratio in zip(bars3, ram_mb, memory_savings):
        fmt = f'{val:.2f}' if val < 10 else f'{val:.1f}'
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.18,
            f'{fmt} MB\n({ratio:.1f}x)',
            ha='center', va='bottom', fontsize=8.5
        )

    plt.tight_layout()
    output_path = output_dir / 'quantization_tradeoff.png'
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_filtered_recall_collapse(data: Dict[str, Any], output_dir: Path):
    """Chart 3: Naive post-filtering vs LocusDB Adaptive Planner (Exact <5% / ACORN-1 >=5%)."""
    print("Generating filtered_recall_collapse.png...")

    benchmark = data['filtered_search_benchmark']
    selectivities = benchmark['selectivity_pct']
    post_filter_recall = benchmark['post_filter_recall']
    acorn_recall = benchmark['acorn_recall']

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        selectivities, post_filter_recall, 'o--',
        label='Naive Post-Filtering (HNSW top-k then filter)',
        linewidth=2.4, markersize=8, color='#e74c3c'
    )
    ax.plot(
        selectivities, acorn_recall, 's-',
        label='LocusDB Adaptive (Exact SIMD <5% / ACORN-1 >=5%)',
        linewidth=2.4, markersize=8, color='#2ecc71'
    )

    for x, yp, ya in zip(selectivities, post_filter_recall, acorn_recall):
        ax.text(x, yp + 0.035, f'{yp:.2f}', ha='center', va='bottom', fontsize=8.5, color='#c0392b')
        ax.text(x, min(ya + 0.035, 1.04), f'{ya:.2f}', ha='center', va='bottom', fontsize=8.5, color='#1e8449')

    ax.axvline(x=5.0, color='#7f8c8d', linestyle='-.', alpha=0.65, label='Planner Threshold (5%)')
    ax.axhline(y=0.95, color='gray', linestyle=':', alpha=0.6, label='Target Recall (0.95)')
    ax.set_xscale('log')
    ax.set_xlabel('Filter Selectivity (%, log scale)')
    ax.set_ylabel('Recall@10 (vs Exact Filtered GT)')
    ax.set_title('Filtered Search: Recall Collapse Comparison')
    ax.set_ylim([-0.03, 1.12])
    ax.set_xlim([0.35, 70])
    ax.set_xticks(selectivities)
    ax.set_xticklabels([f'{s:g}%' for s in selectivities])
    ax.minorticks_off()
    ax.legend(loc='center left', bbox_to_anchor=(0.01, 0.45))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / 'filtered_recall_collapse.png'
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_hybrid_ndcg(data: Dict[str, Any], output_dir: Path):
    """Chart 4: Dense vs BM25 vs Hybrid RRF vs Hybrid Linear search quality."""
    print("Generating hybrid_ndcg.png...")

    benchmark = data['hybrid_search_benchmark']
    query_types = benchmark['query_types']
    dense_ndcg = benchmark['dense_ndcg']
    bm25_ndcg = benchmark['bm25_ndcg']
    hybrid_rrf_ndcg = benchmark['hybrid_rrf_ndcg']
    hybrid_linear_ndcg = benchmark.get('hybrid_linear_ndcg', hybrid_rrf_ndcg)

    x = np.arange(len(query_types))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11.5, 5.5))

    bars1 = ax.bar(x - 1.5 * width, dense_ndcg, width, label='Dense Only',
                   color='#3498db', alpha=0.88, edgecolor='black', linewidth=0.9)
    bars2 = ax.bar(x - 0.5 * width, bm25_ndcg, width, label='BM25 Only',
                   color='#e67e22', alpha=0.88, edgecolor='black', linewidth=0.9)
    bars3 = ax.bar(x + 0.5 * width, hybrid_rrf_ndcg, width, label='Hybrid RRF (k=60)',
                   color='#2ecc71', alpha=0.88, edgecolor='black', linewidth=0.9)
    bars4 = ax.bar(x + 1.5 * width, hybrid_linear_ndcg, width, label='Hybrid Linear (a=0.5)',
                   color='#9b59b6', alpha=0.88, edgecolor='black', linewidth=0.9)

    ax.set_xlabel('Query Intent')
    ax.set_ylabel('nDCG@10')
    ax.set_title('Hybrid Search Quality: Dense vs BM25 vs Fusion')
    ax.set_xticks(x)
    ax.set_xticklabels(query_types)
    ax.set_ylim([0, 1.12])
    ax.axhline(y=0.80, color='gray', linestyle='--', alpha=0.45, linewidth=1)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=4)

    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.018,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=7.8
            )

    plt.tight_layout()
    output_path = output_dir / 'hybrid_ndcg.png'
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def validate_schema(data: Dict[str, Any]) -> bool:
    """Validate that JSON matches expected schema."""
    required_keys = [
        'simd_benchmark',
        'quantization_benchmark',
        'filtered_search_benchmark',
        'hybrid_search_benchmark',
        'durability_benchmark',
    ]
    missing = [k for k in required_keys if k not in data]
    if missing:
        print(f"Error: Missing required benchmark keys: {missing}", file=sys.stderr)
        return False
    return True


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Generate LocusDB benchmark plots")
    parser.add_argument(
        '--input', '-i',
        type=Path,
        default=Path('bench_results.json'),
        help='Input JSON benchmark results (default: bench_results.json)'
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('docs/charts'),
        help='Output directory for charts (default: docs/charts)'
    )

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading benchmark results from {args.input}...")
    try:
        with open(args.input, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {args.input}: {e}", file=sys.stderr)
        sys.exit(1)

    if not validate_schema(data):
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    print()
    print("=" * 60)
    print("LocusDB Benchmark Plotting")
    print("=" * 60)
    print()

    plot_simd_speedup(data, args.output)
    plot_quantization_tradeoff(data, args.output)
    plot_filtered_recall_collapse(data, args.output)
    plot_hybrid_ndcg(data, args.output)

    print()
    print("=" * 60)
    print("All charts generated successfully!")
    print(f"  Output directory: {args.output.resolve()}")
    print("=" * 60)


if __name__ == '__main__':
    main()
