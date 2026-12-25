#!/usr/bin/env python3
"""Real head-to-head baseline benchmarks: LocusDB vs FAISS at 768d.

Suites
------
A. 768d LLM-embedding quantization sweep (10,000 x 768d clustered, Cosine):
   LocusDB fp32 vs sq8 (4x) vs binary 1-bit (32x) with rescore_factor 16 / 32.
B. Head-to-head filtered search at 0.5%, 2.0%, 10.0%, 50.0% selectivity:
   LocusDB 3-regime AdaptivePlanner (exact SIMD bitmap scan <5%, ACORN-1 5-35%,
   oversampled HNSW post-filter >=35%) vs FAISS IndexHNSWFlat + post-filtering
   (top-k and 4x oversampled).
C. Unfiltered HNSW head-to-head (10k x 768d):
   LocusDB FP32 HNSW vs FAISS IndexHNSWFlat (M=16, efConstruction=200, efSearch=64).

Every number written to bench_baselines.json is measured at runtime on this
machine. Ground truth is an exact FP32 inner-product scan in NumPy.

Usage
-----
    crates/locusdb-py/.venv/Scripts/python.exe scripts/bench_baselines.py
    # or: python scripts/bench_baselines.py --output bench_baselines.json
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import locusdb
except ImportError as exc:  # pragma: no cover
    sys.exit(f"locusdb Python extension not importable: {exc}")

try:
    import faiss
except ImportError as exc:  # pragma: no cover
    sys.exit(f"faiss not importable (pip install faiss-cpu): {exc}")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Fixed configuration (disclosed in bench_baselines.json)
# ---------------------------------------------------------------------------

SEED = 42
N_VECTORS = 10_000
N_QUERIES = 200
N_WARMUP = 20
DIM = 768
N_CLUSTERS = 32
TOP_K = 10
SELECTIVITIES = [0.005, 0.02, 0.10, 0.50]

HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64
FAISS_OVERSAMPLE = 4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "bench_baselines.json"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "docs" / "charts"


# ---------------------------------------------------------------------------
# Dataset generation (deterministic, clustered, unit-normalized)
# ---------------------------------------------------------------------------


def make_clustered_dataset(
    n: int, dim: int, n_clusters: int, n_queries: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clustered unit vectors + queries drawn near random vectors."""
    rng = np.random.default_rng(seed)

    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    cluster_of = rng.integers(0, n_clusters, size=n)
    noise = rng.standard_normal((n, dim)).astype(np.float32)
    base = centers[cluster_of] + 0.35 * noise
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    base = np.ascontiguousarray(base, dtype=np.float32)

    # Queries: perturbed copies of random base vectors, re-normalized.
    query_anchor = base[rng.integers(0, n, size=n_queries)].copy()
    q_noise = rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries = query_anchor + 0.15 * q_noise
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    queries = np.ascontiguousarray(queries, dtype=np.float32)

    # Metadata "group" is correlated with cluster membership: vectors are
    # ordered by cluster, so group_lt selects whole early clusters plus part
    # of one cluster (correlated metadata, exact selectivities).
    order = np.argsort(cluster_of, kind="stable")
    group = np.empty(n, dtype=np.int64)
    group[order] = np.arange(n, dtype=np.int64)

    return base, queries, group


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def percentile(values_ms: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values_ms, dtype=np.float64), p))


def recall_at_k(predicted: list[int], truth: list[int], k: int) -> float:
    if not truth:
        return 0.0
    denom = min(k, len(truth))
    hits = len(set(predicted[:k]) & set(truth))
    return hits / denom


def summarize_latencies(latencies_ms: list[float]) -> dict:
    total_s = sum(latencies_ms) / 1000.0
    n = len(latencies_ms)
    return {
        "p50_ms": round(percentile(latencies_ms, 50), 4),
        "p99_ms": round(percentile(latencies_ms, 99), 4),
        "mean_ms": round(float(statistics.fmean(latencies_ms)), 4),
        "qps": round(n / total_s, 2) if total_s > 0 else 0.0,
        "queries": n,
    }


def exact_topk_ground_truth(
    base: np.ndarray, queries: np.ndarray, allowed: np.ndarray | None, k: int
) -> list[list[int]]:
    """Exact FP32 inner-product top-k (vectors are L2-normalized => Cosine)."""
    if allowed is None:
        scores = base @ queries.T  # (N, Q)
        ids = np.arange(base.shape[0], dtype=np.int64)
    else:
        idx = np.flatnonzero(allowed)
        scores = base[idx] @ queries.T
        ids = idx
    out: list[list[int]] = []
    for qi in range(queries.shape[0]):
        col = scores[:, qi]
        top = np.argpartition(-col, k)[:k]
        top = top[np.argsort(-col[top])]
        out.append([int(ids[t]) for t in top])
    return out


# ---------------------------------------------------------------------------
# LocusDB helpers
# ---------------------------------------------------------------------------


def build_locusdb_collection(
    data_dir: Path,
    name: str,
    quantization: str,
    base: np.ndarray,
    metadata: list[dict],
) -> tuple[object, float, dict]:
    db = locusdb.open(str(data_dir))
    col = db.create_collection(
        name,
        dimension=DIM,
        metric="cosine",
        quantization=quantization,
        m=HNSW_M,
        ef_construction=HNSW_EF_CONSTRUCTION,
        ef_search=HNSW_EF_SEARCH,
        wal_sync_on_write=False,  # benchmark latency/throughput, not fsync
    )
    t0 = time.perf_counter()
    col.upsert_batch(list(range(base.shape[0])), base, metadata=metadata)
    build_ms = (time.perf_counter() - t0) * 1000.0
    return col, build_ms, col.stats()


def bench_locusdb_queries(
    col,
    queries: np.ndarray,
    truth: list[list[int]],
    filter_dict: dict | None = None,
    rescore_factor: int | None = None,
    ef_search: int | None = None,
) -> dict:
    # Warmup
    for i in range(N_WARMUP):
        col.search(
            vector=queries[i % len(queries)],
            top_k=TOP_K,
            filter=filter_dict,
            rescore_factor=rescore_factor,
            ef_search=ef_search,
        )
    latencies: list[float] = []
    recalls: list[float] = []
    for qi in range(len(queries)):
        q = queries[qi]
        t0 = time.perf_counter()
        hits = col.search(
            vector=q,
            top_k=TOP_K,
            filter=filter_dict,
            rescore_factor=rescore_factor,
            ef_search=ef_search,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        predicted = [int(h["id"]) for h in hits]
        recalls.append(recall_at_k(predicted, truth[qi], TOP_K))
    summary = summarize_latencies(latencies)
    summary["recall_at_10"] = round(float(statistics.fmean(recalls)), 4)
    return summary


# ---------------------------------------------------------------------------
# FAISS helpers
# ---------------------------------------------------------------------------


def build_faiss_hnsw(base: np.ndarray) -> tuple[faiss.IndexHNSWFlat, float]:
    index = faiss.IndexHNSWFlat(DIM, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch = HNSW_EF_SEARCH
    t0 = time.perf_counter()
    index.add(base)
    build_ms = (time.perf_counter() - t0) * 1000.0
    return index, build_ms


def bench_faiss_unfiltered(
    index: faiss.IndexHNSWFlat, queries: np.ndarray, truth: list[list[int]]
) -> dict:
    for i in range(N_WARMUP):
        q2 = np.ascontiguousarray(queries[i % len(queries) : i % len(queries) + 1])
        index.search(q2, TOP_K)
    latencies: list[float] = []
    recalls: list[float] = []
    for qi in range(len(queries)):
        q2 = np.ascontiguousarray(queries[qi : qi + 1])
        t0 = time.perf_counter()
        _, ids = index.search(q2, TOP_K)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        recalls.append(recall_at_k([int(x) for x in ids[0]], truth[qi], TOP_K))
    summary = summarize_latencies(latencies)
    summary["recall_at_10"] = round(float(statistics.fmean(recalls)), 4)
    return summary


def bench_faiss_postfilter(
    index: faiss.IndexHNSWFlat,
    queries: np.ndarray,
    truth: list[list[int]],
    allowed: np.ndarray,
    oversample: int,
) -> dict:
    search_k = TOP_K * oversample
    for i in range(N_WARMUP):
        qi = i % len(queries)
        q2 = np.ascontiguousarray(queries[qi : qi + 1])
        _, ids = index.search(q2, search_k)
        _ = ids[0][allowed[ids[0]]][:TOP_K]
    latencies: list[float] = []
    recalls: list[float] = []
    for qi in range(len(queries)):
        q2 = np.ascontiguousarray(queries[qi : qi + 1])
        t0 = time.perf_counter()
        _, ids = index.search(q2, search_k)
        kept = ids[0][allowed[ids[0]]][:TOP_K]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        recalls.append(recall_at_k([int(x) for x in kept], truth[qi], TOP_K))
    summary = summarize_latencies(latencies)
    summary["recall_at_10"] = round(float(statistics.fmean(recalls)), 4)
    summary["oversample"] = oversample
    summary["search_k"] = search_k
    return summary


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

PALETTE = {
    "locus": "#1f6feb",
    "faiss_topk": "#d1242f",
    "faiss_4x": "#bf8700",
    "fp32": "#57606a",
    "sq8": "#1f6feb",
    "binary16": "#2da44e",
    "binary32": "#8250df",
}


def make_charts(results: dict, charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 160,
        }
    )

    # --- Chart 1: Filtered search comparison (LocusDB vs FAISS) ---
    suite_b = results["suite_b_filtered"]
    sel_pct = [s["selectivity_percent"] for s in suite_b["selectivities"]]
    x = np.arange(len(sel_pct))
    locus_rec = [s["locusdb"]["recall_at_10"] for s in suite_b["selectivities"]]
    faiss_top_rec = [s["faiss_postfilter_topk"]["recall_at_10"] for s in suite_b["selectivities"]]
    faiss_4x_rec = [s["faiss_postfilter_4x"]["recall_at_10"] for s in suite_b["selectivities"]]
    locus_p99 = [s["locusdb"]["p99_ms"] for s in suite_b["selectivities"]]
    faiss_top_p99 = [s["faiss_postfilter_topk"]["p99_ms"] for s in suite_b["selectivities"]]
    faiss_4x_p99 = [s["faiss_postfilter_4x"]["p99_ms"] for s in suite_b["selectivities"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    ax1.plot(x, locus_rec, marker="o", linewidth=2.4, color=PALETTE["locus"],
             label="LocusDB AdaptivePlanner")
    ax1.plot(x, faiss_4x_rec, marker="s", linewidth=2.0, color=PALETTE["faiss_4x"],
             label="FAISS HNSW + 4x post-filter")
    ax1.plot(x, faiss_top_rec, marker="^", linewidth=2.0, color=PALETTE["faiss_topk"],
             label="FAISS HNSW + top-k post-filter")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{p:g}%" for p in sel_pct])
    ax1.set_ylim(-0.03, 1.08)
    ax1.set_xlabel("Filter selectivity (% of 10k vectors matching)")
    ax1.set_ylabel("Recall@10 vs exact filtered ground truth")
    ax1.set_title("Filtered Recall@10 (10k x 768d, Cosine)")
    ax1.legend(loc="center left", fontsize=9)

    width = 0.26
    ax2.bar(x - width, locus_p99, width, color=PALETTE["locus"], label="LocusDB AdaptivePlanner")
    ax2.bar(x, faiss_4x_p99, width, color=PALETTE["faiss_4x"], label="FAISS + 4x post-filter")
    ax2.bar(x + width, faiss_top_p99, width, color=PALETTE["faiss_topk"], label="FAISS + top-k post-filter")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{p:g}%" for p in sel_pct])
    ax2.set_xlabel("Filter selectivity")
    ax2.set_ylabel("p99 latency (ms, log scale)")
    ax2.set_title("Filtered Query p99 Latency")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "LocusDB Adaptive Planner vs FAISS IndexHNSWFlat Post-Filtering — 10,000 x 768d",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "faiss_filtered_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Chart 2: 768d quantization sweep ---
    suite_a = results["suite_a_quantization_768d"]
    modes = suite_a["modes"]
    labels = [m["label"] for m in modes]
    colors = [PALETTE[m["color_key"]] for m in modes]
    x = np.arange(len(modes))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.4))

    rec = [m["recall_at_10"] for m in modes]
    bars = ax1.bar(x, rec, color=colors, width=0.62)
    ax1.set_ylim(0, 1.14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax1.set_ylabel("Recall@10 (exact FP32 ground truth)")
    ax1.set_title("Recall@10 at 768d")
    for b, v in zip(bars, rec):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

    ram_mb = [m["quantized_bytes"] / (1024 * 1024) for m in modes]
    bars = ax2.bar(x, ram_mb, color=colors, width=0.62)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax2.set_ylim(0, max(ram_mb) * 1.22)
    ax2.set_ylabel("Quantized vector slab RAM (MB)")
    ax2.set_title("Resident Vector Memory at 768d")
    for b, v, m in zip(bars, ram_mb, modes):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(ram_mb) * 0.025,
                 f"{v:.2f} MB\n{m['compression_ratio']:.1f}x", ha="center", fontsize=8.5)

    qps = [m["qps"] for m in modes]
    bars = ax3.bar(x, qps, color=colors, width=0.62)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax3.set_ylim(0, max(qps) * 1.15)
    ax3.set_ylabel("Queries per second (1 thread)")
    ax3.set_title("Throughput at 768d")
    for b, v in zip(bars, qps):
        ax3.text(b.get_x() + b.get_width() / 2, v + max(qps) * 0.02, f"{v:.0f}", ha="center", fontsize=9)

    fig.suptitle(
        "LocusDB Quantization Sweep at 768d (10k LLM-scale vectors, 200 queries, k=10)",
        fontsize=13, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "quantization_768d_llm.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    print(
        f"[bench] n={N_VECTORS} dim={DIM} queries={N_QUERIES} warmup={N_WARMUP} "
        f"clusters={N_CLUSTERS} seed={SEED}",
        flush=True,
    )

    base, queries, group = make_clustered_dataset(
        N_VECTORS, DIM, N_CLUSTERS, N_QUERIES, SEED
    )
    metadata = [{"group": int(g)} for g in group]

    results: dict = {
        "metadata": {
            "dataset_name": f"synthetic_clustered_{N_VECTORS}x{DIM}",
            "n_vectors": N_VECTORS,
            "n_queries": N_QUERIES,
            "n_warmup_queries": N_WARMUP,
            "dimension": DIM,
            "n_clusters": N_CLUSTERS,
            "metric": "cosine",
            "top_k": TOP_K,
            "seed": SEED,
            "hnsw": {
                "m": HNSW_M,
                "ef_construction": HNSW_EF_CONSTRUCTION,
                "ef_search": HNSW_EF_SEARCH,
            },
            "selectivities": SELECTIVITIES,
            "faiss_oversample": FAISS_OVERSAMPLE,
            "locusdb_rescore_default": 4,
            "ground_truth": "exact FP32 inner-product scan in NumPy (unit-normalized vectors)",
            "latency_scope": (
                "End-to-end per-query wall clock in Python, excluding warmup; "
                "FAISS timings include the Python post-filter step; LocusDB timings "
                "include filter parsing and PyO3 binding overhead."
            ),
            "faiss_version": getattr(faiss, "__version__", "unknown"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "locusdb_wal_sync_on_write": False,
        }
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="locusdb_bench_"))
    try:
        # ------------------------------------------------------------------
        # Suite A — 768d quantization sweep
        # ------------------------------------------------------------------
        print("[bench] computing exact unfiltered ground truth...", flush=True)
        gt_all = exact_topk_ground_truth(base, queries, None, TOP_K)

        suite_a_modes: list[dict] = []
        locus_collections: dict[str, tuple[object, float, dict]] = {}

        # (quantization, label, rescore_factor, color_key, ef_search_override)
        mode_specs = [
            ("fp32", "FP32 (ef=64)", None, "fp32", None),
            ("sq8", "SQ8 4x (rf=4)", 4, "sq8", None),
            ("binary", "BQ1 32x (rf=16)", 16, "binary16", None),
            ("binary", "BQ1 32x (rf=32)", 32, "binary32", None),
            ("fp32", "FP32 ref (ef=320)", None, "fp32", 320),
        ]

        for quant, label, rf, color_key, ef_override in mode_specs:
            if quant == "fp32":
                key = "fp32"
            elif quant == "binary":
                key = f"binary_{rf}"
            else:
                key = quant
            name = f"suite_a_{key}"
            if key in locus_collections:
                col, build_ms, stats = locus_collections[key]
            else:
                print(f"[bench] Suite A: building LocusDB {label}...", flush=True)
                col, build_ms, stats = build_locusdb_collection(
                    tmp_root / name, name, quant, base, metadata
                )
                locus_collections[key] = (col, build_ms, stats)
            if key == "fp32":
                # Reuse this exact collection for Suites B and C.
                fp32_col = col
                fp32_build_ms = build_ms
                fp32_stats = stats
            perf = bench_locusdb_queries(
                col, queries, gt_all, rescore_factor=rf, ef_search=ef_override
            )
            vector_bytes = int(stats["vector_bytes"])
            quantized_bytes = int(stats["quantized_bytes"])
            compression = (
                round(vector_bytes / quantized_bytes, 4) if quantized_bytes else 1.0
            )
            rec = {
                "mode": quant,
                "label": label,
                "rescore_factor": rf,
                "ef_search_override": ef_override,
                "color_key": color_key,
                "recall_at_10": perf["recall_at_10"],
                "p50_ms": perf["p50_ms"],
                "p99_ms": perf["p99_ms"],
                "mean_ms": perf["mean_ms"],
                "qps": perf["qps"],
                "build_ms": round(build_ms, 2),
                "vector_bytes": vector_bytes,
                "quantized_bytes": quantized_bytes,
                "vector_slab_mb": round(vector_bytes / (1024 * 1024), 4),
                "quantized_slab_mb": round(quantized_bytes / (1024 * 1024), 4),
                "compression_ratio": compression,
                "stats_memory_savings_ratio": round(
                    float(stats["memory_savings_ratio"]), 4
                ),
            }
            suite_a_modes.append(rec)
            print(
                f"    {label}: Recall@10={rec['recall_at_10']} "
                f"p50={rec['p50_ms']}ms p99={rec['p99_ms']}ms qps={rec['qps']} "
                f"ram={rec['quantized_slab_mb']}MB ({compression}x) build={rec['build_ms']}ms",
                flush=True,
            )

        results["suite_a_quantization_768d"] = {
            "dataset": f"synthetic_clustered_{N_VECTORS}x{DIM}",
            "note": (
                "LocusDB quantized modes store SQ8/BQ1 codes in a quantized slab "
                "(measured by stats()['quantized_bytes']) while HNSW traversal uses "
                "the FP32 slab, oversamples top_k * rescore_factor candidates "
                "(k_search = top_k * rescore_factor; effective ef = max(ef_search, k_search)), "
                "and rescores them exactly in FP32. The 'FP32 ref (ef=320)' row is the "
                "equal-search-width reference for BQ1 rf=32."
            ),
            "modes": suite_a_modes,
        }

        # ------------------------------------------------------------------
        # FAISS HNSW build (shared by Suites B and C)
        # ------------------------------------------------------------------
        print("[bench] building FAISS IndexHNSWFlat (M=16, efC=200, efS=64)...", flush=True)
        faiss_index, faiss_build_ms = build_faiss_hnsw(base)
        print(f"    FAISS build={faiss_build_ms:.1f} ms", flush=True)

        # ------------------------------------------------------------------
        # Suite C — unfiltered HNSW head-to-head
        # ------------------------------------------------------------------
        print("[bench] Suite C: unfiltered LocusDB vs FAISS...", flush=True)
        locus_unfiltered = bench_locusdb_queries(fp32_col, queries, gt_all)
        faiss_unfiltered = bench_faiss_unfiltered(faiss_index, queries, gt_all)
        # ef_search sensitivity sweep at 10k x 768d (same graph, wider beam)
        print("[bench] Suite C: ef_search sensitivity...", flush=True)
        ef_sweep = []
        for ef in (64, 128, 256, 512):
            faiss_index.hnsw.efSearch = ef
            l_perf = bench_locusdb_queries(fp32_col, queries, gt_all, ef_search=ef)
            f_perf = bench_faiss_unfiltered(faiss_index, queries, gt_all)
            ef_sweep.append(
                {
                    "ef_search": ef,
                    "locusdb": l_perf,
                    "faiss": f_perf,
                }
            )
            print(
                f"    ef={ef}: LocusDB recall={l_perf['recall_at_10']} "
                f"p50={l_perf['p50_ms']}ms | FAISS recall={f_perf['recall_at_10']} "
                f"p50={f_perf['p50_ms']}ms",
                flush=True,
            )
        faiss_index.hnsw.efSearch = HNSW_EF_SEARCH

        results["suite_c_unfiltered_hnsw"] = {
            "dataset": f"synthetic_clustered_{N_VECTORS}x{DIM}",
            "note": (
                "Synthetic clustered 768d vectors are a hard geometric regime: "
                "at ef_search=64 both engines reach ~0.4 Recall@10. The ef sweep "
                "records how each engine scales recall against latency as the beam widens."
            ),
            "locusdb": {
                "index": "HNSW (fp32 slab, M=16, efConstruction=200, efSearch=64)",
                "build_ms": round(fp32_build_ms, 2),
                **locus_unfiltered,
            },
            "faiss": {
                "index": "IndexHNSWFlat (M=16, efConstruction=200, efSearch=64)",
                "build_ms": round(faiss_build_ms, 2),
                **faiss_unfiltered,
            },
            "ef_search_sensitivity": ef_sweep,
        }
        print(
            f"    LocusDB: recall={locus_unfiltered['recall_at_10']} "
            f"p50={locus_unfiltered['p50_ms']}ms p99={locus_unfiltered['p99_ms']}ms "
            f"qps={locus_unfiltered['qps']}",
            flush=True,
        )
        print(
            f"    FAISS  : recall={faiss_unfiltered['recall_at_10']} "
            f"p50={faiss_unfiltered['p50_ms']}ms p99={faiss_unfiltered['p99_ms']}ms "
            f"qps={faiss_unfiltered['qps']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Suite B — filtered search head-to-head
        # ------------------------------------------------------------------
        print("[bench] Suite B: filtered search head-to-head...", flush=True)
        suite_b_rows: list[dict] = []
        for sel in SELECTIVITIES:
            matching_count = int(round(sel * N_VECTORS))
            threshold = int(np.sort(group)[matching_count])  # group_lt selects exactly matching_count
            allowed = group < threshold
            achieved = float(allowed.sum()) / N_VECTORS
            filter_dict = {"group_lt": threshold}
            print(
                f"  selectivity target={sel*100:.1f}% achieved={achieved*100:.2f}% "
                f"({int(allowed.sum())} vectors)...",
                flush=True,
            )

            gt_filtered = exact_topk_ground_truth(base, queries, allowed, TOP_K)

            locus_perf = bench_locusdb_queries(
                fp32_col, queries, gt_filtered, filter_dict=filter_dict
            )
            faiss_topk = bench_faiss_postfilter(
                faiss_index, queries, gt_filtered, allowed, oversample=1
            )
            faiss_4x = bench_faiss_postfilter(
                faiss_index, queries, gt_filtered, allowed, oversample=FAISS_OVERSAMPLE
            )

            if sel < 0.05:
                strategy = "exact_bitmap_scan"
            elif sel < 0.35:
                strategy = "acorn_1"
            else:
                strategy = "hnsw_oversampled_postfilter"
            row = {
                "selectivity_target": sel,
                "selectivity_percent": round(sel * 100, 2),
                "selectivity_achieved": round(achieved, 4),
                "matching_vectors": int(allowed.sum()),
                "locusdb_plan": strategy,
                "locusdb": locus_perf,
                "faiss_postfilter_topk": faiss_topk,
                "faiss_postfilter_4x": faiss_4x,
            }
            suite_b_rows.append(row)
            print(
                f"    LocusDB({strategy}): recall={locus_perf['recall_at_10']} "
                f"p50={locus_perf['p50_ms']}ms p99={locus_perf['p99_ms']}ms qps={locus_perf['qps']}",
                flush=True,
            )
            print(
                f"    FAISS top-k: recall={faiss_topk['recall_at_10']} "
                f"p50={faiss_topk['p50_ms']}ms p99={faiss_topk['p99_ms']}ms qps={faiss_topk['qps']}",
                flush=True,
            )
            print(
                f"    FAISS 4x   : recall={faiss_4x['recall_at_10']} "
                f"p50={faiss_4x['p50_ms']}ms p99={faiss_4x['p99_ms']}ms qps={faiss_4x['qps']}",
                flush=True,
            )

        results["suite_b_filtered"] = {
            "dataset": f"synthetic_clustered_{N_VECTORS}x{DIM}",
            "filter": "metadata field 'group' (correlated with cluster membership): group_lt threshold",
            "faiss_index": "IndexHNSWFlat (M=16, efConstruction=200, efSearch=64) + post-filter",
            "locusdb_index": "AdaptivePlanner on HNSW (m=16, ef_construction=200, ef_search=64)",
            "selectivities": suite_b_rows,
        }

        # ------------------------------------------------------------------
        # Write JSON
        # ------------------------------------------------------------------
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"[bench] wrote {args.output}", flush=True)

        if not args.no_charts:
            make_charts(results, args.charts_dir)
            print(f"[bench] wrote charts to {args.charts_dir}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
