#!/usr/bin/env python3
"""LocusDB live HTTP client demo (Python standard library only).

Talks to a running ``locusdb-server`` over REST:

1. ``GET  /health``
2. ``POST /v1/collections``            (create a 4d cosine SQ8 collection)
3. ``POST /v1/collections/:name/points/batch`` (batch upsert with metadata + text)
4. ``POST /v1/collections/:name/search`` (filtered hybrid dense + BM25 RRF search)
5. ``GET  /v1/collections/:name/stats``
6. ``GET  /metrics``                   (Prometheus text)

Start a server first, for example::

    cargo build --release -p locusdb-server
    ./target/release/locusdb-server --data-dir ./demo_data --http-port 8080 --grpc-port 50051

Then run::

    python demo/client_http_demo.py --base-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

COLLECTION = "http_demo"

POINTS = [
    {
        "id": 1,
        "vector": [1.0, 0.0, 0.0, 0.0],
        "metadata": {"lang": {"string": "rust"}, "year": {"int64": 2025}},
        "text": "rust hnsw vector search engine",
    },
    {
        "id": 2,
        "vector": [0.9, 0.1, 0.0, 0.0],
        "metadata": {"lang": {"string": "rust"}, "year": {"int64": 2026}},
        "text": "acorn filtered graph traversal",
    },
    {
        "id": 3,
        "vector": [0.0, 1.0, 0.0, 0.0],
        "metadata": {"lang": {"string": "python"}, "year": {"int64": 2025}},
        "text": "python machine learning embeddings",
    },
    {
        "id": 4,
        "vector": [0.0, 0.9, 0.1, 0.0],
        "metadata": {"lang": {"string": "python"}, "year": {"int64": 2024}},
        "text": "bm25 sparse keyword ranking",
    },
    {
        "id": 5,
        "vector": [0.0, 0.0, 1.0, 0.0],
        "metadata": {"lang": {"string": "go"}, "year": {"int64": 2026}},
        "text": "distributed rpc server metrics",
    },
    {
        "id": 6,
        "vector": [0.0, 0.0, 0.0, 1.0],
        "metadata": {"lang": {"string": "rust"}, "year": {"int64": 2023}},
        "text": "wal crash recovery crc32",
    },
]

SEARCH_REQUEST = {
    "vector": [0.8, 0.2, 0.0, 0.0],
    "text": "acorn graph",
    "top_k": 3,
    "filter": {
        "and": [
            {"eq": {"field": "lang", "value": {"string": "rust"}}},
            {"gte": {"field": "year", "value": {"int64": 2024}}},
        ]
    },
    "fusion": {"rrf": {"k": 60}},
    "include_metadata": True,
    "include_text": True,
}


def http_request(
    base_url: str, method: str, path: str, body: Any | None = None
) -> tuple[int, Any]:
    """Send one HTTP request; return (status, parsed JSON or text)."""
    url = base_url.rstrip("/") + path
    data = None
    headers = {"accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["content-type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} failed: HTTP {err.code}: {raw}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"{method} {path} failed: {err.reason}") from err

    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Base URL of a running locusdb-server HTTP listener",
    )
    args = parser.parse_args()
    base = args.base_url

    print(f"LocusDB HTTP client demo -> {base}")

    # 1. Health
    status, health = http_request(base, "GET", "/health")
    print(f"\n[1] GET /health -> {status} {health}")

    # 2. Create collection
    config = {
        "name": COLLECTION,
        "dimension": 4,
        "metric": "cosine",
        "quantization": "sq8",
        "hnsw": {"m": 16, "ef_construction": 200, "ef_search": 64},
        "rescore_factor": 4,
        "filter_exact_threshold": 0.05,
        "wal_sync_on_write": True,
    }
    try:
        status, created = http_request(base, "POST", "/v1/collections", config)
        print(f"\n[2] POST /v1/collections -> {status}")
        print(f"    live_count={created.get('live_count')} dimension={created.get('dimension')}")
    except RuntimeError as err:
        if "HTTP 409" in str(err):
            print("\n[2] POST /v1/collections -> 409 (collection already exists, reusing)")
        else:
            raise

    # 3. Batch upsert
    status, upserted = http_request(
        base, "POST", f"/v1/collections/{COLLECTION}/points/batch", POINTS
    )
    print(f"\n[3] POST /v1/collections/{COLLECTION}/points/batch -> {status} {upserted}")

    # 4. Filtered hybrid search (dense + BM25 + RRF + metadata filter)
    status, hits = http_request(
        base, "POST", f"/v1/collections/{COLLECTION}/search", SEARCH_REQUEST
    )
    print(f"\n[4] POST /v1/collections/{COLLECTION}/search -> {status} ({len(hits)} hits)")
    for rank, hit in enumerate(hits, 1):
        meta = hit.get("metadata") or {}
        lang = meta.get("lang", {}).get("string", "?")
        year = meta.get("year", {}).get("int64", "?")
        print(
            f"    {rank}. id={hit['id']} score={hit['score']:.4f} "
            f"lang={lang} year={year} text={hit.get('text', '')!r}"
        )

    # 5. Collection stats
    status, stats = http_request(base, "GET", f"/v1/collections/{COLLECTION}/stats")
    print(f"\n[5] GET /v1/collections/{COLLECTION}/stats -> {status}")
    print(
        f"    live_count={stats.get('live_count')} "
        f"vector_bytes={stats.get('vector_bytes')} "
        f"quantized_bytes={stats.get('quantized_bytes')} "
        f"memory_savings_ratio={stats.get('memory_savings_ratio')}"
    )

    # 6. Prometheus metrics
    status, metrics = http_request(base, "GET", "/metrics")
    lines = metrics.splitlines() if isinstance(metrics, str) else []
    interesting = [
        line
        for line in lines
        if line.startswith(("locusdb_search_requests_total", "locusdb_upsert_requests_total"))
    ]
    print(f"\n[6] GET /metrics -> {status} ({len(lines)} lines)")
    for line in interesting:
        print(f"    {line}")

    print("\nHTTP demo completed successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
