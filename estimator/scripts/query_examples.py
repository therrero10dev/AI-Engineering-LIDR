#!/usr/bin/env python
"""Run five example queries against ``POST /search`` and save the results.

Needs the API running with documents already ingested. From ``estimator/``::

    docker compose up -d
    docker compose run --rm estimator python scripts/query_examples.py

The report is printed and written to ``scripts/output_examples.txt``. Pass
``--base-url`` to target another server (outside Docker the default is
``http://localhost:8000``).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent / "output_examples.txt"

# Inside a container the API is reached through its Compose service name.
DEFAULT_BASE_URL = (
    "http://estimator:8000" if Path("/.dockerenv").exists() else "http://localhost:8000"
)

TOP_K = 5
PREVIEW_CHARS = 120

# (what the query probes, query)
QUERIES = [
    (
        "Close match",
        "REST API development with JWT authentication for financial sector",
    ),
    (
        "Same idea, different wording",
        "secure backend service with token-based access control for banking application",
    ),
    (
        "Unrelated topic (expect high distances)",
        "mobile application for restaurant reservations",
    ),
    (
        "Short and generic",
        "integration with external system",
    ),
    (
        "Specific technical vocabulary",
        "migration from monilith to microservices architecture using Kubernetes",
    ),
]


def search(base_url: str, query: str) -> dict:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/search",
        data=json.dumps({"query": query, "k": TOP_K}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def format_report(number: int, label: str, response: dict) -> str:
    lines = [
        f"Query {number} - {label}",
        f'"{response["query"]}"',
        f"{len(response['results'])} result(s) in {response['search_time_ms']} ms",
    ]
    for rank, result in enumerate(response["results"], start=1):
        # Collapse newlines and indentation so each preview stays on one line.
        preview = " ".join(result["content"].split())[:PREVIEW_CHARS]
        lines.append(
            f"  {rank}. chunk_id={result['chunk_id']} "
            f"distance={result['distance']:.4f} chunk_type={result['chunk_type']}"
        )
        lines.append(f"     {preview}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the example queries against POST /search.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="default: %(default)s")
    args = parser.parse_args()

    reports = []
    for number, (label, query) in enumerate(QUERIES, start=1):
        try:
            response = search(args.base_url, query)
        except urllib.error.HTTPError as exc:
            print(f"error: query {number} returned HTTP {exc.code}", file=sys.stderr)
            return 1
        except OSError as exc:
            print(f"error: cannot reach {args.base_url}: {exc}", file=sys.stderr)
            return 1
        reports.append(format_report(number, label, response))
        print(reports[-1])

    OUTPUT_PATH.write_text("\n".join(reports), encoding="utf-8")
    print(f"Results saved to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
