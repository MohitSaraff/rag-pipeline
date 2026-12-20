#!/usr/bin/env python3
"""Seed the sample engineering docs corpus into a running RAG API instance."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def main() -> int:
    base_url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"
    files = sorted(p for p in CORPUS_DIR.iterdir() if p.is_file())
    if not files:
        print(f"No files found in {CORPUS_DIR}", file=sys.stderr)
        return 1

    with httpx.Client(timeout=30.0) as client:
        for path in files:
            with path.open("rb") as fh:
                resp = client.post(
                    f"{base_url}/ingest",
                    files={"file": (path.name, fh.read())},
                )
                resp.raise_for_status()
                data = resp.json()
                print(
                    f"Indexed {data['source']:32s} -> {data['chunks_indexed']:2d} chunks ({data['latency_ms']}ms)"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
