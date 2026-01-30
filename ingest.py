"""CLI entry point for the PDF ingestion pipeline.

Usage:
    uv run python ingest.py [data_dir]
"""

import sys
from pathlib import Path

from src.ingestion.pipeline import run_ingestion


def main() -> None:
    """Run the ingestion pipeline with an optional data directory override."""
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    if data_dir and not data_dir.is_dir():
        print(f"Error: '{data_dir}' is not a valid directory.")
        sys.exit(1)

    print("=" * 50)
    print("  PDF Ingestion Pipeline")
    print("=" * 50)

    results = run_ingestion(data_dir=data_dir)

    print("=" * 50)
    print(f"  Done: {results['stored']} chunks from {results['pages']} pages")
    print("=" * 50)


if __name__ == "__main__":
    main()
