"""CLI entry point for the RAG retrieval pipeline.

Usage:
    uv run python ask.py "What algorithms are used for path planning?"
"""

import argparse

from src.retrieval.pipeline import run_retrieval


def main() -> None:
    """Run the retrieval pipeline with a question from the command line."""
    parser = argparse.ArgumentParser(
        description="Ask a question to the RAG Research Assistant.",
    )
    parser.add_argument("question", help="The question to ask")
    args = parser.parse_args()

    print("=" * 50)
    print("  RAG Research Assistant")
    print("=" * 50)
    print(f"\nQuestion: {args.question}\n")

    response = run_retrieval(args.question)

    print(f"\nAnswer:\n{response.answer}")

    if response.sources:
        print(f"\nSources ({len(response.sources)}):")
        for source in response.sources:
            similarity_pct = source.similarity_score * 100
            rrf_info = f", RRF: {source.rrf_score:.4f}" if source.rrf_score else ""
            print(
                f"  - {source.source_pdf}, p.{source.page_number} "
                f"(similarity: {similarity_pct:.1f}%{rrf_info})"
            )

    print("=" * 50)


if __name__ == "__main__":
    main()
