"""Multi-query retrieval with Reciprocal Rank Fusion (RRF) scoring."""

import chromadb

from src.config import Settings
from src.retrieval.models import RetrievalResult
from src.retrieval.query_generator import generate_sub_queries
from src.retrieval.retriever import retrieve


def _build_chunk_key(result: RetrievalResult) -> str:
    """Build a unique deduplication key matching the ingestion ID format."""
    return f"{result.source_pdf}::{result.page_number}::{result.chunk_index}"


def _compute_rrf_scores(
    ranked_lists: list[list[RetrievalResult]],
    rrf_k: int,
) -> dict[str, float]:
    """Compute RRF scores across multiple ranked result lists.

    Formula: score(chunk) = sum(1 / (k + rank)) for each list containing the chunk.
    Rank is 1-based (first result has rank 1).
    """
    scores: dict[str, float] = {}
    for result_list in ranked_lists:
        for rank, result in enumerate(result_list, start=1):
            key = _build_chunk_key(result)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def _merge_and_rank(
    ranked_lists: list[list[RetrievalResult]],
    rrf_k: int,
    top_k: int,
) -> list[RetrievalResult]:
    """Deduplicate, apply RRF scoring, and return the top-K results.

    For duplicate chunks across lists, keeps the instance with the highest
    similarity_score and attaches the computed RRF score.
    """
    rrf_scores = _compute_rrf_scores(ranked_lists, rrf_k)

    best_results: dict[str, RetrievalResult] = {}
    for result_list in ranked_lists:
        for result in result_list:
            key = _build_chunk_key(result)
            existing = best_results.get(key)
            if existing is None or result.similarity_score > existing.similarity_score:
                best_results[key] = result

    for key, result in best_results.items():
        best_results[key] = result.model_copy(
            update={"rrf_score": round(rrf_scores[key], 6)}
        )

    sorted_results = sorted(
        best_results.values(),
        key=lambda r: r.rrf_score or 0.0,
        reverse=True,
    )
    return sorted_results[:top_k]


def multi_query_retrieve(
    question: str,
    sub_queries: list[str] | None = None,
    settings: Settings | None = None,
    collection: chromadb.Collection | None = None,
) -> list[RetrievalResult]:
    """Orchestrate multi-query retrieval with RRF ranking.

    Generates sub-queries (or uses provided ones), runs a separate retrieval
    for each, then merges and ranks results using Reciprocal Rank Fusion.
    """
    settings = settings or Settings()

    if sub_queries is None:
        sub_queries = generate_sub_queries(question, settings=settings)

    per_query_settings = settings.model_copy(
        update={"retrieval_top_k": settings.per_query_top_k}
    )

    ranked_lists: list[list[RetrievalResult]] = []
    for query in sub_queries:
        results = retrieve(query, settings=per_query_settings, collection=collection)
        ranked_lists.append(results)

    return _merge_and_rank(
        ranked_lists,
        rrf_k=settings.rrf_constant,
        top_k=settings.retrieval_top_k,
    )
