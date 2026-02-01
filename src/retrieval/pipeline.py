"""Orchestrates the retrieval-augmented generation flow: multi-query retrieve -> synthesize."""

from src.config import Settings
from src.retrieval.models import SynthesisResponse
from src.retrieval.multi_retriever import multi_query_retrieve
from src.retrieval.query_generator import generate_sub_queries
from src.retrieval.synthesizer import synthesize


def run_retrieval(question: str) -> SynthesisResponse:
    """Run the full multi-query RAG pipeline for a given question."""
    settings = Settings()

    print(f"[1/3] Generating {settings.num_sub_queries} sub-queries...")
    sub_queries = generate_sub_queries(question, settings=settings)
    for i, query in enumerate(sub_queries, start=1):
        label = "original" if i == 1 else f"generated"
        print(f"       [{i}] ({label}) {query}")

    print(f"[2/3] Retrieving passages ({settings.per_query_top_k} per query, RRF k={settings.rrf_constant})...")
    sources = multi_query_retrieve(
        question, sub_queries=sub_queries, settings=settings
    )

    if not sources:
        return SynthesisResponse(
            question=question,
            answer="No relevant passages found. Please ingest documents first.",
            sources=[],
        )

    print(f"       Merged to {len(sources)} unique passage(s)")
    print(f"[3/3] Synthesizing answer (model={settings.llm_model})...")
    response = synthesize(question, sources, settings=settings)
    print("       Done.")

    return response
