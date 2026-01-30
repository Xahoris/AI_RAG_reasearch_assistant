"""Orchestrates the retrieval-augmented generation flow: retrieve -> synthesize."""

from src.config import Settings
from src.retrieval.models import SynthesisResponse
from src.retrieval.retriever import retrieve
from src.retrieval.synthesizer import synthesize


def run_retrieval(question: str) -> SynthesisResponse:
    """Run the full RAG pipeline for a given question."""
    settings = Settings()

    print(f"[1/2] Retrieving top-{settings.retrieval_top_k} passages...")
    sources = retrieve(question, settings=settings)

    if not sources:
        return SynthesisResponse(
            question=question,
            answer="No relevant passages found. Please ingest documents first.",
            sources=[],
        )

    print(f"       Found {len(sources)} passage(s)")
    print(f"[2/2] Synthesizing answer (model={settings.llm_model})...")
    response = synthesize(question, sources, settings=settings)
    print("       Done.")

    return response
