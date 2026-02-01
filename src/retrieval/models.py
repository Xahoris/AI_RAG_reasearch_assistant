"""Data models for the retrieval and synthesis pipeline."""

from pydantic import BaseModel


class RetrievalResult(BaseModel):
    """A single retrieved passage from the vector store."""

    text: str
    source_pdf: str
    page_number: int
    chunk_index: int
    similarity_score: float
    rrf_score: float | None = None


class SynthesisResponse(BaseModel):
    """The final answer produced by the LLM, with source references."""

    question: str
    answer: str
    sources: list[RetrievalResult]
