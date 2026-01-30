"""Top-K semantic search against ChromaDB."""

import chromadb

from src.config import Settings
from src.ingestion.utils import embed_texts, get_or_create_collection
from src.retrieval.models import RetrievalResult


def retrieve(
    question: str,
    settings: Settings | None = None,
    collection: chromadb.Collection | None = None,
) -> list[RetrievalResult]:
    """Embed the question and retrieve the top-K most similar chunks."""
    settings = settings or Settings()

    if collection is None:
        collection = get_or_create_collection(settings=settings)

    query_embedding = embed_texts([question], settings=settings)[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=settings.retrieval_top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    return [
        RetrievalResult(
            text=doc,
            source_pdf=meta["source_pdf"],
            page_number=meta["page_number"],
            chunk_index=meta["chunk_index"],
            similarity_score=round(1.0 - dist, 4),
        )
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]
