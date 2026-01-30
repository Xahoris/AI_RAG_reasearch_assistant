"""OpenAI embedding generation and ChromaDB storage."""

import chromadb
import openai

from src.config import DEFAULT_COLLECTION_NAME, Settings, TextChunk


def embed_texts(
    texts: list[str], settings: Settings | None = None
) -> list[list[float]]:
    """Generate embeddings for a list of texts using the OpenAI API."""
    settings = settings or Settings()
    client = openai.OpenAI(api_key=settings.openai_api_key)

    all_embeddings: list[list[float]] = []
    batch_size = settings.embedding_batch_size

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            input=batch,
            model=settings.embedding_model,
        )
        all_embeddings.extend([item.embedding for item in response.data])

    return all_embeddings


def get_or_create_collection(
    settings: Settings | None = None,
    client: chromadb.ClientAPI | None = None,
) -> chromadb.Collection:
    """Get or create a ChromaDB collection with cosine distance."""
    if client is None:
        settings = settings or Settings()
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    collection_name = settings.collection_name if settings else DEFAULT_COLLECTION_NAME
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def store_chunks(
    chunks: list[TextChunk],
    settings: Settings | None = None,
    collection: chromadb.Collection | None = None,
) -> int:
    """Embed chunks and upsert them into ChromaDB."""
    if not chunks:
        return 0

    if collection is None:
        settings = settings or Settings()
        collection = get_or_create_collection(settings=settings)

    texts = [chunk.text for chunk in chunks]
    embeddings = embed_texts(texts, settings=settings)

    ids = [
        f"{chunk.source_pdf}::p{chunk.page_number}::c{chunk.chunk_index}"
        for chunk in chunks
    ]
    metadatas = [
        {
            "source_pdf": chunk.source_pdf,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return len(chunks)


def get_collection_stats(
    settings: Settings | None = None,
    collection: chromadb.Collection | None = None,
) -> dict:
    """Return basic statistics about the ChromaDB collection."""
    if collection is None:
        settings = settings or Settings()
        collection = get_or_create_collection(settings=settings)

    count = collection.count()

    result = collection.get(include=["metadatas"])
    source_pdfs = (
        {m["source_pdf"] for m in result["metadatas"]} if result["metadatas"] else set()
    )

    return {
        "total_chunks": count,
        "total_documents": len(source_pdfs),
        "source_pdfs": sorted(source_pdfs),
    }
