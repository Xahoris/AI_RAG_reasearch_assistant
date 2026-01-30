"""Orchestrates the full PDF ingestion flow: parse -> chunk -> embed -> store."""

from pathlib import Path

from src.config import Settings
from src.ingestion.parser import chunk_pages, extract_pages_from_directory
from src.ingestion.utils import get_collection_stats, store_chunks


def run_ingestion(data_dir: Path | None = None) -> dict:
    """Run the complete ingestion pipeline and return statistics."""
    settings = Settings()

    if data_dir is not None:
        settings.data_dir = Path(data_dir)

    print(f"[1/4] Scanning PDFs in: {settings.data_dir}")
    pages = extract_pages_from_directory(settings.data_dir)
    source_pdfs = {p.source_pdf for p in pages}
    print(f"       Found {len(source_pdfs)} PDF(s), extracted {len(pages)} page(s)")

    if not pages:
        print("       No pages extracted. Nothing to ingest.")
        return {"pages": 0, "chunks": 0, "stored": 0}

    print(
        f"[2/4] Chunking pages (size={settings.chunk_size}, overlap={settings.chunk_overlap})"
    )
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    print(f"       Created {len(chunks)} chunk(s)")

    print(f"[3/4] Embedding and storing chunks (model={settings.embedding_model})")
    stored = store_chunks(chunks, settings=settings)
    print(f"       Stored {stored} chunk(s) in ChromaDB")

    print("[4/4] Collection stats:")
    stats = get_collection_stats(settings=settings)
    print(f"       Total chunks: {stats['total_chunks']}")
    print(f"       Total documents: {stats['total_documents']}")

    return {
        "pages": len(pages),
        "chunks": len(chunks),
        "stored": stored,
        "collection_stats": stats,
    }
