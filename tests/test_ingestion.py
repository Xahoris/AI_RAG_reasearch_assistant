"""Tests for the ingestion pipeline modules."""

from pathlib import Path
from unittest.mock import patch

import chromadb
import pytest

from src.config import PageContent, TextChunk
from src.ingestion.parser import (
    chunk_pages,
    clean_text,
    count_tokens,
    extract_pages,
    extract_pages_from_directory,
)
from src.ingestion.utils import get_or_create_collection, store_chunks


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# --- clean_text ---


class TestCleanText:
    """Tests for the clean_text function."""

    def test_normalizes_whitespace(self):
        assert clean_text("hello   world") == "hello world"

    def test_collapses_newlines(self):
        assert clean_text("a\n\n\n\nb") == "a\n\nb"

    def test_removes_null_bytes(self):
        assert clean_text("hello\x00world") == "helloworld"

    def test_strips_edges(self):
        assert clean_text("  hello  ") == "hello"

    def test_empty_string(self):
        assert clean_text("") == ""


# --- count_tokens ---


class TestCountTokens:
    """Tests for the count_tokens function."""

    def test_returns_positive_for_text(self):
        assert count_tokens("Hello, world!") > 0

    def test_empty_string_returns_zero(self):
        assert count_tokens("") == 0

    def test_longer_text_has_more_tokens(self):
        short = count_tokens("Hello")
        long = count_tokens("Hello, this is a much longer sentence with many words.")
        assert long > short


# --- extract_pages ---


class TestExtractPages:
    """Tests for PDF page extraction."""

    @pytest.fixture
    def sample_pdf(self) -> Path | None:
        """Return a path to a real PDF in the data directory, or skip."""
        pdfs = list(DATA_DIR.glob("*.pdf"))
        if not pdfs:
            pytest.skip("No PDF files found in data/ directory")
        return pdfs[0]

    def test_extract_pages_returns_page_content(self, sample_pdf):
        pages = extract_pages(sample_pdf)
        assert len(pages) > 0
        assert all(isinstance(p, PageContent) for p in pages)

    def test_page_numbers_are_positive(self, sample_pdf):
        pages = extract_pages(sample_pdf)
        assert all(p.page_number >= 1 for p in pages)

    def test_source_pdf_is_filename(self, sample_pdf):
        pages = extract_pages(sample_pdf)
        assert all(p.source_pdf == sample_pdf.name for p in pages)

    def test_no_empty_text(self, sample_pdf):
        pages = extract_pages(sample_pdf)
        assert all(p.text.strip() for p in pages)


class TestExtractPagesFromDirectory:
    """Tests for directory-level PDF extraction."""

    def test_extracts_from_data_dir(self):
        pdfs = list(DATA_DIR.glob("*.pdf"))
        if not pdfs:
            pytest.skip("No PDF files found in data/ directory")

        pages = extract_pages_from_directory(DATA_DIR)
        assert len(pages) > 0

        source_pdfs = {p.source_pdf for p in pages}
        assert len(source_pdfs) == len(pdfs)


# --- chunk_pages ---


class TestChunkPages:
    """Tests for the sentence-based chunking logic."""

    def _make_pages(self, texts: list[str]) -> list[PageContent]:
        """Helper to create PageContent objects for testing."""
        return [
            PageContent(text=t, page_number=i + 1, source_pdf="test.pdf")
            for i, t in enumerate(texts)
        ]

    def test_single_short_page_produces_one_chunk(self):
        pages = self._make_pages(["This is a short sentence."])
        chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=10)
        assert len(chunks) == 1
        assert chunks[0].text == "This is a short sentence."

    def test_chunks_have_sequential_indices(self):
        pages = self._make_pages(["First sentence. Second sentence. Third sentence."])
        chunks = chunk_pages(pages, chunk_size=5, chunk_overlap=2)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_all_chunks_are_text_chunk_models(self):
        pages = self._make_pages(["Hello world. Goodbye world."])
        chunks = chunk_pages(pages, chunk_size=50, chunk_overlap=10)
        assert all(isinstance(c, TextChunk) for c in chunks)

    def test_token_count_is_populated(self):
        pages = self._make_pages(["A sample sentence for testing tokens."])
        chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=10)
        assert all(c.token_count > 0 for c in chunks)

    def test_empty_pages_produce_no_chunks(self):
        chunks = chunk_pages([], chunk_size=100, chunk_overlap=10)
        assert chunks == []

    def test_chunk_size_respected(self):
        long_text = ". ".join([f"Sentence number {i}" for i in range(50)]) + "."
        pages = self._make_pages([long_text])
        chunks = chunk_pages(pages, chunk_size=30, chunk_overlap=5)
        for chunk in chunks:
            assert chunk.token_count <= 35  # allow small overshoot from single sentence


# --- store (with ephemeral ChromaDB client) ---


class TestStore:
    """Tests for ChromaDB storage using an ephemeral client."""

    @pytest.fixture
    def ephemeral_collection(self) -> chromadb.Collection:
        """Create an ephemeral ChromaDB collection for testing."""
        client = chromadb.EphemeralClient()
        return client.get_or_create_collection(
            name="test_collection",
            metadata={"hnsw:space": "cosine"},
        )

    @pytest.fixture
    def sample_chunks(self) -> list[TextChunk]:
        """Create sample chunks for testing."""
        return [
            TextChunk(
                text="Machine learning is a subset of artificial intelligence.",
                chunk_index=0,
                page_number=1,
                source_pdf="test.pdf",
                token_count=9,
            ),
            TextChunk(
                text="Neural networks are inspired by biological neurons.",
                chunk_index=1,
                page_number=1,
                source_pdf="test.pdf",
                token_count=8,
            ),
        ]

    @patch("src.ingestion.store.embed_texts")
    def test_store_chunks_returns_count(
        self, mock_embed, ephemeral_collection, sample_chunks
    ):
        mock_embed.return_value = [[0.1] * 1536, [0.2] * 1536]

        count = store_chunks(
            sample_chunks,
            collection=ephemeral_collection,
        )
        assert count == 2

    @patch("src.ingestion.store.embed_texts")
    def test_store_chunks_persists_to_collection(
        self, mock_embed, ephemeral_collection, sample_chunks
    ):
        mock_embed.return_value = [[0.1] * 1536, [0.2] * 1536]

        store_chunks(sample_chunks, collection=ephemeral_collection)
        assert ephemeral_collection.count() == 2

    @patch("src.ingestion.store.embed_texts")
    def test_store_chunks_metadata(
        self, mock_embed, ephemeral_collection, sample_chunks
    ):
        mock_embed.return_value = [[0.1] * 1536, [0.2] * 1536]

        store_chunks(sample_chunks, collection=ephemeral_collection)

        result = ephemeral_collection.get(include=["metadatas"])
        metadatas = result["metadatas"]
        assert all(m["source_pdf"] == "test.pdf" for m in metadatas)
        assert {m["chunk_index"] for m in metadatas} == {0, 1}

    @patch("src.ingestion.store.embed_texts")
    def test_upsert_is_idempotent(
        self, mock_embed, ephemeral_collection, sample_chunks
    ):
        mock_embed.return_value = [[0.1] * 1536, [0.2] * 1536]

        store_chunks(sample_chunks, collection=ephemeral_collection)
        store_chunks(sample_chunks, collection=ephemeral_collection)
        assert ephemeral_collection.count() == 2

    def test_store_empty_chunks(self, ephemeral_collection):
        count = store_chunks([], collection=ephemeral_collection)
        assert count == 0

    def test_get_or_create_collection_with_ephemeral(self):
        client = chromadb.EphemeralClient()
        collection = get_or_create_collection(client=client)
        assert collection is not None
        assert collection.name == "research_papers"
