"""Tests for the retrieval and synthesis pipeline modules."""

from unittest.mock import MagicMock, patch

import chromadb
import pytest

from src.retrieval.models import RetrievalResult, SynthesisResponse
from src.retrieval.retriever import retrieve
from src.retrieval.synthesizer import SYSTEM_PROMPT, _build_context, synthesize


# --- Models ---


class TestRetrievalResult:
    """Tests for the RetrievalResult model."""

    def test_valid_result(self):
        result = RetrievalResult(
            text="Some passage text.",
            source_pdf="paper.pdf",
            page_number=3,
            chunk_index=0,
            similarity_score=0.92,
        )
        assert result.text == "Some passage text."
        assert result.similarity_score == 0.92

    def test_rejects_missing_fields(self):
        with pytest.raises(Exception):
            RetrievalResult(text="hello")


class TestSynthesisResponse:
    """Tests for the SynthesisResponse model."""

    def test_valid_response(self):
        source = RetrievalResult(
            text="text",
            source_pdf="a.pdf",
            page_number=1,
            chunk_index=0,
            similarity_score=0.9,
        )
        resp = SynthesisResponse(
            question="What is AI?",
            answer="AI is artificial intelligence.",
            sources=[source],
        )
        assert resp.question == "What is AI?"
        assert len(resp.sources) == 1

    def test_empty_sources(self):
        resp = SynthesisResponse(
            question="q",
            answer="a",
            sources=[],
        )
        assert resp.sources == []


# --- _build_context ---


class TestBuildContext:
    """Tests for the _build_context helper."""

    def _make_sources(self, count: int = 2) -> list[RetrievalResult]:
        return [
            RetrievalResult(
                text=f"Passage {i} content.",
                source_pdf=f"paper{i}.pdf",
                page_number=i,
                chunk_index=0,
                similarity_score=0.9,
            )
            for i in range(1, count + 1)
        ]

    def test_formats_single_source(self):
        sources = self._make_sources(1)
        context = _build_context(sources)
        assert "[1] paper1.pdf, p.1" in context
        assert "Passage 1 content." in context

    def test_formats_multiple_sources(self):
        sources = self._make_sources(3)
        context = _build_context(sources)
        assert "[1] paper1.pdf, p.1" in context
        assert "[2] paper2.pdf, p.2" in context
        assert "[3] paper3.pdf, p.3" in context

    def test_empty_sources(self):
        context = _build_context([])
        assert context == ""


# --- Retriever ---


class TestRetriever:
    """Tests for the retrieve function with mocked dependencies."""

    @pytest.fixture
    def ephemeral_collection(self) -> chromadb.Collection:
        """Create an ephemeral ChromaDB collection seeded with test data."""
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(
            name="test_retrieval",
            metadata={"hnsw:space": "cosine"},
        )
        collection.upsert(
            ids=["doc1", "doc2", "doc3"],
            embeddings=[[0.1] * 1536, [0.2] * 1536, [0.9] * 1536],
            documents=[
                "Path planning uses A* algorithm.",
                "Neural networks learn representations.",
                "Dijkstra finds shortest paths.",
            ],
            metadatas=[
                {"source_pdf": "robotics.pdf", "page_number": 1, "chunk_index": 0},
                {"source_pdf": "ml.pdf", "page_number": 5, "chunk_index": 1},
                {"source_pdf": "robotics.pdf", "page_number": 3, "chunk_index": 2},
            ],
        )
        return collection

    @patch("src.retrieval.retriever.embed_texts")
    def test_retrieve_returns_results(self, mock_embed, ephemeral_collection):
        mock_embed.return_value = [[0.1] * 1536]

        mock_settings = MagicMock()
        mock_settings.retrieval_top_k = 2

        results = retrieve(
            "path planning algorithms",
            settings=mock_settings,
            collection=ephemeral_collection,
        )
        assert len(results) == 2
        assert all(isinstance(r, RetrievalResult) for r in results)

    @patch("src.retrieval.retriever.embed_texts")
    def test_retrieve_similarity_scores(self, mock_embed, ephemeral_collection):
        mock_embed.return_value = [[0.1] * 1536]

        mock_settings = MagicMock()
        mock_settings.retrieval_top_k = 3

        results = retrieve(
            "test query",
            settings=mock_settings,
            collection=ephemeral_collection,
        )
        for r in results:
            assert 0.0 <= r.similarity_score <= 1.0

    @patch("src.retrieval.retriever.embed_texts")
    def test_retrieve_empty_collection(self, mock_embed):
        mock_embed.return_value = [[0.1] * 1536]

        client = chromadb.EphemeralClient()
        empty_collection = client.get_or_create_collection(
            name="empty",
            metadata={"hnsw:space": "cosine"},
        )

        mock_settings = MagicMock()
        mock_settings.retrieval_top_k = 5

        results = retrieve(
            "anything",
            settings=mock_settings,
            collection=empty_collection,
        )
        assert results == []

    @patch("src.retrieval.retriever.embed_texts")
    def test_retrieve_metadata_populated(self, mock_embed, ephemeral_collection):
        mock_embed.return_value = [[0.1] * 1536]

        mock_settings = MagicMock()
        mock_settings.retrieval_top_k = 1

        results = retrieve(
            "test",
            settings=mock_settings,
            collection=ephemeral_collection,
        )
        assert len(results) == 1
        assert results[0].source_pdf != ""
        assert results[0].page_number >= 1


# --- Synthesizer ---


class TestSynthesizer:
    """Tests for the synthesize function with mocked OpenAI client."""

    def _make_sources(self) -> list[RetrievalResult]:
        return [
            RetrievalResult(
                text="A* is an informed search algorithm.",
                source_pdf="robotics.pdf",
                page_number=1,
                chunk_index=0,
                similarity_score=0.95,
            ),
        ]

    @patch("src.retrieval.synthesizer.openai.OpenAI")
    def test_synthesize_returns_response(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "A* is used for path planning."
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )

        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.llm_temperature = 0.2

        sources = self._make_sources()
        response = synthesize("What is A*?", sources, settings=mock_settings)

        assert isinstance(response, SynthesisResponse)
        assert response.question == "What is A*?"
        assert response.answer == "A* is used for path planning."
        assert len(response.sources) == 1

    @patch("src.retrieval.synthesizer.openai.OpenAI")
    def test_synthesize_calls_openai_correctly(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "answer"
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )

        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.llm_temperature = 0.2

        sources = self._make_sources()
        synthesize("question", sources, settings=mock_settings)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o-mini"
        assert call_kwargs["temperature"] == 0.2
        assert call_kwargs["messages"][0]["role"] == "system"
        assert call_kwargs["messages"][0]["content"] == SYSTEM_PROMPT
        assert "question" in call_kwargs["messages"][1]["content"]

    @patch("src.retrieval.synthesizer.openai.OpenAI")
    def test_synthesize_handles_none_content(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = None
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )

        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.llm_temperature = 0.2

        sources = self._make_sources()
        response = synthesize("question", sources, settings=mock_settings)
        assert response.answer == ""
