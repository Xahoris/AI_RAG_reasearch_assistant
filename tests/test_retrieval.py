"""Tests for the retrieval and synthesis pipeline modules."""

from unittest.mock import MagicMock, patch

import chromadb
import pytest

from src.retrieval.models import RetrievalResult, SynthesisResponse
from src.retrieval.multi_retriever import (
    _build_chunk_key,
    _compute_rrf_scores,
    _merge_and_rank,
    multi_query_retrieve,
)
from src.retrieval.query_generator import generate_sub_queries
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

    def test_rrf_score_defaults_to_none(self):
        result = RetrievalResult(
            text="text",
            source_pdf="paper.pdf",
            page_number=1,
            chunk_index=0,
            similarity_score=0.9,
        )
        assert result.rrf_score is None

    def test_rrf_score_can_be_set(self):
        result = RetrievalResult(
            text="text",
            source_pdf="paper.pdf",
            page_number=1,
            chunk_index=0,
            similarity_score=0.9,
            rrf_score=0.0328,
        )
        assert result.rrf_score == 0.0328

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


# --- Query Generator ---


class TestQueryGenerator:
    """Tests for the generate_sub_queries function."""

    @patch("src.retrieval.query_generator.openai.OpenAI")
    def test_returns_original_plus_generated(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "What are path planning methods?\nHow do robots navigate?"
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )

        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.num_sub_queries = 3

        queries = generate_sub_queries("trajectory planning algorithms", settings=mock_settings)

        assert len(queries) == 3
        assert queries[0] == "trajectory planning algorithms"
        assert queries[1] == "What are path planning methods?"
        assert queries[2] == "How do robots navigate?"

    @patch("src.retrieval.query_generator.openai.OpenAI")
    def test_truncates_excess_generated_queries(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "query1\nquery2\nquery3\nquery4"
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )

        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.num_sub_queries = 3

        queries = generate_sub_queries("test question", settings=mock_settings)
        assert len(queries) == 3
        assert queries[0] == "test question"

    def test_single_query_skips_llm(self):
        """When num_sub_queries=1, no LLM call is made."""
        mock_settings = MagicMock()
        mock_settings.num_sub_queries = 1

        queries = generate_sub_queries("just one", settings=mock_settings)
        assert queries == ["just one"]

    @patch("src.retrieval.query_generator.openai.OpenAI")
    def test_handles_empty_llm_response(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = ""
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )

        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.num_sub_queries = 3

        queries = generate_sub_queries("test", settings=mock_settings)
        assert queries[0] == "test"
        assert len(queries) >= 1


# --- RRF Scoring ---


def _make_result(pdf: str, page: int, chunk: int, score: float) -> RetrievalResult:
    """Helper to create a RetrievalResult for testing."""
    return RetrievalResult(
        text=f"Text from {pdf} p{page} c{chunk}",
        source_pdf=pdf,
        page_number=page,
        chunk_index=chunk,
        similarity_score=score,
    )


class TestRRFScoring:
    """Tests for the _compute_rrf_scores function."""

    def test_single_list_scoring(self):
        results = [
            _make_result("a.pdf", 1, 0, 0.9),
            _make_result("b.pdf", 2, 1, 0.8),
        ]
        scores = _compute_rrf_scores([results], rrf_k=60)

        key_a = "a.pdf::1::0"
        key_b = "b.pdf::2::1"
        assert scores[key_a] == pytest.approx(1.0 / 61)
        assert scores[key_b] == pytest.approx(1.0 / 62)

    def test_duplicate_across_lists_accumulates(self):
        """Same chunk in two lists gets scores summed."""
        list1 = [_make_result("a.pdf", 1, 0, 0.9)]
        list2 = [_make_result("a.pdf", 1, 0, 0.85)]

        scores = _compute_rrf_scores([list1, list2], rrf_k=60)

        key = "a.pdf::1::0"
        expected = 1.0 / 61 + 1.0 / 61
        assert scores[key] == pytest.approx(expected)

    def test_different_ranks_across_lists(self):
        """Same chunk at rank 1 in one list and rank 2 in another."""
        list1 = [
            _make_result("a.pdf", 1, 0, 0.9),
            _make_result("b.pdf", 2, 1, 0.8),
        ]
        list2 = [
            _make_result("b.pdf", 2, 1, 0.85),
            _make_result("a.pdf", 1, 0, 0.7),
        ]

        scores = _compute_rrf_scores([list1, list2], rrf_k=60)

        key_a = "a.pdf::1::0"
        key_b = "b.pdf::2::1"
        assert scores[key_a] == pytest.approx(1.0 / 61 + 1.0 / 62)
        assert scores[key_b] == pytest.approx(1.0 / 62 + 1.0 / 61)

    def test_empty_lists(self):
        scores = _compute_rrf_scores([], rrf_k=60)
        assert scores == {}


class TestMergeAndRank:
    """Tests for the _merge_and_rank function."""

    def test_deduplicates_and_ranks(self):
        list1 = [
            _make_result("a.pdf", 1, 0, 0.9),
            _make_result("b.pdf", 2, 1, 0.8),
        ]
        list2 = [
            _make_result("a.pdf", 1, 0, 0.85),
            _make_result("c.pdf", 3, 2, 0.7),
        ]

        results = _merge_and_rank([list1, list2], rrf_k=60, top_k=5)

        keys = [_build_chunk_key(r) for r in results]
        assert len(keys) == len(set(keys)), "Duplicates should be removed"

    def test_keeps_highest_similarity_for_duplicates(self):
        list1 = [_make_result("a.pdf", 1, 0, 0.9)]
        list2 = [_make_result("a.pdf", 1, 0, 0.7)]

        results = _merge_and_rank([list1, list2], rrf_k=60, top_k=5)

        a_result = [r for r in results if _build_chunk_key(r) == "a.pdf::1::0"][0]
        assert a_result.similarity_score == 0.9

    def test_rrf_scores_assigned(self):
        list1 = [_make_result("a.pdf", 1, 0, 0.9)]
        results = _merge_and_rank([list1], rrf_k=60, top_k=5)
        assert results[0].rrf_score is not None
        assert results[0].rrf_score > 0

    def test_respects_top_k(self):
        results_list = [
            _make_result(f"p{i}.pdf", i, 0, 0.9 - i * 0.01) for i in range(10)
        ]
        merged = _merge_and_rank([results_list], rrf_k=60, top_k=3)
        assert len(merged) == 3

    def test_sorted_by_rrf_descending(self):
        list1 = [
            _make_result("a.pdf", 1, 0, 0.9),
            _make_result("b.pdf", 2, 1, 0.8),
        ]
        list2 = [
            _make_result("a.pdf", 1, 0, 0.85),
            _make_result("c.pdf", 3, 2, 0.7),
        ]

        results = _merge_and_rank([list1, list2], rrf_k=60, top_k=5)
        rrf_scores = [r.rrf_score for r in results]
        assert rrf_scores == sorted(rrf_scores, reverse=True)


# --- Multi-Query Retrieve ---


class TestMultiQueryRetrieve:
    """Tests for the multi_query_retrieve orchestration."""

    @pytest.fixture
    def ephemeral_collection(self) -> chromadb.Collection:
        """Create an ephemeral ChromaDB collection seeded with test data."""
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(
            name="test_multi_retrieval",
            metadata={"hnsw:space": "cosine"},
        )
        collection.upsert(
            ids=[
                "robotics.pdf::1::0",
                "ml.pdf::5::1",
                "robotics.pdf::3::2",
                "control.pdf::2::0",
                "planning.pdf::1::0",
            ],
            embeddings=[
                [0.1] * 1536,
                [0.2] * 1536,
                [0.9] * 1536,
                [0.5] * 1536,
                [0.15] * 1536,
            ],
            documents=[
                "Path planning uses A* algorithm.",
                "Neural networks learn representations.",
                "Dijkstra finds shortest paths.",
                "PID control for robots.",
                "RRT for motion planning.",
            ],
            metadatas=[
                {"source_pdf": "robotics.pdf", "page_number": 1, "chunk_index": 0},
                {"source_pdf": "ml.pdf", "page_number": 5, "chunk_index": 1},
                {"source_pdf": "robotics.pdf", "page_number": 3, "chunk_index": 2},
                {"source_pdf": "control.pdf", "page_number": 2, "chunk_index": 0},
                {"source_pdf": "planning.pdf", "page_number": 1, "chunk_index": 0},
            ],
        )
        return collection

    @patch("src.retrieval.retriever.embed_texts")
    def test_multi_retrieve_with_provided_sub_queries(
        self, mock_embed, ephemeral_collection
    ):
        """Test multi-query retrieval with pre-supplied sub-queries."""
        mock_embed.return_value = [[0.1] * 1536]

        mock_settings = MagicMock()
        mock_settings.retrieval_top_k = 3
        mock_settings.per_query_top_k = 2
        mock_settings.rrf_constant = 60
        mock_settings.model_copy = lambda update: MagicMock(
            retrieval_top_k=update.get("retrieval_top_k", 2),
            **{k: getattr(mock_settings, k) for k in ["per_query_top_k", "rrf_constant"]},
        )

        sub_queries = ["query A", "query B"]
        results = multi_query_retrieve(
            "original question",
            sub_queries=sub_queries,
            settings=mock_settings,
            collection=ephemeral_collection,
        )

        assert len(results) <= 3
        assert all(isinstance(r, RetrievalResult) for r in results)
        assert all(r.rrf_score is not None for r in results)

    @patch("src.retrieval.retriever.embed_texts")
    def test_multi_retrieve_deduplicates(self, mock_embed, ephemeral_collection):
        """Same embedding for all queries should produce deduplicated results."""
        mock_embed.return_value = [[0.1] * 1536]

        mock_settings = MagicMock()
        mock_settings.retrieval_top_k = 5
        mock_settings.per_query_top_k = 3
        mock_settings.rrf_constant = 60
        mock_settings.model_copy = lambda update: MagicMock(
            retrieval_top_k=update.get("retrieval_top_k", 3),
        )

        sub_queries = ["same query", "same query", "same query"]
        results = multi_query_retrieve(
            "same query",
            sub_queries=sub_queries,
            settings=mock_settings,
            collection=ephemeral_collection,
        )

        keys = [_build_chunk_key(r) for r in results]
        assert len(keys) == len(set(keys)), "Should not have duplicate chunks"
