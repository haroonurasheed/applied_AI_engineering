"""Tests for retriever.py and config.py."""

import pytest
from llm_apis.base_client import ConfigurationError
from rag_helpers import make_retriever
from rag_pipeline.config import RagSettings
from rag_pipeline.embeddings import HashingEmbedder
from rag_pipeline.retriever import Retriever
from rag_pipeline.vector_index import EmbedderMismatchError, VectorIndex


def test_retrieve_returns_ranked_chunks_with_ranks() -> None:
    retriever, _, _ = make_retriever(top_k=3)
    results = retriever.retrieve("How many days to return an item after delivery?")
    assert results[0].chunk.source == "returns.md"
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert results == sorted(results, key=lambda r: -r.score)


def test_unrelated_question_returns_nothing() -> None:
    retriever, _, _ = make_retriever()
    assert retriever.retrieve("What is the capital of Australia?") == []


def test_allowed_sources_restricts_results() -> None:
    retriever, _, _ = make_retriever(min_score=0.01)
    results = retriever.retrieve("return refund days", allowed_sources=["shipping.md"])
    assert all(r.chunk.source == "shipping.md" for r in results)


def test_empty_index_returns_nothing() -> None:
    embedder = HashingEmbedder()
    assert Retriever(VectorIndex(embedder.name), embedder).retrieve("anything") == []


def test_query_validation() -> None:
    retriever, _, _ = make_retriever(max_query_chars=20)
    with pytest.raises(ValueError, match="blank"):
        retriever.retrieve("   ")
    with pytest.raises(ValueError, match="longer"):
        retriever.retrieve("x" * 21)


def test_constructor_validation() -> None:
    embedder = HashingEmbedder()
    index = VectorIndex(embedder.name)
    with pytest.raises(EmbedderMismatchError):
        Retriever(VectorIndex("other"), embedder)
    for kwargs in ({"top_k": 0}, {"min_score": 0.0}, {"min_score": 1.5}, {"max_query_chars": 0}):
        with pytest.raises(ValueError, match="positive|min_score"):
            Retriever(index, embedder, **kwargs)  # type: ignore[arg-type]


def test_rag_settings_require_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigurationError, match="OPENAI_EMBEDDING_MODEL"):
        RagSettings(_env_file=None).require_embedding_model()  # type: ignore[call-arg]
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "  ")
    with pytest.raises(ConfigurationError):
        RagSettings(_env_file=None).require_embedding_model()  # type: ignore[call-arg]
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "some-embedding-model")
    assert RagSettings(_env_file=None).require_embedding_model() == "some-embedding-model"  # type: ignore[call-arg]
