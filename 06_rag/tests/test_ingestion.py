"""Tests for ingestion.py: idempotence, updates, failure atomicity."""

import numpy as np
import pytest
from llm_apis.base_client import ProviderError
from rag_helpers import make_documents
from rag_pipeline.chunking import ChunkingConfig
from rag_pipeline.documents import Document
from rag_pipeline.embeddings import Embedder, HashingEmbedder
from rag_pipeline.ingestion import ingest
from rag_pipeline.vector_index import EmbedderMismatchError, VectorIndex


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(64)
        self.texts_embedded = 0

    def embed(self, texts):  # type: ignore[no-untyped-def]
        self.texts_embedded += len(texts)
        return super().embed(texts)


class FailingEmbedder(Embedder):
    name = "hashing-64"

    def embed(self, texts):  # type: ignore[no-untyped-def]
        raise ProviderError("boom")


class WrongCountEmbedder(Embedder):
    name = "hashing-64"

    def embed(self, texts):  # type: ignore[no-untyped-def]
        return np.zeros((len(texts) + 1, 4), dtype=np.float32)


def test_first_ingest_adds_everything() -> None:
    embedder = CountingEmbedder()
    index = VectorIndex(embedder.name)
    report = ingest(make_documents(), index=index, embedder=embedder)
    assert (report.documents_seen, report.documents_added) == (3, 3)
    assert (report.documents_updated, report.documents_unchanged) == (0, 0)
    assert report.chunks_added == len(index) == embedder.texts_embedded > 0
    assert report.chunks_removed == 0


def test_second_ingest_is_a_no_op_and_costs_nothing() -> None:
    embedder = CountingEmbedder()
    index = VectorIndex(embedder.name)
    docs = make_documents()
    ingest(docs, index=index, embedder=embedder)
    spent = embedder.texts_embedded
    report = ingest(docs, index=index, embedder=embedder)
    assert (report.documents_unchanged, report.chunks_added) == (3, 0)
    assert embedder.texts_embedded == spent


def test_changed_document_replaces_its_chunks() -> None:
    embedder = CountingEmbedder()
    index = VectorIndex(embedder.name)
    ingest(make_documents(), index=index, embedder=embedder)
    edited = make_documents({"shipping.md": "# Shipping\n\nExpress delivery now costs 12 euros."})
    report = ingest(edited, index=index, embedder=embedder)
    assert (report.documents_updated, report.documents_unchanged) == (1, 2)
    assert report.chunks_removed >= 1
    texts = " ".join(c.text for c in index.chunks if c.source == "shipping.md")
    assert "12 euros" in texts
    assert "9.90" not in texts


def test_added_document_is_indexed_next_to_existing_ones() -> None:
    embedder = CountingEmbedder()
    index = VectorIndex(embedder.name)
    ingest(make_documents(), index=index, embedder=embedder)
    report = ingest(
        make_documents({"new.md": "# New\n\nBrand new content."}), index=index, embedder=embedder
    )
    assert (report.documents_added, report.documents_unchanged) == (1, 3)


def test_embedding_failure_leaves_the_index_untouched() -> None:
    index = VectorIndex("hashing-64")
    good = HashingEmbedder(64)
    ingest(make_documents(), index=index, embedder=good)
    before = index.chunks
    edited = make_documents({"shipping.md": "# Shipping\n\nChanged text."})
    with pytest.raises(ProviderError):
        ingest(edited, index=index, embedder=FailingEmbedder())
    assert index.chunks == before


def test_wrong_vector_count_is_rejected() -> None:
    index = VectorIndex("hashing-64")
    with pytest.raises(ValueError, match="wrong number"):
        ingest(make_documents(), index=index, embedder=WrongCountEmbedder())
    assert len(index) == 0


def test_duplicate_doc_ids_and_embedder_mismatch() -> None:
    embedder = HashingEmbedder(64)
    index = VectorIndex(embedder.name)
    doc = Document.create("a.md", "text")
    with pytest.raises(ValueError, match="duplicate"):
        ingest([doc, doc], index=index, embedder=embedder)
    with pytest.raises(EmbedderMismatchError):
        ingest([doc], index=VectorIndex("something-else"), embedder=embedder)


def test_custom_chunking_is_used() -> None:
    embedder = HashingEmbedder(64)
    index = VectorIndex(embedder.name)
    long_doc = Document.create("long.md", "Sentence about topic. " * 40)
    ingest([long_doc], index=index, embedder=embedder, chunking=ChunkingConfig(100, 0))
    assert len(index) > 5
    assert all(len(c.text) <= 100 for c in index.chunks)
