"""Shared test helpers (imported as ``rag_helpers``)."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx2
from llm_apis.base_client import LLMClient, LLMRequest, LLMResponse
from llm_apis.openai_client import OpenAIClient
from llm_apis.token_usage import TokenUsage
from pydantic import SecretStr
from rag_pipeline.documents import Document
from rag_pipeline.embeddings import HashingEmbedder
from rag_pipeline.ingestion import ingest
from rag_pipeline.retriever import Retriever
from rag_pipeline.vector_index import VectorIndex

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DOCS = {
    "returns.md": "# Returns\n\n## Window\nItems can be returned within 30 days of delivery.\n\n"
    "## Refunds\nRefunds arrive within 5 business days after we receive the parcel.",
    "shipping.md": "# Shipping\n\n## Cost\nExpress delivery costs 9.90 euros and arrives next day.",
    "accounts.md": "# Accounts\n\n## Password\nThe password reset link is valid for 60 minutes.",
}


def make_documents(extra: dict[str, str] | None = None) -> list[Document]:
    """Small fixed corpus (plus optional extras)."""
    return [Document.create(name, text) for name, text in {**DOCS, **(extra or {})}.items()]


def make_retriever(
    documents: Sequence[Document] | None = None, **kwargs: Any
) -> tuple[Retriever, VectorIndex, HashingEmbedder]:
    """Ingest ``documents`` with the hashing embedder and return a retriever over them."""
    embedder = HashingEmbedder()
    index = VectorIndex(embedder.name)
    ingest(documents if documents is not None else make_documents(), index=index, embedder=embedder)
    return Retriever(index, embedder, **kwargs), index, embedder


class FakeLLM(LLMClient):
    """Returns canned texts in order and records the requests."""

    def __init__(self, *texts: str, usage: TokenUsage | None = None) -> None:
        super().__init__("fake", "fake-model")
        self._texts = list(texts)
        self._usage = usage
        self.requests: list[LLMRequest] = []

    def _send(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse("fake", "fake-model", self._texts.pop(0), self._usage, 0.0, "stop")


def reply(answer: str, citations: list[int], answerable: bool = True) -> str:
    """JSON text of a structured model reply."""
    return json.dumps({"answer": answer, "citations": citations, "answerable": answerable})


def embeddings_body(vectors: Sequence[Sequence[float]], *, tokens: int = 5) -> dict[str, Any]:
    """An OpenAI embeddings response body."""
    return {
        "object": "list",
        "model": "embed-test",
        "data": [
            {"object": "embedding", "index": i, "embedding": list(v)} for i, v in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


def openai_client(handler: Callable[[httpx2.Request], httpx2.Response]) -> OpenAIClient:
    """A real ``OpenAIClient`` whose HTTP layer is ``handler``."""
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return OpenAIClient(SecretStr("test-key-not-real"), "chat-model", http_client=http)
