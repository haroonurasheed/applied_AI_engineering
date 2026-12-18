"""End-to-end RAG demo over the sample corpus in ``data/docs``.

Offline (default, no keys, no network): hashing embeddings + a local extractive "model"::

    python -m src.examples.rag_demo
    python -m src.examples.rag_demo "How long is the warranty on electronics?"

Live (billed; needs keys and model names in ``.env``; unverified against the real APIs)::

    python -m src.examples.rag_demo --embedder openai --provider anthropic "How do refunds work?"

``--embedder openai`` needs ``OPENAI_API_KEY`` and ``OPENAI_EMBEDDING_MODEL``; ``--provider`` picks
the model that writes the answer (``OPENAI_MODEL`` / ``ANTHROPIC_MODEL``). Anthropic has no
embeddings endpoint, so embeddings are always hashing or OpenAI.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from llm_apis.anthropic_client import AnthropicClient
from llm_apis.base_client import ConfigurationError, LLMClient, LLMError
from llm_apis.config import Settings
from llm_apis.examples._common import fail, load_settings, require, with_retries
from llm_apis.openai_client import OpenAIClient
from llm_apis.retry_handler import RetryPolicy

from ..config import RagSettings
from ..documents import load_documents
from ..embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from ..evaluation import evaluate, load_cases
from ..generation import AnswerStatus, RagAnswer, RagAnswerer
from ..ingestion import ingest
from ..offline_llm import ExtractiveClient
from ..retriever import Retriever
from ..vector_index import VectorIndex

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_QUESTIONS = (
    "How long do I have to return an item?",
    "How much does express delivery cost?",
    "How long is the password reset link valid?",
    "What is the capital of Australia?",
)


def build_embedder(kind: str, settings: Settings) -> Embedder:
    """Create the requested embedder (exits cleanly if it is not configured)."""
    if kind == "hashing":
        return HashingEmbedder()
    try:
        model = RagSettings().require_embedding_model()
    except ConfigurationError as exc:
        fail(str(exc))
    config = require(settings, "openai")
    policy = RetryPolicy(max_retries=settings.llm_max_retries)
    return OpenAIEmbedder(OpenAIClient.from_config(config), model, retry_policy=policy)


def build_llm(provider: str | None, settings: Settings) -> LLMClient:
    """Create the answering client: the offline extractive one, or a real provider."""
    if provider is None:
        return ExtractiveClient()
    config = require(settings, provider)
    cls = OpenAIClient if provider == "openai" else AnthropicClient
    return with_retries(cls.from_config(config), settings)


def show(answer: RagAnswer) -> None:
    """Print one answer with its citations."""
    print(f"\nQ: {answer.question}")
    if answer.status is AnswerStatus.ANSWERED:
        print(f"A: {answer.text}")
        for c in answer.citations:
            print(f"   [{c.number}] {c.source} › {c.heading or '(intro)'}  (score {c.score:.2f})")
    else:
        print(f"A: {answer.text}  [{answer.status.value}]")
    if answer.usage is not None:
        print(f"   tokens: {answer.usage.input_tokens} in, {answer.usage.output_tokens} out")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the demo; returns the process exit status."""
    parser = argparse.ArgumentParser(description="RAG demo over the sample knowledge base.")
    parser.add_argument("question", nargs="*", help="questions (default: a built-in set)")
    parser.add_argument("--embedder", choices=("hashing", "openai"), default="hashing")
    parser.add_argument("--provider", choices=("openai", "anthropic"), default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    embedder = build_embedder(args.embedder, settings)
    llm = build_llm(args.provider, settings)

    try:
        index = VectorIndex(embedder.name)
        report = ingest(load_documents(DATA_DIR / "docs"), index=index, embedder=embedder)
        print(
            f"ingested {report.documents_added} documents -> {report.chunks_added} chunks "
            f"(embedder: {embedder.name})"
        )
        retriever = Retriever(index, embedder)
        if args.embedder == "hashing":
            quality = evaluate(retriever, load_cases(DATA_DIR / "eval_cases.json"))
            print(
                f"retrieval check: hit rate {quality.hit_rate:.2f}, MRR {quality.mrr:.2f}, "
                f"abstention {quality.abstention_rate:.2f}"
            )
        answerer = RagAnswerer(retriever, llm)
        for question in args.question or DEFAULT_QUESTIONS:
            show(answerer.answer(question))
    except (LLMError, ValueError) as exc:
        logger.error("demo failed: %s", exc)
        fail(str(exc))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
