"""Embedders: turn text into unit-length vectors whose dot product measures similarity.

What an embedding is:
    A fixed-length vector of floats such that *texts about similar things are close together*.
    With vectors scaled to length 1, the cosine similarity of two texts is simply their dot product,
    which is what the index computes.

Two implementations behind one small interface (:class:`Embedder`):

    :class:`HashingEmbedder` (offline, default for tests and demos)
        Bag of words/bigrams hashed into a fixed number of buckets (the "hashing trick"), with a
        crude stemmer, stop-word removal and log-scaled term frequency. Deterministic,
        dependency-free
        (NumPy only), instant, and needs no keys. It is **lexical**: it matches shared words, not
        meaning ("refund" will not match "money back"). Good enough to test the whole pipeline and
        a legitimate baseline; not a substitute for a learned model.

    :class:`OpenAIEmbedder` (live)
        OpenAI's embeddings endpoint via module 02's client: same credentials, timeout, error
        taxonomy and retry policy. The model ID comes from configuration
        (``OPENAI_EMBEDDING_MODEL``), never from code. Anthropic does not offer an embeddings
        endpoint, so there is no Anthropic embedder.

Rules that prevent silent quality bugs:
    * Index and query must use the **same** embedder (``name`` is stored in the index and checked).
    * Texts are batched; the response is checked for count, order, dimension and finite values.
    * Never embed blank text (providers reject it); callers validate first.

Interview explanation:
    "Same interface, two implementations: a deterministic lexical embedder so the pipeline is
    testable
    offline, and the provider's model for real semantic search. The index records which embedder
    built
    it so a mismatch fails loudly instead of returning plausible garbage."
"""

import hashlib
import math
import re
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
import openai
from llm_apis.base_client import EmptyResponseError
from llm_apis.openai_client import OpenAIClient, translate_openai_error
from llm_apis.retry_handler import RetryPolicy, retry_call
from numpy.typing import NDArray

Vectors = NDArray[np.float32]

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)
_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "s")


def tokenize(text: str) -> list[str]:
    """Lowercase, split into alphanumeric tokens, drop stop words and apply a crude stemmer."""
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            return stem + "y" if suffix in ("ies", "ied") else stem
    return token


def normalise(matrix: Vectors) -> Vectors:
    """Scale each row to unit length (all-zero rows stay zero)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    return (matrix / safe).astype(np.float32)


class Embedder(ABC):
    """Maps texts to unit-length ``float32`` vectors."""

    name: str

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts``; returns an ``(len(texts), dimension)`` matrix with unit-length rows.

        Raises:
            llm_apis.base_client.LLMError: On provider failure (provider-backed embedders).
        """


class HashingEmbedder(Embedder):
    """Deterministic lexical embedder (see the module docstring)."""

    def __init__(self, dimension: int = 2048) -> None:
        """Create an embedder.

        Args:
            dimension: Number of hash buckets (vector length).

        Raises:
            ValueError: If ``dimension`` is smaller than 16.
        """
        if dimension < 16:
            raise ValueError("dimension must be at least 16")
        self.dimension = dimension
        self.name = f"hashing-{dimension}"

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts`` (empty or stop-word-only texts become all-zero vectors)."""
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = Counter(tokens)
            features.update(f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False))
            for feature, count in features.items():
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                sign = 1.0 if value & 1 else -1.0
                weight = (1.0 + math.log(count)) * (0.5 if "_" in feature else 1.0)
                matrix[row, (value >> 1) % self.dimension] += sign * weight
        return normalise(matrix)


class OpenAIEmbedder(Embedder):
    """OpenAI embeddings through module 02's client (batching, retries, validation)."""

    def __init__(
        self,
        client: OpenAIClient,
        model: str,
        *,
        dimensions: int | None = None,
        batch_size: int = 64,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the embedder.

        Args:
            client: Module 02 client (credentials, timeout, SDK instance).
            model: Embedding model ID from configuration.
            dimensions: Optional output size, for models that support shortening.
            batch_size: Texts per request.
            retry_policy: Retry limits for recoverable errors (``None`` disables retries).
            sleep: Injectable sleep (tests).

        Raises:
            ValueError: If ``model`` is blank or a size is not positive.
        """
        if not model.strip():
            raise ValueError("embedding model must not be blank")
        if batch_size < 1 or (dimensions is not None and dimensions < 1):
            raise ValueError("batch_size and dimensions must be positive")
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._retry = retry_policy
        self._sleep = sleep
        self.name = f"openai-{model}-{dimensions or 'default'}"
        self.input_tokens = 0

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts`` in batches.

        Raises:
            ValueError: If a text is blank.
            llm_apis.base_client.LLMError: On provider failure or a malformed response.
        """
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed blank text")
        batches = [
            list(texts[i : i + self._batch_size]) for i in range(0, len(texts), self._batch_size)
        ]
        parts = [self._embed_batch(batch) for batch in batches]
        if not parts:
            return np.zeros((0, self._dimensions or 1), dtype=np.float32)
        return normalise(np.concatenate(parts))

    def _embed_batch(self, batch: list[str]) -> Vectors:
        def attempt() -> Vectors:
            try:
                response = self._client.sdk.embeddings.create(
                    model=self._model,
                    input=batch,
                    encoding_format="float",
                    dimensions=self._dimensions if self._dimensions else openai.omit,
                )
            except openai.OpenAIError as exc:
                raise translate_openai_error(exc, self._client.timeout_seconds) from exc
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise EmptyResponseError("openai returned the wrong number of embeddings")
            try:
                matrix = np.array([item.embedding for item in items], dtype=np.float32)
            except (ValueError, TypeError) as exc:  # ragged or non-numeric vectors
                raise EmptyResponseError("openai returned malformed embeddings") from exc
            if matrix.ndim != 2 or not np.isfinite(matrix).all():
                raise EmptyResponseError("openai returned malformed embeddings")
            self.input_tokens += response.usage.prompt_tokens
            return matrix

        if self._retry is None:
            return attempt()
        return retry_call(attempt, self._retry, sleep=self._sleep)
