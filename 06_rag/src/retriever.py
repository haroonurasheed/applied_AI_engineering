"""Retrieval: embed the question, find the nearest chunks, drop weak matches.

The ``min_score`` cutoff is what makes "I don't know" possible: without it, a nearest-neighbour
search
*always* returns something, even for an unrelated question, and the generator is then tempted to
answer from irrelevant text. Pick the threshold from your retrieval evaluation (``evaluation.py``)
and your embedder: cosine scores of different models are not on the same scale.

Access control: ``allowed_sources`` restricts which documents may be returned *before* ranking, so
per-user permissions are enforced at retrieval time (the model never sees what the caller may not).

Interview explanation:
    "Retrieval is embed, search, threshold. The threshold gives the system a way to say 'nothing
    relevant'; the source filter is where document-level authorisation belongs."
"""

import logging
from collections.abc import Collection
from dataclasses import dataclass

from .documents import Chunk
from .embeddings import Embedder
from .vector_index import VectorIndex

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A retrieved chunk with its rank (1 = best) and similarity.

    Attributes:
        chunk: The chunk.
        score: Cosine similarity.
        rank: 1-based position in the result list.
    """

    chunk: Chunk
    score: float
    rank: int


class Retriever:
    """Embeds queries and searches one index."""

    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        *,
        top_k: int = 4,
        min_score: float = 0.25,
        max_query_chars: int = 2_000,
    ) -> None:
        """Create a retriever.

        Args:
            index: The index to search.
            embedder: Must be the embedder the index was built with.
            top_k: Maximum results.
            min_score: Minimum cosine similarity to return a chunk (must be above 0).
            max_query_chars: Longest accepted query.

        Raises:
            EmbedderMismatchError: If the embedder is not the index's embedder.
            ValueError: On invalid limits.
        """
        index.check_embedder(embedder.name)
        if top_k < 1 or max_query_chars < 1 or not 0.0 < min_score <= 1.0:
            raise ValueError("top_k and max_query_chars must be positive; 0 < min_score <= 1")
        self._index = index
        self._embedder = embedder
        self._top_k = top_k
        self._min_score = min_score
        self._max_query_chars = max_query_chars

    def retrieve(
        self, query: str, *, allowed_sources: Collection[str] | None = None
    ) -> list[RetrievedChunk]:
        """Return the best matching chunks for ``query`` (possibly none).

        Raises:
            ValueError: If the query is blank or too long.
            llm_apis.base_client.LLMError: If a provider-backed embedder fails.
        """
        if not query.strip():
            raise ValueError("query must not be blank")
        if len(query) > self._max_query_chars:
            raise ValueError(f"query is longer than {self._max_query_chars} characters")
        vector = self._embedder.embed([query])[0]
        hits = self._index.search(
            vector, self._top_k, min_score=self._min_score, allowed_sources=allowed_sources
        )
        logger.debug(
            "retrieval finished", extra={"hits": len(hits), "index_size": len(self._index)}
        )
        return [RetrievedChunk(h.chunk, h.score, rank) for rank, h in enumerate(hits, start=1)]
