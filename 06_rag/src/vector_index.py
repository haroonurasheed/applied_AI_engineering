"""A NumPy in-memory vector index with exact cosine search and safe persistence.

What it does:
    Stores one unit-length vector per :class:`~.documents.Chunk` in a single ``float32`` matrix.
    A search is one matrix-vector product (cosine similarity, since rows are unit length) followed
    by
    a deterministic top-k. This is *exact* nearest-neighbour search: O(n * d) per query, which is
    comfortable up to roughly 10^5 chunks; beyond that use an approximate index or a vector database
    (Chroma, pgvector...), which this module deliberately does not need.

Design points:
    * **Deterministic ranking:** ties break by insertion order (a full stable sort, not
      ``argpartition``), so results never flicker between runs.
    * **Mixed-embedder protection:** the index records its embedder's ``name``; the retriever
      refuses
      to query it with a different one. Vectors of different models are not comparable.
    * **Idempotent updates:** chunks carry their document's hash; :meth:`remove_document` lets
      ingestion replace a changed document without duplicates.
    * **Access control hook:** ``search(..., allowed_sources=...)`` filters *before* ranking, so
      callers can enforce per-user document permissions at retrieval time (filtering after
      generation is too late: the model has already seen the text).
    * **Safe persistence:** one ``.npz`` file holding the matrix and JSON metadata, written
      atomically
      and read with ``allow_pickle=False`` (loading a pickle from a file is arbitrary code
      execution).
      Loading validates version, shapes, unit norms, and chunk fields, and caps the file size.

Interview explanation:
    "A matrix and a dot product. Exact, deterministic, easy to test; I know where it stops scaling
    and
    what I would swap in. The index records which embedder built it and supports pre-ranking filters
    for access control."
"""

import json
import logging
import os
import tempfile
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from function_calling.tool_schema import ToolError

from .documents import Chunk
from .embeddings import Vectors

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
_UNIT_TOLERANCE = 1e-3


class VectorIndexError(ToolError):
    """The index was given inconsistent data or could not be loaded."""


class EmbedderMismatchError(VectorIndexError):
    """The index was built with a different embedder than the one being used."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One search result.

    Attributes:
        chunk: The matching chunk.
        score: Cosine similarity in ``[-1, 1]``.
    """

    chunk: Chunk
    score: float


class VectorIndex:
    """Exact cosine-similarity index over chunks (see the module docstring)."""

    def __init__(self, embedder_name: str) -> None:
        """Create an empty index bound to one embedder.

        Args:
            embedder_name: ``Embedder.name`` of the model that produces the vectors.
        """
        self.embedder_name = embedder_name
        self._chunks: list[Chunk] = []
        self._vectors: Vectors = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        """Number of chunks."""
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        """Vector length, or ``None`` while empty."""
        return int(self._vectors.shape[1]) if self._chunks else None

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """All chunks in insertion order."""
        return tuple(self._chunks)

    def document_hashes(self) -> dict[str, str]:
        """Map each indexed ``doc_id`` to the hash it was indexed with."""
        return {c.doc_id: c.doc_sha256 for c in self._chunks}

    def add(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        """Add chunks with their vectors.

        Raises:
            VectorIndexError: On a shape/dimension mismatch, duplicate chunk ids, non-finite or
                non-unit-length vectors. The index is unchanged on failure.
        """
        if not chunks:
            return
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise VectorIndexError("vectors must be a (n_chunks, dimension) matrix")
        if self._chunks and vectors.shape[1] != self._vectors.shape[1]:
            raise VectorIndexError("vector dimension differs from the index")
        if not np.isfinite(vectors).all():
            raise VectorIndexError("vectors contain non-finite values")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.all((np.abs(norms - 1.0) <= _UNIT_TOLERANCE) | (norms == 0)):
            raise VectorIndexError("vectors must be unit length (or all zero)")
        existing = {c.chunk_id for c in self._chunks}
        new_ids = [c.chunk_id for c in chunks]
        if len(set(new_ids)) != len(new_ids) or existing & set(new_ids):
            raise VectorIndexError("duplicate chunk id")
        stacked = vectors.astype(np.float32)
        self._vectors = np.concatenate([self._vectors, stacked]) if self._chunks else stacked
        self._chunks.extend(chunks)

    def check_embedder(self, embedder_name: str) -> None:
        """Ensure ``embedder_name`` is the embedder this index was built with.

        Raises:
            EmbedderMismatchError: If it is not (vectors of different models are not comparable).
        """
        if embedder_name != self.embedder_name:
            raise EmbedderMismatchError(
                f"index was built with {self.embedder_name!r}, not {embedder_name!r}"
            )

    def replace_documents(
        self, remove: Collection[str], chunks: Sequence[Chunk], vectors: Vectors
    ) -> int:
        """Atomically remove documents and add chunks (the index is unchanged on any error).

        Returns:
            The number of chunks removed.
        """
        doomed = set(remove)
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id not in doomed]
        candidate = VectorIndex(self.embedder_name)
        candidate._chunks = [self._chunks[i] for i in keep]
        candidate._vectors = self._vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        candidate.add(chunks, vectors)
        removed = len(self._chunks) - len(keep)
        self._chunks, self._vectors = candidate._chunks, candidate._vectors
        return removed

    def remove_document(self, doc_id: str) -> int:
        """Remove every chunk of ``doc_id``; returns how many were removed."""
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        removed = len(self._chunks) - len(keep)
        if removed:
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep]
        return removed

    def search(
        self,
        query: Vectors,
        k: int = 5,
        *,
        min_score: float | None = None,
        allowed_sources: Collection[str] | None = None,
    ) -> list[SearchHit]:
        """Return the ``k`` most similar chunks, best first.

        Args:
            query: One unit-length vector (shape ``(dimension,)`` or ``(1, dimension)``).
            k: Number of results (at most the number of eligible chunks).
            min_score: Drop hits scoring below this cosine similarity.
            allowed_sources: If given, only chunks from these sources are eligible.

        Raises:
            VectorIndexError: If the query dimension does not match the index.
            ValueError: If ``k`` is not positive.
        """
        if k < 1:
            raise ValueError("k must be positive")
        if not self._chunks:
            return []
        vector = query.reshape(-1).astype(np.float32)
        if vector.shape[0] != self._vectors.shape[1]:
            raise VectorIndexError("query dimension differs from the index")
        scores = self._vectors @ vector
        if allowed_sources is not None:
            allowed = set(allowed_sources)
            eligible = np.array([c.source in allowed for c in self._chunks])
            scores = np.where(eligible, scores, -np.inf)
        order = np.lexsort((np.arange(len(scores)), -scores))
        hits: list[SearchHit] = []
        for position in order[:k]:
            score = float(scores[position])
            if score == -np.inf or (min_score is not None and score < min_score):
                break
            hits.append(SearchHit(self._chunks[int(position)], score))
        return hits

    # -- persistence ------------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Write the index to ``path`` (``.npz``), atomically."""
        meta = json.dumps(
            {
                "version": FORMAT_VERSION,
                "embedder": self.embedder_name,
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "doc_sha256": c.doc_sha256,
                        "source": c.source,
                        "heading": c.heading,
                        "position": c.position,
                        "text": c.text,
                    }
                    for c in self._chunks
                ],
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as file:
                np.savez_compressed(file, vectors=self._vectors, meta=np.array(meta))
            os.replace(temp_name, path)
        finally:
            Path(temp_name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, *, max_bytes: int = 200_000_000) -> "VectorIndex":
        """Load an index written by :meth:`save` (never unpickles).

        Raises:
            VectorIndexError: If the file is missing, too large, malformed or from another version.
        """
        try:
            if path.stat().st_size > max_bytes:
                raise VectorIndexError("index file is larger than the allowed maximum")
            with np.load(path, allow_pickle=False) as data:
                vectors = np.asarray(data["vectors"], dtype=np.float32)
                meta = json.loads(str(data["meta"]))
        except VectorIndexError:
            raise
        except (OSError, ValueError, KeyError, EOFError) as exc:
            raise VectorIndexError("index file is missing or malformed") from exc
        if not isinstance(meta, dict) or meta.get("version") != FORMAT_VERSION:
            raise VectorIndexError("unsupported index format version")
        try:
            chunks = [Chunk(**fields) for fields in meta["chunks"]]
            index = cls(str(meta["embedder"]))
        except (KeyError, TypeError) as exc:
            raise VectorIndexError("index metadata is malformed") from exc
        if chunks:
            index.add(chunks, vectors)
        return index
