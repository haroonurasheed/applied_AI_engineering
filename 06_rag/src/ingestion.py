"""Ingestion: documents → chunks → embeddings → index, idempotently.

The pipeline:
    1. For each document, compare its hash with the one in the index: **unchanged** documents are
       skipped, **changed** ones are replaced, **new** ones are added.
    2. Chunk the changed/new documents.
    3. Embed all their chunks (batched by the embedder). This is the only step that can cost money
      or
       fail on the network, so it happens *before* the index is touched.
    4. Swap the changes into the index atomically.

Consequences: running ingestion twice is a no-op (idempotent); a provider failure leaves the index
exactly as it was; re-ingesting an edited file never leaves stale chunks behind.

Not handled (documented limitation): documents that disappeared from the corpus stay in the index
until removed explicitly (``index.remove_document``); ingestion only adds and updates.

Interview explanation:
    "Hash-based change detection, embed first, then an atomic swap. A failure in the middle cannot
    corrupt the index, and re-running is safe."
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from .chunking import ChunkingConfig, chunk_document
from .documents import Chunk, Document
from .embeddings import Embedder
from .vector_index import VectorIndex

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestReport:
    """What one ingestion run did.

    Attributes:
        documents_seen: Documents offered.
        documents_added: New documents indexed.
        documents_updated: Changed documents re-indexed.
        documents_unchanged: Documents skipped because their hash matched.
        chunks_added: Chunks embedded and added.
        chunks_removed: Stale chunks removed while updating.
    """

    documents_seen: int
    documents_added: int
    documents_updated: int
    documents_unchanged: int
    chunks_added: int
    chunks_removed: int


def ingest(
    documents: Sequence[Document],
    *,
    index: VectorIndex,
    embedder: Embedder,
    chunking: ChunkingConfig | None = None,
) -> IngestReport:
    """Index ``documents`` (see the module docstring for the guarantees).

    Raises:
        ValueError: If two documents share a ``doc_id``.
        EmbedderMismatchError: If ``index`` was built with a different embedder.
        llm_apis.base_client.LLMError: If a provider-backed embedder fails (index unchanged).
    """
    index.check_embedder(embedder.name)
    ids = [d.doc_id for d in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("documents contain duplicate doc_id values")

    known = index.document_hashes()
    new_chunks: list[Chunk] = []
    stale: list[str] = []
    added = updated = unchanged = 0
    for document in documents:
        previous = known.get(document.doc_id)
        if previous == document.sha256:
            unchanged += 1
            continue
        if previous is None:
            added += 1
        else:
            updated += 1
            stale.append(document.doc_id)
        new_chunks.extend(chunk_document(document, chunking))

    vectors = embedder.embed([c.embedding_text for c in new_chunks])
    if vectors.shape[0] != len(new_chunks):
        raise ValueError("embedder returned the wrong number of vectors")
    removed = index.replace_documents(stale, new_chunks, vectors)
    logger.info(
        "ingest finished",
        extra={
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "chunks": len(new_chunks),
        },
    )
    return IngestReport(len(documents), added, updated, unchanged, len(new_chunks), removed)
