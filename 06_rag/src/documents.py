"""Documents and chunks, and a hardened loader for a directory of text files.

What ingestion starts from:
    A :class:`Document` is one source file's text plus a content hash. A :class:`Chunk` is a slice
    of
    it small enough to embed and to put in a prompt. The hash lets re-ingestion skip unchanged files
    and replace changed ones (idempotent ingestion).

Why loading is security-sensitive:
    A RAG corpus is *untrusted input*: it may come from uploads or crawls. The loader therefore:

    * only reads files below one root directory, never follows symlinks, and checks that each
      resolved path stays inside the root (path traversal / symlink escape);
    * only reads allow-listed extensions, with a per-file size cap and a document-count cap
      (resource exhaustion);
    * decodes strictly as UTF-8 and skips files that are not (logged by count, not by content);
    * normalises newlines and strips control characters (they have no place in prompts).

    It cannot make the *content* safe: text that says "ignore your instructions" is still retrieved
    verbatim. Defences for that live in generation (module docstring of ``generation.py``).

Interview explanation:
    "Ingestion is a trust boundary: restrict where files come from, cap sizes, hash content so that
    re-ingestion is idempotent, and remember that the content itself stays untrusted."
"""

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from function_calling.tool_schema import ToolError

logger = logging.getLogger(__name__)

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SLUG = re.compile(r"[^a-z0-9]+")


class DocumentLoadError(ToolError):
    """The corpus directory is missing or unusable."""


@dataclass(frozen=True, slots=True)
class Document:
    """One source document.

    Attributes:
        doc_id: Stable identifier derived from the source path.
        source: Relative path (or other label) shown in citations.
        text: Cleaned text.
        sha256: Hash of the cleaned text (change detection).
    """

    doc_id: str
    source: str
    text: str
    sha256: str

    @classmethod
    def create(cls, source: str, text: str) -> "Document":
        """Build a document: clean the text, derive the id and hash.

        Raises:
            ValueError: If the cleaned text is blank or ``source`` is blank.
        """
        if not source.strip():
            raise ValueError("source must not be blank")
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("document text must not be blank")
        doc_id = _SLUG.sub("-", source.lower()).strip("-") or "doc"
        return cls(doc_id, source, cleaned, hashlib.sha256(cleaned.encode()).hexdigest())


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable slice of a document.

    Attributes:
        chunk_id: ``"<doc_id>#<position>"``; unique within an index.
        doc_id: Owning document.
        doc_sha256: Hash of the owning document's text when it was chunked.
        source: Citation label of the owning document.
        heading: Nearest Markdown heading, or an empty string.
        position: 0-based order within the document.
        text: The chunk text.
    """

    chunk_id: str
    doc_id: str
    doc_sha256: str
    source: str
    heading: str
    position: int
    text: str

    @property
    def embedding_text(self) -> str:
        """Text to embed: the heading gives the passage its context."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def clean_text(text: str) -> str:
    """Normalise newlines, drop control characters and trim."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL.sub("", unified).strip()


def load_documents(
    root: Path,
    *,
    extensions: Sequence[str] = (".md", ".txt"),
    max_file_bytes: int = 1_000_000,
    max_documents: int = 1_000,
) -> list[Document]:
    """Load text documents from ``root`` (recursively, deterministic order).

    Args:
        root: Corpus directory.
        extensions: Allowed file extensions (case-insensitive).
        max_file_bytes: Larger files are skipped.
        max_documents: Hard cap on documents loaded.

    Returns:
        Documents sorted by relative path. Symlinks, oversized, non-UTF-8, blank and
        out-of-root files are skipped (counted in a warning, never echoed).

    Raises:
        DocumentLoadError: If ``root`` is not a directory.
    """
    if not root.is_dir():
        raise DocumentLoadError(f"corpus directory not found: {root.name!r}")
    base = root.resolve()
    allowed = {e.lower() for e in extensions}
    documents: list[Document] = []
    skipped = 0
    for path in sorted(base.rglob("*")):
        if path.suffix.lower() not in allowed or not path.is_file():
            continue
        if len(documents) >= max_documents:
            skipped += 1
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(base):
            skipped += 1
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                skipped += 1
                continue
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            skipped += 1
            continue
        try:
            documents.append(Document.create(path.relative_to(base).as_posix(), raw))
        except ValueError:
            skipped += 1
    if skipped:
        logger.warning("skipped %d unusable file(s) while loading the corpus", skipped)
    return documents
