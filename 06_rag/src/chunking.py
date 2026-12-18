"""Chunking: split documents into passages that are good to embed and to cite.

Why chunk at all:
    Embedding a whole document blurs many topics into one vector, and a prompt has a limited budget.
    Chunks should be small enough to be about *one thing* and big enough to be understood alone.

Strategy (deterministic, no model needed):
    1. Split Markdown into **sections** at headings (``#`` to ``###``); each chunk remembers its
       heading, which is also embedded with it (it supplies context the paragraph alone lacks).
    2. Within a section, pack **paragraphs** greedily up to ``max_chars``; a paragraph longer than
       that is split at **sentence** boundaries; a sentence longer than that is cut into fixed
       windows.
    3. Consecutive chunks of a section share an **overlap** (the tail of the previous chunk, cut
      at a
       word boundary) so a fact straddling a boundary is still found whole in one chunk.

Invariants (tested): no chunk exceeds ``max_chars``; every character of the section body appears in
some chunk; order is preserved; the same input always gives the same output.

Trade-offs and production notes:
    * Characters are a proxy for tokens (~4 chars per English token); count real tokens in module
      07.
    * Smaller chunks raise precision and lower recall of surrounding context; larger ones do the
      opposite. Tune against retrieval metrics (``evaluation.py``), not by feel.
    * Tables, code blocks and non-English text may need dedicated splitters.

Interview explanation:
    "Structure-aware splitting first, size limits second, a little overlap, and a heading carried as
    context. I check the invariants with tests and tune sizes against a retrieval eval."
"""

import re
from dataclasses import dataclass

from .documents import Chunk, Document

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Chunk size settings.

    Attributes:
        max_chars: Hard upper bound on chunk length.
        overlap_chars: Characters of the previous chunk repeated at the start of the next.
    """

    max_chars: int = 600
    overlap_chars: int = 80

    def __post_init__(self) -> None:
        """Validate the sizes.

        Raises:
            ValueError: If sizes are non-positive or the overlap is not smaller than half the limit.
        """
        if self.max_chars < 50:
            raise ValueError("max_chars must be at least 50")
        if not 0 <= self.overlap_chars <= self.max_chars // 2:
            raise ValueError("overlap_chars must be between 0 and max_chars / 2")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into ``(heading, body)`` pairs (text before a heading has heading ``""``)."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.split("\n"):
        match = _HEADING.match(line)
        if match:
            sections.append((match.group(2), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "".join(body).strip()]


def _units(body: str, max_chars: int) -> list[tuple[str, str]]:
    """Split a section body into ``(separator, text)`` units no longer than ``max_chars``."""
    units: list[tuple[str, str]] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        pieces = [paragraph] if len(paragraph) <= max_chars else _SENTENCE_END.split(paragraph)
        for index, piece in enumerate(pieces):
            separator = "\n\n" if index == 0 else " "
            if len(piece) <= max_chars:
                units.append((separator, piece))
                continue
            for start in range(0, len(piece), max_chars):  # last resort: fixed windows
                units.append((separator if start == 0 else "", piece[start : start + max_chars]))
    return units


def _tail(text: str, size: int) -> str:
    """The last ``size`` characters of ``text``, trimmed forward to a word boundary."""
    if size <= 0 or len(text) <= size:
        return text if size > 0 else ""
    tail = text[-size:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail


def chunk_text(body: str, config: ChunkingConfig | None = None) -> list[str]:
    """Split one section body into chunks (see the module docstring for the strategy)."""
    cfg = config or ChunkingConfig()
    chunks: list[str] = []
    current = ""
    for separator, unit in _units(body, cfg.max_chars):
        candidate = unit if not current else current + separator + unit
        if len(candidate) <= cfg.max_chars:
            current = candidate
            continue
        chunks.append(current)
        overlap = _tail(current, cfg.overlap_chars)
        with_overlap = f"{overlap} {unit}" if overlap else unit
        current = with_overlap if len(with_overlap) <= cfg.max_chars else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document: Document, config: ChunkingConfig | None = None) -> list[Chunk]:
    """Chunk a whole document: sections, then size-limited chunks with headings attached."""
    chunks: list[Chunk] = []
    for heading, body in split_sections(document.text):
        for text in chunk_text(body, config):
            position = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}#{position}",
                    doc_id=document.doc_id,
                    doc_sha256=document.sha256,
                    source=document.source,
                    heading=heading,
                    position=position,
                    text=text,
                )
            )
    return chunks
