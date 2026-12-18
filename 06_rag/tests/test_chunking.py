"""Tests for chunking.py: invariants, overlap, sections."""

import pytest
from rag_pipeline.chunking import ChunkingConfig, chunk_document, chunk_text, split_sections
from rag_pipeline.documents import Document


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        ChunkingConfig(max_chars=10)
    with pytest.raises(ValueError, match="overlap"):
        ChunkingConfig(max_chars=100, overlap_chars=60)
    with pytest.raises(ValueError, match="overlap"):
        ChunkingConfig(max_chars=100, overlap_chars=-1)


def test_split_sections_by_headings() -> None:
    text = "Intro line\n# Title\nbody1\n## Sub\nbody2\n### Deep\nbody3\n#### not a heading\nmore"
    assert split_sections(text) == [
        ("", "Intro line"),
        ("Title", "body1"),
        ("Sub", "body2"),
        ("Deep", "body3\n#### not a heading\nmore"),
    ]


def test_split_sections_skips_empty_sections() -> None:
    assert split_sections("# A\n# B\ntext") == [("B", "text")]


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("Short text.", ChunkingConfig()) == ["Short text."]
    assert chunk_text("   ", ChunkingConfig()) == []


def test_paragraphs_are_packed_and_never_exceed_limit() -> None:
    config = ChunkingConfig(max_chars=120, overlap_chars=0)
    paragraphs = [f"Paragraph number {i} has some words in it to take space." for i in range(8)]
    chunks = chunk_text("\n\n".join(paragraphs), config)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"number {i}" in joined for i in range(8))


def test_long_paragraph_splits_on_sentences_then_windows() -> None:
    config = ChunkingConfig(max_chars=60, overlap_chars=0)
    sentences = "First sentence is here. Second sentence follows it. Third one ends."
    chunks = chunk_text(sentences, config)
    assert all(len(c) <= 60 for c in chunks)
    blob = "x" * 200  # no spaces or sentence marks: fixed windows
    windows = chunk_text(blob, config)
    assert all(len(w) <= 60 for w in windows)
    assert "".join(windows) == blob


def test_overlap_repeats_the_tail_of_the_previous_chunk() -> None:
    config = ChunkingConfig(max_chars=100, overlap_chars=30)
    sentences = " ".join(f"Sentence number {i:02d} says something." for i in range(12))
    chunks = chunk_text(sentences, config)
    assert len(chunks) > 2
    assert all(len(c) <= 100 for c in chunks)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.split()[0] in previous.split()


def test_full_windows_never_exceed_limit_even_with_overlap() -> None:
    chunks = chunk_text("x" * 130, ChunkingConfig(max_chars=60, overlap_chars=20))
    assert all(len(c) <= 60 for c in chunks)
    assert sum(c.count("x") for c in chunks) >= 130  # nothing lost (overlap may repeat some)


def test_chunk_document_ids_headings_and_positions() -> None:
    doc = Document.create("g/guide.md", "# One\nAlpha text.\n\n## Two\nBeta text.")
    chunks = chunk_document(doc)
    assert [c.chunk_id for c in chunks] == ["g-guide-md#0", "g-guide-md#1"]
    assert [c.heading for c in chunks] == ["One", "Two"]
    assert [c.position for c in chunks] == [0, 1]
    assert all(c.doc_sha256 == doc.sha256 and c.source == "g/guide.md" for c in chunks)


def test_chunking_is_deterministic() -> None:
    doc = Document.create("a.md", "# H\n" + "Some sentence here. " * 80)
    assert chunk_document(doc) == chunk_document(doc)
