"""Tests for documents.py: cleaning and the hardened loader."""

from pathlib import Path

import pytest
from rag_pipeline.documents import Chunk, Document, DocumentLoadError, clean_text, load_documents


def test_clean_text_normalises_newlines_and_strips_control_chars() -> None:
    assert clean_text("a\r\nb\rc\x00\x07 ") == "a\nb\nc"


def test_document_id_hash_and_validation() -> None:
    doc = Document.create("Guides/Return Policy.md", "  Hello  ")
    assert doc.doc_id == "guides-return-policy-md"
    assert doc.text == "Hello"
    assert doc.sha256 == Document.create("other", "Hello").sha256
    with pytest.raises(ValueError, match="blank"):
        Document.create("x.md", " \x00 ")
    with pytest.raises(ValueError, match="source"):
        Document.create(" ", "text")


def test_chunk_embedding_text_includes_heading() -> None:
    with_heading = Chunk("d#0", "d", "h", "d.md", "Refunds", 0, "Body")
    assert with_heading.embedding_text == "Refunds\nBody"
    assert Chunk("d#0", "d", "h", "d.md", "", 0, "Body").embedding_text == "Body"


def test_load_documents_sorted_recursive_and_filtered(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("bee")
    (tmp_path / "a.txt").write_text("ay")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.md").write_text("see")
    (tmp_path / "ignored.pdf").write_text("no")
    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["a.txt", "b.md", "sub/c.md"]


def test_load_documents_skips_unusable_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "ok.md").write_text("fine")
    (tmp_path / "blank.md").write_text("  \n")
    (tmp_path / "big.md").write_text("x" * 100)
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe\x00bad")
    outside = tmp_path.parent / f"{tmp_path.name}-secret.md"
    outside.write_text("secret")
    (tmp_path / "link.md").symlink_to(outside)
    (tmp_path / "dir.md").mkdir()
    with caplog.at_level("WARNING"):
        docs = load_documents(tmp_path, max_file_bytes=50)
    assert [d.source for d in docs] == ["ok.md"]
    assert "skipped 4 unusable" in caplog.text
    assert "secret" not in caplog.text


def test_load_documents_respects_max_documents(tmp_path: Path) -> None:
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.md").write_text(name)
    assert [d.source for d in load_documents(tmp_path, max_documents=2)] == ["a.md", "b.md"]


def test_load_documents_missing_root(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="not found"):
        load_documents(tmp_path / "nope")


def test_load_documents_unreadable_file_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "locked.md").write_text("x")

    def deny(self: Path, *args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_text", deny)
    assert load_documents(tmp_path) == []
