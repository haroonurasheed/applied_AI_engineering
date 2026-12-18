"""Tests for vector_index.py: search semantics, validation, atomicity, persistence."""

from pathlib import Path

import numpy as np
import pytest
from rag_pipeline.documents import Chunk
from rag_pipeline.vector_index import EmbedderMismatchError, VectorIndex, VectorIndexError


def chunk(chunk_id: str, doc: str = "d", source: str = "d.md") -> Chunk:
    return Chunk(chunk_id, doc, f"hash-{doc}", source, "Head", 0, f"text of {chunk_id}")


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture
def index() -> VectorIndex:
    idx = VectorIndex("test-embedder")
    idx.add(
        [chunk("a", "d1", "one.md"), chunk("b", "d2", "two.md"), chunk("c", "d2", "two.md")],
        np.stack([unit(1, 0), unit(1, 1), unit(0, 1)]),
    )
    return idx


def test_empty_index_properties() -> None:
    idx = VectorIndex("e")
    assert len(idx) == 0
    assert idx.dimension is None
    assert idx.search(unit(1, 0)) == []
    idx.add([], np.zeros((0, 2), dtype=np.float32))
    assert len(idx) == 0


def test_search_ranks_by_cosine_similarity(index: VectorIndex) -> None:
    hits = index.search(unit(1, 0.1), k=3)
    assert [h.chunk.chunk_id for h in hits] == ["a", "b", "c"]
    assert hits[0].score > hits[1].score > hits[2].score
    assert index.dimension == 2
    assert [c.chunk_id for c in index.chunks] == ["a", "b", "c"]
    assert index.document_hashes() == {"d1": "hash-d1", "d2": "hash-d2"}


def test_search_accepts_row_vector_and_limits_k(index: VectorIndex) -> None:
    assert len(index.search(unit(1, 0).reshape(1, -1), k=1)) == 1
    assert len(index.search(unit(1, 0), k=10)) == 3


def test_search_min_score_and_filters(index: VectorIndex) -> None:
    assert [h.chunk.chunk_id for h in index.search(unit(1, 0), k=5, min_score=0.6)] == ["a", "b"]
    only_two = index.search(unit(1, 0), k=5, allowed_sources=["two.md"])
    assert {h.chunk.source for h in only_two} == {"two.md"}
    assert index.search(unit(1, 0), allowed_sources=[]) == []
    assert index.search(unit(1, 0), allowed_sources=["missing.md"]) == []


def test_filter_is_applied_before_ranking(index: VectorIndex) -> None:
    # "a" is the best match overall, but excluded: k=1 must still return the best *allowed* chunk.
    hits = index.search(unit(1, 0), k=1, allowed_sources=["two.md"])
    assert [h.chunk.chunk_id for h in hits] == ["b"]


def test_ties_are_broken_by_insertion_order() -> None:
    idx = VectorIndex("e")
    same = unit(1, 0)
    idx.add([chunk("x"), chunk("y"), chunk("z")], np.stack([same, same, same]))
    assert [h.chunk.chunk_id for h in idx.search(same, k=3)] == ["x", "y", "z"]


def test_search_validation(index: VectorIndex) -> None:
    with pytest.raises(ValueError, match="k must"):
        index.search(unit(1, 0), k=0)
    with pytest.raises(VectorIndexError, match="dimension"):
        index.search(unit(1, 0, 0))


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (np.stack([unit(1, 0)]), "matrix"),
        (np.array([1.0, 0.0], dtype=np.float32), "matrix"),
        (np.stack([unit(1, 0, 0), unit(0, 1, 0)]), "dimension"),
        (np.array([[np.nan, 0.0], [1.0, 0.0]], dtype=np.float32), "non-finite"),
        (np.array([[2.0, 0.0], [1.0, 0.0]], dtype=np.float32), "unit length"),
    ],
)
def test_add_rejects_bad_vectors_and_leaves_index_unchanged(
    index: VectorIndex, vectors: np.ndarray, message: str
) -> None:
    before = len(index)
    with pytest.raises(VectorIndexError, match=message):
        index.add([chunk("n1"), chunk("n2")], vectors)
    assert len(index) == before


def test_add_rejects_duplicate_ids(index: VectorIndex) -> None:
    with pytest.raises(VectorIndexError, match="duplicate"):
        index.add([chunk("a")], np.stack([unit(1, 0)]))
    with pytest.raises(VectorIndexError, match="duplicate"):
        index.add([chunk("n"), chunk("n")], np.stack([unit(1, 0), unit(1, 0)]))


def test_zero_vectors_are_allowed_and_score_zero() -> None:
    idx = VectorIndex("e")
    idx.add([chunk("z")], np.zeros((1, 2), dtype=np.float32))
    assert idx.search(unit(1, 0))[0].score == 0.0


def test_remove_document(index: VectorIndex) -> None:
    assert index.remove_document("d2") == 2
    assert index.remove_document("d2") == 0
    assert [c.chunk_id for c in index.chunks] == ["a"]
    assert index.remove_document("d1") == 1
    assert len(index) == 0
    index.add([chunk("again")], np.stack([unit(1, 0, 0)]))  # dimension may restart when empty
    assert index.dimension == 3


def test_replace_documents_is_atomic(index: VectorIndex) -> None:
    removed = index.replace_documents(["d2"], [chunk("n", "d2", "two.md")], np.stack([unit(0, 1)]))
    assert removed == 2
    assert [c.chunk_id for c in index.chunks] == ["a", "n"]
    with pytest.raises(VectorIndexError):
        index.replace_documents(["d1"], [chunk("bad")], np.stack([unit(1, 0, 0)]))
    assert [c.chunk_id for c in index.chunks] == ["a", "n"]  # unchanged after the failure
    assert index.search(unit(1, 0), k=1)[0].chunk.chunk_id == "a"


def test_replace_documents_can_empty_the_index() -> None:
    idx = VectorIndex("e")
    idx.add([chunk("a")], np.stack([unit(1, 0)]))
    assert idx.replace_documents(["d"], [], np.zeros((0, 2), dtype=np.float32)) == 1
    assert len(idx) == 0


def test_check_embedder(index: VectorIndex) -> None:
    index.check_embedder("test-embedder")
    with pytest.raises(EmbedderMismatchError, match="built with"):
        index.check_embedder("other")


def test_save_and_load_round_trip(index: VectorIndex, tmp_path: Path) -> None:
    path = tmp_path / "nested" / "index.npz"
    index.save(path)
    loaded = VectorIndex.load(path)
    assert loaded.embedder_name == "test-embedder"
    assert loaded.chunks == index.chunks
    assert [h.chunk.chunk_id for h in loaded.search(unit(1, 0), k=3)] == [
        h.chunk.chunk_id for h in index.search(unit(1, 0), k=3)
    ]
    assert not list(path.parent.glob("*.tmp"))


def test_save_and_load_empty_index(tmp_path: Path) -> None:
    VectorIndex("e").save(tmp_path / "e.npz")
    assert len(VectorIndex.load(tmp_path / "e.npz")) == 0


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(VectorIndexError, match="missing or malformed"):
        VectorIndex.load(tmp_path / "absent.npz")
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"not a zip file")
    with pytest.raises(VectorIndexError, match="malformed"):
        VectorIndex.load(garbage)
    big = tmp_path / "big.npz"
    big.write_bytes(b"x" * 100)
    with pytest.raises(VectorIndexError, match="larger"):
        VectorIndex.load(big, max_bytes=10)


def test_load_rejects_pickled_object_arrays(tmp_path: Path) -> None:
    path = tmp_path / "evil.npz"
    np.savez(path, vectors=np.array([{"x": 1}], dtype=object), meta=np.array("{}"))
    with pytest.raises(VectorIndexError):
        VectorIndex.load(path)


@pytest.mark.parametrize(
    "meta",
    ['{"version": 99, "embedder": "e", "chunks": []}', "[]", '{"version": 1}',
     '{"version": 1, "embedder": "e", "chunks": [{"chunk_id": "x"}]}'],
)  # fmt: skip
def test_load_rejects_bad_metadata(tmp_path: Path, meta: str) -> None:
    path = tmp_path / "bad.npz"
    np.savez(path, vectors=np.zeros((0, 0), dtype=np.float32), meta=np.array(meta))
    with pytest.raises(VectorIndexError):
        VectorIndex.load(path)
