"""Tests for 04_list_dict_and_comprehensions.py."""

import pytest

MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi"},
    {"role": "user", "content": "Explain RAG"},
]


@pytest.fixture
def col(load_example):
    return load_example("04_list_dict_and_comprehensions.py")


def test_extract_and_group_messages(col):
    assert col.extract_user_messages(MESSAGES) == ["Hello", "Explain RAG"]
    grouped = col.group_by_role(MESSAGES)
    assert grouped["user"] == ["Hello", "Explain RAG"]
    assert set(grouped) == {"system", "user", "assistant"}


def test_group_by_role_returns_plain_dict_without_phantom_keys(col):
    grouped = col.group_by_role(MESSAGES)
    assert type(grouped) is dict
    assert "tool" not in grouped


def test_index_by_id_and_unique_tags(col):
    docs = [{"id": "a", "tags": ["x", "y"]}, {"id": "b", "tags": ["y"]}, {"id": "c"}]
    assert list(col.index_by_id(docs)) == ["a", "b", "c"]
    assert col.unique_tags(docs) == {"x", "y"}


def test_flatten_and_count_words(col):
    assert col.flatten([[1, 2], [], [3]]) == [1, 2, 3]
    assert col.count_words(["The cat", "the DOG"])["the"] == 2


def test_top_k_orders_best_first_and_handles_edges(col):
    scores = {"a": 0.1, "b": 0.9, "c": 0.5}
    assert col.top_k(scores, 2) == [("b", 0.9), ("c", 0.5)]
    assert col.top_k(scores, 10) == [("b", 0.9), ("c", 0.5), ("a", 0.1)]
    assert col.top_k(scores, 0) == []
    with pytest.raises(ValueError):
        col.top_k(scores, -1)


def test_rank_documents_picks_closest_vector(col):
    embeddings = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
    assert col.rank_documents([0.9, 0.1], embeddings, k=1)[0][0] == "a"


def test_merge_configs_later_wins_and_inputs_untouched(col):
    first = {"temperature": 0.7, "n": 1}
    merged = col.merge_configs(first, {"temperature": 0.0})
    assert merged == {"temperature": 0.0, "n": 1}
    assert first["temperature"] == 0.7


def test_batch_splits_and_validates(col):
    assert list(col.batch([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert list(col.batch([], 3)) == []
    with pytest.raises(ValueError):
        list(col.batch([1], 0))


def test_number_chunks(col):
    assert col.number_chunks(["a", "b"], source="f.md") == [
        {"id": "f.md#1", "text": "a"},
        {"id": "f.md#2", "text": "b"},
    ]
