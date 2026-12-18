"""Tests for 02_functions_and_type_hints.py."""

import logging

import pytest


@pytest.fixture
def fn(load_example):
    return load_example("02_functions_and_type_hints.py")


def test_make_message_optional_name(fn):
    assert fn.make_message("user", "hi") == {"role": "user", "content": "hi"}
    assert fn.make_message("tool", "42", name="calc")["name"] == "calc"


def test_build_prompt_fills_placeholders(fn):
    assert fn.build_prompt("Hi {name}, {topic}?", name="Ali", topic="RAG") == "Hi Ali, RAG?"


def test_build_prompt_reports_all_missing_variables(fn):
    with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
        fn.build_prompt("{b} {a}")


def test_build_prompt_allows_variable_named_template(fn):
    assert fn.build_prompt("{template}", template="x") == "x"


@pytest.mark.parametrize(("text", "expected"), [("", 0), ("abcd", 1), ("abcde", 2)])
def test_estimate_tokens_rounds_up(fn, text, expected):
    assert fn.estimate_tokens(text) == expected


def test_estimate_tokens_rejects_bad_ratio(fn):
    with pytest.raises(ValueError):
        fn.estimate_tokens("x", chars_per_token=0)


def test_estimate_tokens_cached_matches_uncached(fn):
    assert fn.estimate_tokens_cached("hello world") == fn.estimate_tokens("hello world")


def test_truncate_keeps_short_text(fn):
    assert fn.truncate_to_budget("short", 10) == "short"


def test_truncate_respects_budget_and_marks_cut(fn):
    result = fn.truncate_to_budget("word " * 100, 10)
    assert result.endswith("...")
    assert fn.estimate_tokens(result) <= 10


def test_truncate_zero_budget_and_negative(fn):
    assert fn.truncate_to_budget("anything", 0) == ""
    with pytest.raises(ValueError):
        fn.truncate_to_budget("x", -1)


def test_chunk_text_without_overlap(fn):
    assert fn.chunk_text("abcdefghij", size=4) == ["abcd", "efgh", "ij"]


def test_chunk_text_with_overlap_has_no_redundant_tail(fn):
    assert fn.chunk_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij"]


def test_chunk_text_edge_cases(fn):
    assert fn.chunk_text("", size=3) == []
    assert fn.chunk_text("ab", size=5) == ["ab"]
    with pytest.raises(ValueError):
        fn.chunk_text("abc", size=0)
    with pytest.raises(ValueError):
        fn.chunk_text("abc", size=3, overlap=3)


def test_add_stop_sequence_does_not_mutate_or_share_state(fn):
    original = ["A"]
    assert fn.add_stop_sequence("B", original) == ["A", "B"]
    assert original == ["A"]
    assert fn.add_stop_sequence("X") == ["X"]
    assert fn.add_stop_sequence("Y") == ["Y"]  # no leakage between calls


def test_first_generic_helper(fn):
    assert fn.first([3, 4]) == 3
    assert fn.first([], default="none") == "none"
    assert fn.first([]) is None


def test_total_tokens_varargs(fn):
    assert fn.total_tokens() == 0
    assert fn.total_tokens(1, 2, 3) == 6


def test_make_token_counter_closure(fn):
    count = fn.make_token_counter(2.0)
    assert count("abcdefgh") == 4


def test_timed_preserves_metadata_and_logs(fn, caplog):
    with caplog.at_level(logging.DEBUG, logger=fn.logger.name):
        result = fn.render_conversation([fn.make_message("user", "ping")])
    assert result == "user: ping"
    assert fn.render_conversation.__name__ == "render_conversation"
    assert any("render_conversation took" in r.getMessage() for r in caplog.records)


def test_timed_logs_even_when_function_raises(fn, caplog):
    @fn.timed
    def explode() -> None:
        raise RuntimeError("x")

    with caplog.at_level(logging.DEBUG, logger=fn.logger.name), pytest.raises(RuntimeError):
        explode()
    assert any("explode took" in r.getMessage() for r in caplog.records)
