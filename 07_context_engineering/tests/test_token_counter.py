"""Tests for token_counter.py."""

import math

import pytest
from context_eng.token_counter import HeuristicCounter, count_messages
from llm_apis.base_client import ChatMessage


def test_counts_bytes_conservatively() -> None:
    counter = HeuristicCounter()
    assert counter.count("") == 0
    assert counter.count("abc") == 1
    assert counter.count("abcd") == 2
    assert HeuristicCounter(4.0).count("abcd") == 1


def test_non_ascii_text_counts_more_per_character() -> None:
    counter = HeuristicCounter()
    assert counter.count("日本語") == 3  # 9 bytes
    assert counter.count("abc") < counter.count("日本語")


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf])
def test_invalid_ratio_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="bytes_per_token"):
        HeuristicCounter(value)


def test_count_messages_adds_overhead_and_system() -> None:
    counter = HeuristicCounter(1.0)
    messages = [ChatMessage("user", "abc"), ChatMessage("assistant", "de")]
    assert count_messages(counter, messages) == 3 + 4 + 2 + 4
    assert count_messages(counter, messages, system="xy", per_message_overhead=0) == 2 + 3 + 2
    assert count_messages(counter, []) == 0
    with pytest.raises(ValueError, match="overhead"):
        count_messages(counter, messages, per_message_overhead=-1)
