"""Tests for token_usage.py."""

from decimal import Decimal
from types import SimpleNamespace

import pytest
from llm_apis.token_usage import (
    Pricing,
    TokenUsage,
    UsageTracker,
    estimate_cost,
    sum_usage,
    usage_from_anthropic,
    usage_from_openai,
    usage_from_openai_responses,
)


def test_token_usage_basics():
    usage = TokenUsage(100, 40)
    assert usage.total_tokens == 140
    assert usage + TokenUsage(1, 2) == TokenUsage(101, 42)
    with pytest.raises(ValueError):
        TokenUsage(-1, 0)


def test_usage_from_openai_reads_reported_numbers():
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=8, completion_tokens=3))
    assert usage_from_openai(response) == TokenUsage(8, 3)


def test_usage_from_anthropic_reads_reported_numbers():
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=5, output_tokens=6))
    assert usage_from_anthropic(response) == TokenUsage(5, 6)


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(),  # no usage attribute
        SimpleNamespace(usage=None),
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=8)),  # incomplete
        SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens="8", completion_tokens=3)
        ),  # wrong type
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=8.0, completion_tokens=3)),
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=True, completion_tokens=3)),
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=-1, completion_tokens=3)),
    ],
)
def test_unusable_usage_is_none_never_invented(response):
    assert usage_from_openai(response) is None


def test_zero_is_a_legitimate_reported_value():
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=0, output_tokens=0))
    assert usage_from_anthropic(response) == TokenUsage(0, 0)


def test_sum_usage_skips_unknowns():
    assert sum_usage([]) is None
    assert sum_usage([None, None]) is None
    assert sum_usage([TokenUsage(1, 1), None, TokenUsage(2, 3)]) == TokenUsage(3, 4)


def test_estimate_cost_is_exact():
    pricing = Pricing(Decimal("3"), Decimal("15"))
    assert estimate_cost(TokenUsage(1_000, 500), pricing) == Decimal("0.0105")
    assert estimate_cost(TokenUsage(0, 0), pricing) == 0
    assert estimate_cost(TokenUsage(1_000_000, 0), pricing) == Decimal("3")


def test_estimate_cost_unknown_usage_is_none_not_zero():
    assert estimate_cost(None, Pricing(Decimal("1"), Decimal("1"))) is None


def test_pricing_rejects_negative_values():
    with pytest.raises(ValueError):
        Pricing(Decimal("-1"), Decimal("1"))


def test_tracker_aggregates_per_model_and_counts_missing_usage():
    tracker = UsageTracker()
    assert tracker.total() is None
    tracker.record("openai", "m1", TokenUsage(10, 5))
    tracker.record("openai", "m1", TokenUsage(1, 1))
    tracker.record("anthropic", "m2", TokenUsage(2, 2))
    tracker.record("anthropic", "m2", None)
    assert tracker.calls == 4
    assert tracker.calls_without_usage == 1
    assert tracker.by_model()[("openai", "m1")] == TokenUsage(11, 6)
    assert tracker.total() == TokenUsage(13, 8)


def test_tracker_by_model_returns_a_copy():
    tracker = UsageTracker()
    tracker.record("p", "m", TokenUsage(1, 1))
    tracker.by_model().clear()
    assert tracker.total() == TokenUsage(1, 1)


def test_usage_from_openai_responses_reads_input_output_names():
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=7, output_tokens=2))
    assert usage_from_openai_responses(response) == TokenUsage(7, 2)
    assert usage_from_openai_responses(SimpleNamespace(usage=None)) is None
