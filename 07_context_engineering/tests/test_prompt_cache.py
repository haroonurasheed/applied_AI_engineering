"""Tests for prompt_cache.py."""

from decimal import Decimal
from types import SimpleNamespace

import pytest
from context_eng.prompt_cache import (
    CacheUsage,
    PrefixMonitor,
    anthropic_system_blocks,
    cache_usage_from_anthropic,
    cache_usage_from_openai,
    cached_cost,
    fingerprint,
)
from context_eng.token_counter import HeuristicCounter
from llm_apis.token_usage import Pricing

COUNTER = HeuristicCounter(1.0)


def test_fingerprint_is_stable_and_sensitive() -> None:
    assert fingerprint("a") == fingerprint("a")
    assert fingerprint("a") != fingerprint("b")
    assert len(fingerprint("a")) == 16


def test_monitor_reports_changed_parts() -> None:
    monitor = PrefixMonitor()
    assert monitor.observe({"system": "s", "tools": "t"}) == ()  # first call: nothing to compare
    assert monitor.observe({"system": "s", "tools": "t"}) == ()
    assert monitor.observe({"system": "s 10:01", "tools": "t"}) == ("system",)
    assert monitor.observe({"system": "s 10:01"}) == ("tools",)  # a part disappeared
    assert monitor.observe({"system": "s 10:01", "extra": "e"}) == ("extra",)
    assert (monitor.calls, monitor.calls_with_changes) == (5, 3)


def test_system_blocks_put_breakpoint_on_last_stable_block() -> None:
    prompt = anthropic_system_blocks(
        ["a" * 60, "b" * 60], ["volatile"], counter=COUNTER, min_cacheable_tokens=100
    )
    assert prompt.cacheable
    assert prompt.estimated_tokens >= 100
    assert [b.get("cache_control") for b in prompt.blocks] == [
        None,
        {"type": "ephemeral"},
        None,
    ]
    assert prompt.blocks[-1]["text"] == "volatile"
    assert all(b["type"] == "text" for b in prompt.blocks)


def test_short_prefix_is_not_marked_cacheable() -> None:
    prompt = anthropic_system_blocks(["short"], counter=COUNTER, min_cacheable_tokens=100)
    assert not prompt.cacheable
    assert "cache_control" not in prompt.blocks[0]


def test_system_blocks_validation() -> None:
    with pytest.raises(ValueError):
        anthropic_system_blocks([], counter=COUNTER, min_cacheable_tokens=10)
    with pytest.raises(ValueError):
        anthropic_system_blocks(["x"], counter=COUNTER, min_cacheable_tokens=0)
    with pytest.raises(ValueError, match="blank"):
        anthropic_system_blocks(["x", " "], counter=COUNTER, min_cacheable_tokens=1)


def test_cache_usage_validation_and_properties() -> None:
    usage = CacheUsage(100, 700, 200, 50)
    assert usage.total_input == 1_000
    assert usage.hit_rate == pytest.approx(0.7)
    assert CacheUsage(0, 0, 0, 5).hit_rate == 0.0
    with pytest.raises(ValueError):
        CacheUsage(-1, 0, 0, 0)


def test_anthropic_usage_object_and_dict() -> None:
    obj = SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=90, cache_creation_input_tokens=0
    )
    assert cache_usage_from_anthropic(obj) == CacheUsage(10, 90, 0, 5)
    assert cache_usage_from_anthropic({"input_tokens": 3, "output_tokens": 1}) == CacheUsage(
        3, 0, 0, 1
    )
    nulls = {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": None}
    assert cache_usage_from_anthropic(nulls) == CacheUsage(3, 0, 0, 1)


@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"input_tokens": 1},
        {"input_tokens": True, "output_tokens": 1},
        {"input_tokens": -1, "output_tokens": 1},
        None,
    ],
)
def test_anthropic_usage_unknown_is_none(usage: object) -> None:
    assert cache_usage_from_anthropic(usage) is None


def test_openai_usage_chat_and_responses_naming() -> None:
    chat = {
        "prompt_tokens": 1_000,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 768},
    }
    assert cache_usage_from_openai(chat) == CacheUsage(232, 768, 0, 20)
    responses = SimpleNamespace(
        input_tokens=500, output_tokens=7, input_tokens_details=SimpleNamespace(cached_tokens=128)
    )
    assert cache_usage_from_openai(responses) == CacheUsage(372, 128, 0, 7)
    assert cache_usage_from_openai({"prompt_tokens": 5, "completion_tokens": 1}) == CacheUsage(
        5, 0, 0, 1
    )


@pytest.mark.parametrize(
    "usage",
    [{}, {"prompt_tokens": 5}, {"input_tokens": 5},
     {"prompt_tokens": 5, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 9}}],
)  # fmt: skip
def test_openai_usage_unknown_or_inconsistent_is_none(usage: object) -> None:
    assert cache_usage_from_openai(usage) is None


def test_cached_cost_uses_configured_multipliers() -> None:
    pricing = Pricing(Decimal(2), Decimal(10))  # per million
    usage = CacheUsage(100_000, 800_000, 100_000, 10_000)
    cost = cached_cost(
        usage, pricing, read_multiplier=Decimal("0.1"), write_multiplier=Decimal("1.25")
    )
    # input units: 100k + 80k + 125k = 305k -> 0.61 ; output 10k -> 0.10
    assert cost == Decimal("0.71")
    no_cache = cached_cost(
        CacheUsage(1_000_000, 0, 0, 0),
        pricing,
        read_multiplier=Decimal(0),
        write_multiplier=Decimal(1),
    )
    assert no_cache == Decimal(2)
    with pytest.raises(ValueError):
        cached_cost(usage, pricing, read_multiplier=Decimal(-1), write_multiplier=Decimal(1))


def test_caching_saves_money_on_repeated_prefixes() -> None:
    pricing = Pricing(Decimal(3), Decimal(15))
    cold = CacheUsage(0, 0, 50_000, 500)
    warm = CacheUsage(1_000, 49_000, 0, 500)
    args = {"read_multiplier": Decimal("0.1"), "write_multiplier": Decimal("1.25")}
    assert cached_cost(warm, pricing, **args) < cached_cost(cold, pricing, **args)
    uncached = cached_cost(CacheUsage(50_000, 0, 0, 500), pricing, **args)
    assert cached_cost(warm, pricing, **args) < uncached
