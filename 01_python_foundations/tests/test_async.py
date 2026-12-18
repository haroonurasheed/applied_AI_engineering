"""Tests for 06_async_await.py (driven with asyncio.run; no pytest plugin needed)."""

import asyncio
import time

import pytest


@pytest.fixture
def aw(load_example):
    return load_example("06_async_await.py")


PROMPTS = [f"q{i}" for i in range(5)]


def test_sequential_and_concurrent_return_same_ordered_answers(aw):
    sequential = asyncio.run(aw.run_sequential(PROMPTS, latency=0.01))
    concurrent = asyncio.run(aw.run_concurrent(PROMPTS, latency=0.01))
    assert sequential == concurrent == [f"answer to: {p}" for p in PROMPTS]


def test_concurrent_is_much_faster_than_sequential(aw):
    start = time.perf_counter()
    asyncio.run(aw.run_sequential(PROMPTS, latency=0.05))
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    asyncio.run(aw.run_concurrent(PROMPTS, latency=0.05))
    concurrent = time.perf_counter() - start

    assert concurrent < sequential / 2


def test_bounded_never_exceeds_limit(aw):
    active = 0
    peak = 0

    async def tracking_call(prompt: str, *, latency: float = 0.0, fail: bool = False) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return prompt

    original = aw.fake_llm_call
    aw.fake_llm_call = tracking_call
    try:
        result = asyncio.run(aw.run_bounded(PROMPTS, limit=2))
    finally:
        aw.fake_llm_call = original
    assert result == PROMPTS
    assert peak == 2


def test_bounded_rejects_invalid_limit(aw):
    with pytest.raises(ValueError):
        asyncio.run(aw.run_bounded(PROMPTS, limit=0))


def test_timeout_raises_timeout_error(aw):
    with pytest.raises(TimeoutError):
        asyncio.run(aw.call_with_timeout("slow", latency=1.0, timeout=0.01))


def test_timeout_not_triggered_for_fast_call(aw):
    assert asyncio.run(aw.call_with_timeout("fast", latency=0.0, timeout=1.0)) == "answer to: fast"


def test_gather_tolerant_collects_successes_and_failures(aw):
    answers, errors = asyncio.run(aw.gather_tolerant(["a", "b", "c"], failing=["b"], latency=0.0))
    assert answers == ["answer to: a", "answer to: c"]
    assert len(errors) == 1
    assert isinstance(errors[0], aw.SimulatedCallError)


def test_task_group_raises_exception_group_on_failure(aw):
    with pytest.raises(ExceptionGroup) as info:
        asyncio.run(aw.run_task_group(["a", "b"], failing=["b"], latency=0.0))
    assert info.group_contains(aw.SimulatedCallError)


def test_task_group_success_keeps_order(aw):
    assert asyncio.run(aw.run_task_group(["a", "b"], latency=0.0)) == [
        "answer to: a",
        "answer to: b",
    ]


def test_streaming_yields_words_in_order(aw):
    assert asyncio.run(aw.collect_stream(aw.stream_tokens("one two three"))) == "one two three"
    assert asyncio.run(aw.collect_stream(aw.stream_tokens(""))) == ""


def test_run_blocking_uses_worker_thread(aw):
    import threading

    main_thread = threading.get_ident()
    thread_id = asyncio.run(aw.run_blocking(threading.get_ident))
    assert thread_id != main_thread
