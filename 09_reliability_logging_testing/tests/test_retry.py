"""Tests for retry.py: retries tested with injected failures."""

import pytest
from llm_apis.base_client import (
    ChatMessage,
    InvalidRequestError,
    LLMClient,
    LLMRequest,
    LLMResponse,
    RateLimitError,
    TransientError,
)
from llm_apis.retry_handler import RetryingClient, RetryPolicy
from reliability.faults import FaultyClient, ManualClock, Script
from reliability.retry import RetryEvent, default_is_retryable, default_retry_after, retry

POLICY = RetryPolicy(max_retries=3, base_delay=1.0, max_delay=10.0, jitter=False)


def test_success_on_first_try_never_sleeps() -> None:
    clock = ManualClock()
    assert retry(Script("ok"), POLICY, sleep=clock.sleep) == "ok"
    assert clock.sleeps == []


def test_retries_transient_failures_with_exponential_backoff() -> None:
    clock = ManualClock()
    script = Script(TransientError("a"), TimeoutError("b"), ConnectionResetError("c"), "ok")
    assert retry(script, POLICY, sleep=clock.sleep) == "ok"
    assert script.calls == 4
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_gives_up_after_max_retries_and_raises_the_original_error() -> None:
    clock = ManualClock()
    error = TransientError("still down")
    script = Script(error)
    with pytest.raises(TransientError) as caught:
        retry(script, POLICY, sleep=clock.sleep)
    assert caught.value is error
    assert script.calls == 4  # 1 attempt + 3 retries
    assert len(clock.sleeps) == 3


def test_non_retryable_errors_fail_immediately() -> None:
    script = Script(InvalidRequestError("bad"))
    with pytest.raises(InvalidRequestError):
        retry(script, POLICY, sleep=lambda s: None)
    assert script.calls == 1
    with pytest.raises(ValueError):
        retry(Script(ValueError("nope")), POLICY, sleep=lambda s: None)


def test_zero_retries_means_one_attempt() -> None:
    script = Script(TransientError("x"))
    with pytest.raises(TransientError):
        retry(script, RetryPolicy(max_retries=0), sleep=lambda s: None)
    assert script.calls == 1


def test_base_exceptions_are_never_swallowed() -> None:
    def interrupted() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        retry(interrupted, POLICY, is_retryable=lambda e: True, sleep=lambda s: None)


def test_retry_after_hint_is_honoured() -> None:
    clock = ManualClock()
    script = Script(RateLimitError("slow", retry_after=7.0), "ok")
    assert retry(script, POLICY, sleep=clock.sleep) == "ok"
    assert clock.sleeps == [7.0]


def test_retry_after_longer_than_max_delay_means_give_up() -> None:
    script = Script(RateLimitError("slow", retry_after=60.0), "ok")
    with pytest.raises(RateLimitError):
        retry(script, POLICY, sleep=lambda s: None)
    assert script.calls == 1


def test_time_budget_stops_retrying() -> None:
    clock = ManualClock()
    script = Script(TransientError("x"))
    with pytest.raises(TransientError):
        retry(script, POLICY, max_elapsed=2.5, sleep=clock.sleep, clock=clock.clock)
    assert clock.sleeps == [1.0]  # the next wait (2 s) would pass the 2.5 s budget
    assert script.calls == 2


def test_invalid_time_budget_rejected() -> None:
    with pytest.raises(ValueError, match="max_elapsed"):
        retry(Script("ok"), POLICY, max_elapsed=0)


def test_custom_predicates_and_callback() -> None:
    seen: list[RetryEvent] = []
    clock = ManualClock()
    script = Script(KeyError("k"), "ok")
    result = retry(
        script, POLICY,
        is_retryable=lambda e: isinstance(e, KeyError),
        retry_after_of=lambda e: 3.0,
        on_retry=seen.append, sleep=clock.sleep,
    )  # fmt: skip
    assert result == "ok"
    assert [(e.retry, e.delay_s, type(e.error)) for e in seen] == [(1, 3.0, KeyError)]


def test_jitter_uses_the_injected_rng() -> None:
    clock = ManualClock()
    jittery = RetryPolicy(max_retries=1, base_delay=4.0, jitter=True)
    retry(Script(TransientError("x"), "ok"), jittery, sleep=clock.sleep, rng=lambda: 0.0)
    assert clock.sleeps == [2.0]  # 50% of 4 s at the low end


def test_default_predicates() -> None:
    assert default_is_retryable(TimeoutError())
    assert default_is_retryable(ConnectionError())
    assert default_is_retryable(TransientError("x"))
    assert not default_is_retryable(ValueError())
    assert default_retry_after(RateLimitError("x", retry_after=1.5)) == 1.5
    assert default_retry_after(TransientError("x")) is None


class _Echo(LLMClient):
    def __init__(self) -> None:
        super().__init__("echo", "echo-model")

    def _send(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse("echo", "echo-model", "fine", None, 0.0, "stop")


def test_module_02_retrying_client_recovers_from_injected_faults() -> None:
    clock = ManualClock()
    faulty = FaultyClient(_Echo(), Script(RateLimitError("x"), TransientError("y"), None))
    client = RetryingClient(faulty, RetryPolicy(max_retries=3, jitter=False), sleep=clock.sleep)
    assert client.complete([ChatMessage("user", "hi")]).text == "fine"
    assert len(clock.sleeps) == 2
