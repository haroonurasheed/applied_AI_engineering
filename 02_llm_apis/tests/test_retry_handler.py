"""Tests for retry_handler.py (instant: sleep and randomness are injected)."""

import logging

import httpx2
import pytest
from llm_apis import base_client as bc
from llm_apis.retry_handler import RetryingClient, RetryPolicy, is_retryable, retry_call

NO_JITTER = RetryPolicy(base_delay=1.0, max_delay=30.0, jitter=False)


class Flaky:
    """Callable that raises the scripted errors, then returns ``"ok"``."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def run(operation, policy=NO_JITTER):
    sleeps: list[float] = []
    result = retry_call(operation, policy, sleep=sleeps.append, rng=lambda: 0.0)
    return result, sleeps


# --- policy ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [{"max_retries": -1}, {"base_delay": -1}, {"max_delay": -1}, {"multiplier": 0.5}],
)
def test_policy_validation(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_exponential_growth_without_jitter():
    delays = [NO_JITTER.delay_for(n, rng=lambda: 0.0) for n in (1, 2, 3, 4)]
    assert delays == [1.0, 2.0, 4.0, 8.0]


def test_delay_is_capped_at_max_delay():
    policy = RetryPolicy(base_delay=10, max_delay=15, jitter=False)
    assert policy.delay_for(5, rng=lambda: 0.0) == 15


def test_jitter_stays_between_half_and_full_nominal_delay():
    policy = RetryPolicy(base_delay=4.0, jitter=True)
    assert policy.delay_for(1, rng=lambda: 0.0) == 2.0
    assert policy.delay_for(1, rng=lambda: 0.999999) == pytest.approx(4.0, rel=1e-4)


def test_retry_after_is_honoured_and_too_long_waits_are_refused():
    assert NO_JITTER.delay_for(1, retry_after=7.0, rng=lambda: 0.0) == 7.0
    assert NO_JITTER.delay_for(1, retry_after=31.0, rng=lambda: 0.0) is None


# --- classification --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (bc.RateLimitError("x"), True),
        (bc.TransientError("x"), True),
        (bc.AuthenticationError("x"), False),
        (bc.InvalidRequestError("x"), False),
        (bc.ConfigurationError("x"), False),
        (bc.EmptyResponseError("x"), False),
        (bc.ProviderError("x"), False),
        (ValueError("x"), False),
    ],
)
def test_is_retryable(error, expected):
    assert is_retryable(error) is expected


# --- retry_call ------------------------------------------------------------------------------


def test_success_on_first_attempt_never_sleeps():
    operation = Flaky()
    result, sleeps = run(operation)
    assert (result, operation.calls, sleeps) == ("ok", 1, [])


def test_recovers_after_transient_failures_with_backoff():
    operation = Flaky(bc.TransientError("a"), bc.RateLimitError("b"))
    result, sleeps = run(operation)
    assert result == "ok"
    assert operation.calls == 3
    assert sleeps == [1.0, 2.0]


def test_attempts_are_bounded_and_last_error_is_raised():
    errors = [bc.TransientError(f"e{i}") for i in range(10)]
    operation = Flaky(*errors)
    sleeps: list[float] = []
    with pytest.raises(bc.TransientError, match="e3"):
        retry_call(operation, RetryPolicy(max_retries=3, jitter=False), sleep=sleeps.append)
    assert operation.calls == 4  # 1 attempt + 3 retries, never more
    assert len(sleeps) == 3


def test_zero_retries_means_a_single_attempt():
    operation = Flaky(bc.TransientError("x"))
    with pytest.raises(bc.TransientError):
        retry_call(operation, RetryPolicy(max_retries=0), sleep=lambda _: None)
    assert operation.calls == 1


@pytest.mark.parametrize(
    "error",
    [
        bc.AuthenticationError("401"),
        bc.InvalidRequestError("400"),
        bc.ConfigurationError("cfg"),
        bc.EmptyResponseError("empty"),
        bc.ProviderError("unknown"),
        ValueError("programming error"),
    ],
)
def test_non_recoverable_errors_are_never_retried(error):
    operation = Flaky(error, error)
    sleeps: list[float] = []
    with pytest.raises(type(error)):
        retry_call(operation, NO_JITTER, sleep=sleeps.append)
    assert operation.calls == 1
    assert sleeps == []


def test_retry_after_from_provider_overrides_backoff():
    operation = Flaky(bc.RateLimitError("429", retry_after=6.0))
    _, sleeps = run(operation)
    assert sleeps == [6.0]


def test_retry_after_beyond_budget_gives_up_without_sleeping():
    operation = Flaky(bc.RateLimitError("429", retry_after=300.0))
    sleeps: list[float] = []
    with pytest.raises(bc.RateLimitError):
        retry_call(operation, NO_JITTER, sleep=sleeps.append)
    assert operation.calls == 1
    assert sleeps == []


def test_each_retry_is_logged(caplog):
    operation = Flaky(bc.TransientError("a"))
    with caplog.at_level(logging.WARNING, logger="llm_apis.retry_handler"):
        run(operation)
    record = next(r for r in caplog.records if r.getMessage() == "llm_retry scheduled")
    assert (record.retry, record.max_retries, record.delay_s) == (1, 3, 1.0)
    assert record.error == "TransientError"


def test_exhaustion_is_logged(caplog):
    operation = Flaky(bc.TransientError("a"), bc.TransientError("b"))
    with (
        caplog.at_level(logging.ERROR, logger="llm_apis.retry_handler"),
        pytest.raises(bc.TransientError),
    ):
        retry_call(operation, RetryPolicy(max_retries=1, jitter=False), sleep=lambda _: None)
    assert any(r.getMessage() == "llm_retry exhausted" for r in caplog.records)


# --- RetryingClient --------------------------------------------------------------------------


def test_retrying_client_wraps_any_client(fake_client):
    inner = fake_client([bc.TransientError("blip"), "recovered"])
    sleeps: list[float] = []
    client = RetryingClient(inner, NO_JITTER, sleep=sleeps.append)
    response = client.complete([bc.ChatMessage("user", "hi")])
    assert response.text == "recovered"
    assert (client.provider, client.model) == (inner.provider, inner.model)
    assert len(inner.requests) == 2
    assert sleeps == [1.0]


def test_retrying_client_does_not_retry_bad_requests(fake_client):
    inner = fake_client([bc.InvalidRequestError("bad model"), "never"])
    client = RetryingClient(inner, NO_JITTER, sleep=lambda _: None)
    with pytest.raises(bc.InvalidRequestError):
        client.complete([bc.ChatMessage("user", "hi")])
    assert len(inner.requests) == 1


def test_retrying_client_validates_requests_before_any_call(fake_client):
    inner = fake_client(["x"])
    with pytest.raises(ValueError):
        RetryingClient(inner, NO_JITTER).complete([])
    assert inner.requests == []


def test_end_to_end_rate_limit_then_success_with_the_real_sdk(make_openai, openai_body):
    """429 + Retry-After, then 200: one HTTP request per attempt (SDK retries are off)."""
    responses = [
        httpx2.Response(429, headers={"retry-after": "2"}, json={"error": {"message": "slow"}}),
        httpx2.Response(500, json={"error": {"message": "boom"}}),
        httpx2.Response(200, json=openai_body("finally")),
    ]
    seen: list[int] = []

    def handler(request):
        seen.append(1)
        return responses.pop(0)

    sleeps: list[float] = []
    client = RetryingClient(make_openai(handler), NO_JITTER, sleep=sleeps.append)
    assert client.complete([bc.ChatMessage("user", "hi")]).text == "finally"
    assert len(seen) == 3
    assert sleeps == [2.0, 2.0]  # Retry-After honoured, then exponential step 2


def test_end_to_end_auth_failure_is_not_retried(make_anthropic):
    seen: list[int] = []

    def handler(request):
        seen.append(1)
        return httpx2.Response(
            401,
            json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}},
        )

    client = RetryingClient(make_anthropic(handler), NO_JITTER, sleep=lambda _: None)
    with pytest.raises(bc.AuthenticationError):
        client.complete([bc.ChatMessage("user", "hi")])
    assert len(seen) == 1
