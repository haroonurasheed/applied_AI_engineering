"""Tests for circuit_breaker.py."""

import threading

import pytest
from llm_apis.base_client import InvalidRequestError, TransientError
from reliability.circuit_breaker import CircuitBreaker, CircuitOpenError, CircuitState
from reliability.faults import ManualClock, Script


def failing() -> None:
    raise TransientError("down")


def make(threshold: int = 3, timeout: float = 10.0) -> tuple[CircuitBreaker, ManualClock]:
    clock = ManualClock()
    return CircuitBreaker(
        failure_threshold=threshold, recovery_timeout=timeout, clock=clock.clock
    ), clock


def trip(breaker: CircuitBreaker, times: int) -> None:
    for _ in range(times):
        with pytest.raises(TransientError):
            breaker.call(failing)


def test_validation() -> None:
    for kwargs in ({"failure_threshold": 0}, {"recovery_timeout": 0}):
        with pytest.raises(ValueError):
            CircuitBreaker(**kwargs)  # type: ignore[arg-type]


def test_closed_circuit_passes_calls_and_returns_results() -> None:
    breaker, _ = make()
    assert breaker.call(lambda: 42) == 42
    assert breaker.state is CircuitState.CLOSED


def test_opens_after_consecutive_failures_and_fails_fast() -> None:
    breaker, _ = make(threshold=3)
    trip(breaker, 3)
    assert breaker.state is CircuitState.OPEN
    calls = Script("never")
    with pytest.raises(CircuitOpenError):
        breaker.call(calls)
    assert calls.calls == 0  # the operation was not attempted


def test_success_resets_the_failure_count() -> None:
    breaker, _ = make(threshold=3)
    trip(breaker, 2)
    breaker.call(lambda: "ok")
    trip(breaker, 2)
    assert breaker.state is CircuitState.CLOSED  # never 3 in a row


def test_half_open_trial_success_closes_the_circuit() -> None:
    breaker, clock = make(threshold=2, timeout=10)
    trip(breaker, 2)
    clock.advance(9.9)
    assert breaker.state is CircuitState.OPEN
    clock.advance(0.1)
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.state is CircuitState.CLOSED


def test_half_open_trial_failure_reopens_for_a_full_timeout() -> None:
    breaker, clock = make(threshold=2, timeout=10)
    trip(breaker, 2)
    clock.advance(10)
    trip(breaker, 1)
    assert breaker.state is CircuitState.OPEN
    clock.advance(9)
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "x")


def test_only_one_trial_call_runs_in_half_open() -> None:
    breaker, clock = make(threshold=1, timeout=5)
    trip(breaker, 1)
    clock.advance(5)
    entered, release = threading.Event(), threading.Event()
    results: list[str] = []

    def slow_trial() -> str:
        entered.set()
        release.wait(timeout=5)
        return "trial"

    worker = threading.Thread(target=lambda: results.append(breaker.call(slow_trial)))
    worker.start()
    assert entered.wait(timeout=5)
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "second caller")
    release.set()
    worker.join(timeout=5)
    assert results == ["trial"]
    assert breaker.state is CircuitState.CLOSED


def test_non_dependency_errors_do_not_trip_the_breaker() -> None:
    breaker, _ = make(threshold=1)
    for _ in range(5):
        with pytest.raises(InvalidRequestError):
            breaker.call(Script(InvalidRequestError("bad request")))
    assert breaker.state is CircuitState.CLOSED


def test_custom_failure_predicate() -> None:
    breaker = CircuitBreaker(failure_threshold=1, is_failure=lambda e: isinstance(e, KeyError))
    with pytest.raises(KeyError):
        breaker.call(Script(KeyError("k")))
    assert breaker.state is CircuitState.OPEN
