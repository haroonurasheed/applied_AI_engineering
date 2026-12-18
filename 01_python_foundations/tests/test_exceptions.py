"""Tests for 05_exceptions_and_error_handling.py."""

import json
import logging

import pytest


@pytest.fixture
def ex(load_example):
    return load_example("05_exceptions_and_error_handling.py")


def test_exception_hierarchy(ex):
    assert issubclass(ex.RateLimitError, ex.LLMError)
    assert issubclass(ex.InvalidResponseError, ex.LLMError)
    assert issubclass(ex.ToolExecutionError, ex.LLMError)


def test_parse_tool_call_valid(ex):
    name, args = ex.parse_tool_call('{"name": "search", "arguments": {"q": "rag"}}')
    assert (name, args) == ("search", {"q": "rag"})


def test_parse_tool_call_invalid_json_chains_original_cause(ex):
    with pytest.raises(ex.InvalidResponseError) as info:
        ex.parse_tool_call("{not json")
    assert isinstance(info.value.__cause__, json.JSONDecodeError)


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '"text"',
        '{"name": 1, "arguments": {}}',
        '{"name": "x"}',
        '{"name": "x", "arguments": []}',
    ],
)
def test_parse_tool_call_wrong_shape(ex, raw):
    with pytest.raises(ex.InvalidResponseError):
        ex.parse_tool_call(raw)


def test_execute_tool_success(ex):
    assert ex.execute_tool({"add": lambda a, b: a + b}, "add", {"a": 1, "b": 2}) == 3


def test_execute_tool_unknown_tool(ex):
    with pytest.raises(ex.ToolExecutionError, match="unknown tool") as info:
        ex.execute_tool({}, "nope", {})
    assert info.value.tool_name == "nope"


def test_execute_tool_bad_arguments(ex):
    with pytest.raises(ex.ToolExecutionError, match="bad arguments"):
        ex.execute_tool({"add": lambda a, b: a + b}, "add", {"a": 1})


def test_execute_tool_wraps_tool_failure_and_keeps_cause(ex, caplog):
    with (
        caplog.at_level(logging.ERROR, logger=ex.logger.name),
        pytest.raises(ex.ToolExecutionError) as info,
    ):
        ex.execute_tool({"boom": lambda: 1 / 0}, "boom", {})
    assert isinstance(info.value.__cause__, ZeroDivisionError)
    assert any("boom" in r.getMessage() for r in caplog.records)


def make_flaky(ex, failures: int, retry_after: float | None = None):
    state = {"calls": 0}

    def operation() -> str:
        state["calls"] += 1
        if state["calls"] <= failures:
            raise ex.RateLimitError("429", retry_after=retry_after)
        return "ok"

    return operation, state


def test_retry_succeeds_after_transient_failures_with_exponential_backoff(ex):
    operation, state = make_flaky(ex, failures=2)
    delays: list[float] = []
    assert ex.call_with_retry(operation, base_delay=1.0, sleep=delays.append) == "ok"
    assert state["calls"] == 3
    assert delays == [1.0, 2.0]


def test_retry_honours_retry_after_hint(ex):
    operation, _ = make_flaky(ex, failures=1, retry_after=7.5)
    delays: list[float] = []
    ex.call_with_retry(operation, sleep=delays.append)
    assert delays == [7.5]


def test_retry_gives_up_and_reraises_original_error(ex):
    operation, state = make_flaky(ex, failures=10)
    with pytest.raises(ex.RateLimitError):
        ex.call_with_retry(operation, max_attempts=3, sleep=lambda _: None)
    assert state["calls"] == 3


def test_retry_does_not_retry_other_errors(ex):
    calls = {"n": 0}

    def operation() -> str:
        calls["n"] += 1
        raise ex.InvalidResponseError("permanent")

    with pytest.raises(ex.InvalidResponseError):
        ex.call_with_retry(operation, sleep=lambda _: None)
    assert calls["n"] == 1


def test_retry_validates_max_attempts(ex):
    with pytest.raises(ValueError):
        ex.call_with_retry(lambda: "x", max_attempts=0)
