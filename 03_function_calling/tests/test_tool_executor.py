"""Tests for safe tool execution: unknown tools, bad arguments, failures, limits."""

import json
import logging
import threading
from collections.abc import Iterator

import pytest
from fc_helpers import ADD, BOOM, REFUSE, AddArgs
from function_calling.tool_executor import ToolCall, ToolExecutor, ToolResult
from function_calling.tool_registry import ToolRegistry
from function_calling.tool_schema import Tool


@pytest.fixture
def executor(registry: ToolRegistry) -> Iterator[ToolExecutor]:
    with ToolExecutor(registry, timeout_seconds=2) as ex:
        yield ex


def payload(result: ToolResult) -> dict[str, object]:
    decoded = json.loads(result.content)
    assert isinstance(decoded, dict)
    return decoded


def test_success_from_json_string(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "add", '{"a": 2, "b": 3}'))
    assert result.ok
    assert result.call_id == "c1"
    assert result.error_type is None
    assert payload(result) == {"ok": True, "result": {"sum": 5}}


def test_success_from_mapping(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "add", {"a": 1}))
    assert payload(result)["result"] == {"sum": 1}


def test_unknown_tool_is_reported_not_executed(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "delete_everything", "{}"))
    assert not result.ok
    assert result.error_type == "unknown_tool"
    error = payload(result)["error"]
    assert isinstance(error, dict)
    assert error["available_tools"] == ["add", "boom", "refuse"]


def test_long_unknown_tool_name_is_truncated(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "x" * 5000, "{}"))
    assert result.error_type == "unknown_tool"
    assert len(result.content) < 600


def test_malformed_json(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "add", '{"a": 1'))
    assert result.error_type == "invalid_arguments"
    assert "invalid_json" in result.content


def test_missing_required_argument(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "add", "{}"))
    assert result.error_type == "invalid_arguments"
    error = payload(result)["error"]
    assert isinstance(error, dict)
    assert any(str(p).startswith("a:") for p in error["problems"])  # type: ignore[attr-defined]


def test_wrong_type_and_extra_argument(executor: ToolExecutor) -> None:
    assert executor.execute(ToolCall("c1", "add", {"a": "x"})).error_type == "invalid_arguments"
    assert (
        executor.execute(ToolCall("c2", "add", {"a": 1, "z": 1})).error_type == "invalid_arguments"
    )


def test_handler_not_called_when_arguments_invalid() -> None:
    calls: list[AddArgs] = []
    tool = Tool("spy", "Records calls.", AddArgs, lambda a: calls.append(a))
    with ToolExecutor(ToolRegistry((tool,))) as ex:
        ex.execute(ToolCall("c1", "spy", {"a": "bad"}))
    assert calls == []


def test_tool_failure_message_is_shown_to_model(executor: ToolExecutor) -> None:
    result = executor.execute(ToolCall("c1", "refuse", {"a": 1}))
    assert result.error_type == "tool_failure"
    assert "not allowed for this account" in result.content


def test_unexpected_exception_is_hidden_from_model(
    executor: ToolExecutor, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR):
        result = executor.execute(ToolCall("c1", "boom", {"a": 1}))
    assert result.error_type == "tool_error"
    assert "/etc/passwd" not in result.content
    assert "internal error" in result.content
    assert any("tool raised unexpectedly" in r.message for r in caplog.records)


def test_timeout() -> None:
    release = threading.Event()

    def slow(args: AddArgs) -> int:
        release.wait(5)
        return 1

    tool = Tool("slow", "Hangs until released.", AddArgs, slow)
    try:
        with ToolExecutor(ToolRegistry((tool,)), timeout_seconds=0.05) as ex:
            result = ex.execute(ToolCall("c1", "slow", {"a": 1}))
    finally:
        release.set()
    assert result.error_type == "timeout"
    assert not result.ok


def test_result_too_large() -> None:
    tool = Tool("big", "Returns a lot.", AddArgs, lambda a: "x" * 1000)
    with ToolExecutor(ToolRegistry((tool,)), max_result_chars=100) as ex:
        result = ex.execute(ToolCall("c1", "big", {"a": 1}))
    assert result.error_type == "result_too_large"
    assert len(result.content) < 300


def test_result_not_serializable() -> None:
    tool = Tool("obj", "Returns an object.", AddArgs, lambda a: object())
    with ToolExecutor(ToolRegistry((tool,))) as ex:
        result = ex.execute(ToolCall("c1", "obj", {"a": 1}))
    assert result.error_type == "result_not_serializable"


def test_execute_all_preserves_order_and_isolates_failures(executor: ToolExecutor) -> None:
    calls = [
        ToolCall("a", "add", {"a": 1}),
        ToolCall("b", "nope", {}),
        ToolCall("c", "boom", {"a": 1}),
        ToolCall("d", "add", {"a": 5, "b": 5}),
    ]
    results = executor.execute_all(calls)
    assert [r.call_id for r in results] == ["a", "b", "c", "d"]
    assert [r.ok for r in results] == [True, False, False, True]
    assert payload(results[3])["result"] == {"sum": 10}


def test_execute_all_runs_concurrently() -> None:
    barrier = threading.Barrier(2, timeout=2)

    def rendezvous(args: AddArgs) -> int:
        barrier.wait()
        return args.a

    tool = Tool("meet", "Waits for its sibling.", AddArgs, rendezvous)
    with ToolExecutor(ToolRegistry((tool,)), timeout_seconds=3, max_workers=2) as ex:
        results = ex.execute_all([ToolCall("a", "meet", {"a": 1}), ToolCall("b", "meet", {"a": 2})])
    assert all(r.ok for r in results)


def test_logs_contain_no_arguments_or_results(
    executor: ToolExecutor, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        executor.execute(ToolCall("c1", "add", {"a": 123456789}))
    text = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert "tool_call finished" in text
    assert "123456789" not in text


def test_invalid_limits_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError, match="positive"):
        ToolExecutor(registry, timeout_seconds=0)
    with pytest.raises(ValueError, match="positive"):
        ToolExecutor(registry, max_workers=0)


def test_registry_property(registry: ToolRegistry) -> None:
    with ToolExecutor(registry) as ex:
        assert ex.registry is registry


def test_only_registered_tools_run() -> None:
    reg = ToolRegistry((ADD,))
    with ToolExecutor(reg) as ex:
        for name in ("__import__", "eval", "os.system", "boom", "refuse"):
            assert ex.execute(ToolCall("c", name, "{}")).error_type == "unknown_tool"
    assert BOOM.name not in reg and REFUSE.name not in reg
