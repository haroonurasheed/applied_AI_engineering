"""Tests for the bounded agent scratchpad."""

import json

import pytest
from agents.memory import READ_TOOL, WRITE_TOOL, AgentMemory
from function_calling.tool_executor import ToolCall, ToolExecutor
from function_calling.tool_registry import ToolRegistry
from function_calling.tool_schema import ToolFailureError


def test_write_read_overwrite_snapshot() -> None:
    memory = AgentMemory()
    memory.write("a", "1")
    memory.write("a", "2")
    assert memory.read("a") == "2"
    assert memory.snapshot() == {"a": "2"}


def test_snapshot_is_a_copy() -> None:
    memory = AgentMemory()
    memory.write("a", "1")
    memory.snapshot()["a"] = "tampered"
    assert memory.read("a") == "1"


def test_missing_key() -> None:
    with pytest.raises(ToolFailureError):
        AgentMemory().read("nope")


def test_value_too_long() -> None:
    with pytest.raises(ToolFailureError, match="too long"):
        AgentMemory(max_value_chars=5).write("k", "123456")


def test_capacity_limit_allows_overwrite_but_not_new_keys() -> None:
    memory = AgentMemory(max_entries=2)
    memory.write("a", "1")
    memory.write("b", "2")
    memory.write("a", "3")
    with pytest.raises(ToolFailureError, match="full"):
        memory.write("c", "4")


def test_invalid_limits() -> None:
    with pytest.raises(ValueError, match="positive"):
        AgentMemory(max_entries=0)


def run(memory: AgentMemory, name: str, args: dict[str, object]) -> dict[str, object]:
    with ToolExecutor(ToolRegistry(memory.tools())) as executor:
        result = executor.execute(ToolCall("c", name, args))
    decoded: dict[str, object] = json.loads(result.content)
    return decoded


def test_tools_roundtrip() -> None:
    memory = AgentMemory()
    assert run(memory, WRITE_TOOL, {"key": "city", "value": "Paris"})["ok"] is True
    assert run(memory, READ_TOOL, {"key": "city"})["result"] == {"city": "Paris"}
    assert run(memory, READ_TOOL, {})["result"] == {"notes": {"city": "Paris"}}


@pytest.mark.parametrize("key", ["Bad Key", "1abc", "a" * 40, "../etc", ""])
def test_tool_rejects_bad_keys(key: str) -> None:
    memory = AgentMemory()
    assert run(memory, WRITE_TOOL, {"key": key, "value": "x"})["ok"] is False
    assert memory.snapshot() == {}


def test_tool_reports_limit_errors_to_the_model() -> None:
    memory = AgentMemory(max_entries=1)
    run(memory, WRITE_TOOL, {"key": "a", "value": "1"})
    response = run(memory, WRITE_TOOL, {"key": "b", "value": "2"})
    assert response["ok"] is False
    assert "full" in json.dumps(response)
