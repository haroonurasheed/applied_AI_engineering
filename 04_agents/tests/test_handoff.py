"""Tests for the handoff tool."""

import json

import pytest
from agents.handoff import HANDOFF_TOOL, make_handoff_tool
from function_calling.tool_executor import ToolCall, ToolExecutor
from function_calling.tool_registry import ToolRegistry

TARGETS = {"billing": "invoice questions", "orders": "order questions"}


def run(args: object) -> dict[str, object]:
    tool = make_handoff_tool(TARGETS)
    with ToolExecutor(ToolRegistry((tool,))) as executor:
        decoded: dict[str, object] = json.loads(
            executor.execute(ToolCall("c", HANDOFF_TOOL, args)).content  # type: ignore[arg-type]
        )
    return decoded


def test_valid_handoff_echoes_the_request() -> None:
    out = run({"target": "billing", "reason": "invoice", "summary": "total for CUST-1001"})
    assert out == {
        "ok": True,
        "result": {"target": "billing", "reason": "invoice", "summary": "total for CUST-1001"},
    }


def test_summary_is_optional() -> None:
    assert run({"target": "orders", "reason": "r"})["ok"] is True


def test_unknown_target_is_a_tool_failure_listing_valid_targets() -> None:
    out = run({"target": "admin", "reason": "r"})
    assert out["ok"] is False
    assert "billing" in json.dumps(out)


@pytest.mark.parametrize(
    "args",
    [
        {"target": "billing"},
        {"target": "Bill Ing", "reason": "r"},
        {"target": "billing", "reason": ""},
        {"target": "billing", "reason": "x" * 301},
        {"target": "billing", "reason": "r", "summary": "x" * 1001},
        {"target": "billing", "reason": "r", "extra": 1},
    ],
)
def test_invalid_arguments(args: dict[str, object]) -> None:
    assert run(args)["ok"] is False


def test_description_lists_targets() -> None:
    assert "invoice questions" in make_handoff_tool(TARGETS).description


def test_needs_a_target() -> None:
    with pytest.raises(ValueError, match="at least one"):
        make_handoff_tool({})
