"""Tests for the scripted fake LLM itself."""

import pytest
from agents.scripted_llm import ScriptedAdapter, call, say
from function_calling.tool_registry import ToolRegistry
from llm_apis.base_client import TransientError


def generate(adapter: ScriptedAdapter) -> object:
    return adapter.generate(
        adapter.start("hi"), system="sys", registry=ToolRegistry(), max_tokens=5
    )


def test_replays_in_order_and_records_requests() -> None:
    adapter = ScriptedAdapter(say("one"), call(("c", "t", {"a": 1})))
    assert generate(adapter).text == "one"  # type: ignore[attr-defined]
    turn = generate(adapter)
    assert turn.tool_calls[0].name == "t"  # type: ignore[attr-defined]
    assert adapter.remaining == 0
    assert adapter.systems == ["sys", "sys"]
    assert adapter.requests[0] == [{"role": "user", "content": "hi"}]


def test_exhaustion_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="exhausted"):
        generate(ScriptedAdapter())


def test_exceptions_in_the_script_are_raised() -> None:
    with pytest.raises(TransientError):
        generate(ScriptedAdapter(TransientError("boom")))
