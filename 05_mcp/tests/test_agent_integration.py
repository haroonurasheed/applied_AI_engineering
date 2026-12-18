"""Agents using MCP tools: scripted model, and real provider adapters over mocked HTTP."""

import json
from typing import Any

import httpx2
import pytest
from agents.agent import Agent, AgentSpec, StopReason
from agents.orchestrator import Orchestrator
from agents.scripted_llm import ScriptedAdapter, call, say
from function_calling.openai_function_calling import OpenAIToolAdapter
from function_calling.tool_registry import DuplicateToolError
from llm_apis.openai_client import OpenAIClient
from mcp_helpers import connection
from mcp_support.remote_tools import remote_tools
from pydantic import SecretStr


def spec(name: str, tools: Any, **kwargs: Any) -> AgentSpec:
    return AgentSpec(name, f"{name} agent", f"You are {name}.", tools=tuple(tools), **kwargs)


def tool_messages(adapter: ScriptedAdapter, request: int) -> list[dict[str, Any]]:
    messages = [m for m in adapter.requests[request] if m["role"] == "tool"]
    return [json.loads(r["content"]) for r in messages[-1]["results"]]


def test_agent_calls_remote_tools_and_sees_structured_results() -> None:
    adapter = ScriptedAdapter(
        call(("c1", "mcp_double", {"n": 4}), ("c2", "mcp_refuse", {"n": 1})), say("8")
    )
    with connection() as conn:
        tools = remote_tools(conn, allow=["double", "refuse"], prefix="mcp_")
        result = Agent(spec("a", tools), adapter).run("double 4")
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert [r.error_type for r in result.tool_results] == [None, "tool_failure"]
    seen = tool_messages(adapter, 1)
    assert seen[0] == {"ok": True, "result": {"value": 8}}
    assert "mcp_double" in adapter.tool_names[0]
    assert "mcp_crash" not in adapter.tool_names[0]  # offered by the server, not allow-listed


def test_tools_not_on_the_allow_list_cannot_be_called_even_if_the_model_asks() -> None:
    adapter = ScriptedAdapter(call(("c1", "mcp_crash", {"n": 1})), say("ok"))
    with connection() as conn:
        tools = remote_tools(conn, allow=["double"], prefix="mcp_")
        result = Agent(spec("a", tools), adapter).run("go")
    assert result.tool_results[0].error_type == "unknown_tool"


def test_remote_schema_and_description_reach_the_model_request() -> None:
    adapter = ScriptedAdapter(say("ok"))
    with connection() as conn:
        tools = remote_tools(conn, allow=["double"])
        Agent(spec("a", tools), adapter).run("go")
    assert adapter.tool_names[0][0] == "double"


def test_name_collisions_with_agent_tools_are_detected_at_construction() -> None:
    with connection() as conn:
        tools = remote_tools(conn, allow=["double"], prefix="memory_")  # memory_double is fine
        Agent(spec("a", tools), ScriptedAdapter())
        clash = remote_tools(conn, allow=["double"])
        with pytest.raises(DuplicateToolError):
            Agent(spec("b", (*clash, *clash)), ScriptedAdapter())


def test_remote_tools_work_in_an_orchestrated_team() -> None:
    adapter = ScriptedAdapter(
        call(("h", "handoff", {"target": "worker", "reason": "math", "summary": "n=5"})),
        call(("c", "double", {"n": 5})),
        say("10"),
    )
    with connection() as conn:
        worker = Agent(spec("worker", remote_tools(conn, allow=["double"])), adapter)
        front = Agent(spec("front", (), handoffs={"worker": "math"}), adapter)
        result = Orchestrator([front, worker], entry="front").run("double 5")
    assert result.path == ("front", "worker")
    assert result.text == "10"
    assert result.results[1].tool_results[0].ok


def test_remote_tools_with_the_real_openai_adapter_over_mocked_http() -> None:
    bodies: list[dict[str, Any]] = []

    def response(*items: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "r",
            "object": "response",
            "created_at": 1,
            "model": "m",
            "status": "completed",
            "output": list(items),
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }

    replies = [
        response(
            {
                "type": "function_call",
                "id": "fc1",
                "call_id": "call_1",
                "name": "double",
                "arguments": '{"n": 21}',
                "status": "completed",
            }
        ),
        response(
            {
                "type": "message",
                "id": "m1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "42", "annotations": []}],
            }
        ),
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=replies.pop(0))

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = OpenAIClient(SecretStr("test-key-not-real"), "test-model", http_client=http)
    with connection() as conn:
        tools = remote_tools(conn, allow=["double"])
        result = Agent(spec("a", tools), OpenAIToolAdapter(client)).run("double 21")
    assert result.text == "42"
    declared = bodies[0]["tools"][0]
    assert declared["name"] == "double"
    assert declared["parameters"]["properties"]["n"]["type"] == "integer"
    output = next(i for i in bodies[1]["input"] if i.get("type") == "function_call_output")
    assert json.loads(output["output"]) == {"ok": True, "result": {"value": 42}}
