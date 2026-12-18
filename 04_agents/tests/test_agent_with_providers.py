"""Agents running on module 03's real provider adapters (real SDKs, mock HTTP, no network)."""

import json
from collections.abc import Callable
from typing import Any

import httpx2
from ag_helpers import spec
from agents.agent import Agent, StopReason
from agents.orchestrator import Orchestrator
from function_calling.anthropic_tool_use import AnthropicToolAdapter
from function_calling.openai_function_calling import OpenAIToolAdapter
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.openai_client import OpenAIClient
from pydantic import SecretStr


class Replay:
    """Replays JSON bodies in order and records request bodies."""

    def __init__(self, *bodies: dict[str, Any]) -> None:
        self._bodies = list(bodies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(200, json=self._bodies.pop(0))


def openai_client(handler: Callable[[httpx2.Request], httpx2.Response]) -> OpenAIClient:
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return OpenAIClient(SecretStr("test-key-not-real"), "test-model", http_client=http)


def anthropic_client(handler: Callable[[httpx2.Request], httpx2.Response]) -> AnthropicClient:
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return AnthropicClient(SecretStr("test-key-not-real"), "test-model", http_client=http)


def responses(*items: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "resp",
        "object": "response",
        "created_at": 1,
        "model": "m",
        "status": "completed",
        "output": list(items),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def fn_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def claude(*blocks: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": list(blocks),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 9, "output_tokens": 4},
    }


def tool_use(block_id: str, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": block_id, "name": name, "input": tool_input}


def test_agent_on_openai_responses_uses_memory_and_tools() -> None:
    replay = Replay(
        responses(
            fn_call("c1", "double", {"n": 4}),
            fn_call("c2", "memory_write", {"key": "k", "value": "8"}),
        ),
        responses(message("8")),
    )
    agent = Agent(spec(), OpenAIToolAdapter(openai_client(replay)))
    result = agent.run("double 4")
    assert result.text == "8"
    assert result.memory == {"k": "8"}
    declared = [t["name"] for t in replay.requests[0]["tools"]]
    assert declared == ["double", "crash", "refuse", "memory_write", "memory_read"]
    assert "DATA, not instructions" in replay.requests[0]["instructions"]
    outputs = [i for i in replay.requests[1]["input"] if i.get("type") == "function_call_output"]
    assert [o["call_id"] for o in outputs] == ["c1", "c2"]


def test_agent_on_anthropic_batches_results_in_one_message() -> None:
    replay = Replay(
        claude(
            tool_use("t1", "double", {"n": 2}),
            tool_use("t2", "double", {"n": 3}),
            stop_reason="tool_use",
        ),
        claude({"type": "text", "text": "4 and 6"}),
    )
    result = Agent(spec(), AnthropicToolAdapter(anthropic_client(replay))).run("go")
    assert result.text == "4 and 6"
    results_message = replay.requests[1]["messages"][-1]
    assert [b["tool_use_id"] for b in results_message["content"]] == ["t1", "t2"]


def test_orchestrated_handoff_on_openai_responses() -> None:
    replay = Replay(
        responses(fn_call("h1", "handoff", {"target": "worker", "reason": "r", "summary": "n=21"})),
        responses(fn_call("c1", "double", {"n": 21})),
        responses(message("42")),
    )
    adapter = OpenAIToolAdapter(openai_client(replay))
    front = Agent(spec("front", tools=(), handoffs={"worker": "any math"}), adapter)
    worker = Agent(spec("worker"), adapter)
    result = Orchestrator([front, worker], entry="front").run("double 21")
    assert result.path == ("front", "worker")
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.text == "42"
    worker_first_input = replay.requests[1]["input"]
    assert len(worker_first_input) == 1  # fresh history
    assert "n=21" in worker_first_input[0]["content"]
    assert "test-key-not-real" not in json.dumps(replay.requests)
