"""Shared test helpers (loaded by ``conftest.py`` as the module ``fc_helpers``)."""

import json
from collections.abc import Callable
from typing import Any

import httpx2
from function_calling.tool_schema import Tool, ToolFailureError, ToolInput
from pydantic import Field

# --- small tools used across tests -----------------------------------------------------------


class AddArgs(ToolInput):
    """Arguments for the ``add`` test tool."""

    a: int
    b: int = Field(default=0, ge=0)


def _add(args: AddArgs) -> dict[str, int]:
    return {"sum": args.a + args.b}


def _boom(args: AddArgs) -> None:
    raise RuntimeError("secret internal detail /etc/passwd")


def _refuse(args: AddArgs) -> None:
    raise ToolFailureError("not allowed for this account")


ADD = Tool("add", "Add two integers.", AddArgs, _add)
BOOM = Tool("boom", "Always crashes.", AddArgs, _boom)
REFUSE = Tool("refuse", "Always refuses.", AddArgs, _refuse)


# --- provider mocks ----------------------------------------------------------------------------

Handler = Callable[[httpx2.Request], httpx2.Response]


class Script:
    """Replays JSON bodies (or ``(status, body)``) in order and records the request bodies."""

    def __init__(self, *replies: dict[str, Any] | tuple[int, dict[str, Any]]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        reply = self._replies.pop(0)
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        return httpx2.Response(status, json=body)


# --- response body builders ----------------------------------------------------------------------


def responses_body(
    *items: dict[str, Any],
    status: str = "completed",
    incomplete_reason: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI Responses API body from output items."""
    body: dict[str, Any] = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": "returned-model",
        "status": status,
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
    if incomplete_reason:
        body["incomplete_details"] = {"reason": incomplete_reason}
    return body


def fn_call_item(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    """A Responses ``function_call`` output item."""
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def message_item(text: str) -> dict[str, Any]:
    """A Responses assistant message output item."""
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def chat_body(
    text: str | None = None,
    tool_calls: list[tuple[str, str, str]] | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Build a Chat Completions body; ``tool_calls`` are ``(id, name, arguments)``."""
    message: dict[str, Any] = {"role": "assistant", "content": text, "refusal": None}
    if tool_calls:
        message["tool_calls"] = [
            {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
            for i, n, a in tool_calls
        ]
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "returned-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def anthropic_body(*blocks: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    """Build an Anthropic message body from content blocks."""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "returned-model",
        "content": list(blocks),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 9, "output_tokens": 4},
    }


def tool_use_block(block_id: str, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """An Anthropic ``tool_use`` content block."""
    return {"type": "tool_use", "id": block_id, "name": name, "input": tool_input}


def text_block(text: str) -> dict[str, Any]:
    """An Anthropic ``text`` content block."""
    return {"type": "text", "text": text}
