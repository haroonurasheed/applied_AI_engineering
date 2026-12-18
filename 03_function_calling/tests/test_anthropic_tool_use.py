"""Tests for the Anthropic adapter: tool_use / tool_result blocks, real SDK + mock HTTP."""

import json
from collections.abc import Callable

import pytest
from fc_helpers import Script, anthropic_body, text_block, tool_use_block
from function_calling.anthropic_tool_use import AnthropicToolAdapter
from function_calling.execution_loop import ToolLoop, TruncatedToolCallError
from function_calling.tool_executor import ToolExecutor
from function_calling.tool_registry import ToolRegistry
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.base_client import (
    AuthenticationError,
    EmptyResponseError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
    TransientError,
)
from llm_apis.retry_handler import RetryPolicy

MakeClient = Callable[..., AnthropicClient]


def run(adapter: AnthropicToolAdapter, registry: ToolRegistry) -> object:
    with ToolExecutor(registry, timeout_seconds=2) as executor:
        return ToolLoop(adapter, executor, system="Be brief.").run("q")


def test_two_tool_use_blocks_answered_in_one_user_message(
    make_anthropic: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(
        anthropic_body(
            text_block("Let me add those."),
            tool_use_block("toolu_1", "add", {"a": 1, "b": 2}),
            tool_use_block("toolu_2", "add", {"a": 10}),
            stop_reason="tool_use",
        ),
        anthropic_body(text_block("3 and 10")),
    )
    result = run(AnthropicToolAdapter(make_anthropic(script)), registry)

    first, second = script.requests
    assert first["system"] == "Be brief."
    assert first["tools"][0]["input_schema"]["type"] == "object"
    assert "tool_choice" not in first
    assert "temperature" not in first
    assert first["max_tokens"] == 1024

    messages = second["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assistant_blocks = messages[1]["content"]
    assert [b["type"] for b in assistant_blocks] == ["text", "tool_use", "tool_use"]
    assert assistant_blocks[1]["input"] == {"a": 1, "b": 2}
    result_blocks = messages[2]["content"]
    assert [b["type"] for b in result_blocks] == ["tool_result", "tool_result"]
    assert [b["tool_use_id"] for b in result_blocks] == ["toolu_1", "toolu_2"]
    assert json.loads(result_blocks[0]["content"])["result"] == {"sum": 3}
    assert "is_error" not in result_blocks[0]
    assert result.text == "3 and 10"  # type: ignore[attr-defined]
    assert result.usage.output_tokens == 8  # type: ignore[attr-defined]


def test_failures_set_is_error(make_anthropic: MakeClient, registry: ToolRegistry) -> None:
    script = Script(
        anthropic_body(
            tool_use_block("t1", "add", {"a": 1}),
            tool_use_block("t2", "boom", {"a": 1}),
            tool_use_block("t3", "ghost", {}),
            tool_use_block("t4", "add", {"a": "x"}),
            stop_reason="tool_use",
        ),
        anthropic_body(text_block("Some failed.")),
    )
    run(AnthropicToolAdapter(make_anthropic(script)), registry)
    blocks = script.requests[1]["messages"][2]["content"]
    assert [b.get("is_error", False) for b in blocks] == [False, True, True, True]
    types = [json.loads(b["content"]).get("error", {}).get("type") for b in blocks]
    assert types == [None, "tool_error", "unknown_tool", "invalid_arguments"]


def test_max_tokens_with_tool_use_is_not_executed(
    make_anthropic: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(anthropic_body(tool_use_block("t1", "add", {"a": 1}), stop_reason="max_tokens"))
    with pytest.raises(TruncatedToolCallError):
        run(AnthropicToolAdapter(make_anthropic(script)), registry)


def test_pause_turn_is_unsupported(make_anthropic: MakeClient, registry: ToolRegistry) -> None:
    script = Script(anthropic_body(text_block("..."), stop_reason="pause_turn"))
    with pytest.raises(ProviderError, match="pause_turn"):
        run(AnthropicToolAdapter(make_anthropic(script)), registry)


def test_refusal_without_text(make_anthropic: MakeClient, registry: ToolRegistry) -> None:
    script = Script(anthropic_body(stop_reason="refusal"))
    with pytest.raises(EmptyResponseError, match="refusal"):
        run(AnthropicToolAdapter(make_anthropic(script)), registry)


def test_omits_system_and_tools_when_absent(make_anthropic: MakeClient) -> None:
    script = Script(anthropic_body(text_block("hi")))
    adapter = AnthropicToolAdapter(make_anthropic(script))
    turn = adapter.generate(
        adapter.start("hi"), system=None, registry=ToolRegistry(), max_tokens=20
    )
    assert turn.text == "hi"
    assert "system" not in script.requests[0]
    assert "tools" not in script.requests[0]


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, AuthenticationError), (400, InvalidRequestError), (429, RateLimitError)],
)
def test_http_errors_are_translated(
    make_anthropic: MakeClient, registry: ToolRegistry, status: int, expected: type[Exception]
) -> None:
    body = {"type": "error", "error": {"type": "api_error", "message": "nope"}}
    with pytest.raises(expected):
        run(AnthropicToolAdapter(make_anthropic(Script((status, body)))), registry)


def test_transient_errors_are_retried(make_anthropic: MakeClient, registry: ToolRegistry) -> None:
    err = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    script = Script((529, err), anthropic_body(text_block("ok")))
    sleeps: list[float] = []
    adapter = AnthropicToolAdapter(
        make_anthropic(script), retry_policy=RetryPolicy(max_retries=2), sleep=sleeps.append
    )
    assert run(adapter, registry).text == "ok"  # type: ignore[attr-defined]
    assert len(script.requests) == 2
    assert len(sleeps) == 1


def test_retries_are_bounded(make_anthropic: MakeClient, registry: ToolRegistry) -> None:
    err = {"type": "error", "error": {"type": "api_error", "message": "boom"}}
    script = Script(*[(500, err)] * 4)
    adapter = AnthropicToolAdapter(
        make_anthropic(script), retry_policy=RetryPolicy(max_retries=1), sleep=lambda s: None
    )
    with pytest.raises(TransientError):
        run(adapter, registry)
    assert len(script.requests) == 2


def test_api_key_never_appears_in_request_bodies(
    make_anthropic: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(anthropic_body(text_block("ok")))
    run(AnthropicToolAdapter(make_anthropic(script)), registry)
    assert "test-key-not-real" not in json.dumps(script.requests)
