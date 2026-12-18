"""Tests for the OpenAI adapter: Responses API and Chat Completions, real SDK + mock HTTP."""

import json
from collections.abc import Callable

import pytest
from fc_helpers import Script, chat_body, fn_call_item, message_item, responses_body
from function_calling.execution_loop import ToolLoop
from function_calling.openai_function_calling import OpenAIToolAdapter
from function_calling.tool_executor import ToolExecutor
from function_calling.tool_registry import ToolRegistry
from llm_apis.base_client import (
    AuthenticationError,
    EmptyResponseError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
    TransientError,
)
from llm_apis.openai_client import OpenAIClient
from llm_apis.retry_handler import RetryPolicy

MakeClient = Callable[..., OpenAIClient]


def run(adapter: OpenAIToolAdapter, registry: ToolRegistry, question: str = "q") -> object:
    with ToolExecutor(registry, timeout_seconds=2) as executor:
        return ToolLoop(adapter, executor, system="Be brief.").run(question)


# --- Responses API -------------------------------------------------------------------------------


def test_responses_two_parallel_calls_then_answer(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(
        responses_body(
            {"type": "reasoning", "id": "rs_1", "summary": []},
            fn_call_item("call_1", "add", '{"a": 1, "b": 2}'),
            fn_call_item("call_2", "add", '{"a": 10}'),
        ),
        responses_body(message_item("3 and 10")),
    )
    adapter = OpenAIToolAdapter(make_openai(script))
    result = run(adapter, registry)

    first, second = script.requests
    assert first["model"] == "test-model"
    assert first["instructions"] == "Be brief."
    assert first["input"] == [{"role": "user", "content": "q"}]
    assert first["tools"][0]["name"] == "add"
    assert first["tools"][0]["strict"] is False
    assert "function" not in first["tools"][0]
    assert first["max_output_tokens"] == 1024

    items = second["input"]
    assert items[0] == {"role": "user", "content": "q"}
    assert [i["type"] for i in items[1:]] == [
        "reasoning",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    outputs = items[-2:]
    assert [o["call_id"] for o in outputs] == ["call_1", "call_2"]
    assert json.loads(outputs[0]["output"]) == {"ok": True, "result": {"sum": 3}}
    assert json.loads(outputs[1]["output"]) == {"ok": True, "result": {"sum": 10}}
    assert result.text == "3 and 10"  # type: ignore[attr-defined]
    assert result.usage.input_tokens == 20  # type: ignore[attr-defined]


def test_responses_malformed_arguments_become_an_error_result(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(
        responses_body(fn_call_item("call_1", "add", '{"a": ')),
        responses_body(message_item("Sorry.")),
    )
    result = run(OpenAIToolAdapter(make_openai(script)), registry)
    output = json.loads(script.requests[1]["input"][-1]["output"])
    assert output["ok"] is False
    assert output["error"]["type"] == "invalid_arguments"
    assert result.text == "Sorry."  # type: ignore[attr-defined]


def test_responses_unknown_tool(make_openai: MakeClient, registry: ToolRegistry) -> None:
    script = Script(
        responses_body(fn_call_item("call_1", "format_disk", "{}")),
        responses_body(message_item("I cannot do that.")),
    )
    run(OpenAIToolAdapter(make_openai(script)), registry)
    output = json.loads(script.requests[1]["input"][-1]["output"])
    assert output["error"]["type"] == "unknown_tool"


def test_responses_truncated_reply_with_tool_call_is_not_executed(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(
        responses_body(
            fn_call_item("call_1", "add", '{"a": 1'),
            status="incomplete",
            incomplete_reason="max_output_tokens",
        )
    )
    from function_calling.execution_loop import TruncatedToolCallError

    with pytest.raises(TruncatedToolCallError):
        run(OpenAIToolAdapter(make_openai(script)), registry)
    assert len(script.requests) == 1


def test_responses_failed_status_is_a_provider_error(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    body = responses_body(status="failed")
    body["error"] = {"code": "server_error", "message": "boom"}
    with pytest.raises(ProviderError, match="server_error"):
        run(OpenAIToolAdapter(make_openai(Script(body))), registry)


def test_responses_empty_final_answer(make_openai: MakeClient, registry: ToolRegistry) -> None:
    with pytest.raises(EmptyResponseError):
        run(OpenAIToolAdapter(make_openai(Script(responses_body()))), registry)


def test_responses_omits_tools_and_instructions_when_absent(make_openai: MakeClient) -> None:
    script = Script(responses_body(message_item("hi")))
    adapter = OpenAIToolAdapter(make_openai(script))
    turn = adapter.generate(
        adapter.start("hi"), system=None, registry=ToolRegistry(), max_tokens=50
    )
    assert turn.text == "hi"
    assert "tools" not in script.requests[0]
    assert "instructions" not in script.requests[0]


# --- Chat Completions ---------------------------------------------------------------------------


def test_chat_parallel_calls_and_history_shape(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(
        chat_body(
            None,
            [("call_a", "add", '{"a": 1}'), ("call_b", "add", '{"a": 2, "b": 5}')],
            finish_reason="tool_calls",
        ),
        chat_body("1 and 7"),
    )
    adapter = OpenAIToolAdapter(make_openai(script), api="chat_completions")
    result = run(adapter, registry)

    first, second = script.requests
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    assert first["tools"][0]["function"]["name"] == "add"
    assert first["max_completion_tokens"] == 1024

    messages = second["messages"]
    assistant = messages[2]
    assert assistant["role"] == "assistant"
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_a", "call_b"]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    tool_messages = messages[3:]
    assert [m["role"] for m in tool_messages] == ["tool", "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_a", "call_b"]
    assert json.loads(tool_messages[1]["content"])["result"] == {"sum": 7}
    assert result.text == "1 and 7"  # type: ignore[attr-defined]


def test_chat_length_finish_with_tool_calls_is_truncated(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(chat_body(None, [("c", "add", '{"a":')], finish_reason="length"))
    from function_calling.execution_loop import TruncatedToolCallError

    with pytest.raises(TruncatedToolCallError):
        run(OpenAIToolAdapter(make_openai(script), api="chat_completions"), registry)


def test_chat_no_choices(make_openai: MakeClient, registry: ToolRegistry) -> None:
    body = chat_body("x")
    body["choices"] = []
    adapter = OpenAIToolAdapter(make_openai(Script(body)), api="chat_completions")
    with pytest.raises(EmptyResponseError):
        run(adapter, registry)


# --- errors and retries (both APIs) --------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, AuthenticationError), (400, InvalidRequestError), (429, RateLimitError)],
)
def test_http_errors_are_translated(
    make_openai: MakeClient, registry: ToolRegistry, status: int, expected: type[Exception]
) -> None:
    script = Script((status, {"error": {"message": "nope", "type": "x", "code": None}}))
    with pytest.raises(expected):
        run(OpenAIToolAdapter(make_openai(script)), registry)


def test_transient_errors_are_retried_then_succeed(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    err = {"error": {"message": "overloaded", "type": "server_error", "code": None}}
    script = Script((503, err), (503, err), responses_body(message_item("ok")))
    sleeps: list[float] = []
    adapter = OpenAIToolAdapter(
        make_openai(script), retry_policy=RetryPolicy(max_retries=3), sleep=sleeps.append
    )
    assert run(adapter, registry).text == "ok"  # type: ignore[attr-defined]
    assert len(script.requests) == 3
    assert len(sleeps) == 2


def test_retries_are_bounded(make_openai: MakeClient, registry: ToolRegistry) -> None:
    err = {"error": {"message": "overloaded", "type": "server_error", "code": None}}
    script = Script(*[(503, err)] * 5)
    adapter = OpenAIToolAdapter(
        make_openai(script), retry_policy=RetryPolicy(max_retries=2), sleep=lambda s: None
    )
    with pytest.raises(TransientError):
        run(adapter, registry)
    assert len(script.requests) == 3


def test_non_retryable_error_is_not_retried(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script((401, {"error": {"message": "bad key", "type": "x", "code": None}}))
    adapter = OpenAIToolAdapter(
        make_openai(script), retry_policy=RetryPolicy(max_retries=3), sleep=lambda s: None
    )
    with pytest.raises(AuthenticationError):
        run(adapter, registry)
    assert len(script.requests) == 1


def test_api_key_never_appears_in_request_bodies(
    make_openai: MakeClient, registry: ToolRegistry
) -> None:
    script = Script(responses_body(message_item("ok")))
    run(OpenAIToolAdapter(make_openai(script)), registry)
    assert "test-key-not-real" not in json.dumps(script.requests)
