"""Tests for /v1/chat/stream and streaming.py (SSE format, failures, real SDK streaming)."""

import json
from collections.abc import Iterator

import pytest
from ai_service.streaming import (
    AnthropicStreamer,
    ChunkedStreamer,
    OpenAIStreamer,
    format_sse,
)
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.base_client import (
    ChatMessage,
    EmptyResponseError,
    RateLimitError,
    TransientError,
)
from pydantic import SecretStr
from svc_helpers import (
    HEADERS,
    RaisingClient,
    ScriptedStreamer,
    make_settings,
    openai_client_on,
    parse_sse,
)

URL = "/v1/chat/stream"
BODY = {"messages": [{"role": "user", "content": "hi"}]}
USER = [ChatMessage("user", "hi")]


def stream(client, body=BODY):  # type: ignore[no-untyped-def]
    response = client.post(URL, headers=HEADERS, json=body)
    return response, (parse_sse(response.text) if response.status_code == 200 else None)


def test_format_sse_is_one_json_line() -> None:
    text = format_sse("delta", {"text": "line1\nline2 é"})
    assert text == 'event: delta\ndata: {"text": "line1\\nline2 é"}\n\n'
    assert text.count("\n") == 3  # the JSON's own newline is escaped


def test_stream_event_sequence_and_headers(make_client) -> None:  # type: ignore[no-untyped-def]
    response, events = stream(make_client())
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert events is not None
    names = [e for e, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert set(names[1:-1]) == {"delta"}
    assert (
        "".join(d["text"] for e, d in events if e == "delta") == "[offline demo model] You said: hi"
    )
    meta = events[0][1]
    assert meta["request_id"] == response.headers["X-Request-ID"]
    assert meta["provider"] == "offline"


def test_stream_validation_and_budget_errors_are_normal_http_errors(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client(make_settings(service_context_window=256, service_max_output_tokens=100))
    assert client.post(URL, headers=HEADERS, json={"messages": []}).status_code == 422
    assert client.post(URL, json=BODY).status_code == 401
    assert (
        client.post(
            URL, headers=HEADERS, json={"messages": [{"role": "user", "content": "x" * 4_000}]}
        ).status_code
        == 413
    )
    too_many = {**BODY, "max_tokens": 5_000}
    assert client.post(URL, headers=HEADERS, json=too_many).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"), [(RateLimitError("slow", 1), 429), (TransientError("down"), 503)]
)
def test_failure_before_the_first_piece_keeps_a_real_status(make_client, error, status) -> None:  # type: ignore[no-untyped-def]
    client = make_client(streamer=ScriptedStreamer([], then=error))
    response = client.post(URL, headers=HEADERS, json=BODY)
    assert response.status_code == status
    assert response.json()["error"]["request_id"]


def test_empty_stream_is_502(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client(streamer=ScriptedStreamer([])).post(URL, headers=HEADERS, json=BODY)
    assert response.status_code == 502


def test_failure_mid_stream_becomes_an_error_event(make_client) -> None:  # type: ignore[no-untyped-def]
    streamer = ScriptedStreamer(["one ", "two "], then=TransientError("secret provider detail"))
    response, events = stream(make_client(streamer=streamer))
    assert response.status_code == 200
    assert events is not None
    assert [e for e, _ in events] == ["meta", "delta", "delta", "error"]
    assert events[-1][1]["code"] == "upstream_unavailable"
    assert "secret provider detail" not in response.text
    assert streamer.closed


def test_crash_mid_stream_becomes_a_generic_error_event(make_client) -> None:  # type: ignore[no-untyped-def]
    streamer = ScriptedStreamer(["x"], then=RuntimeError("internal secret"))
    response, events = stream(make_client(streamer=streamer))
    assert events is not None
    assert events[-1] == ("error", {"code": "internal_error", "message": "Internal server error."})
    assert "internal secret" not in response.text


def test_chunked_streamer_splits_words_and_exposes_identity() -> None:
    from ai_service.offline import OfflineChatClient

    streamer = ChunkedStreamer(OfflineChatClient())
    pieces = list(streamer.stream(USER, system="s", max_tokens=10))
    assert "".join(pieces) == "[offline demo model] You said: hi"
    assert len(pieces) > 3
    assert (streamer.provider, streamer.model) == ("offline", "echo-v1")


def test_chunked_streamer_propagates_client_errors() -> None:
    streamer = ChunkedStreamer(RaisingClient(TransientError("down")))
    with pytest.raises(TransientError):
        list(streamer.stream(USER, system="s", max_tokens=10))


def _openai_sse(*texts: str | None) -> str:
    def chunk(text: str | None) -> str:
        delta = {"role": "assistant"} if text is None else {"content": text}
        payload = {
            "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }  # fmt: skip
        return f"data: {json.dumps(payload)}\n\n"

    return "".join(chunk(t) for t in texts) + "data: [DONE]\n\n"


def test_openai_streamer_yields_text_deltas() -> None:
    client = openai_client_on(_openai_sse(None, "Hel", "lo"))
    streamer = OpenAIStreamer(client)
    assert list(streamer.stream(USER, system="sys", max_tokens=20)) == ["Hel", "lo"]
    assert (streamer.provider, streamer.model) == ("openai", "chat-model")


def test_openai_streamer_with_no_text_is_an_empty_response() -> None:
    streamer = OpenAIStreamer(openai_client_on(_openai_sse(None)))
    with pytest.raises(EmptyResponseError):
        list(streamer.stream(USER, system="sys", max_tokens=20))


def test_openai_streamer_maps_http_errors_to_the_taxonomy() -> None:
    body = json.dumps({"error": {"message": "slow down", "type": "x"}})
    streamer = OpenAIStreamer(openai_client_on(body, status=429))
    with pytest.raises(RateLimitError):
        list(streamer.stream(USER, system="sys", max_tokens=20))


def _anthropic_sse(*texts: str) -> str:
    def event(name: str, data: dict[str, object]) -> str:
        return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"

    parts = [
        event("message_start", {"message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        event("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
    ]  # fmt: skip
    for text in texts:
        parts.append(event("content_block_delta", {
            "index": 0, "delta": {"type": "text_delta", "text": text}}))  # fmt: skip
    parts += [
        event("content_block_stop", {"index": 0}),
        event("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                "usage": {"output_tokens": 2}}),
        event("message_stop", {}),
    ]  # fmt: skip
    return "".join(parts)


def _anthropic_client(body: str, status: int = 200) -> AnthropicClient:
    import httpx2

    def handler(request: httpx2.Request) -> httpx2.Response:
        kind = "text/event-stream" if status == 200 else "application/json"
        return httpx2.Response(status, content=body.encode(), headers={"content-type": kind})

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return AnthropicClient(SecretStr("test-key-not-real"), "claude-model", http_client=http)


def test_anthropic_streamer_yields_text_deltas() -> None:
    streamer = AnthropicStreamer(_anthropic_client(_anthropic_sse("Hi ", "there")))
    assert list(streamer.stream(USER, system="sys", max_tokens=20)) == ["Hi ", "there"]
    assert (streamer.provider, streamer.model) == ("anthropic", "claude-model")


def test_anthropic_streamer_with_no_text_is_an_empty_response() -> None:
    streamer = AnthropicStreamer(_anthropic_client(_anthropic_sse()))
    with pytest.raises(EmptyResponseError):
        list(streamer.stream(USER, system="sys", max_tokens=20))


def test_anthropic_streamer_maps_http_errors_to_the_taxonomy() -> None:
    body = json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    streamer = AnthropicStreamer(_anthropic_client(body, status=529))
    with pytest.raises(TransientError):
        list(streamer.stream(USER, system="sys", max_tokens=20))


def test_route_streams_from_a_real_sdk_streamer(make_client) -> None:  # type: ignore[no-untyped-def]
    streamer = OpenAIStreamer(openai_client_on(_openai_sse(None, "Hello ", "world")))
    response, events = stream(make_client(streamer=streamer))
    assert events is not None
    assert "".join(d["text"] for e, d in events if e == "delta") == "Hello world"
    assert events[0][1]["provider"] == "openai"


def _unused(it: Iterator[str]) -> None:  # pragma: no cover - keeps the import used
    del it
