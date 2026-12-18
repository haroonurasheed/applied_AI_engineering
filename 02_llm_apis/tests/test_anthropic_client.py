"""Tests for anthropic_client.py: the real Anthropic SDK against a mocked HTTP layer."""

import json

import httpx2
import pytest
from llm_apis import base_client as bc
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.config import ProviderConfig
from pydantic import SecretStr

USER = bc.ChatMessage("user", "What is 2+2?")


def ok(body):
    return lambda request: httpx2.Response(200, json=body)


def failing(status, headers=None):
    body = {"type": "error", "error": {"type": "api_error", "message": "problem"}}
    return lambda request: httpx2.Response(status, json=body, headers=headers)


def test_success_maps_text_usage_and_metadata(make_anthropic, anthropic_body):
    client = make_anthropic(ok(anthropic_body("four", input_tokens=21, output_tokens=2)))
    response = client.complete([USER], system="Be brief.")
    assert response.text == "four"
    assert response.provider == "anthropic"
    assert response.model == "returned-model"
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (21, 2)
    assert response.finish_reason == "end_turn"
    assert response.request_id == "msg_test"
    assert not response.truncated


def test_request_shape_system_is_top_level_and_max_tokens_is_sent(make_anthropic, anthropic_body):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["headers"] = request.headers
        seen["path"] = request.url.path
        return httpx2.Response(200, json=anthropic_body())

    make_anthropic(handler, model="configured-model").complete(
        [USER, bc.ChatMessage("assistant", "4"), bc.ChatMessage("user", "again?")],
        system="Be brief.",
        max_tokens=55,
    )
    body = seen["body"]
    assert seen["path"].endswith("/messages")
    assert body["model"] == "configured-model"
    assert body["system"] == "Be brief."  # NOT inside messages (unlike OpenAI)
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["max_tokens"] == 55
    assert "temperature" not in body
    assert (
        "test-key-not-real" in seen["headers"]["authorization"]
    )  # SDK 2.x sends a bearer-style header


def test_system_is_omitted_when_not_given(make_anthropic, anthropic_body):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=anthropic_body())

    make_anthropic(handler).complete([USER])
    assert "system" not in seen["body"]


def test_temperature_is_rejected_without_a_network_call(make_anthropic):
    def handler(request):
        raise AssertionError("no request should be sent")

    with pytest.raises(bc.InvalidRequestError, match="temperature"):
        make_anthropic(handler).complete([USER], temperature=0.3)


def test_text_blocks_are_concatenated_and_other_blocks_ignored(make_anthropic, anthropic_body):
    blocks = [
        {"type": "text", "text": "Hello "},
        {"type": "tool_use", "id": "toolu_1", "name": "x", "input": {}},
        {"type": "text", "text": "world"},
    ]
    client = make_anthropic(ok(anthropic_body(content=blocks)))
    assert client.complete([USER]).text == "Hello world"


def test_missing_usage_is_none_not_zero(make_anthropic, anthropic_body):
    client = make_anthropic(ok(anthropic_body(input_tokens=None, output_tokens=None)))
    assert client.complete([USER]).usage is None


def test_truncation_is_visible(make_anthropic, anthropic_body):
    client = make_anthropic(ok(anthropic_body("cut", stop_reason="max_tokens")))
    assert client.complete([USER]).truncated


def test_no_text_blocks_is_an_error_mentioning_stop_reason(make_anthropic, anthropic_body):
    client = make_anthropic(ok(anthropic_body(content=[], stop_reason="refusal")))
    with pytest.raises(bc.EmptyResponseError, match="refusal"):
        client.complete([USER])


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, bc.AuthenticationError),
        (403, bc.AuthenticationError),
        (400, bc.InvalidRequestError),
        (404, bc.InvalidRequestError),
        (429, bc.RateLimitError),
        (500, bc.TransientError),
        (529, bc.TransientError),  # Anthropic "overloaded"
    ],
)
def test_http_errors_are_mapped(make_anthropic, status, expected):
    with pytest.raises(expected) as info:
        make_anthropic(failing(status)).complete([USER])
    assert info.value.__cause__ is not None


def test_rate_limit_carries_retry_after(make_anthropic):
    with pytest.raises(bc.RateLimitError) as info:
        make_anthropic(failing(429, headers={"retry-after": "4"})).complete([USER])
    assert info.value.retry_after == 4.0


def test_timeout_and_connection_errors_are_transient(make_anthropic):
    def timeout(request):
        raise httpx2.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(bc.TransientError, match="timed out"):
        make_anthropic(timeout).complete([USER])
    with pytest.raises(bc.TransientError, match="connection"):
        make_anthropic(refused).complete([USER])


def test_sdk_does_not_retry_on_its_own(make_anthropic):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx2.Response(
            529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
        )

    with pytest.raises(bc.TransientError):
        make_anthropic(handler).complete([USER])
    assert len(calls) == 1


def test_unclassified_sdk_errors_become_provider_error(make_anthropic, monkeypatch):
    import anthropic

    client = make_anthropic(lambda r: httpx2.Response(200, json={}))

    def explode(*args, **kwargs):
        raise anthropic.APIError("weird", request=httpx2.Request("POST", "http://x"), body=None)

    monkeypatch.setattr(client._sdk.messages, "create", explode)
    with pytest.raises(bc.ProviderError):
        client.complete([USER])


def test_timeout_is_configurable(make_anthropic, anthropic_body):
    assert make_anthropic(ok(anthropic_body()), timeout_seconds=3.0)._sdk.timeout == 3.0


def test_error_messages_never_contain_the_api_key(make_anthropic):
    with pytest.raises(bc.AuthenticationError) as info:
        make_anthropic(failing(401)).complete([USER])
    assert "test-key-not-real" not in str(info.value)


def test_from_config_and_blank_model():
    client = AnthropicClient.from_config(
        ProviderConfig("anthropic", SecretStr("k"), "cfg-model", 9.0)
    )
    assert (client.provider, client.model) == ("anthropic", "cfg-model")
    with pytest.raises(bc.ConfigurationError):
        AnthropicClient(SecretStr("k"), "")


def test_public_accessors_for_reuse_by_module_03(make_anthropic, anthropic_body):
    client = make_anthropic(ok(anthropic_body()), timeout_seconds=6.0)
    assert client.sdk is client._sdk
    assert client.timeout_seconds == 6.0


def test_translate_anthropic_error_covers_non_api_errors():
    import anthropic
    from llm_apis.anthropic_client import translate_anthropic_error

    assert isinstance(translate_anthropic_error(anthropic.AnthropicError("x"), 5), bc.ProviderError)
