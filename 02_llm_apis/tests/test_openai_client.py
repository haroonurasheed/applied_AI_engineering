"""Tests for openai_client.py: the real OpenAI SDK against a mocked HTTP layer."""

import json

import httpx2
import pytest
from llm_apis import base_client as bc
from llm_apis.config import ProviderConfig
from llm_apis.openai_client import OpenAIClient
from pydantic import SecretStr

USER = bc.ChatMessage("user", "What is 2+2?")


def ok(body):
    return lambda request: httpx2.Response(200, json=body)


def failing(status, body=None, headers=None):
    return lambda request: httpx2.Response(
        status, json=body or {"error": {"message": "problem", "type": "x"}}, headers=headers
    )


def test_success_maps_text_usage_and_metadata(make_openai, openai_body):
    client = make_openai(ok(openai_body("four", prompt_tokens=12, completion_tokens=3)))
    response = client.complete([USER], system="Be brief.")
    assert response.text == "four"
    assert response.provider == "openai"
    assert response.model == "returned-model"  # what the provider reported, not what we asked
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 3)
    assert response.finish_reason == "stop"
    assert response.request_id == "chatcmpl-test"
    assert response.latency_s >= 0
    assert not response.truncated


def test_request_shape_system_first_and_modern_token_parameter(make_openai, openai_body):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["headers"] = request.headers
        seen["path"] = request.url.path
        return httpx2.Response(200, json=openai_body())

    make_openai(handler, model="configured-model").complete(
        [USER, bc.ChatMessage("assistant", "4"), bc.ChatMessage("user", "and 3+3?")],
        system="Be brief.",
        max_tokens=77,
    )
    body = seen["body"]
    assert seen["path"].endswith("/chat/completions")
    assert body["model"] == "configured-model"
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert body["max_completion_tokens"] == 77
    assert "max_tokens" not in body
    assert "temperature" not in body  # only sent when explicitly requested
    assert seen["headers"]["authorization"] == "Bearer test-key-not-real"


def test_no_system_message_when_not_given_and_temperature_when_set(make_openai, openai_body):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=openai_body())

    make_openai(handler).complete([USER], temperature=0.2)
    assert seen["body"]["messages"] == [{"role": "user", "content": "What is 2+2?"}]
    assert seen["body"]["temperature"] == 0.2


def test_missing_usage_is_none_not_zero(make_openai, openai_body):
    client = make_openai(ok(openai_body(prompt_tokens=None, completion_tokens=None)))
    assert client.complete([USER]).usage is None


def test_truncation_is_visible(make_openai, openai_body):
    client = make_openai(ok(openai_body("cut off", finish_reason="length")))
    assert client.complete([USER]).truncated


@pytest.mark.parametrize("text", [None, "", "   "])
def test_empty_content_is_an_error(make_openai, openai_body, text):
    client = make_openai(ok(openai_body(text)))
    with pytest.raises(bc.EmptyResponseError):
        client.complete([USER])


def test_refusal_is_reported_as_such(make_openai, openai_body):
    client = make_openai(ok(openai_body(None, refusal="I can't help with that")))
    with pytest.raises(bc.EmptyResponseError, match="refusal"):
        client.complete([USER])


def test_no_choices_is_an_error(make_openai, openai_body):
    with pytest.raises(bc.EmptyResponseError, match="no choices"):
        make_openai(ok(openai_body(choices=False))).complete([USER])


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, bc.AuthenticationError),
        (403, bc.AuthenticationError),
        (400, bc.InvalidRequestError),
        (404, bc.InvalidRequestError),
        (422, bc.InvalidRequestError),
        (429, bc.RateLimitError),
        (500, bc.TransientError),
        (503, bc.TransientError),
    ],
)
def test_http_errors_are_mapped(make_openai, status, expected):
    with pytest.raises(expected) as info:
        make_openai(failing(status)).complete([USER])
    assert not isinstance(info.value, bc.ProviderError)
    assert info.value.__cause__ is not None  # original SDK error is chained


def test_rate_limit_carries_retry_after(make_openai):
    client = make_openai(failing(429, headers={"retry-after": "2"}))
    with pytest.raises(bc.RateLimitError) as info:
        client.complete([USER])
    assert info.value.retry_after == 2.0


def test_timeout_and_connection_errors_are_transient(make_openai):
    def timeout(request):
        raise httpx2.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(bc.TransientError, match="timed out"):
        make_openai(timeout, timeout_seconds=5).complete([USER])
    with pytest.raises(bc.TransientError, match="connection"):
        make_openai(refused).complete([USER])


def test_sdk_does_not_retry_on_its_own(make_openai):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx2.Response(500, json={"error": {"message": "x"}})

    with pytest.raises(bc.TransientError):
        make_openai(handler).complete([USER])
    assert len(calls) == 1  # exactly one retry layer in the system: ours


def test_unclassified_sdk_errors_become_provider_error(make_openai, monkeypatch):
    import openai

    client = make_openai(lambda r: httpx2.Response(200, json={}))

    def explode(*args, **kwargs):
        raise openai.APIError("weird", request=httpx2.Request("POST", "http://x"), body=None)

    monkeypatch.setattr(client._sdk.chat.completions, "create", explode)
    with pytest.raises(bc.ProviderError):
        client.complete([USER])


def test_timeout_is_configurable(make_openai, openai_body):
    client = make_openai(ok(openai_body()), timeout_seconds=7.5)
    assert client._sdk.timeout == 7.5


def test_error_messages_never_contain_the_api_key(make_openai):
    with pytest.raises(bc.AuthenticationError) as info:
        make_openai(failing(401)).complete([USER])
    assert "test-key-not-real" not in str(info.value)
    assert "test-key-not-real" not in repr(info.value)


def test_from_config_and_blank_model():
    config = ProviderConfig("openai", SecretStr("k"), "cfg-model", 12.0)
    client = OpenAIClient.from_config(config)
    assert (client.provider, client.model) == ("openai", "cfg-model")
    with pytest.raises(bc.ConfigurationError):
        OpenAIClient(SecretStr("k"), " ")


def test_public_accessors_for_reuse_by_module_03(make_openai, openai_body):
    client = make_openai(ok(openai_body()), timeout_seconds=6.0)
    assert client.sdk is client._sdk
    assert client.timeout_seconds == 6.0


def test_translate_openai_error_covers_non_api_errors():
    import openai
    from llm_apis.openai_client import translate_openai_error

    assert isinstance(translate_openai_error(openai.OpenAIError("x"), 5), bc.ProviderError)
