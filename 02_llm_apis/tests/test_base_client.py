"""Tests for base_client.py (error taxonomy, request validation, logging)."""

import logging

import pytest
from llm_apis import base_client as bc
from llm_apis.token_usage import TokenUsage


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, bc.AuthenticationError),
        (403, bc.AuthenticationError),
        (429, bc.RateLimitError),
        (408, bc.TransientError),
        (409, bc.TransientError),
        (500, bc.TransientError),
        (503, bc.TransientError),
        (529, bc.TransientError),
        (400, bc.InvalidRequestError),
        (404, bc.InvalidRequestError),
        (422, bc.InvalidRequestError),
    ],
)
def test_error_from_status_taxonomy(status, expected):
    error = bc.error_from_status("prov", status, "boom")
    assert type(error) is expected
    assert isinstance(error, bc.LLMError)


def test_error_from_status_details():
    rate = bc.error_from_status("prov", 429, "slow down", retry_after=3.0)
    assert isinstance(rate, bc.RateLimitError)
    assert rate.retry_after == 3.0
    assert "model" in str(bc.error_from_status("prov", 404, "nope")).lower()
    assert len(str(bc.error_from_status("prov", 400, "x" * 5000))) < 400


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2", 2.0),
        ("0.5", 0.5),
        ("0", 0.0),
        (None, None),
        ("-1", None),
        ("Wed, 21 Oct 2026", None),
        ("", None),
    ],
)
def test_parse_retry_after(value, expected):
    assert bc.parse_retry_after(value) == expected


def test_chat_message_validation():
    assert bc.ChatMessage("user", "hi").content == "hi"
    with pytest.raises(ValueError, match="role"):
        bc.ChatMessage("system", "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="blank"):
        bc.ChatMessage("user", "   ")


def test_request_validation():
    user = bc.ChatMessage("user", "q")
    assistant = bc.ChatMessage("assistant", "a")
    assert bc.LLMRequest((user,)).max_tokens == 1024
    for kwargs in (
        {"messages": ()},
        {"messages": (assistant,)},
        {"messages": (user,), "max_tokens": 0},
        {"messages": (user,), "system": "  "},
        {"messages": (user,), "temperature": 2.5},
        {"messages": (user,), "temperature": -0.1},
    ):
        with pytest.raises(ValueError):
            bc.LLMRequest(**kwargs)  # type: ignore[arg-type]


def test_truncated_property():
    def response(reason):
        return bc.LLMResponse("p", "m", "t", None, 0.1, finish_reason=reason)

    assert response("length").truncated
    assert response("max_tokens").truncated
    assert not response("stop").truncated
    assert not response(None).truncated


def test_blank_model_is_a_configuration_error(fake_client):
    class Dummy(bc.LLMClient):
        def _send(self, request):
            raise AssertionError

    with pytest.raises(bc.ConfigurationError):
        Dummy("p", "  ")


def test_base_class_is_abstract():
    with pytest.raises(TypeError):
        bc.LLMClient("p", "m")  # type: ignore[abstract]


def test_complete_validates_before_calling_provider(fake_client):
    client = fake_client(["never used"])
    with pytest.raises(ValueError):
        client.complete([])
    assert client.requests == []


def test_complete_logs_metadata_not_content(fake_client, caplog):
    client = fake_client(["the secret answer"])
    with caplog.at_level(logging.INFO, logger="llm_apis.base_client"):
        response = client.complete([bc.ChatMessage("user", "private question")], system="sys")
    assert response.text == "the secret answer"
    record = next(r for r in caplog.records if r.getMessage() == "llm_call completed")
    assert record.provider == "fake"
    assert record.input_tokens == 10
    assert record.output_tokens == 5
    logged = " ".join(str(v) for v in vars(record).values())
    assert "private question" not in logged
    assert "the secret answer" not in logged


def test_complete_logs_unknown_usage_as_none(fake_client, caplog):
    reply = bc.LLMResponse("fake", "m", "t", usage=None, latency_s=0.1)
    with caplog.at_level(logging.INFO, logger="llm_apis.base_client"):
        fake_client([reply]).complete([bc.ChatMessage("user", "q")])
    record = next(r for r in caplog.records if r.getMessage() == "llm_call completed")
    assert record.input_tokens is None


def test_complete_logs_and_reraises_provider_errors(fake_client, caplog):
    client = fake_client([bc.TransientError("down")])
    with (
        caplog.at_level(logging.WARNING, logger="llm_apis.base_client"),
        pytest.raises(bc.TransientError),
    ):
        client.complete([bc.ChatMessage("user", "q")])
    record = next(r for r in caplog.records if r.getMessage() == "llm_call failed")
    assert record.error == "TransientError"


def test_usage_type_is_reexported_correctly():
    assert bc.LLMResponse("p", "m", "t", TokenUsage(1, 2), 0.0).usage == TokenUsage(1, 2)
