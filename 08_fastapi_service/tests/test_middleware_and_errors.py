"""Tests for middleware.py and errors.py: request ids, size limits, error format and mapping."""

import logging

import pytest
from ai_service.errors import describe_llm_error
from context_eng.budget import BudgetExceededError
from llm_apis.base_client import (
    AuthenticationError,
    ConfigurationError,
    EmptyResponseError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
    TransientError,
)
from svc_helpers import HEADERS, RaisingClient, make_settings

BODY = {"messages": [{"role": "user", "content": "hi"}]}


def test_request_id_is_generated_and_echoed(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client().get("/health")
    assert len(response.headers["X-Request-ID"]) == 32


def test_safe_request_id_is_reused_and_unsafe_one_replaced(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    assert (
        client.get("/health", headers={"X-Request-ID": "trace-1.A_b"}).headers["X-Request-ID"]
        == "trace-1.A_b"
    )
    for bad in ("x" * 65, "has space", "a;b", "log\\ninjection"):
        got = client.get("/health", headers={"X-Request-ID": bad}).headers["X-Request-ID"]
        assert got != bad
        assert len(got) == 32


def test_error_body_carries_the_request_id(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client().post("/v1/chat", headers={"X-Request-ID": "abc-123"})
    assert response.json()["error"]["request_id"] == "abc-123"


def test_declared_oversized_body_is_rejected_with_413(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client(make_settings(service_max_request_bytes=1_024))
    response = client.post("/v1/chat", headers=HEADERS, content=b"x" * 2_000)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    assert "X-Request-ID" in response.headers


def test_chunked_oversized_body_is_aborted_with_413(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client(make_settings(service_max_request_bytes=1_024))

    def chunks():  # type: ignore[no-untyped-def]
        for _ in range(10):
            yield b"x" * 500

    response = client.post(
        "/v1/chat", headers={**HEADERS, "Content-Type": "application/json"}, content=chunks()
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_body_at_the_limit_is_accepted(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client(make_settings(service_max_request_bytes=1_024))
    assert client.post("/v1/chat", headers=HEADERS, json=BODY).status_code == 200


def test_access_log_has_no_body_or_query(make_client, caplog) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    with caplog.at_level(logging.INFO, logger="ai_service.middleware"):
        client.post(
            "/v1/chat?secret=qqq",
            headers=HEADERS,
            json={"messages": [{"role": "user", "content": "private text"}]},
        )
    record = next(r for r in caplog.records if r.getMessage() == "request")
    assert (record.method, record.path, record.status) == ("POST", "/v1/chat", 200)  # type: ignore[attr-defined]
    assert "private text" not in caplog.text
    assert "qqq" not in caplog.text


def test_validation_errors_use_the_standard_format_without_echoing_input(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client().post(
        "/v1/chat",
        headers=HEADERS,
        json={"messages": [{"role": "user", "content": "x"}], "evil": "SECRETVALUE"},
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["location"].endswith("evil")
    assert "SECRETVALUE" not in response.text


def test_unknown_route_and_wrong_method_use_the_standard_format(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    missing = client.get("/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    wrong = client.get("/v1/chat", headers=HEADERS)
    assert wrong.status_code == 405
    assert wrong.json()["error"]["code"] == "method_not_allowed"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (
            TransientError("timeout after 30s to https://secret.example"),
            503,
            "upstream_unavailable",
        ),
        (ConfigurationError("OPENAI_API_KEY missing"), 503, "service_misconfigured"),
        (AuthenticationError("bad key sk-123"), 503, "service_misconfigured"),
        (InvalidRequestError("bad model"), 502, "bad_upstream_response"),
        (EmptyResponseError("no text"), 502, "bad_upstream_response"),
        (ProviderError("boom"), 502, "bad_upstream_response"),
        (BudgetExceededError("too big"), 413, "context_too_large"),
    ],
)
def test_library_errors_map_to_statuses_without_leaking(make_client, error, status, code) -> None:  # type: ignore[no-untyped-def]
    client = make_client(chat_client=RaisingClient(error))
    response = client.post("/v1/chat", headers=HEADERS, json=BODY)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert str(error) not in response.text


def test_rate_limit_maps_to_429_with_retry_after(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client(chat_client=RaisingClient(RateLimitError("slow", retry_after=2.2)))
    response = client.post("/v1/chat", headers=HEADERS, json=BODY)
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "3"
    assert response.json()["error"]["code"] == "upstream_rate_limited"


def test_rate_limit_without_hint_has_no_retry_after() -> None:
    info = describe_llm_error(RateLimitError("slow"))
    assert info.status == 429
    assert "Retry-After" not in info.headers
    assert describe_llm_error(RateLimitError("slow", retry_after=0.0)).headers["Retry-After"] == "1"


def test_unexpected_exceptions_become_generic_500s(make_client, caplog) -> None:  # type: ignore[no-untyped-def]
    client = make_client(chat_client=RaisingClient(RuntimeError("db password is hunter2")))
    with caplog.at_level(logging.ERROR):
        response = client.post("/v1/chat", headers=HEADERS, json=BODY)
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": "Internal server error.",
        "request_id": response.headers["X-Request-ID"],
    }
    assert "hunter2" not in response.text
    assert "unhandled error" in caplog.text
