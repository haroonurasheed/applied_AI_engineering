"""Tests for 07_http_requests.py, fully offline via httpx.MockTransport."""

import json

import httpx
import pytest


@pytest.fixture
def http(load_example):
    return load_example("07_http_requests.py")


def make_client(http, handler, **kwargs):
    return http.build_client(
        base_url="http://test.local", transport=httpx.MockTransport(handler), **kwargs
    )


def test_get_json_success_with_query_params(http):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"status": "ok"})

    with make_client(http, handler) as client:
        assert http.get_json(client, "/health", params={"verbose": 1}) == {"status": "ok"}
    assert seen["url"] == "http://test.local/health?verbose=1"


def test_post_json_sends_json_body_and_content_type(http):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["content-type"] == "application/json"
        return httpx.Response(200, json={"echo": json.loads(request.content)})

    with make_client(http, handler) as client:
        assert http.post_json(client, "/x", {"a": 1}) == {"echo": {"a": 1}}


def test_bearer_header_only_when_key_given(http):
    headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        headers.update(request.headers)
        return httpx.Response(200, json={})

    with make_client(http, handler, api_key="token-123") as client:
        http.get_json(client, "/")
    assert headers["authorization"] == "Bearer token-123"

    headers.clear()
    with make_client(http, handler) as client:
        http.get_json(client, "/")
    assert "authorization" not in headers


def test_status_error_exposes_code_and_retryability(http):
    def handler(request: httpx.Request) -> httpx.Response:
        code = int(request.url.path.strip("/"))
        return httpx.Response(code, text="problem")

    with make_client(http, handler) as client:
        retryable = {}
        for code in (400, 404, 429, 500, 503):
            with pytest.raises(http.ApiStatusError) as info:
                http.get_json(client, f"/{code}")
            assert info.value.status_code == code
            assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
            retryable[code] = info.value.is_retryable
    assert retryable == {400: False, 404: False, 429: True, 500: True, 503: True}


def test_status_error_body_is_truncated(http):
    with (
        make_client(http, lambda r: httpx.Response(500, text="x" * 1000)) as client,
        pytest.raises(http.ApiStatusError) as info,
    ):
        http.get_json(client, "/")
    assert len(info.value.body) == 200


def test_timeout_is_mapped_to_api_timeout_error(http):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(http, handler) as client, pytest.raises(http.ApiTimeoutError) as info:
        http.get_json(client, "/")
    assert isinstance(info.value.__cause__, httpx.ReadTimeout)


def test_connection_failure_is_mapped(http):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with make_client(http, handler) as client, pytest.raises(http.ApiConnectionError):
        http.get_json(client, "/")


def test_timeout_error_is_not_reported_as_connection_error(http):
    assert not issubclass(http.ApiTimeoutError, http.ApiConnectionError)


@pytest.mark.parametrize(
    "response",
    [httpx.Response(200, text="not json"), httpx.Response(200, json=[1, 2])],
)
def test_non_object_or_invalid_json_raises_api_error(http, response):
    with make_client(http, lambda r: response) as client, pytest.raises(http.ApiError):
        http.get_json(client, "/")


def test_create_chat_completion_with_demo_transport(http):
    with http.build_client(base_url="http://mock.local", transport=http.demo_transport()) as client:
        reply = http.create_chat_completion(
            client, model="example-model", messages=[{"role": "user", "content": "Hi"}]
        )
    assert reply == "mock reply to: Hi"


def test_create_chat_completion_requires_reply_field(http):
    with (
        make_client(http, lambda r: httpx.Response(200, json={"oops": 1})) as client,
        pytest.raises(http.ApiError, match="reply"),
    ):
        http.create_chat_completion(client, model="m", messages=[])


def test_default_timeouts_are_explicit(http):
    assert http.DEFAULT_TIMEOUT.connect == 5.0
    assert http.DEFAULT_TIMEOUT.read == 10.0
    with http.build_client(base_url="http://x") as client:
        assert client.timeout == http.DEFAULT_TIMEOUT
