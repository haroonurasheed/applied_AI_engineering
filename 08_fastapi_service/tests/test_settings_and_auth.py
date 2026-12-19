"""Tests for settings.py, security.py and the app factory's fail-closed behaviour."""

import pytest
from ai_service.app import create_app
from ai_service.settings import DEFAULT_RAG_DIR, ServiceSettings, digest
from llm_apis.base_client import ConfigurationError
from svc_helpers import HEADERS, KEY, make_settings

BODY = {"messages": [{"role": "user", "content": "hi"}]}


def test_defaults_are_safe() -> None:
    settings = ServiceSettings(_env_file=None, service_api_keys="topsecretvalue")  # type: ignore[call-arg,arg-type]
    assert settings.service_provider == "offline"
    assert settings.service_embedder == "hashing"
    assert not settings.service_docs_enabled
    assert not settings.service_auth_disabled
    assert DEFAULT_RAG_DIR.is_dir()
    assert "topsecretvalue" not in repr(settings)  # the SecretStr never prints


def test_api_key_digests_hash_and_trim() -> None:
    settings = make_settings(service_api_keys=" a , b ,, ")
    assert settings.api_key_digests() == frozenset({digest("a"), digest("b")})


def test_missing_keys_fail_closed() -> None:
    with pytest.raises(ConfigurationError, match="SERVICE_API_KEYS"):
        create_app(make_settings(service_api_keys=None))
    with pytest.raises(ConfigurationError):
        make_settings(service_api_keys="  , ").api_key_digests()


def test_auth_can_be_disabled_explicitly(make_client, caplog) -> None:  # type: ignore[no-untyped-def]
    settings = make_settings(service_api_keys=None, service_auth_disabled=True)
    with caplog.at_level("WARNING"):
        client = make_client(settings)
    assert client.post("/v1/chat", json=BODY).status_code == 200
    assert "DISABLED" in caplog.text


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"X-API-Key": ""},
        {"X-API-Key": "wrong"},
        {"X-API-Key": KEY + "x"},
        {"X-API-Key": KEY[:-1]},
    ],
)
def test_protected_routes_reject_missing_or_wrong_keys(make_client, bad) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    for method, path in (("post", "/v1/chat"), ("get", "/v1/tools"), ("post", "/v1/rag/query")):
        response = getattr(client, method)(path, headers=bad)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "unauthorized"
        assert response.headers["WWW-Authenticate"] == "ApiKey"


def test_any_configured_key_is_accepted(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    assert client.post("/v1/chat", json=BODY, headers=HEADERS).status_code == 200
    assert (
        client.post("/v1/chat", json=BODY, headers={"X-API-Key": "test-key-two"}).status_code == 200
    )


def test_auth_runs_before_body_validation(make_client) -> None:  # type: ignore[no-untyped-def]
    # An unauthenticated caller learns nothing about the schema.
    assert make_client().post("/v1/chat", json={"junk": 1}).status_code == 401


def test_health_endpoints_are_public(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    assert client.get("/health").json() == {"status": "ok", "detail": {}}
    assert client.get("/ready").status_code == 200


def test_docs_are_off_by_default_and_opt_in(make_client) -> None:  # type: ignore[no-untyped-def]
    assert make_client().get("/docs").status_code == 404
    assert make_client().get("/openapi.json").status_code == 404
    client = make_client(make_settings(service_docs_enabled=True))
    schema = client.get("/openapi.json").json()
    assert "/v1/chat/stream" in schema["paths"]
    assert client.get("/docs").status_code == 200
