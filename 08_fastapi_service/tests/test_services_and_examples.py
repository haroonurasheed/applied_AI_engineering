"""Tests for services.py wiring, the app lifecycle and the examples."""

from pathlib import Path

import pytest
from ai_service.app import create_app
from ai_service.examples import client_demo, serve
from ai_service.services import build_services
from ai_service.streaming import AnthropicStreamer, ChunkedStreamer, OpenAIStreamer
from fastapi.testclient import TestClient
from llm_apis.base_client import ConfigurationError
from llm_apis.config import Settings
from llm_apis.retry_handler import RetryingClient
from rag_pipeline.config import RagSettings
from rag_pipeline.documents import DocumentLoadError
from svc_helpers import make_settings


def llm(**env: str) -> Settings:
    return Settings(_env_file=None, **env)  # type: ignore[arg-type]


def test_offline_services_need_no_credentials() -> None:
    services = build_services(make_settings(), llm_settings=llm())
    try:
        assert services.provider == "offline"
        assert isinstance(services.streamer, ChunkedStreamer)
        assert services.index_size > 0
        assert services.embedder_name.startswith("hashing")
        assert len(services.executor.registry) == 3
    finally:
        services.close()


def test_openai_provider_wires_retries_and_real_streaming() -> None:
    settings = llm(openai_api_key="test-key-not-real", openai_model="chat-model")
    services = build_services(make_settings(service_provider="openai"), llm_settings=settings)
    try:
        assert isinstance(services.chat_client, RetryingClient)
        assert isinstance(services.streamer, OpenAIStreamer)
    finally:
        services.close()


def test_anthropic_provider_wires_retries_and_real_streaming() -> None:
    settings = llm(anthropic_api_key="test-key-not-real", anthropic_model="claude-model")
    services = build_services(make_settings(service_provider="anthropic"), llm_settings=settings)
    try:
        assert isinstance(services.streamer, AnthropicStreamer)
    finally:
        services.close()


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_live_provider_without_credentials_fails_with_configuration_error(provider: str) -> None:
    with pytest.raises(ConfigurationError):
        build_services(make_settings(service_provider=provider), llm_settings=llm())


def test_openai_embedder_needs_a_model_name_and_key() -> None:
    settings = make_settings(service_embedder="openai")
    with pytest.raises(ConfigurationError, match="OPENAI_EMBEDDING_MODEL"):
        build_services(settings, llm_settings=llm(), rag_settings=RagSettings(_env_file=None))  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError):
        build_services(
            settings,
            llm_settings=llm(),
            rag_settings=RagSettings(_env_file=None, openai_embedding_model="embed"),  # type: ignore[call-arg]
        )


def test_missing_corpus_directory_is_reported(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError):
        build_services(make_settings(service_rag_dir=tmp_path / "absent"), llm_settings=llm())


def test_lifespan_closes_the_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    services = build_services(make_settings(), llm_settings=llm())
    closed: list[bool] = []
    original = services.executor.close
    monkeypatch.setattr(services.executor, "close", lambda: (closed.append(True), original())[1])
    with TestClient(create_app(make_settings(), services=services)) as client:
        assert client.get("/health").status_code == 200
        assert closed == []
    assert closed == [True]


def test_create_app_builds_services_from_settings() -> None:
    app = create_app(make_settings(), llm_settings=llm())
    try:
        assert app.state.services.index_size > 0
    finally:
        app.state.services.close()


def test_client_demo_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert client_demo.main() == 0
    out = capsys.readouterr().out
    for marker in ("== health -> HTTP 200", "== chat -> HTTP 200", "== no API key -> HTTP 401",
                   "event: delta", "returns.md", "== tool call -> HTTP 200"):  # fmt: skip
        assert marker in out


def test_serve_starts_uvicorn_with_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVICE_API_KEYS", "k")
    monkeypatch.setattr("ai_service.app.ServiceSettings", lambda: make_settings())
    seen: dict[str, object] = {}
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    assert serve.main(["--port", "9001"]) == 0
    assert seen["host"] == "127.0.0.1"
    assert seen["port"] == 9001
    seen["app"].state.services.close()  # type: ignore[attr-defined]


def test_serve_exits_cleanly_on_bad_configuration(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ai_service.app.ServiceSettings", lambda: make_settings(service_api_keys=None)
    )
    with pytest.raises(SystemExit) as exc:
        serve.main([])
    assert exc.value.code == 2
    assert "SERVICE_API_KEYS" in capsys.readouterr().err
