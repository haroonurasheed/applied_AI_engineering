"""Shared test helpers (imported as ``svc_helpers``)."""

import json
from collections.abc import Iterator, Sequence
from typing import Any

import httpx2
from ai_service.app import create_app
from ai_service.services import build_services
from ai_service.settings import ServiceSettings
from ai_service.streaming import TextStreamer
from fastapi.testclient import TestClient
from llm_apis.base_client import ChatMessage, LLMClient, LLMRequest, LLMResponse
from llm_apis.config import Settings
from llm_apis.openai_client import OpenAIClient
from llm_apis.token_usage import TokenUsage
from pydantic import SecretStr

KEY = "test-key-one"
HEADERS = {"X-API-Key": KEY}


def make_settings(**overrides: Any) -> ServiceSettings:
    """Offline service settings that ignore any real ``.env``."""
    values: dict[str, Any] = {"service_api_keys": f"{KEY},test-key-two"}
    values.update(overrides)
    return ServiceSettings(_env_file=None, **values)


def build_client(settings: ServiceSettings | None = None, **service_overrides: Any) -> TestClient:
    """A TestClient over the offline app; ``service_overrides`` replace fields of ``Services``."""
    settings = settings or make_settings()
    services = build_services(settings, llm_settings=Settings(_env_file=None))
    for name, value in service_overrides.items():
        setattr(services, name, value)
    return TestClient(create_app(settings, services=services), raise_server_exceptions=False)


def parse_sse(text: str) -> list[tuple[str, Any]]:
    """Parse an SSE body into ``(event, data)`` pairs."""
    events: list[tuple[str, Any]] = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class RaisingClient(LLMClient):
    """An LLM client that always raises ``error``."""

    def __init__(self, error: Exception) -> None:
        super().__init__("fake", "fake-model")
        self._error = error

    def _send(self, request: LLMRequest) -> LLMResponse:
        raise self._error


class UsageClient(LLMClient):
    """Replies with fixed text and usage."""

    def __init__(self) -> None:
        super().__init__("fake", "fake-model")
        self.requests: list[LLMRequest] = []

    def _send(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse("fake", "fake-model", "hi", TokenUsage(7, 3), 0.0, "stop")


class ScriptedStreamer(TextStreamer):
    """Yields ``pieces``, then raises ``then`` (if given)."""

    provider = "scripted"
    model = "scripted-model"

    def __init__(self, pieces: Sequence[str], then: Exception | None = None) -> None:
        self._pieces = list(pieces)
        self._then = then
        self.closed = False

    def stream(
        self, messages: Sequence[ChatMessage], *, system: str, max_tokens: int
    ) -> Iterator[str]:
        try:
            yield from self._pieces
            if self._then is not None:
                raise self._then
        finally:
            self.closed = True


def openai_client_on(body: str, status: int = 200) -> OpenAIClient:
    """A real ``OpenAIClient`` whose HTTP layer returns ``body`` as an SSE/JSON response."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        content_type = "text/event-stream" if status == 200 else "application/json"
        return httpx2.Response(
            status, content=body.encode(), headers={"content-type": content_type}
        )

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return OpenAIClient(SecretStr("test-key-not-real"), "chat-model", http_client=http)
