"""Test setup: stable package alias, env isolation and offline provider fakes.

* ``02_llm_apis/src`` is registered as the package ``llm_apis`` so tests can ``import
  llm_apis.config`` regardless of the numbered directory name (and without clashing with the
  ``src`` packages of other modules).
* Every test starts with provider-related environment variables removed, and tests build
  ``Settings(_env_file=None)``, so a developer's real ``.env`` can never reach a test.
* Provider tests run the **real SDKs** against ``httpx2.MockTransport``: no network, no keys.
"""

import importlib.util
import socket
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx2
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _register_package() -> None:
    if "llm_apis" in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        "llm_apis", SRC_DIR / "__init__.py", submodule_search_locations=[str(SRC_DIR)]
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["llm_apis"] = module
    spec.loader.exec_module(module)


_register_package()

from llm_apis.anthropic_client import AnthropicClient  # noqa: E402
from llm_apis.base_client import LLMClient, LLMRequest, LLMResponse  # noqa: E402
from llm_apis.openai_client import OpenAIClient  # noqa: E402
from llm_apis.token_usage import TokenUsage  # noqa: E402
from pydantic import SecretStr  # noqa: E402

ENV_VARS = (
    "APP_ENV",
    "LOG_LEVEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_INPUT_USD_PER_MILLION",
    "OPENAI_OUTPUT_USD_PER_MILLION",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_INPUT_USD_PER_MILLION",
    "ANTHROPIC_OUTPUT_USD_PER_MILLION",
)

Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove provider environment variables for every test."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any real network connection fail loudly in unit tests (integration tests exempt)."""
    if request.node.get_closest_marker("integration"):
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("real network access is blocked in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _mock_http(handler: Handler) -> httpx2.Client:
    return httpx2.Client(transport=httpx2.MockTransport(handler))


@pytest.fixture
def openai_body() -> Callable[..., dict[str, Any]]:
    """Build an OpenAI chat-completion JSON body."""

    def build(
        text: str | None = "hello",
        *,
        prompt_tokens: int | None = 11,
        completion_tokens: int | None = 7,
        finish_reason: str = "stop",
        model: str = "returned-model",
        refusal: str | None = None,
        choices: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text, "refusal": refusal},
                    "finish_reason": finish_reason,
                }
            ]
            if choices
            else [],
        }
        if prompt_tokens is not None and completion_tokens is not None:
            body["usage"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        return body

    return build


@pytest.fixture
def anthropic_body() -> Callable[..., dict[str, Any]]:
    """Build an Anthropic message JSON body."""

    def build(
        text: str | None = "hello",
        *,
        input_tokens: int | None = 9,
        output_tokens: int | None = 4,
        stop_reason: str = "end_turn",
        model: str = "returned-model",
        content: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        blocks = content if content is not None else [{"type": "text", "text": text}]
        body: dict[str, Any] = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
        }
        if input_tokens is not None and output_tokens is not None:
            body["usage"] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        return body

    return build


@pytest.fixture
def make_openai() -> Callable[..., OpenAIClient]:
    """Build an :class:`OpenAIClient` whose HTTP layer is ``handler``."""

    def build(handler: Handler, **kwargs: Any) -> OpenAIClient:
        return OpenAIClient(
            SecretStr("test-key-not-real"),
            kwargs.pop("model", "test-model"),
            http_client=_mock_http(handler),
            **kwargs,
        )

    return build


@pytest.fixture
def make_anthropic() -> Callable[..., AnthropicClient]:
    """Build an :class:`AnthropicClient` whose HTTP layer is ``handler``."""

    def build(handler: Handler, **kwargs: Any) -> AnthropicClient:
        return AnthropicClient(
            SecretStr("test-key-not-real"),
            kwargs.pop("model", "test-model"),
            http_client=_mock_http(handler),
            **kwargs,
        )

    return build


class FakeClient(LLMClient):
    """Scripted client: each reply is text, an exception to raise, or a ready response."""

    def __init__(
        self, replies: Sequence[str | Exception | LLMResponse], provider: str = "fake"
    ) -> None:
        super().__init__(provider, "fake-model")
        self._replies = list(replies)
        self.requests: list[LLMRequest] = []

    def _send(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(
            provider=self.provider,
            model=self.model,
            text=reply,
            usage=TokenUsage(10, 5),
            latency_s=0.01,
            finish_reason="stop",
        )


@pytest.fixture
def fake_client() -> Callable[..., FakeClient]:
    """Build a :class:`FakeClient` from a list of scripted replies."""
    return FakeClient
