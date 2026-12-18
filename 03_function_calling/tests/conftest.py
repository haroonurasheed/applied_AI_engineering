"""Test setup: package aliases, env isolation and offline provider fakes.

* ``03_function_calling/src`` is registered as ``function_calling``; importing it also registers
  module 02 as ``llm_apis`` (see ``src/__init__.py``).
* Provider tests run the **real SDKs** against ``httpx2.MockTransport``: no network, no keys.
  Handlers also capture request bodies so tests can assert exactly what was sent.
"""

import importlib.util
import socket
import sys
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _register_package() -> None:
    if "function_calling" in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        "function_calling", SRC_DIR / "__init__.py", submodule_search_locations=[str(SRC_DIR)]
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["function_calling"] = module
    spec.loader.exec_module(module)


_register_package()


def _register_helpers() -> None:
    spec = importlib.util.spec_from_file_location(
        "fc_helpers", Path(__file__).with_name("helpers.py")
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["fc_helpers"] = module
    spec.loader.exec_module(module)


_register_helpers()

from fc_helpers import ADD, BOOM, REFUSE, Handler  # noqa: E402
from function_calling.tool_registry import ToolRegistry  # noqa: E402
from llm_apis.anthropic_client import AnthropicClient  # noqa: E402
from llm_apis.openai_client import OpenAIClient  # noqa: E402
from pydantic import SecretStr  # noqa: E402

ENV_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove provider environment variables for every test."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make real network connections fail loudly in unit tests."""
    if request.node.get_closest_marker("integration"):
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("real network access is blocked in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def registry() -> ToolRegistry:
    """A registry with the ``add``, ``boom`` and ``refuse`` test tools."""
    return ToolRegistry((ADD, BOOM, REFUSE))


@pytest.fixture
def make_openai() -> Callable[..., OpenAIClient]:
    """Build an :class:`OpenAIClient` whose HTTP layer is ``handler``."""

    def build(handler: Handler) -> OpenAIClient:
        return OpenAIClient(
            SecretStr("test-key-not-real"),
            "test-model",
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        )

    return build


@pytest.fixture
def make_anthropic() -> Callable[..., AnthropicClient]:
    """Build an :class:`AnthropicClient` whose HTTP layer is ``handler``."""

    def build(handler: Handler) -> AnthropicClient:
        return AnthropicClient(
            SecretStr("test-key-not-real"),
            "test-model",
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        )

    return build
