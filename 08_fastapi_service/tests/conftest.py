"""Test setup: package alias, env isolation, no network.

``08_fastapi_service/src`` is registered as ``ai_service`` (importing it also registers modules
06 and 07 as ``rag_pipeline`` / ``context_eng`` and, through them, modules 03 and 02). The API is
exercised in-process with ``TestClient`` (no sockets); provider SDK streaming is exercised on
``httpx2.MockTransport``. Real network access is blocked.
"""

import importlib.util
import socket
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"


def _register(name: str, path: Path, search: Path | None = None) -> None:
    if name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(search)] if search else None
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_register("ai_service", SRC_DIR / "__init__.py", SRC_DIR)
_register("svc_helpers", TESTS_DIR / "helpers.py")

ENV_VARS = (
    "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL", "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL", "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES", "SERVICE_PROVIDER",
    "SERVICE_EMBEDDER", "SERVICE_API_KEYS", "SERVICE_AUTH_DISABLED", "SERVICE_DOCS_ENABLED",
    "SERVICE_MAX_REQUEST_BYTES", "SERVICE_CONTEXT_WINDOW", "SERVICE_MAX_OUTPUT_TOKENS",
    "SERVICE_RAG_DIR",
)  # fmt: skip


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove provider and service environment variables for every test."""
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
def make_client() -> Iterator[Callable[..., Any]]:
    """Factory for TestClients over the offline app; every client is closed after the test."""
    from svc_helpers import build_client

    clients: list[Any] = []

    def factory(settings: Any = None, **kwargs: Any) -> Any:
        client = build_client(settings, **kwargs)
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.close()
