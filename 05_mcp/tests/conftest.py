"""Test setup: package aliases, env isolation, no network.

``05_mcp/src`` is registered as ``mcp_support`` (NOT ``mcp``: that is the SDK). Importing it also
registers module 04 as ``agents``, module 03 as ``function_calling`` and module 02 as ``llm_apis``.
In-process MCP sessions and stdio subprocesses need no sockets, so the network blocker stays on.
"""

import importlib.util
import socket
import sys
from pathlib import Path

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


_register("mcp_support", SRC_DIR / "__init__.py", SRC_DIR)
_register("mcp_helpers", TESTS_DIR / "helpers.py")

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
