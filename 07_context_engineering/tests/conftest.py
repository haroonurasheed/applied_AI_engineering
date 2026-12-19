"""Test setup: package alias, env isolation, no network.

``07_context_engineering/src`` is registered as ``context_eng`` (importing it also registers
module 02 as ``llm_apis``). Nothing here needs the network.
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


_register("context_eng", SRC_DIR / "__init__.py", SRC_DIR)
_register("ctx_helpers", TESTS_DIR / "helpers.py")

ENV_VARS = ("OPENAI_API_KEY", "OPENAI_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL")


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
