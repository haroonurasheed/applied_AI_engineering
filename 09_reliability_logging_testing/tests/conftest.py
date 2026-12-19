"""Test setup: package alias, env isolation, no network.

``09_reliability_logging_testing/src`` is registered as ``reliability`` (importing it also
registers module 02 as ``llm_apis``). Nothing here needs the network.
"""

import importlib.util
import logging
import socket
import sys
from collections.abc import Iterator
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


_register("reliability", SRC_DIR / "__init__.py", SRC_DIR)

_register("rel_helpers", TESTS_DIR / "helpers.py")


@pytest.fixture(autouse=True)
def block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make real network connections fail loudly in unit tests."""
    if request.node.get_closest_marker("integration"):
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("real network access is blocked in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def restore_root_logger() -> Iterator[None]:
    """Undo handler/level changes made by configure_logging."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
