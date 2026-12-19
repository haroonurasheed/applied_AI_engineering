"""Test setup: alias this module's ``src`` package as ``git_workflow`` and share helpers."""

import importlib.util
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _register() -> None:
    if "git_workflow" in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        "git_workflow", SRC_DIR / "__init__.py", submodule_search_locations=[str(SRC_DIR)]
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["git_workflow"] = module
    spec.loader.exec_module(module)


_register()


@pytest.fixture
def git_repo(tmp_path: Path) -> Callable[..., Path]:
    """Create a throwaway repository on branch ``main`` and return a ``run(*args)`` helper."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        ).stdout

    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "Test")
    run("config", "commit.gpgsign", "false")
    return lambda *args: (run(*args), tmp_path)[1] if args else tmp_path
