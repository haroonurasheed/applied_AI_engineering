"""Shared fixtures: load the numbered example files, which cannot be imported normally."""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="session")
def load_example() -> Callable[[str], ModuleType]:
    """Return a loader that imports ``src/<filename>`` under a safe alias.

    ``01_functions.py`` is not a valid identifier, so ``import`` cannot reach it. The module
    is registered in ``sys.modules`` before execution because ``dataclasses`` and Pydantic
    look their own module up there.
    """

    def _load(filename: str) -> ModuleType:
        alias = f"m01_{Path(filename).stem}"
        if alias in sys.modules:
            return sys.modules[alias]
        spec = importlib.util.spec_from_file_location(alias, SRC_DIR / filename)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
        return module

    return _load
