"""Module 08: serving the AI features over HTTP with FastAPI.

Reuse of earlier modules
------------------------
Every module's package is literally named ``src``, so earlier modules cannot be imported under
that name. Importing this package registers module 06 as ``rag_pipeline`` (which registers
module 03 as ``function_calling`` and module 02 as ``llm_apis``) and module 07 as
``context_eng``. This module then reuses the provider clients and error taxonomy (02), the tool
registry and executor (03), the RAG pipeline (06) and the context budgeter (07) instead of
copying them.

All intra-package imports are relative. Run from the ``08_fastapi_service`` directory:
``python -m src.examples.serve`` (server) or ``python -m src.examples.client_demo`` (in-process).
"""

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _register(alias: str, directory: str) -> None:
    """Make ``<directory>/src`` importable as ``alias`` (idempotent)."""
    if alias in sys.modules:  # pragma: no cover - depends on import order
        return
    source = _ROOT / directory / "src"
    spec = importlib.util.spec_from_file_location(
        alias, source / "__init__.py", submodule_search_locations=[str(source)]
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load {directory}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)


_register("rag_pipeline", "06_rag")
_register("context_eng", "07_context_engineering")
