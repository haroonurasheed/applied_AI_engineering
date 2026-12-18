"""Module 06: retrieval-augmented generation (RAG) with a NumPy in-memory vector index.

Reuse of earlier modules
------------------------
Every module's package is literally named ``src``, so earlier modules cannot be imported under that
name. Importing this package registers module 03 as ``function_calling`` (which registers module 02
as ``llm_apis``). RAG reuses module 02's provider clients, error taxonomy, retries, structured
output
and token accounting, and module 03's tool type (to expose retrieval to agents).

All intra-package imports here are relative. Run examples from the ``06_rag`` directory:
``python -m src.examples.rag_demo``.
"""

import importlib.util
import sys
from pathlib import Path


def _register_module_03() -> None:
    """Make ``03_function_calling/src`` importable as ``function_calling`` (idempotent)."""
    if "function_calling" in sys.modules:  # pragma: no cover - depends on import order
        return
    source = Path(__file__).resolve().parents[2] / "03_function_calling" / "src"
    spec = importlib.util.spec_from_file_location(
        "function_calling", source / "__init__.py", submodule_search_locations=[str(source)]
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load module 03 from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["function_calling"] = module
    spec.loader.exec_module(module)


_register_module_03()
