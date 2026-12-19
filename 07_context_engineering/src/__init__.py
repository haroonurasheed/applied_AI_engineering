"""Module 07: context engineering and token optimisation.

Reuse of module 02
------------------
Every module's package is literally named ``src``, so module 02 cannot be imported under that
name. Importing this package registers it as ``llm_apis`` (idempotent), so this module can reuse
``ChatMessage``, ``LLMClient``, ``TokenUsage``, ``Pricing`` and the error taxonomy.

Run the demo from the ``07_context_engineering`` directory:
``python -m src.examples.context_demo``.
"""

import importlib.util
import sys
from pathlib import Path


def _register_module_02() -> None:
    """Make ``02_llm_apis/src`` importable as ``llm_apis`` (idempotent)."""
    if "llm_apis" in sys.modules:  # pragma: no cover - depends on import order
        return
    source = Path(__file__).resolve().parents[2] / "02_llm_apis" / "src"
    spec = importlib.util.spec_from_file_location(
        "llm_apis", source / "__init__.py", submodule_search_locations=[str(source)]
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load module 02 from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["llm_apis"] = module
    spec.loader.exec_module(module)


_register_module_02()
