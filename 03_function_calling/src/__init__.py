"""Module 03: LLM function calling and tool execution.

Reuse of module 02
------------------
Module 02 lives in ``02_llm_apis/src``. Every module's package is literally named ``src``, so it
cannot be imported under that name from here. Instead, importing this package registers module 02
under the stable alias ``llm_apis`` (the same alias its own tests use), which lets this module
write ``from llm_apis.base_client import LLMError`` and reuse module 02's clients, configuration,
error taxonomy, retry policy and token accounting rather than copying them.

All intra-package imports in this module are relative. Run the examples from the
``03_function_calling`` directory: ``python -m src.examples.customer_lookup``.
"""

import importlib.util
import sys
from pathlib import Path


def _register_module_02() -> None:
    """Make ``02_llm_apis/src`` importable as ``llm_apis`` (idempotent)."""
    if "llm_apis" in sys.modules:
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
