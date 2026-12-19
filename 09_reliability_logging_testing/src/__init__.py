"""Module 09: reliability, logging and testing toolkit.

Reuse of module 02
------------------
Module 02 already owns LLM-specific retry (``RetryPolicy``, ``retry_call``, ``RetryingClient``),
the error taxonomy and ``LLMClient``. Importing this package registers module 02 as ``llm_apis``
(idempotent) so this module *builds on* them (the same ``RetryPolicy`` drives the generic retry
here, and ``FaultyClient`` is a Module 02 ``LLMClient``) instead of copying them.

Run the demo from the ``09_reliability_logging_testing`` directory:
``python -m src.examples.reliability_demo``.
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
