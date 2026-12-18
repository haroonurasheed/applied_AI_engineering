"""Module 05: the Model Context Protocol (MCP): a tool server and an agent-side client.

Reuse of modules 02-04
----------------------
Every module's package is literally named ``src``, so earlier modules cannot be imported under that
name. Importing this package registers module 04 as ``agents`` (which registers module 03 as
``function_calling``, which registers module 02 as ``llm_apis``). This module therefore reuses the
tool definitions, validated executor, provider adapters and agent loop instead of copying them.

All intra-package imports here are relative. Run examples from the ``05_mcp`` directory:
``python -m src.examples.agent_with_mcp``.
"""

import importlib.util
import sys
from pathlib import Path


def _register_module_04() -> None:
    """Make ``04_agents/src`` importable as ``agents`` (idempotent)."""
    if "agents" in sys.modules:
        return
    source = Path(__file__).resolve().parents[2] / "04_agents" / "src"
    spec = importlib.util.spec_from_file_location(
        "agents", source / "__init__.py", submodule_search_locations=[str(source)]
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load module 04 from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["agents"] = module
    spec.loader.exec_module(module)


_register_module_04()
