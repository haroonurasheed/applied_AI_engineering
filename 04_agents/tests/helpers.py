"""Shared test helpers (loaded by ``conftest.py`` as the module ``ag_helpers``)."""

from decimal import Decimal
from typing import Any

from agents.agent import Agent, AgentLimits, AgentSpec
from agents.scripted_llm import ScriptedAdapter
from function_calling.tool_schema import Tool, ToolFailureError, ToolInput
from llm_apis.token_usage import Pricing


class NumArgs(ToolInput):
    """Arguments for the test tools."""

    n: int


def _double(args: NumArgs) -> dict[str, int]:
    return {"value": args.n * 2}


def _crash(args: NumArgs) -> None:
    raise RuntimeError("secret internal detail")


def _refuse(args: NumArgs) -> None:
    raise ToolFailureError("not allowed")


DOUBLE = Tool("double", "Double a number.", NumArgs, _double)
CRASH = Tool("crash", "Always crashes.", NumArgs, _crash)
REFUSE = Tool("refuse", "Always refuses.", NumArgs, _refuse)

PRICING = Pricing(Decimal("1000000"), Decimal("1000000"))  # $1 per token: easy arithmetic


def spec(name: str = "worker", **kwargs: Any) -> AgentSpec:
    """Build an agent spec with the three test tools unless overridden."""
    defaults: dict[str, Any] = {
        "description": f"{name} agent",
        "instructions": f"You are the {name} agent.",
        "tools": (DOUBLE, CRASH, REFUSE),
    }
    defaults.update(kwargs)
    return AgentSpec(name, **defaults)


def make_agent(
    adapter: ScriptedAdapter, agent_spec: AgentSpec | None = None, **kwargs: Any
) -> Agent:
    """Build an agent over the scripted adapter."""
    limits = kwargs.pop("limits", AgentLimits())
    return Agent(agent_spec or spec(), adapter, limits=limits, **kwargs)
