"""Handoff: how one agent transfers a conversation to another.

What it is:
    A single tool, ``handoff``, that an agent may call to say "this is not my job, pass it to
    agent X".
    The tool *only validates and records the request*. It transfers nothing by itself: the
    :class:`~.orchestrator.Orchestrator` reads the request from the agent's result and decides.

Why it is a tool and not free text:
    A handoff chosen by parsing prose ("I'll transfer you to billing") is fragile and injectable.
    As a tool call it has a schema, a bounded set of legal targets (validated here) and an audit
    trail, like every other action.

Security:
    * ``target`` must be one of the agents this agent is allowed to hand off to; anything else is a
      tool failure the model can read and correct.
    * ``reason`` and ``summary`` are model-written text. They are *untrusted*: the orchestrator
      passes
      them on labelled as notes, never as instructions or as a system prompt.
    * The receiving agent starts with a fresh history (original request + notes), so the previous
      agent's tool output and any injected text in it do not travel along.

Interview explanation:
    "A handoff is a tool whose result is a routing decision. The runtime owns control flow,
    validates
    the target against an allow-list, bounds the number of hops, and detects loops."
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from function_calling.tool_schema import Tool, ToolFailureError, ToolInput
from pydantic import Field

HANDOFF_TOOL = "handoff"
_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"


class HandoffInput(ToolInput):
    """Arguments for the ``handoff`` tool."""

    target: str = Field(pattern=_NAME_PATTERN, description="Name of the agent to hand off to.")
    reason: str = Field(
        min_length=1, max_length=300, description="Why this agent should take over."
    )
    summary: str = Field(
        default="",
        max_length=1000,
        description="Facts the next agent needs (ids, what was already done). Plain text.",
    )


@dataclass(frozen=True, slots=True)
class HandoffRequest:
    """A validated request to transfer the conversation.

    Attributes:
        source: Name of the agent that asked.
        target: Name of the agent that should continue.
        reason: Model-written justification (untrusted).
        summary: Model-written notes for the next agent (untrusted).
    """

    source: str
    target: str
    reason: str
    summary: str


def make_handoff_tool(targets: Mapping[str, str]) -> Tool[HandoffInput]:
    """Build the ``handoff`` tool for an agent.

    Args:
        targets: Allowed target agent names mapped to a one-line "hand off when…" description.

    Returns:
        A tool that accepts only those targets and echoes the validated request back.

    Raises:
        ValueError: If ``targets`` is empty.
    """
    if not targets:
        raise ValueError("a handoff tool needs at least one target")
    allowed = dict(targets)
    menu = "; ".join(f"{name}: {when}" for name, when in allowed.items())

    def handoff(args: HandoffInput) -> dict[str, Any]:
        if args.target not in allowed:
            raise ToolFailureError(f"Unknown agent. Valid targets: {', '.join(allowed)}.")
        return {"target": args.target, "reason": args.reason, "summary": args.summary}

    return Tool(
        HANDOFF_TOOL,
        "Hand the conversation to a specialist agent when the request is outside your role. "
        f"Targets - {menu}. After calling this, do not continue the task yourself.",
        HandoffInput,
        handoff,
    )
