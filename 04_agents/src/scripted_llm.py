"""A scripted fake LLM for deterministic agent tests and offline demos.

What it is:
    :class:`ScriptedAdapter` implements module 03's :class:`ToolCallingAdapter` but replays a fixed
    list of model turns instead of calling a provider. Everything else (executor, validation,
    budgets,
    memory, handoff, orchestrator) is the real code, so a test or demo exercises the full agent
    machinery with zero network and zero nondeterminism.

Why it lives in ``src`` (not ``tests``):
    The offline demos use it, and so do other modules' tests later. It is small and has no
    dependencies beyond module 03.

How to use:
    ``ScriptedAdapter(say("hello"))`` answers once. ``ScriptedAdapter(call("t1", "tool", {...}),
    say("done"))`` requests a tool, then answers. An :class:`Exception` in the script is raised from
    ``generate`` (to simulate provider failures). Running past the end of the script fails loudly.
    ``requests`` records the history the agent sent each time, so tests can assert what the model
    saw.

Interview explanation:
    "To test an agent deterministically I replace only the model with a script and keep everything
    else real. The test asserts the agent's decisions, not the model's prose."
"""

from collections.abc import Mapping, Sequence
from typing import Any

from function_calling.execution_loop import ModelTurn, ToolCallingAdapter
from function_calling.tool_executor import ToolCall, ToolResult
from function_calling.tool_registry import ToolRegistry
from llm_apis.token_usage import TokenUsage

DEFAULT_USAGE = TokenUsage(10, 5)


def say(
    text: str, *, usage: TokenUsage | None = DEFAULT_USAGE, truncated: bool = False
) -> ModelTurn:
    """A scripted reply with text and no tool calls."""
    return ModelTurn(text, (), usage, 0.0, "stop", truncated, None)


def call(
    *calls: tuple[str, str, str | Mapping[str, Any] | None],
    text: str = "",
    usage: TokenUsage | None = DEFAULT_USAGE,
    truncated: bool = False,
) -> ModelTurn:
    """A scripted reply requesting tools, given as ``(call_id, tool_name, arguments)`` tuples."""
    return ModelTurn(
        text,
        tuple(ToolCall(call_id, name, arguments) for call_id, name, arguments in calls),
        usage,
        0.0,
        "tool_calls",
        truncated,
        None,
    )


class ScriptedAdapter(ToolCallingAdapter):
    """Replays scripted turns; keeps a provider-neutral history."""

    provider = "scripted"
    model = "scripted-model"

    def __init__(self, *script: ModelTurn | Exception) -> None:
        """Create the adapter from a sequence of turns (or exceptions to raise)."""
        self._script = list(script)
        self.requests: list[list[dict[str, Any]]] = []
        self.systems: list[str | None] = []
        self.tool_names: list[tuple[str, ...]] = []

    @property
    def remaining(self) -> int:
        """Number of scripted turns not yet consumed."""
        return len(self._script)

    def start(self, user_message: str) -> list[Any]:
        """Return a history holding the user's message."""
        return [{"role": "user", "content": user_message}]

    def generate(
        self,
        history: Sequence[Any],
        *,
        system: str | None,
        registry: ToolRegistry,
        max_tokens: int,
    ) -> ModelTurn:
        """Return the next scripted turn (recording what the agent sent)."""
        self.requests.append([dict(item) for item in history])
        self.systems.append(system)
        self.tool_names.append(registry.names())
        if not self._script:
            raise AssertionError("scripted LLM exhausted: the agent made an unexpected model call")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def record_turn(self, history: list[Any], turn: ModelTurn) -> None:
        """Append the assistant turn."""
        history.append(
            {"role": "assistant", "text": turn.text, "calls": [c.id for c in turn.tool_calls]}
        )

    def record_results(self, history: list[Any], results: Sequence[ToolResult]) -> None:
        """Append the tool results."""
        history.append(
            {"role": "tool", "results": [{"id": r.call_id, "content": r.content} for r in results]}
        )
