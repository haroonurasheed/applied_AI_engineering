"""Tool registry: the allow-list of everything a model is permitted to run.

What it is:
    A name → :class:`~.tool_schema.Tool` mapping with duplicate protection.

How it works:
    ``register`` rejects a second tool with the same name (a silent overwrite could swap a safe
    tool for a dangerous one). ``get`` raises :class:`UnknownToolError` for anything not
    registered. The registry also renders the tool list in each provider's wire format.

Why it matters (security):
    The registry **is** the security boundary for "what can the model do". Only registered
    functions can ever be executed; there is no ``eval``, no dynamic import and no lookup by
    attribute path. A hallucinated or injected tool name simply fails to resolve.

Practical implementation:
    Build one registry per agent/session and pass it explicitly, so different users or tasks can
    be given different capabilities (least privilege).

Production problems:
    * Too many tools degrade selection accuracy and cost tokens on every request.
    * Tool lists must be deterministic (stable order) for prompt caching to work.
    * Registries mutated while a loop is running cause confusing behaviour: build, then freeze.

Interview explanation:
    "Tool execution is allow-list based: the model names a tool, I look it up in a registry I
    built, and anything unregistered is rejected before any code runs."
"""

from collections.abc import Iterator
from typing import Any

from .tool_schema import Tool, ToolError


class DuplicateToolError(ToolError):
    """A tool with this name is already registered."""


class UnknownToolError(ToolError):
    """No tool with this name is registered.

    Attributes:
        name: The requested (untrusted) name.
        available: Names that *are* registered.
    """

    def __init__(self, name: str, available: tuple[str, ...]) -> None:
        """Create the error."""
        super().__init__(f"unknown tool {name[:64]!r}")
        self.name = name
        self.available = available


class ToolRegistry:
    """Mutable collection of tools, keyed by unique name (insertion ordered)."""

    def __init__(self, tools: tuple[Tool[Any], ...] = ()) -> None:
        """Create a registry, optionally pre-populated.

        Raises:
            DuplicateToolError: If ``tools`` contains the same name twice.
        """
        self._tools: dict[str, Tool[Any]] = {}
        for item in tools:
            self.register(item)

    def register(self, tool: Tool[Any]) -> None:
        """Add ``tool``.

        Raises:
            DuplicateToolError: If the name is taken.
        """
        if tool.name in self._tools:
            raise DuplicateToolError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """Remove a tool.

        Raises:
            UnknownToolError: If it is not registered.
        """
        self.get(name)
        del self._tools[name]

    def get(self, name: str) -> Tool[Any]:
        """Return the tool called ``name``.

        Raises:
            UnknownToolError: If it is not registered.
        """
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name, self.names()) from None

    def names(self) -> tuple[str, ...]:
        """Registered names in registration order."""
        return tuple(self._tools)

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is registered."""
        return name in self._tools

    def __len__(self) -> int:
        """Number of registered tools."""
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool[Any]]:
        """Iterate over registered tools."""
        return iter(self._tools.values())

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """Tool list for the Anthropic Messages API."""
        return [t.to_anthropic() for t in self]

    def openai_responses_tools(self) -> list[dict[str, Any]]:
        """Tool list for the OpenAI Responses API."""
        return [t.to_openai_responses() for t in self]

    def openai_chat_tools(self) -> list[dict[str, Any]]:
        """Tool list for the OpenAI Chat Completions API."""
        return [t.to_openai_chat() for t in self]
