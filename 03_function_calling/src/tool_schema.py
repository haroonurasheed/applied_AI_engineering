"""Tool definitions: a name, a description, a validated input model and a handler.

What function calling is:
    A model cannot run code. Function calling lets you *describe* functions to the model (name,
    purpose, JSON Schema of the arguments). Instead of answering, the model may reply with a
    structured request: "call ``order_status`` with ``{"order_id": ...}``". **Your code** decides
    whether and how to run it, then sends the result back so the model can write the final answer.

How the model "selects" a tool:
    Nothing is executed or matched by rules. The tool names, descriptions and parameter
    descriptions are put in the model's context and the model *predicts* a call when it judges that
    a tool would help. Good names and descriptions are therefore the most important lever for
    selection quality, and the model can pick the wrong tool, invent arguments or call tools that
    do not exist. Everything it emits is untrusted input.

Why it matters:
    One typed ``Tool`` is the single source of truth: the same Pydantic model produces the JSON
    Schema shown to the model (all providers) *and* validates the arguments that come back.

Practical implementation:
    :class:`ToolInput` forbids unknown fields (``additionalProperties: false``), so a model that
    invents an argument gets a validation error instead of silently being ignored. :class:`Tool`
    renders itself in the three wire formats used in this module.

Production problems:
    * Vague descriptions and overlapping tools make selection unreliable.
    * Schemas drift from handlers when maintained separately (avoided here: one model).
    * Provider schema subsets differ (e.g. OpenAI strict mode requires every field be required);
      this module uses the portable, non-strict form and validates locally.

Interview explanation:
    "A tool is a typed contract. I describe it to the model with JSON Schema generated from the
    Pydantic model, and I validate the model's arguments against the same model before running
    anything, because the model's output is untrusted input."
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
MAX_DESCRIPTION_CHARS = 1024


class ToolError(Exception):
    """Base class for tool-related errors raised by this module."""


class ToolFailureError(ToolError):
    """An *expected* failure whose message is safe to show to the model.

    Handlers raise this for normal business outcomes ("customer not found"). Any other exception
    is treated as a bug and replaced by a generic message so internals never leak to the model.
    """


class ToolInput(BaseModel):
    """Base class for tool argument models: immutable and strict about unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True, slots=True)
class Tool[InputT: ToolInput]:
    """A callable capability exposed to a model.

    Attributes:
        name: Unique identifier shown to the model (letters, digits, ``_`` and ``-``; max 64).
        description: What the tool does and when to use it (the model reads this).
        input_model: :class:`ToolInput` subclass describing and validating the arguments.
        handler: Function receiving the *validated* model and returning a JSON-serialisable value.
    """

    name: str
    description: str
    input_model: type[InputT]
    handler: Callable[[InputT], object]

    def __post_init__(self) -> None:
        """Validate the definition at registration time, not at call time."""
        if not _NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"invalid tool name {self.name!r}: use letters, digits, '_' or '-' (max 64)"
            )
        if not self.description.strip():
            raise ValueError(f"tool {self.name!r} needs a description")
        if len(self.description) > MAX_DESCRIPTION_CHARS:
            raise ValueError(
                f"tool {self.name!r} description exceeds {MAX_DESCRIPTION_CHARS} chars"
            )
        if not (isinstance(self.input_model, type) and issubclass(self.input_model, ToolInput)):
            raise TypeError(f"tool {self.name!r}: input_model must subclass ToolInput")

    def json_schema(self) -> dict[str, Any]:
        """Return the JSON Schema of the arguments (``additionalProperties: false``)."""
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def to_anthropic(self) -> dict[str, Any]:
        """Anthropic Messages API format (``input_schema``)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.json_schema(),
        }

    def to_openai_responses(self) -> dict[str, Any]:
        """OpenAI Responses API format (flat ``function`` tool)."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.json_schema(),
            "strict": False,
        }

    def to_openai_chat(self) -> dict[str, Any]:
        """OpenAI Chat Completions format (``function`` nested under ``type: function``)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.json_schema(),
            },
        }


def tool[InputT: ToolInput](
    name: str, description: str, input_model: type[InputT]
) -> Callable[[Callable[[InputT], object]], Tool[InputT]]:
    """Decorator that turns a function into a :class:`Tool`.

    Example:
        >>> class Args(ToolInput):
        ...     x: int
        >>> @tool("double", "Double a number.", Args)
        ... def double(args: Args) -> int:
        ...     return args.x * 2
        >>> double.name
        'double'
    """

    def decorate(handler: Callable[[InputT], object]) -> Tool[InputT]:
        return Tool(name, description, input_model, handler)

    return decorate
