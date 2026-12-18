r"""Argument validation: turn untrusted model output into a validated, typed input.

What it is:
    Two steps that run before *any* handler: :func:`parse_arguments` (text/dict → plain dict) and
    :func:`validate_arguments` (dict → the tool's Pydantic model).

How it works:
    OpenAI sends arguments as a **JSON string** (``"{\\"order_id\\": \\"ORD-00001\\"}"``) which may
    be malformed, empty, truncated or not an object. Anthropic sends an already-parsed object, but
    it is still model output. Both are size-limited, then validated against the tool's model, which
    rejects missing fields, wrong types, out-of-range values, patterns and unknown fields.

Why it matters (security):
    This is the "validate every argument" control. Validation errors are returned to the model as
    a tool result so it can correct itself; **input values are never echoed back** (only field
    names and messages), so a malicious value cannot be reflected into logs or the next prompt.

Practical implementation:
    :class:`ToolArgumentError` carries a ``kind`` (``invalid_json``, ``not_an_object``,
    ``too_large``, ``validation``) and short ``problems`` like ``"order_id: String should match
    pattern"``.

Production problems:
    * Models sometimes wrap JSON in prose or code fences: not accepted here (fail closed); the model
      is told what was wrong and retries.
    * Lax coercion (``"5"`` → ``5``) is convenient but can hide mistakes; use ``strict`` fields
      where
      it matters (money, ids).
    * Business-rule checks (does this customer own this order?) belong in the handler, not here.

Interview explanation:
    "Parse, size-limit, validate against the same Pydantic model that generated the schema, and
    return field-level errors without echoing values. Authorisation is a separate check in the
    handler."
"""

import json
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import ValidationError

from .tool_schema import Tool, ToolError, ToolInput

MAX_ARGUMENT_CHARS = 20_000

ArgumentErrorKind = Literal["invalid_json", "not_an_object", "too_large", "validation"]


class ToolArgumentError(ToolError):
    """The model's arguments were unusable.

    Attributes:
        kind: Machine-readable category.
        problems: Short, input-free descriptions of what was wrong.
    """

    def __init__(
        self, kind: ArgumentErrorKind, message: str, problems: tuple[str, ...] = ()
    ) -> None:
        """Create the error."""
        super().__init__(message)
        self.kind: ArgumentErrorKind = kind
        self.problems = problems


def parse_arguments(
    raw: str | Mapping[str, Any] | None, *, max_chars: int = MAX_ARGUMENT_CHARS
) -> dict[str, Any]:
    """Turn the raw arguments from a tool call into a plain dict.

    Args:
        raw: A JSON string (OpenAI), an already-decoded mapping (Anthropic) or ``None``.
            Empty/whitespace strings and ``None`` mean "no arguments".
        max_chars: Maximum serialised size accepted.

    Returns:
        The decoded argument object.

    Raises:
        ToolArgumentError: For oversized, malformed or non-object arguments.
    """
    if raw is None:
        return {}
    try:
        if isinstance(raw, str):
            if len(raw) > max_chars:
                raise ToolArgumentError("too_large", f"arguments exceed {max_chars} characters")
            if not raw.strip():
                return {}
            decoded: Any = json.loads(raw)
        else:
            if len(json.dumps(raw, default=str)) > max_chars:
                raise ToolArgumentError("too_large", f"arguments exceed {max_chars} characters")
            decoded = dict(raw)
    except json.JSONDecodeError as exc:
        raise ToolArgumentError(
            "invalid_json", f"arguments are not valid JSON ({exc.msg} at position {exc.pos})"
        ) from exc
    except RecursionError as exc:
        raise ToolArgumentError("invalid_json", "arguments are nested too deeply") from exc
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError("invalid_json", "arguments are not JSON-serialisable") from exc
    if not isinstance(decoded, dict):
        raise ToolArgumentError("not_an_object", "arguments must be a JSON object")
    return decoded


def validate_arguments[InputT: ToolInput](
    tool: Tool[InputT], arguments: Mapping[str, Any]
) -> InputT:
    """Validate ``arguments`` against ``tool.input_model``.

    Raises:
        ToolArgumentError: With field-level ``problems`` (never containing the input values).
    """
    try:
        return tool.input_model.model_validate(dict(arguments))
    except ValidationError as exc:
        problems = tuple(
            f"{'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors(include_input=False, include_url=False)
        )
        raise ToolArgumentError(
            "validation", f"invalid arguments for tool {tool.name!r}", problems
        ) from exc
    except RecursionError as exc:
        raise ToolArgumentError("invalid_json", "arguments are nested too deeply") from exc
