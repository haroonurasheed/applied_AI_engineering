"""Turn a remote MCP server's tools into module 03 tools an agent can use.

What it does:
    :func:`remote_tools` lists a server's tools, keeps only those you **explicitly allow**, and
    wraps
    each as a module 03 :class:`~function_calling.tool_schema.Tool`. The result drops straight
    into a
    module 04 :class:`~agents.agent.AgentSpec` (``tools=...``): the agent, the executor, the loop
    and
    both provider adapters need no changes. This is the "function calling vs MCP" relationship made
    concrete: MCP *discovers* tools; the model still requests them through ordinary function
    calling.

Why a bridge needs care (the server is not trusted):
    * **Allow-list, not "use everything".** You name the tools the agent may use. A server that
      later
      adds a dangerous tool (or a look-alike of a trusted one) gains nothing.
    * **Descriptions are untrusted prompt text** ("tool poisoning"): they are stripped, capped and
      never executed. The schema is size-limited and checked to be a valid object schema.
    * **Local validation first.** Arguments are validated against the server's JSON Schema *before*
      the network call, with error text that names the failing keyword and field but never echoes
      the
      model's values. (The server validates again; this is defence in depth, and saves a round
      trip.)
    * **Namespacing.** An optional ``prefix`` avoids collisions with local tools and makes the
      origin
      of a tool visible to the model and in logs.
    * **Results are data.** Remote output is size-capped (client and executor) and returned as data;
      remote failure text is truncated and delivered as a normal tool failure.
    * **Hints are not guarantees.** MCP annotations such as ``readOnlyHint`` come from the server,
      so
      they are ignored for security decisions here.

Limits:
    JSON Schema features are enforced by the ``jsonschema`` library with ``$ref`` limited to the
    schema document itself (no network fetching). Schemas the library cannot check are rejected at
    conversion time rather than trusted blindly.

Interview explanation:
    "MCP is discovery and transport; function calling is how the model asks. My bridge adapts remote
    tools to my local Tool type with an allow-list and local validation, so a remote server can't
    widen what the agent is able to do."
"""

import logging
import re
from collections.abc import Collection
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from function_calling.tool_schema import (
    MAX_DESCRIPTION_CHARS,
    Tool,
    ToolError,
    ToolFailureError,
    ToolInput,
)
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator
from jsonschema.validators import validator_for
from pydantic import ConfigDict, model_validator

from .client import McpClientError, McpConnection, McpTimeoutError

logger = logging.getLogger(__name__)

MAX_SCHEMA_CHARS = 20_000
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class RemoteToolSelectionError(ToolError):
    """A requested remote tool is missing, badly named, or has an unusable schema."""


class RemoteArgs(ToolInput):
    """Permissive base for remote tool arguments; the server's schema does the real checking."""

    model_config = ConfigDict(extra="allow", frozen=True)


@dataclass(frozen=True, slots=True)
class RemoteTool(Tool[RemoteArgs]):
    """A :class:`Tool` whose JSON Schema comes from a remote server rather than a Pydantic model.

    Attributes:
        remote_schema: The (sanitised) schema advertised to the model.
        remote_name: The tool's name on the server (``name`` may carry a prefix).
    """

    remote_schema: dict[str, Any]
    remote_name: str

    def json_schema(self) -> dict[str, Any]:
        """Return a copy of the server's schema."""
        return deepcopy(self.remote_schema)


def _problems(validator: Validator, data: dict[str, Any]) -> list[str]:
    """Describe schema violations without echoing the offending values."""
    found: list[str] = []
    for error in sorted(validator.iter_errors(data), key=lambda e: list(map(str, e.path))):
        path = ".".join(str(part) for part in error.path) or "<root>"
        if error.validator in ("required", "additionalProperties"):
            found.append(f"{path}: {error.message}")  # names fields only
        else:
            found.append(f"{path}: violates '{error.validator}'")
    return found[:10]


def _args_model(schema: dict[str, Any]) -> type[RemoteArgs]:
    """Create a Pydantic model that validates input against ``schema`` (no value echo)."""
    validator = validator_for(schema, default=Draft202012Validator)(schema)

    class SchemaCheckedArgs(RemoteArgs):
        """Remote arguments, checked against the server's JSON Schema."""

        @model_validator(mode="before")
        @classmethod
        def schema_check(cls, data: Any) -> Any:
            """Reject arguments that violate the schema (messages never contain values)."""
            if isinstance(data, dict):
                try:
                    problems = _problems(validator, data)
                except Exception as exc:  # boundary: a hostile schema must not crash the agent
                    raise ValueError(
                        "arguments could not be checked against the tool's schema"
                    ) from exc
                if problems:
                    raise ValueError("; ".join(problems))
            return data

    return SchemaCheckedArgs


def _clean_schema(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Validate and sanitise a server-supplied input schema."""
    if schema.get("type") != "object":
        raise RemoteToolSelectionError(f"tool {name!r}: input schema must be an object schema")
    if len(repr(schema)) > MAX_SCHEMA_CHARS:
        raise RemoteToolSelectionError(f"tool {name!r}: input schema is too large")
    cleaned = {k: v for k, v in schema.items() if k not in ("$schema", "title")}
    try:
        validator_for(schema, default=Draft202012Validator).check_schema(schema)
    except SchemaError as exc:
        raise RemoteToolSelectionError(f"tool {name!r}: invalid JSON Schema") from exc
    return cleaned


def _clean_description(name: str, description: str) -> str:
    text = _CONTROL.sub(" ", description).strip()
    if not text:
        return f"Remote MCP tool {name}."
    return text[:MAX_DESCRIPTION_CHARS]


def remote_tools(
    connection: McpConnection,
    *,
    allow: Collection[str],
    prefix: str = "",
    call_timeout_seconds: float | None = None,
) -> tuple[RemoteTool, ...]:
    """Wrap the allow-listed tools of a connected server as module 03 tools.

    Args:
        connection: An open :class:`McpConnection` (it must outlive the returned tools).
        allow: Server-side names of the tools the agent may use. Anything else is ignored.
        prefix: Prepended to local names (for example ``"crm_"``) to avoid collisions.
        call_timeout_seconds: Per-call timeout (defaults to the connection's).

    Returns:
        One tool per allowed name, in the order of ``allow``.

    Raises:
        RemoteToolSelectionError: If an allowed tool is not offered, its local name is invalid,
            or its schema is not a usable object schema.
    """
    offered = {t.name: t for t in connection.list_tools()}
    ignored = sorted(set(offered) - set(allow))
    if ignored:
        logger.info("ignoring %d tool(s) not on the allow-list", len(ignored))
    tools: list[RemoteTool] = []
    for remote_name in dict.fromkeys(allow):
        info = offered.get(remote_name)
        if info is None:
            raise RemoteToolSelectionError(f"server does not offer tool {remote_name!r}")
        local_name = f"{prefix}{remote_name}"
        if not _NAME.fullmatch(local_name):
            raise RemoteToolSelectionError(f"tool name {local_name!r} is not a valid local name")
        schema = _clean_schema(remote_name, info.input_schema)
        tools.append(
            RemoteTool(
                name=local_name,
                description=_clean_description(remote_name, info.description),
                input_model=_args_model(schema),
                handler=_make_handler(connection, remote_name, call_timeout_seconds),
                remote_schema=schema,
                remote_name=remote_name,
            )
        )
    return tuple(tools)


def _make_handler(connection: McpConnection, remote_name: str, timeout: float | None) -> Any:
    def handler(args: RemoteArgs) -> object:
        try:
            result = connection.call_tool(remote_name, args.model_dump(), timeout=timeout)
        except McpTimeoutError as exc:
            raise ToolFailureError("The remote tool timed out.") from exc
        except McpClientError as exc:
            logger.warning("remote tool call failed: %s", type(exc).__name__)
            raise ToolFailureError(
                "The remote tool server is unavailable or returned an error."
            ) from exc
        if result.is_error:
            raise ToolFailureError(result.text[:500] or "The remote tool reported an error.")
        return result.structured if result.structured is not None else result.text

    return handler
