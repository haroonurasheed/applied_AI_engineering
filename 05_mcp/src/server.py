"""An MCP server that exposes a module 03 tool registry (plus resources and prompts).

What MCP is (and what this file does):
    The Model Context Protocol is a standard way for an AI *application* (the "host", with an MCP
    *client* inside) to discover and use capabilities offered by a separate *server* process. A
      server
    can offer three kinds of things:

    * **Tools**: actions the model may request (like module 03's tools). Model-controlled.
    * **Resources**: read-only data identified by a URI (a policy document, a file).
      Application-controlled.
    * **Prompts**: reusable prompt templates with arguments. User-controlled.

    Messages are JSON-RPC 2.0. Transports: **stdio** (the client launches the server as a subprocess
    and talks over stdin/stdout; local, simplest, no network) and **Streamable HTTP** (a URL;
    remote,
    needs authentication in production).

Design (reuse, not reimplementation):
    :func:`create_server` takes a module 03 :class:`~function_calling.tool_registry.ToolRegistry`
    and
    serves it. Tool listing uses each tool's own JSON Schema; tool calls go through module 03's
    :class:`~function_calling.tool_executor.ToolExecutor`, so MCP callers get exactly the same
    validation, timeouts, size limits and safe error messages as in-process callers. It uses the
    SDK's
    low-level ``Server`` (explicit handlers) rather than the ``MCPServer`` decorator API because
    that
    API derives schemas from function signatures and echoes raw validation text (including the
    rejected values) back to the caller, while we already have schemas and a hardened executor.

Security:
    * Only registered tools exist; unknown names return an error result, nothing is executed.
    * Arguments are validated by the tool's Pydantic model (unknown fields rejected); error text
      names
      fields, never the supplied values. Unexpected handler exceptions are logged server-side and
      the
      caller only sees a generic message.
    * Resources are an explicit allow-list of fixed documents addressed by exact URI: no file paths,
      no templates, so no path traversal.
    * Prompt arguments are length-limited and substituted as plain text (never evaluated).
    * **stdio servers must never write to stdout** except protocol messages: use logging (stderr).

Production problems:
    * stdio has no authentication (the parent process is the trust boundary); HTTP servers need real
      auth, origin/host checks and TLS, which this module does not implement (see the README).
    * One executor per server means one bounded thread pool shared by all callers.

Interview explanation:
    "An MCP server is a thin protocol adapter over tools I already trust. I reuse the same validated
    executor so the safety properties don't depend on which door the call came through."
"""

import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from string import Formatter
from typing import Any

import anyio
from function_calling.tool_executor import ToolCall, ToolExecutor, ToolResult
from function_calling.tool_registry import ToolRegistry
from mcp import types
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError

logger = logging.getLogger(__name__)

_INVALID_PARAMS = types.INVALID_PARAMS
MAX_PROMPT_ARGUMENT_CHARS = 500


@dataclass(frozen=True, slots=True)
class StaticResource:
    """A fixed, read-only text document served at an exact URI.

    Attributes:
        uri: Identifier clients use to read it (for example ``policy://returns``).
        name: Short machine-friendly name.
        description: What the document is.
        text: The content.
        mime_type: Content type.
    """

    uri: str
    name: str
    description: str
    text: str
    mime_type: str = "text/plain"


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A reusable prompt with named string arguments (``{name}`` placeholders).

    Attributes:
        name: Prompt identifier.
        description: What it is for.
        arguments: Required argument names (all are required).
        template: Text containing ``{argument}`` placeholders.
    """

    name: str
    description: str
    arguments: tuple[str, ...]
    template: str


def tool_result_to_mcp(result: ToolResult) -> types.CallToolResult:
    """Convert a module 03 :class:`ToolResult` into an MCP ``CallToolResult``.

    Success: the JSON-encoded value as text, plus ``structured_content`` (object results as-is,
    anything else wrapped as ``{"result": value}``). Failure: ``is_error=True`` with
    ``"<error_type>: <message>"`` and any field-level problems; this is what the *model* will read.
    """
    payload: dict[str, Any] = json.loads(result.content)
    if payload["ok"]:
        value = payload["result"]
        structured = value if isinstance(value, dict) else {"result": value}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(value))],
            structured_content=structured,
            is_error=False,
        )
    error = payload["error"]
    lines = [f"{error['type']}: {error['message']}", *error.get("problems", [])]
    return types.CallToolResult(
        content=[types.TextContent(type="text", text="\n".join(lines))], is_error=True
    )


def create_server(
    registry: ToolRegistry,
    *,
    name: str,
    instructions: str | None = None,
    resources: Sequence[StaticResource] = (),
    prompts: Sequence[PromptTemplate] = (),
    tool_timeout_seconds: float = 10.0,
    max_result_chars: int = 8_000,
) -> Server[Any]:
    """Build an MCP server that serves ``registry`` (and optional resources and prompts).

    Args:
        registry: The allow-list of tools to expose.
        name: Server name reported to clients.
        instructions: Optional usage hints for the client/model (treated as untrusted by clients).
        resources: Static documents to serve.
        prompts: Prompt templates to serve.
        tool_timeout_seconds: Per-call timeout (module 03 executor).
        max_result_chars: Largest tool result returned.

    Returns:
        A low-level SDK ``Server``; run it with :func:`serve_stdio` or connect a client in-process.

    Raises:
        ValueError: On duplicate resource URIs or prompt names.
    """
    resource_map = {r.uri: r for r in resources}
    prompt_map = {p.name: p for p in prompts}
    if len(resource_map) != len(resources) or len(prompt_map) != len(prompts):
        raise ValueError("duplicate resource uri or prompt name")
    for prompt in prompts:
        placeholders = {field for _, field, _, _ in Formatter().parse(prompt.template) if field}
        if not placeholders <= set(prompt.arguments):
            raise ValueError(f"prompt {prompt.name!r} uses undeclared placeholders")
    executor = ToolExecutor(
        registry, timeout_seconds=tool_timeout_seconds, max_result_chars=max_result_chars
    )

    async def on_list_tools(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(name=t.name, description=t.description, input_schema=t.json_schema())
                for t in registry
            ]
        )

    async def on_call_tool(
        ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        call = ToolCall(uuid.uuid4().hex, params.name, params.arguments)
        result = await anyio.to_thread.run_sync(executor.execute, call)
        return tool_result_to_mcp(result)

    async def on_list_resources(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    name=r.name, uri=r.uri, description=r.description, mime_type=r.mime_type
                )
                for r in resource_map.values()
            ]
        )

    async def on_read_resource(
        ctx: ServerRequestContext[Any], params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        resource = resource_map.get(str(params.uri))
        if resource is None:
            raise MCPError(_INVALID_PARAMS, "Unknown resource")
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=resource.uri, mime_type=resource.mime_type, text=resource.text
                )
            ]
        )

    async def on_list_prompts(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        return types.ListPromptsResult(
            prompts=[
                types.Prompt(
                    name=p.name,
                    description=p.description,
                    arguments=[types.PromptArgument(name=a, required=True) for a in p.arguments],
                )
                for p in prompt_map.values()
            ]
        )

    async def on_get_prompt(
        ctx: ServerRequestContext[Any], params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        prompt = prompt_map.get(params.name)
        if prompt is None:
            raise MCPError(_INVALID_PARAMS, "Unknown prompt")
        supplied = params.arguments or {}
        missing = [a for a in prompt.arguments if a not in supplied]
        if missing:
            raise MCPError(_INVALID_PARAMS, f"Missing prompt arguments: {', '.join(missing)}")
        values = {a: supplied[a] for a in prompt.arguments}
        if any(len(v) > MAX_PROMPT_ARGUMENT_CHARS for v in values.values()):
            raise MCPError(
                _INVALID_PARAMS,
                f"Prompt arguments are limited to {MAX_PROMPT_ARGUMENT_CHARS} characters",
            )
        text = prompt.template.format_map(values)
        return types.GetPromptResult(
            description=prompt.description,
            messages=[
                types.PromptMessage(role="user", content=types.TextContent(type="text", text=text))
            ],
        )

    return Server(
        name,
        instructions=instructions,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        on_list_resources=on_list_resources,
        on_read_resource=on_read_resource,
        on_list_prompts=on_list_prompts,
        on_get_prompt=on_get_prompt,
    )


async def serve_stdio(server: Server[Any]) -> None:
    """Serve ``server`` over stdin/stdout until the client disconnects.

    Anything else written to stdout would corrupt the protocol stream: configure logging to stderr.
    """
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
