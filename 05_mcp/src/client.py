"""A synchronous MCP client connection for agents.

What it is:
    :class:`McpConnection` connects to one MCP server (an in-process server for tests, a stdio
    subprocess, or an ``http(s)`` URL) and exposes blocking methods: list/call tools, read
    resources,
    get prompts.

Why a background thread:
    The official SDK client is ``async``; module 03's executor (and so module 04's agents) call tool
    handlers synchronously from worker threads. The connection owns one dedicated event-loop thread
    for the lifetime of the session (the SDK requires a session to be entered and exited by the same
    task), and every blocking call is a ``run_coroutine_threadsafe`` with a hard timeout. A call
    that
    times out is cancelled in the loop, so it does not pile up.

Security (the client is where MCP risk concentrates):
    * **A server is not trusted.** Tool descriptions, instructions, resource text and results are
      untrusted data (they can carry prompt injection or "tool poisoning"). Sizes are capped and
      non-text content is replaced with a placeholder; nothing is ever executed.
    * Sampling, elicitation and roots callbacks are *not* registered, so a server cannot make this
      client call a model, ask the user questions or read local roots.
    * stdio servers are launched with the SDK's minimal environment (``PATH`` etc.), **not** your
      full
      environment, so API keys are not handed to the subprocess unless you pass ``env`` explicitly.
    * URL targets must be ``http://`` or ``https://``; use ``https`` and authentication for anything
      beyond localhost (authentication is outside this module's scope; see the README).
    * Errors are mapped to a small exception hierarchy whose messages never contain arguments.

Interview explanation:
    "The MCP client is the trust boundary. I treat everything the server says as data, cap it,
    allow-list
    what the agent may use (see ``remote_tools``), and keep the session on its own loop thread so
    the
    synchronous agent code stays simple."
"""

import asyncio
import concurrent.futures
import logging
import threading
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import anyio
from function_calling.tool_schema import ToolError
from mcp import Client, StdioServerParameters, types
from mcp.server import Server
from mcp.shared.exceptions import MCPError

logger = logging.getLogger(__name__)

_MAX_PAGES = 10
_TRUNCATED = "\n[truncated]"


class McpClientError(ToolError):
    """Base class for MCP client failures."""


class McpConnectionError(McpClientError):
    """The server could not be reached, the session is closed, or the transport failed."""


class McpTimeoutError(McpClientError):
    """A request did not complete in time (it was cancelled)."""


class McpProtocolError(McpClientError):
    """The server answered with a protocol-level error (for example an unknown resource)."""


@dataclass(frozen=True, slots=True)
class RemoteToolInfo:
    """A tool as advertised by a server (untrusted).

    Attributes:
        name: Tool name.
        description: Description text (untrusted).
        input_schema: JSON Schema for the arguments (untrusted).
    """

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RemoteCallResult:
    """Outcome of ``tools/call`` reduced to what an agent needs.

    Attributes:
        is_error: Whether the server flagged the call as failed.
        text: Concatenated text content (capped); non-text blocks become placeholders.
        structured: ``structured_content`` if the server returned an object.
    """

    is_error: bool
    text: str
    structured: dict[str, Any] | None


Target = Server[Any] | StdioServerParameters | str


def _cap(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - len(_TRUNCATED)] + _TRUNCATED


def _text_of(blocks: list[Any], limit: int) -> str:
    parts = [
        b.text if isinstance(b, types.TextContent) else f"[{getattr(b, 'type', 'unknown')} omitted]"
        for b in blocks
    ]
    return _cap("\n".join(parts), limit)


class McpConnection:
    """One live session to an MCP server, usable from any thread."""

    def __init__(
        self,
        target: Target,
        *,
        connect_timeout_seconds: float = 15.0,
        call_timeout_seconds: float = 10.0,
        max_text_chars: int = 8_000,
    ) -> None:
        """Configure (but do not open) a connection.

        Args:
            target: An in-process ``Server``, ``StdioServerParameters`` (subprocess) or an
                ``http(s)://`` URL (Streamable HTTP).
            connect_timeout_seconds: Time allowed to start and initialise the session.
            call_timeout_seconds: Default per-request timeout.
            max_text_chars: Cap on any text returned to the caller.

        Raises:
            ValueError: On a non-http(s) URL or a non-positive limit.
        """
        if isinstance(target, str) and not target.startswith(("http://", "https://")):
            raise ValueError("a URL target must start with http:// or https://")
        if connect_timeout_seconds <= 0 or call_timeout_seconds <= 0 or max_text_chars < 1:
            raise ValueError("timeouts and max_text_chars must be positive")
        self._target = target
        self._connect_timeout = connect_timeout_seconds
        self._call_timeout = call_timeout_seconds
        self._max_chars = max_text_chars
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._client: Client | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------------------------------

    def open(self) -> Self:
        """Start the session thread and initialise the connection.

        Raises:
            McpConnectionError: If already open, or the server cannot be reached in time.
        """
        with self._lock:
            if self._thread is not None:
                raise McpConnectionError("connection is already open or was closed")
            self._thread = threading.Thread(
                target=self._thread_main, name="mcp-client", daemon=True
            )
            self._thread.start()
        if not self._ready.wait(self._connect_timeout):
            self.close()
            raise McpConnectionError(
                f"MCP server did not respond within {self._connect_timeout:g}s"
            )
        if self._startup_error is not None:
            error = self._startup_error
            self.close()
            raise McpConnectionError(
                f"could not connect to MCP server ({type(error).__name__})"
            ) from error
        return self

    def close(self) -> None:
        """Close the session and stop the thread (idempotent)."""
        loop, stop, thread = self._loop, self._stop, self._thread
        if loop is not None and stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:  # pragma: no cover - race: loop closed between the check and call
                logger.debug("event loop already closed")
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
        self._client = None

    def __enter__(self) -> Self:
        """Open the connection."""
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the connection."""
        self.close()

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._session())
        except Exception as exc:  # pragma: no cover - last resort: surface it via open()
            self._startup_error = self._startup_error or exc
        finally:
            self._ready.set()

    async def _session(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        try:
            async with Client(self._target, read_timeout_seconds=self._call_timeout) as client:
                self._client = client
                self._ready.set()
                await self._stop.wait()
        except Exception as exc:
            if not self._ready.is_set():
                self._startup_error = exc
            else:
                logger.warning("MCP session ended with %s", type(exc).__name__)
        finally:
            self._client = None

    # -- helpers ---------------------------------------------------------------------------------

    def _call[T](self, make: Awaitable[T], timeout: float | None) -> T:
        loop = self._loop
        if loop is None or self._client is None or loop.is_closed():
            raise McpConnectionError("connection is not open")
        limit = timeout if timeout is not None else self._call_timeout
        future: concurrent.futures.Future[T] = asyncio.run_coroutine_threadsafe(_await(make), loop)
        try:
            return future.result(limit)
        except (TimeoutError, concurrent.futures.TimeoutError) as exc:
            future.cancel()
            raise McpTimeoutError(f"MCP request timed out after {limit:g}s") from exc
        except MCPError as exc:
            if exc.code == types.CONNECTION_CLOSED:
                raise McpConnectionError("MCP server closed the connection") from exc
            if exc.code == types.REQUEST_TIMEOUT:
                raise McpTimeoutError("MCP server reported a request timeout") from exc
            raise McpProtocolError(f"MCP server returned an error (code {exc.code})") from exc
        except (
            OSError,
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            anyio.EndOfStream,
        ) as exc:
            raise McpConnectionError(f"MCP transport failed ({type(exc).__name__})") from exc

    def _require_client(self) -> Client:
        if self._client is None:
            raise McpConnectionError("connection is not open")
        return self._client

    # -- information -----------------------------------------------------------------------------

    @property
    def server_name(self) -> str:
        """Name the server reported (untrusted)."""
        info = self._require_client().server_info
        return info.name if info is not None else "unknown"

    @property
    def instructions(self) -> str | None:
        """Server-supplied usage hints (untrusted; never put them in a system prompt)."""
        text = self._require_client().instructions
        return None if text is None else _cap(text, self._max_chars)

    # -- tools -----------------------------------------------------------------------------------

    def list_tools(self) -> tuple[RemoteToolInfo, ...]:
        """List every tool the server advertises (bounded pagination)."""
        client = self._require_client()
        found: list[RemoteToolInfo] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            page = self._call(client.list_tools(cursor=cursor), None)
            found.extend(
                RemoteToolInfo(t.name, t.description or "", dict(t.input_schema))
                for t in page.tools
            )
            cursor = page.next_cursor
            if cursor is None:
                break
        return tuple(found)

    def call_tool(
        self, name: str, arguments: Mapping[str, Any], *, timeout: float | None = None
    ) -> RemoteCallResult:
        """Call a tool on the server.

        Raises:
            McpTimeoutError: On timeout (the request is cancelled).
            McpConnectionError: On transport failure or a closed connection.
            McpProtocolError: On a protocol-level error.
        """
        client = self._require_client()
        result = self._call(client.call_tool(name, dict(arguments)), timeout)
        structured = result.structured_content
        return RemoteCallResult(
            is_error=bool(result.is_error),
            text=_text_of(list(result.content), self._max_chars),
            structured=dict(structured) if isinstance(structured, dict) else None,
        )

    # -- resources and prompts -------------------------------------------------------------------

    def list_resources(self) -> tuple[tuple[str, str], ...]:
        """Return ``(uri, description)`` for each advertised resource."""
        page = self._call(self._require_client().list_resources(), None)
        return tuple((str(r.uri), r.description or "") for r in page.resources)

    def read_resource(self, uri: str) -> str:
        """Read a resource as text (binary content is replaced by a placeholder; text is capped).

        Raises:
            McpProtocolError: If the server does not know the URI.
        """
        result = self._call(self._require_client().read_resource(uri), None)
        parts = [
            c.text if isinstance(c, types.TextResourceContents) else "[binary resource omitted]"
            for c in result.contents
        ]
        return _cap("\n".join(parts), self._max_chars)

    def list_prompts(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Return ``(name, argument_names)`` for each advertised prompt."""
        page = self._call(self._require_client().list_prompts(), None)
        return tuple((p.name, tuple(a.name for a in p.arguments or [])) for p in page.prompts)

    def get_prompt(self, name: str, arguments: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
        """Render a prompt and return ``(role, text)`` messages (untrusted text, capped)."""
        result = self._call(self._require_client().get_prompt(name, dict(arguments)), None)
        return tuple((m.role, _text_of([m.content], self._max_chars)) for m in result.messages)


async def _await[T](awaitable: Awaitable[T]) -> T:
    """Adapt any awaitable to a coroutine for ``run_coroutine_threadsafe``."""
    return await awaitable
