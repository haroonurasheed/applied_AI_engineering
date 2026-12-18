"""Tests for the synchronous MCP connection (in-process server, real protocol, real thread)."""

import asyncio
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import StdioServerParameters, types
from mcp.server import Server
from mcp.shared.exceptions import MCPError
from mcp_helpers import RELEASE, connection, make_server
from mcp_support.client import (
    McpConnection,
    McpConnectionError,
    McpProtocolError,
    McpTimeoutError,
)


def odd_server() -> Server[Any]:
    """A server with paginated tools, mixed content and binary resources."""

    async def list_tools(ctx: Any, params: types.PaginatedRequestParams | None) -> Any:
        schema = {"type": "object", "properties": {}}
        cursor = params.cursor if params else None
        if cursor is None:
            return types.ListToolsResult(
                tools=[types.Tool(name="one", description="", input_schema=schema)], next_cursor="2"
            )
        return types.ListToolsResult(tools=[types.Tool(name="two", input_schema=schema)])

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> Any:
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text="hello"),
                types.ImageContent(type="image", data="AAAA", mime_type="image/png"),
                types.TextContent(type="text", text="y" * 500),
            ]
        )

    async def list_resources(ctx: Any, params: Any) -> Any:
        return types.ListResourcesResult(
            resources=[
                types.Resource(name="b", uri="bin://x"),
                types.Resource(name="t", uri="txt://x"),
            ]
        )

    async def read_resource(ctx: Any, params: types.ReadResourceRequestParams) -> Any:
        if params.uri == "bin://x":
            return types.ReadResourceResult(
                contents=[
                    types.BlobResourceContents(uri="bin://x", mime_type="image/png", blob="AAAA")
                ]
            )
        return types.ReadResourceResult(
            contents=[types.TextResourceContents(uri="txt://x", text="z" * 5000)]
        )

    return Server(
        "odd",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_read_resource=read_resource,
    )


def test_open_close_and_information() -> None:
    with connection() as conn:
        assert conn.server_name == "test-server"
        assert conn.instructions == "Test instructions."
    with pytest.raises(McpConnectionError, match="not open"):
        conn.list_tools()


def test_lists_and_calls_tools() -> None:
    with connection() as conn:
        names = [t.name for t in conn.list_tools()]
        assert "double" in names
        ok = conn.call_tool("double", {"n": 3})
        assert (ok.is_error, ok.structured) == (False, {"value": 6})
        bad = conn.call_tool("double", {"n": "x"})
        assert bad.is_error is True
        assert bad.structured is None


def test_concurrent_calls_from_many_threads() -> None:
    with connection() as conn:
        results: list[int] = []

        def worker(n: int) -> None:
            value = conn.call_tool("double", {"n": n}).structured
            assert value is not None
            results.append(value["value"])

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) == [n * 2 for n in range(8)]


def test_resources_and_prompts() -> None:
    with connection() as conn:
        assert conn.list_resources() == (("policy://test", "A test policy."),)
        assert conn.read_resource("policy://test") == "Policy text."
        assert conn.list_prompts() == (("greet", ("who",)),)
        assert conn.get_prompt("greet", {"who": "Bo"}) == (("user", "Say hello to Bo."),)


def test_protocol_errors_are_wrapped() -> None:
    with connection() as conn:
        with pytest.raises(McpProtocolError):
            conn.read_resource("policy://missing")
        with pytest.raises(McpProtocolError):
            conn.get_prompt("greet", {})


def test_timeout_cancels_the_request_and_the_connection_survives() -> None:
    with connection() as conn:
        with pytest.raises(McpTimeoutError):
            conn.call_tool("slow", {}, timeout=0.3)
        RELEASE.set()
        assert conn.call_tool("double", {"n": 1}).structured == {"value": 2}


def test_pagination_and_non_text_content_and_caps() -> None:
    with connection(odd_server(), max_text_chars=100) as conn:
        assert [t.name for t in conn.list_tools()] == ["one", "two"]
        result = conn.call_tool("any", {})
        assert "hello" in result.text
        assert "[image omitted]" in result.text
        assert len(result.text) <= 100
        assert result.text.endswith("[truncated]")
        assert conn.read_resource("bin://x") == "[binary resource omitted]"
        assert len(conn.read_resource("txt://x")) <= 100


def test_instructions_absent() -> None:
    with connection(odd_server()) as conn:
        assert conn.instructions is None


def test_unreachable_stdio_server() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-c", "raise SystemExit(3)"])
    with pytest.raises(McpConnectionError, match="could not connect"):
        McpConnection(params, connect_timeout_seconds=10).open()


def test_missing_executable() -> None:
    params = StdioServerParameters(command="definitely-not-a-real-command-xyz")
    with pytest.raises(McpConnectionError):
        McpConnection(params, connect_timeout_seconds=5).open()


def test_connect_timeout() -> None:
    @asynccontextmanager
    async def slow_start(server: Server[Any]) -> Any:
        await asyncio.sleep(1.5)
        yield {}

    server: Server[Any] = Server("slow", lifespan=slow_start)
    conn = McpConnection(server, connect_timeout_seconds=0.3)
    with pytest.raises(McpConnectionError, match="did not respond"):
        conn.open()


def test_cannot_open_twice_and_close_is_idempotent() -> None:
    conn = McpConnection(make_server()).open()
    with pytest.raises(McpConnectionError, match="already"):
        conn.open()
    conn.close()
    conn.close()
    with pytest.raises(McpConnectionError):
        conn.call_tool("double", {"n": 1})


def test_use_before_open() -> None:
    conn = McpConnection(make_server())
    with pytest.raises(McpConnectionError, match="not open"):
        conn.server_name  # noqa: B018
    conn.close()


@pytest.mark.parametrize("target", ["ftp://host/x", "file:///etc/passwd", "localhost:8000", ""])
def test_only_http_urls_accepted(target: str) -> None:
    with pytest.raises(ValueError, match="http"):
        McpConnection(target)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"connect_timeout_seconds": 0},
        {"call_timeout_seconds": 0},
        {"max_text_chars": 0},
    ],
)
def test_invalid_limits(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="positive"):
        McpConnection(make_server(), **kwargs)  # type: ignore[arg-type]


def test_server_crash_mid_session_is_a_connection_error() -> None:
    script = Path(__file__).with_name("stdio_env_server.py")
    params = StdioServerParameters(command=sys.executable, args=[str(script)])
    with McpConnection(params, connect_timeout_seconds=60, call_timeout_seconds=10) as conn:
        assert conn.call_tool("env", {}).is_error is False
        with pytest.raises(McpConnectionError, match="closed"):
            conn.call_tool("die", {})
        with pytest.raises(McpConnectionError):
            conn.call_tool("env", {})


def test_transport_errors_are_wrapped() -> None:
    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise anyio.ClosedResourceError

    with connection() as conn:
        assert conn._client is not None
        conn._client.call_tool = broken  # type: ignore[method-assign]
        with pytest.raises(McpConnectionError, match="transport failed"):
            conn.call_tool("double", {"n": 1})


def test_server_reported_timeout_code_is_a_timeout() -> None:
    async def timed_out(*args: Any, **kwargs: Any) -> Any:
        raise MCPError(types.REQUEST_TIMEOUT, "slow")

    with connection() as conn:
        assert conn._client is not None
        conn._client.call_tool = timed_out  # type: ignore[method-assign]
        with pytest.raises(McpTimeoutError):
            conn.call_tool("double", {"n": 1})
