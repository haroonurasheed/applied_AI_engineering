"""Shared test helpers (loaded by ``conftest.py`` as the module ``mcp_helpers``)."""

import asyncio
import threading
from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from typing import Any, cast

from function_calling.tool_registry import ToolRegistry
from function_calling.tool_schema import Tool, ToolFailureError, ToolInput
from mcp import Client, types
from mcp.server import Server
from mcp_support.client import McpConnection
from mcp_support.server import PromptTemplate, StaticResource, create_server
from pydantic import Field


class NumArgs(ToolInput):
    """Arguments for the numeric test tools."""

    n: int = Field(ge=0, le=1000)


class NoArgs(ToolInput):
    """No arguments."""


RELEASE = threading.Event()


def _double(args: NumArgs) -> dict[str, int]:
    return {"value": args.n * 2}


def _crash(args: NumArgs) -> None:
    raise RuntimeError("secret internal detail /etc/passwd")


def _refuse(args: NumArgs) -> None:
    raise ToolFailureError("not allowed for this account")


def _big(args: NoArgs) -> str:
    return "x" * 20_000


def _as_list(args: NoArgs) -> list[int]:
    return [1, 2, 3]


def _slow(args: NoArgs) -> str:
    RELEASE.wait(5)
    return "finally"


DOUBLE = Tool("double", "Double a number.", NumArgs, _double)
CRASH = Tool("crash", "Always crashes.", NumArgs, _crash)
REFUSE = Tool("refuse", "Always refuses.", NumArgs, _refuse)
BIG = Tool("big", "Returns a huge string.", NoArgs, _big)
AS_LIST = Tool("as_list", "Returns a list.", NoArgs, _as_list)
SLOW = Tool("slow", "Blocks until released.", NoArgs, _slow)

POLICY = StaticResource("policy://test", "policy", "A test policy.", "Policy text.")
GREETING = PromptTemplate("greet", "Greet someone.", ("who",), "Say hello to {who}.")


def make_registry() -> ToolRegistry:
    """A registry with every test tool."""
    return ToolRegistry((DOUBLE, CRASH, REFUSE, BIG, AS_LIST, SLOW))


def make_server(**kwargs: Any) -> Server[Any]:
    """Build the standard test server."""
    defaults: dict[str, Any] = {
        "name": "test-server",
        "instructions": "Test instructions.",
        "resources": [POLICY],
        "prompts": [GREETING],
        "max_result_chars": 1000,
    }
    defaults.update(kwargs)
    return create_server(make_registry(), **defaults)


def run[T](coro: Awaitable[T]) -> T:
    """Run a coroutine to completion (the repo has no pytest-asyncio)."""

    async def wrapper() -> T:
        return await coro

    return asyncio.run(wrapper())


def with_client[T](server: Server[Any], action: Any) -> T:
    """Open an in-process ``Client`` on ``server`` and run ``await action(client)``.

    Exceptions are captured inside the session and re-raised outside it: letting them cross
    ``async with Client`` would wrap them in an ``ExceptionGroup``.
    """

    async def go() -> tuple[T | None, Exception | None]:
        async with Client(server) as client:
            try:
                return await action(client), None
            except Exception as exc:
                return None, exc

    result, error = run(go())
    if error is not None:
        raise error
    return cast("T", result)


@contextmanager
def connection(server: Server[Any] | None = None, **kwargs: Any) -> Iterator[McpConnection]:
    """An open :class:`McpConnection` to an in-process server; releases blocked tools on exit."""
    RELEASE.clear()
    conn = McpConnection(server or make_server(), **kwargs)
    conn.open()
    try:
        yield conn
    finally:
        RELEASE.set()
        conn.close()


def text(result: types.CallToolResult) -> str:
    """The text of the first content block of a tool result."""
    block = result.content[0]
    assert isinstance(block, types.TextContent)
    return block.text
