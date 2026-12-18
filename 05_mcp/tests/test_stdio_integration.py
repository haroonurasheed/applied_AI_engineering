"""Real MCP over stdio: the server runs as a subprocess (no sockets, no network, no keys)."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from mcp import StdioServerParameters
from mcp_support.client import McpConnection
from mcp_support.examples.agent_with_mcp import server_parameters
from mcp_support.remote_tools import remote_tools


@pytest.fixture(scope="module")
def stdio_connection() -> Iterator[McpConnection]:
    with McpConnection(server_parameters(), connect_timeout_seconds=60) as conn:
        yield conn


def test_server_identity_and_inventory(stdio_connection: McpConnection) -> None:
    assert stdio_connection.server_name == "support-tools"
    names = [t.name for t in stdio_connection.list_tools()]
    assert names == ["customer_lookup", "order_status", "invoice_calculator"]
    assert stdio_connection.list_resources()[0][0] == "policy://returns"
    assert stdio_connection.list_prompts() == (("order_inquiry", ("order_id", "customer_id")),)


def test_tool_call_over_stdio(stdio_connection: McpConnection) -> None:
    result = stdio_connection.call_tool("customer_lookup", {"customer_id": "CUST-1001"})
    assert result.is_error is False
    assert result.structured is not None
    assert result.structured["name"] == "Ada Example"
    assert result.structured["email_masked"] == "a***@example.com"


def test_server_side_validation_over_stdio(stdio_connection: McpConnection) -> None:
    result = stdio_connection.call_tool("customer_lookup", {"customer_id": "CUST-1001 OR 1=1"})
    assert result.is_error is True
    assert result.text.startswith("invalid_arguments:")
    assert "1=1" not in result.text


def test_ownership_check_holds_over_stdio(stdio_connection: McpConnection) -> None:
    mine = {"order_id": "ORD-20001", "customer_id": "CUST-1001"}
    theirs = {"order_id": "ORD-20002", "customer_id": "CUST-1001"}
    assert stdio_connection.call_tool("order_status", mine).is_error is False
    assert stdio_connection.call_tool("order_status", theirs).is_error is True


def test_resource_and_prompt_over_stdio(stdio_connection: McpConnection) -> None:
    assert "30 days" in stdio_connection.read_resource("policy://returns")
    prompt = stdio_connection.get_prompt(
        "order_inquiry", {"order_id": "ORD-20001", "customer_id": "CUST-1001"}
    )
    assert prompt == (("user", "Where is order ORD-20001? My customer id is CUST-1001."),)


def test_remote_tool_wrapper_over_stdio(stdio_connection: McpConnection) -> None:
    (tool,) = remote_tools(stdio_connection, allow=["invoice_calculator"])
    assert "tax_rate_percent" in tool.json_schema()["properties"]


def test_subprocess_does_not_inherit_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_TEST_SECRET", "super-secret-value")
    script = Path(__file__).with_name("stdio_env_server.py")
    params = StdioServerParameters(command=sys.executable, args=[str(script)])
    with McpConnection(params, connect_timeout_seconds=60) as conn:
        assert conn.call_tool("env", {}).text == "<unset>"

    explicit = StdioServerParameters(
        command=sys.executable, args=[str(script)], env={"MCP_TEST_SECRET": "passed-on-purpose"}
    )
    with McpConnection(explicit, connect_timeout_seconds=60) as conn:
        assert conn.call_tool("env", {}).text == "passed-on-purpose"
