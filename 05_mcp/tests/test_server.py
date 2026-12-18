"""Tests for the MCP server over a module 03 registry (in-process, real protocol)."""

import json
from typing import Any

import pytest
from function_calling.tool_executor import ToolResult
from mcp import Client, types
from mcp.shared.exceptions import MCPError
from mcp_helpers import GREETING, POLICY, make_registry, make_server, text, with_client
from mcp_support.server import PromptTemplate, StaticResource, create_server, tool_result_to_mcp


def test_lists_every_registered_tool_with_its_own_schema() -> None:
    result = with_client(make_server(), lambda c: c.list_tools())
    registry = make_registry()
    assert [t.name for t in result.tools] == list(registry.names())
    double = next(t for t in result.tools if t.name == "double")
    assert double.input_schema == registry.get("double").json_schema()
    assert double.description == "Double a number."


def test_call_success_returns_text_and_structured_content() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("double", {"n": 4}))
    assert result.is_error is False
    assert json.loads(text(result)) == {"value": 8}
    assert result.structured_content == {"value": 8}


def test_non_object_results_are_wrapped() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("as_list", {}))
    assert result.structured_content == {"result": [1, 2, 3]}
    assert json.loads(text(result)) == [1, 2, 3]


def test_invalid_arguments_are_errors_that_never_echo_values() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("double", {"n": "SECRET-VALUE"}))
    assert result.is_error is True
    assert text(result).startswith("invalid_arguments:")
    assert "SECRET-VALUE" not in text(result)
    assert "n:" in text(result)


@pytest.mark.parametrize("arguments", [{}, {"n": -1}, {"n": 1, "extra": True}, {"n": 10_000}])
def test_other_invalid_arguments(arguments: dict[str, object]) -> None:
    result = with_client(make_server(), lambda c: c.call_tool("double", arguments))
    assert result.is_error is True
    assert text(result).startswith("invalid_arguments:")


def test_unknown_tool_is_an_error_and_nothing_runs() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("rm_rf", {}))
    assert result.is_error is True
    assert text(result).startswith("unknown_tool:")


def test_internal_errors_are_hidden() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("crash", {"n": 1}))
    assert result.is_error is True
    assert "/etc/passwd" not in text(result)
    assert text(result).startswith("tool_error:")


def test_tool_failure_message_is_passed_on() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("refuse", {"n": 1}))
    assert "not allowed for this account" in text(result)
    assert result.is_error is True


def test_oversized_results_are_rejected() -> None:
    result = with_client(make_server(), lambda c: c.call_tool("big", {}))
    assert result.is_error is True
    assert text(result).startswith("result_too_large:")


def test_server_reports_name_and_instructions() -> None:
    async def action(client: Client) -> tuple[str, str | None]:
        assert client.server_info is not None
        return client.server_info.name, client.instructions

    assert with_client(make_server(), action) == ("test-server", "Test instructions.")


def test_resources() -> None:
    listed = with_client(make_server(), lambda c: c.list_resources())
    assert [(str(r.uri), r.mime_type) for r in listed.resources] == [
        ("policy://test", "text/plain")
    ]
    read = with_client(make_server(), lambda c: c.read_resource("policy://test"))
    content = read.contents[0]
    assert isinstance(content, types.TextResourceContents)
    assert content.text == "Policy text."


@pytest.mark.parametrize("uri", ["policy://other", "file:///etc/passwd", "policy://test/../x", ""])
def test_unknown_resources_are_protocol_errors(uri: str) -> None:
    with pytest.raises(MCPError):
        with_client(make_server(), lambda c: c.read_resource(uri))


def test_prompts() -> None:
    listed = with_client(make_server(), lambda c: c.list_prompts())
    assert listed.prompts[0].name == "greet"
    assert [a.name for a in listed.prompts[0].arguments or []] == ["who"]
    got = with_client(make_server(), lambda c: c.get_prompt("greet", {"who": "Ada"}))
    message = got.messages[0].content
    assert isinstance(message, types.TextContent)
    assert message.text == "Say hello to Ada."


def test_prompt_arguments_are_plain_text_not_templates() -> None:
    got = with_client(make_server(), lambda c: c.get_prompt("greet", {"who": "{who.__class__}"}))
    message = got.messages[0].content
    assert isinstance(message, types.TextContent)
    assert message.text == "Say hello to {who.__class__}."


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("nope", {"who": "x"}), ("greet", {}), ("greet", {"who": "x" * 501})],
)
def test_bad_prompt_requests(name: str, arguments: dict[str, str]) -> None:
    with pytest.raises(MCPError):
        with_client(make_server(), lambda c: c.get_prompt(name, arguments))


def test_construction_errors() -> None:
    registry = make_registry()
    with pytest.raises(ValueError, match="duplicate"):
        create_server(registry, name="s", resources=[POLICY, POLICY])
    with pytest.raises(ValueError, match="duplicate"):
        create_server(registry, name="s", prompts=[GREETING, GREETING])
    bad = PromptTemplate("p", "d", ("a",), "uses {b}")
    with pytest.raises(ValueError, match="undeclared"):
        create_server(registry, name="s", prompts=[bad])
    assert StaticResource("a://b", "n", "d", "t").mime_type == "text/plain"


def test_tool_result_conversion_for_failures_with_problems() -> None:
    payload = {
        "ok": False,
        "error": {"type": "invalid_arguments", "message": "bad", "problems": ["n: too small"]},
    }
    converted = tool_result_to_mcp(
        ToolResult("c", "t", False, json.dumps(payload), "invalid_arguments")
    )
    assert converted.is_error is True
    assert text(converted) == "invalid_arguments: bad\nn: too small"


def test_serve_stdio_runs_until_the_client_disconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import asynccontextmanager

    import anyio
    from mcp_helpers import run
    from mcp_support import server as server_module

    @asynccontextmanager
    async def fake_stdio():  # type: ignore[no-untyped-def]
        client_to_server_send, client_to_server_read = anyio.create_memory_object_stream[Any](1)
        server_to_client_send, server_to_client_read = anyio.create_memory_object_stream[Any](1)
        await client_to_server_send.aclose()  # the client "disconnects" immediately
        async with server_to_client_read, client_to_server_read, server_to_client_send:
            yield client_to_server_read, server_to_client_send

    monkeypatch.setattr(server_module, "stdio_server", fake_stdio)
    run(server_module.serve_stdio(make_server()))
