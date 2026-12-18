"""Tests for the runnable examples."""

import pytest
from agents.agent import StopReason
from mcp_helpers import connection
from mcp_support.examples import agent_with_mcp, support_server


def test_support_server_exposes_three_tools_a_resource_and_a_prompt() -> None:
    with connection(support_server.build_support_server()) as conn:
        assert [t.name for t in conn.list_tools()] == [
            "customer_lookup",
            "order_status",
            "invoice_calculator",
        ]
        assert "30 days" in conn.read_resource("policy://returns")
        assert conn.list_prompts()[0][0] == "order_inquiry"


def test_support_server_main_serves_stdio_and_logs_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[object] = []
    monkeypatch.setattr(support_server.anyio, "run", lambda fn, server: served.append(server))
    assert support_server.main() == 0
    assert len(served) == 1


def test_scripted_agent_run_against_an_in_process_server() -> None:
    with connection(support_server.build_support_server()) as conn:
        adapter = agent_with_mcp.scripted_adapter()
        agent_with_mcp.run_agent(conn, adapter, agent_with_mcp.DEFAULT_QUESTION)
        assert adapter.remaining == 0


def test_offline_demo_end_to_end_over_a_real_stdio_subprocess(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert agent_with_mcp.main([]) == 0
    out = capsys.readouterr().out
    assert "connected to MCP server 'support-tools'" in out
    assert "tools offered: customer_lookup, order_status, invoice_calculator" in out
    assert "mcp_order_status=ok" in out
    assert "mcp_customer_lookup=invalid_arguments" in out
    assert "mcp_invoice_calculator=unknown_tool" in out  # offered by the server, not allow-listed
    assert f"({StopReason.FINAL_ANSWER.value})" in out
    assert "Example Freight" in out


def test_live_demo_without_key_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        agent_with_mcp.main(["--provider", "anthropic"])
    assert info.value.code != 0
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_demo_reports_connection_failures_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mcp import StdioServerParameters

    monkeypatch.setattr(
        agent_with_mcp,
        "server_parameters",
        lambda: StdioServerParameters(command="definitely-not-a-real-command-xyz"),
    )
    with pytest.raises(SystemExit) as info:
        agent_with_mcp.main([])
    assert info.value.code != 0
    assert "McpConnectionError" in capsys.readouterr().err


def test_live_path_uses_the_adapter_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agents.scripted_llm import ScriptedAdapter, say

    monkeypatch.setattr(
        agent_with_mcp,
        "build_live_adapter",
        lambda provider, api: (ScriptedAdapter(say("live answer")), None),
    )
    assert agent_with_mcp.main(["--provider", "openai", "any question"]) == 0
    assert "live answer" in capsys.readouterr().out
