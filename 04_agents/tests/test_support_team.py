"""Tests for the support-team example (offline script and live-path wiring)."""

import json

import httpx2
import pytest
from agents.agent import StopReason
from agents.examples import support_team
from llm_apis.openai_client import OpenAIClient
from pydantic import SecretStr


def test_scripted_team_end_to_end() -> None:
    adapter = support_team.scripted_adapter()
    result = support_team.build_orchestrator(adapter).run(support_team.DEFAULT_QUESTION)
    assert result.path == ("triage", "orders")
    assert result.stop_reason is StopReason.FINAL_ANSWER
    orders = result.results[1]
    assert [r.error_type for r in orders.tool_results] == [None, None, None]
    assert orders.memory == {"customer": "Ada Example, gold tier"}
    assert adapter.remaining == 0
    triage_tools = adapter.tool_names[0]
    assert "order_status" not in triage_tools  # triage has no data tools
    assert "handoff" in triage_tools


def test_each_agent_gets_only_its_own_tools() -> None:
    triage, orders, billing = support_team.build_specs()
    assert [t.name for t in triage.tools] == []
    assert [t.name for t in orders.tools] == ["customer_lookup", "order_status"]
    assert [t.name for t in billing.tools] == ["invoice_calculator"]


def test_offline_demo_runs_without_credentials(capsys: pytest.CaptureFixture[str]) -> None:
    assert support_team.main([]) == 0
    out = capsys.readouterr().out
    assert "[triage] stopped: handoff" in out
    assert "[orders] stopped: final_answer" in out
    assert "Example Freight" in out


def test_live_demo_without_key_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        support_team.main(["--provider", "openai"])
    assert info.value.code != 0
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_live_path_with_mocked_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def item(call_id: str, name: str, args: dict[str, object]) -> dict[str, object]:
        return {
            "type": "function_call",
            "id": f"fc_{call_id}",
            "call_id": call_id,
            "name": name,
            "arguments": json.dumps(args),
            "status": "completed",
        }

    def body(*items: dict[str, object]) -> dict[str, object]:
        return {
            "id": "r",
            "object": "response",
            "created_at": 1,
            "model": "m",
            "status": "completed",
            "output": list(items),
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }

    answer = {
        "type": "message",
        "id": "m1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Total: 9.99", "annotations": []}],
    }
    replies = [
        body(item("h", "handoff", {"target": "billing", "reason": "math", "summary": "x"})),
        body(answer),
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=replies.pop(0))

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = OpenAIClient(SecretStr("test-key-not-real"), "test-model", http_client=http)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(OpenAIClient, "from_config", classmethod(lambda cls, config: client))

    assert support_team.main(["--provider", "openai", "Total for one item at 9.99?"]) == 0
    out = capsys.readouterr().out
    assert "[triage] stopped: handoff" in out
    assert "[billing] stopped: final_answer" in out
    assert "Total: 9.99" in out
    assert "test-key-not-real" not in out


def test_anthropic_adapter_is_built_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from function_calling.anthropic_tool_use import AnthropicToolAdapter

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    adapter, pricing = support_team.build_live_adapter("anthropic", "responses")
    assert isinstance(adapter, AnthropicToolAdapter)
    assert adapter.model == "test-model"
    assert pricing is None
