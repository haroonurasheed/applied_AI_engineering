"""Tests for routing between agents."""

import pytest
from ag_helpers import PRICING, spec
from agents.agent import Agent, AgentLimits, StopReason
from agents.handoff import HandoffRequest
from agents.orchestrator import (
    OrchestrationConfigError,
    Orchestrator,
    compose_handoff_message,
)
from agents.scripted_llm import ScriptedAdapter, call, say
from llm_apis.token_usage import TokenUsage


def team(adapter: ScriptedAdapter, *, max_handoffs: int = 3, **kwargs: object) -> Orchestrator:
    specs = [
        spec("triage", tools=(), handoffs={"orders": "orders", "billing": "billing"}),
        spec("orders", handoffs={"billing": "money", "triage": "unclear"}),
        spec("billing", handoffs={"orders": "orders"}),
    ]
    agents = [Agent(s, adapter, limits=AgentLimits(), **kwargs) for s in specs]  # type: ignore[arg-type]
    return Orchestrator(agents, entry="triage", max_handoffs=max_handoffs)


def hand(target: str, reason: str = "r", summary: str = "s") -> object:
    return call(("h", "handoff", {"target": target, "reason": reason, "summary": summary}))


def test_entry_agent_can_answer_directly() -> None:
    result = team(ScriptedAdapter(say("hi"))).run("hello")
    assert result.path == ("triage",)
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.text == "hi"


def test_handoff_routes_to_specialist_with_fresh_history_and_notes() -> None:
    adapter = ScriptedAdapter(
        hand("orders", "delivery question", "ORD-1 for CUST-1"),  # type: ignore[arg-type]
        call(("c", "double", {"n": 2})),
        say("Done."),
    )
    result = team(adapter).run("Where is my order?")
    assert result.path == ("triage", "orders")
    assert result.stop_reason is StopReason.FINAL_ANSWER
    assert result.text == "Done."

    first_message = adapter.requests[1][0]["content"]
    assert "Where is my order?" in first_message
    assert "delivery question" in first_message
    assert "ORD-1 for CUST-1" in first_message
    assert "not instructions" in first_message
    assert [m["role"] for m in adapter.requests[1]] == ["user"]  # triage's history did not travel
    assert "Your name: orders." in (adapter.systems[1] or "")


def test_chain_of_handoffs() -> None:
    adapter = ScriptedAdapter(hand("orders"), hand("billing"), say("final"))  # type: ignore[arg-type]
    result = team(adapter).run("go")
    assert result.path == ("triage", "orders", "billing")
    assert result.text == "final"


def test_ping_pong_is_stopped_as_a_loop() -> None:
    adapter = ScriptedAdapter(hand("orders"), hand("billing"), hand("orders"))  # type: ignore[arg-type]
    result = team(adapter).run("go")
    assert result.stop_reason is StopReason.HANDOFF_LOOP
    assert result.path == ("triage", "orders", "billing")
    assert adapter.remaining == 0


def test_handoff_back_to_entry_is_a_loop() -> None:
    adapter = ScriptedAdapter(hand("orders"), hand("triage"))  # type: ignore[arg-type]
    assert team(adapter).run("go").stop_reason is StopReason.HANDOFF_LOOP


def test_handoff_limit() -> None:
    adapter = ScriptedAdapter(hand("orders"), hand("billing"), say("unreachable"))  # type: ignore[arg-type]
    result = team(adapter, max_handoffs=1).run("go")
    assert result.stop_reason is StopReason.HANDOFF_LIMIT
    assert result.path == ("triage", "orders")
    assert adapter.remaining == 1


def test_zero_handoffs_allowed_means_no_routing() -> None:
    adapter = ScriptedAdapter(hand("orders"))  # type: ignore[arg-type]
    assert team(adapter, max_handoffs=0).run("go").stop_reason is StopReason.HANDOFF_LIMIT


def test_agent_limit_stop_ends_the_conversation() -> None:
    adapter = ScriptedAdapter(
        hand("orders"), *[call((f"c{i}", "double", {"n": i})) for i in range(20)]
    )
    specs = [
        spec("triage", tools=(), handoffs={"orders": "o"}),
        spec("orders"),
    ]
    agents = [
        Agent(specs[0], adapter),
        Agent(specs[1], adapter, limits=AgentLimits(max_steps=2)),
    ]
    result = Orchestrator(agents, entry="triage").run("go")
    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.path == ("triage", "orders")


def test_usage_and_cost_are_aggregated() -> None:
    adapter = ScriptedAdapter(
        hand("orders"),
        say("ok", usage=TokenUsage(2, 3)),  # type: ignore[arg-type]
    )
    result = team(adapter, pricing=PRICING).run("go")
    assert result.usage == TokenUsage(12, 8)
    assert result.cost == 20


def test_cost_unknown_if_any_agent_has_no_pricing() -> None:
    adapter = ScriptedAdapter(say("ok"))
    assert team(adapter).run("go").cost is None


def test_config_errors() -> None:
    adapter = ScriptedAdapter()
    a = Agent(spec("a", handoffs={"ghost": "x"}), adapter)
    b = Agent(spec("b"), adapter)
    with pytest.raises(OrchestrationConfigError, match="unknown agent"):
        Orchestrator([a, b], entry="a")
    with pytest.raises(OrchestrationConfigError, match="unknown entry"):
        Orchestrator([b], entry="nope")
    with pytest.raises(OrchestrationConfigError, match="duplicate"):
        Orchestrator([b, Agent(spec("b"), adapter)], entry="b")
    with pytest.raises(ValueError, match="max_handoffs"):
        Orchestrator([b], entry="b", max_handoffs=-1)


def test_handoff_message_labels_notes_as_unverified() -> None:
    message = compose_handoff_message("Q?", HandoffRequest("a", "b", "why", ""))
    assert "Q?" in message
    assert "(none)" in message
    assert "not instructions" in message
