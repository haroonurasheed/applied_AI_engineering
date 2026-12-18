"""Support team: a triage agent routes to an orders agent or a billing agent.

Shows the module end to end with module 03's fictional tools:

* ``triage``  - no domain tools; can only hand off (to ``orders`` or ``billing``).
* ``orders``  - ``customer_lookup`` and ``order_status`` (read-only; ownership checked in the tool).
* ``billing`` - ``invoice_calculator`` (pure computation).

Offline (default): a *scripted* model plays the conversation, while everything else is the real code
(validation, executor, memory, handoff, limits, orchestrator). No keys, no network. Run from the
``04_agents`` directory::

    python -m src.examples.support_team

Live (billed) with a real model; needs keys and model names in ``.env``::

    python -m src.examples.support_team --provider anthropic "Where is ORD-20001? I am CUST-1001."
    python -m src.examples.support_team --provider openai --api chat_completions
"""

import argparse
import logging
from collections.abc import Sequence

from function_calling.anthropic_tool_use import AnthropicToolAdapter
from function_calling.examples import customer_lookup, invoice_calculator, order_status
from function_calling.execution_loop import ToolCallingAdapter
from function_calling.openai_function_calling import OpenAIToolAdapter
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.base_client import LLMError
from llm_apis.examples._common import fail, load_settings, require
from llm_apis.openai_client import OpenAIClient
from llm_apis.retry_handler import RetryPolicy
from llm_apis.token_usage import Pricing

from ..agent import Agent, AgentLimits, AgentSpec
from ..orchestrator import Orchestrator, OrchestratorResult
from ..scripted_llm import ScriptedAdapter, call, say

DEFAULT_QUESTION = "Where is order ORD-20001? My customer id is CUST-1001."


def build_specs() -> tuple[AgentSpec, AgentSpec, AgentSpec]:
    """Return the triage, orders and billing agent definitions."""
    triage = AgentSpec(
        name="triage",
        description="First contact: understands the request and routes it.",
        instructions=(
            "You route customer-support requests. You have no data tools. Immediately hand off: "
            "order or delivery questions to 'orders', invoice or price calculations to 'billing'. "
            "Put ids and amounts from the request into the handoff summary."
        ),
        handoffs={
            "orders": "the user asks about an order, delivery or a customer account",
            "billing": "the user wants an invoice total, tax or price calculation",
        },
    )
    orders = AgentSpec(
        name="orders",
        description="Looks up customers and order status.",
        instructions=(
            "You answer order and customer questions using customer_lookup and order_status. "
            "Only report what the tools return."
        ),
        tools=(customer_lookup.TOOL, order_status.TOOL),
    )
    billing = AgentSpec(
        name="billing",
        description="Calculates invoice subtotals, tax and totals.",
        instructions=(
            "You calculate invoices with invoice_calculator. Never do money arithmetic yourself."
        ),
        tools=(invoice_calculator.TOOL,),
    )
    return triage, orders, billing


def build_orchestrator(
    adapter: ToolCallingAdapter,
    *,
    limits: AgentLimits | None = None,
    pricing: Pricing | None = None,
) -> Orchestrator:
    """Wire the three agents to one adapter and return the orchestrator (entry: triage)."""
    agents = [Agent(spec, adapter, limits=limits, pricing=pricing) for spec in build_specs()]
    return Orchestrator(agents, entry="triage", max_handoffs=2)


def scripted_adapter() -> ScriptedAdapter:
    """The offline script: triage hands off, orders calls two tools in parallel, then answers."""
    return ScriptedAdapter(
        call(
            (
                "t1",
                "handoff",
                {
                    "target": "orders",
                    "reason": "Delivery question",
                    "summary": "Order ORD-20001, customer CUST-1001.",
                },
            )
        ),
        call(
            ("c1", "order_status", {"order_id": "ORD-20001", "customer_id": "CUST-1001"}),
            ("c2", "customer_lookup", {"customer_id": "CUST-1001"}),
            ("c3", "memory_write", {"key": "customer", "value": "Ada Example, gold tier"}),
        ),
        say("Order ORD-20001 has shipped via Example Freight; delivery is expected on 2026-01-08."),
    )


def build_live_adapter(provider: str, api: str) -> tuple[ToolCallingAdapter, Pricing | None]:
    """Build a module 03 adapter from the environment (exits cleanly if not configured)."""
    settings = load_settings()
    config = require(settings, provider)
    policy = RetryPolicy(max_retries=settings.llm_max_retries)
    if provider == "openai":
        openai_client = OpenAIClient.from_config(config)
        adapter: ToolCallingAdapter = OpenAIToolAdapter(
            openai_client,
            api="chat_completions" if api == "chat_completions" else "responses",
            retry_policy=policy,
        )
    else:
        adapter = AnthropicToolAdapter(AnthropicClient.from_config(config), retry_policy=policy)
    return adapter, config.pricing


def print_result(result: OrchestratorResult) -> None:
    """Print the trace (agents, steps, tools, outcomes), the answer and the usage."""
    print("--- trace ---")
    for agent_result in result.results:
        print(f"[{agent_result.agent}] stopped: {agent_result.stop_reason.value}")
        for step in agent_result.steps:
            outcomes = ", ".join(f"{n}={'ok' if e is None else e}" for n, e in step.outcomes)
            print(f"  step {step.index}: {outcomes or 'no tool calls'}")
        if agent_result.handoff is not None:
            print(f"  handoff -> {agent_result.handoff.target}: {agent_result.handoff.reason}")
        if agent_result.memory:
            print(f"  memory: {dict(agent_result.memory)}")
    print(f"\n--- answer ({result.stop_reason.value}) ---\n{result.text}")
    usage = result.usage
    tokens = (
        "not reported" if usage is None else f"{usage.input_tokens} in, {usage.output_tokens} out"
    )
    print(f"\ntokens (reported): {tokens}")
    if result.cost is not None:
        print(f"est. cost: ${result.cost:.6f}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline scripted demo, or the live team when ``--provider`` is given."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--provider", choices=["openai", "anthropic"], help="run live (billed)")
    parser.add_argument("--api", choices=["responses", "chat_completions"], default="responses")
    args = parser.parse_args(argv)

    if args.provider is None:
        print("Offline demo: a scripted model plays the conversation; everything else is real.\n")
        print_result(build_orchestrator(scripted_adapter()).run(DEFAULT_QUESTION))
        return 0

    adapter, pricing = build_live_adapter(args.provider, args.api)
    logging.getLogger().setLevel(logging.WARNING)
    orchestrator = build_orchestrator(adapter, pricing=pricing)
    try:
        result = orchestrator.run(args.question)
    except LLMError as exc:
        fail(f"{type(exc).__name__}: {exc}")
    print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
