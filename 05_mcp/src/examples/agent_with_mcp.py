"""An agent whose tools come from a real MCP server over stdio.

Offline (default): launches ``support_server`` as a subprocess (real MCP over stdin/stdout), lists
its
tools/resources/prompts, builds a module 04 agent from an **allow-list** of the remote tools, and
lets a
*scripted* model drive it. No keys, no network. From the ``05_mcp`` directory::

    python -m src.examples.agent_with_mcp

Live (billed): the same agent with a real model; needs keys and model names in ``.env``::

    python -m src.examples.agent_with_mcp --provider anthropic "Where is ORD-20001? I am CUST-1001."
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from agents.agent import Agent, AgentSpec
from agents.examples.support_team import build_live_adapter
from agents.scripted_llm import ScriptedAdapter, call, say
from function_calling.execution_loop import ToolCallingAdapter
from llm_apis.base_client import LLMError
from llm_apis.examples._common import fail
from mcp import StdioServerParameters

from ..client import McpClientError, McpConnection
from ..remote_tools import RemoteToolSelectionError, remote_tools

MODULE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_QUESTION = "Where is order ORD-20001? My customer id is CUST-1001."
ALLOWED_TOOLS = ("order_status", "customer_lookup")  # the server also offers invoice_calculator


def server_parameters() -> StdioServerParameters:
    """How to launch the example server: this interpreter, from the module directory."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.examples.support_server"],
        cwd=MODULE_DIR,
    )


def scripted_adapter() -> ScriptedAdapter:
    """The offline script: two remote tool calls (one is rejected locally), then an answer."""
    return ScriptedAdapter(
        call(
            ("c1", "mcp_order_status", {"order_id": "ORD-20001", "customer_id": "CUST-1001"}),
            ("c2", "mcp_customer_lookup", {"customer_id": "CUST-1001 OR 1=1"}),
            ("c3", "mcp_invoice_calculator", {"items": [], "tax_rate_percent": 0}),
        ),
        say("Order ORD-20001 has shipped via Example Freight; delivery is expected on 2026-01-08."),
    )


def run_agent(connection: McpConnection, adapter: ToolCallingAdapter, question: str) -> None:
    """Build the agent from allow-listed remote tools, run it and print the trace."""
    tools = remote_tools(connection, allow=ALLOWED_TOOLS, prefix="mcp_")
    spec = AgentSpec(
        name="support",
        description="Answers order questions using tools from an MCP server.",
        instructions="Answer order questions using the mcp_ tools. Only report what they return.",
        tools=tools,
    )
    result = Agent(spec, adapter).run(question)
    print("--- agent trace ---")
    for step in result.steps:
        outcomes = ", ".join(f"{n}={'ok' if e is None else e}" for n, e in step.outcomes)
        print(f"step {step.index}: {outcomes or 'no tool calls'}")
    print(f"\n--- answer ({result.stop_reason.value}) ---\n{result.text}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline scripted demo, or the live agent when ``--provider`` is given."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--provider", choices=["openai", "anthropic"], help="run live (billed)")
    parser.add_argument("--api", choices=["responses", "chat_completions"], default="responses")
    args = parser.parse_args(argv)

    adapter: ToolCallingAdapter
    if args.provider is None:
        adapter = scripted_adapter()
        print("Offline demo: real MCP server over stdio; a scripted model drives the agent.\n")
    else:
        adapter, _ = build_live_adapter(args.provider, args.api)
        logging.getLogger().setLevel(logging.WARNING)

    try:
        with McpConnection(server_parameters()) as connection:
            print(f"connected to MCP server {connection.server_name!r}")
            print("tools offered:", ", ".join(t.name for t in connection.list_tools()))
            print("resources:", ", ".join(uri for uri, _ in connection.list_resources()))
            print("prompts:", ", ".join(name for name, _ in connection.list_prompts()))
            print("returns policy:", connection.read_resource("policy://returns").splitlines()[0])
            print(f"allow-list for the agent: {', '.join(ALLOWED_TOOLS)}\n")
            question = args.question
            if args.provider is None:
                question = connection.get_prompt(
                    "order_inquiry", {"order_id": "ORD-20001", "customer_id": "CUST-1001"}
                )[0][1]
            run_agent(connection, adapter, question)
    except (McpClientError, RemoteToolSelectionError, LLMError) as exc:
        fail(f"{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
