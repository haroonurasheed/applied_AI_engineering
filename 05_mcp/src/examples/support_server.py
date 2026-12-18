"""A stdio MCP server exposing module 03's fictional support tools, a policy resource and a prompt.

Normally an MCP *client* launches this as a subprocess (see ``agent_with_mcp``); running it directly
waits for JSON-RPC on stdin, which is only useful with an MCP client or the MCP Inspector::

    python -m src.examples.support_server          # from the 05_mcp directory

Never ``print`` in a stdio server: stdout carries the protocol. Logging goes to stderr.
"""

import logging
import sys

import anyio
from function_calling.examples._common import default_registry
from mcp.server import Server

from ..server import PromptTemplate, StaticResource, create_server, serve_stdio

RETURNS_POLICY = StaticResource(
    uri="policy://returns",
    name="returns_policy",
    description="Fictional returns policy for the example shop.",
    text=(
        "Returns policy (fictional example).\n"
        "- Items may be returned within 30 days of delivery.\n"
        "- Refunds are issued to the original payment method within 5 business days.\n"
    ),
)

ORDER_INQUIRY = PromptTemplate(
    name="order_inquiry",
    description="Ask where an order is.",
    arguments=("order_id", "customer_id"),
    template="Where is order {order_id}? My customer id is {customer_id}.",
)


def build_support_server() -> Server[None]:
    """Create the server: three tools, one resource, one prompt."""
    return create_server(
        default_registry(),
        name="support-tools",
        instructions="Fictional customer-support tools. Read-only.",
        resources=[RETURNS_POLICY],
        prompts=[ORDER_INQUIRY],
    )


def main() -> int:
    """Serve over stdio until the client disconnects."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    anyio.run(serve_stdio, build_support_server())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
