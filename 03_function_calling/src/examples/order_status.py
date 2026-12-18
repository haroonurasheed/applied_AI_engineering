"""Tool B: order status (read-only, fictional data, with an ownership check).

Takes an order id **and** the customer id, and only answers if the order belongs to that customer.
This is the key security lesson of the module: *the model is not an authorisation layer*. If the
tool
accepted any order id, a prompt-injected or confused model could read anybody's orders (an "insecure
direct object reference"). Authorisation is enforced in the handler, with the same message for
"does not exist" and "belongs to someone else" so ids cannot be enumerated.

In a real system the customer id comes from the authenticated session (injected by your code), not
from the model. Here it is a model argument only so the example is self-contained.

Run offline (no keys, no network) from the ``03_function_calling`` directory::

    python -m src.examples.order_status

Run live with a real model (billed)::

    python -m src.examples.order_status --provider openai "Where is order ORD-20001? I am
    CUST-1001."
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from ..tool_executor import ToolCall
from ..tool_schema import Tool, ToolFailureError, ToolInput
from ._common import run_demo

_ORDERS: dict[str, dict[str, object]] = {
    "ORD-20001": {
        "customer_id": "CUST-1001",
        "status": "shipped",
        "items": ["Notebook (A5)", "Desk lamp"],
        "carrier": "Example Freight",
        "eta": "2026-01-08",
    },
    "ORD-20002": {
        "customer_id": "CUST-1002",
        "status": "processing",
        "items": ["USB-C cable"],
        "carrier": None,
        "eta": None,
    },
    "ORD-20003": {
        "customer_id": "CUST-1001",
        "status": "delivered",
        "items": ["Wireless mouse"],
        "carrier": "Example Freight",
        "eta": "2025-12-02",
    },
}


class OrderStatusInput(ToolInput):
    """Arguments for :func:`order_status`."""

    order_id: str = Field(pattern=r"^ORD-\d{5}$", description="Order id in the form ORD-12345.")
    customer_id: str = Field(
        pattern=r"^CUST-\d{4}$", description="The customer who owns the order (CUST-1234)."
    )


class OrderStatus(BaseModel):
    """Order information returned to the model."""

    order_id: str
    status: Literal["processing", "shipped", "delivered"]
    items: list[str]
    carrier: str | None
    estimated_or_actual_delivery: str | None


def order_status(args: OrderStatusInput) -> OrderStatus:
    """Return the status of ``args.order_id`` if it belongs to ``args.customer_id``.

    Raises:
        ToolFailureError: If the order does not exist or belongs to another customer.
    """
    record = _ORDERS.get(args.order_id)
    if record is None or record["customer_id"] != args.customer_id:
        raise ToolFailureError("No order found with that id for this customer.")
    status = str(record["status"])
    assert status in ("processing", "shipped", "delivered")
    items = record["items"]
    assert isinstance(items, list)
    carrier, eta = record["carrier"], record["eta"]
    return OrderStatus(
        order_id=args.order_id,
        status=status,  # type: ignore[arg-type]  # narrowed by the assert above
        items=[str(item) for item in items],
        carrier=None if carrier is None else str(carrier),
        estimated_or_actual_delivery=None if eta is None else str(eta),
    )


TOOL = Tool(
    name="order_status",
    description=(
        "Get the status, items and delivery date of an order. Requires the order id AND the id of "
        "the "
        "customer who owns it. Use when the user asks where an order is. Read-only."
    ),
    input_model=OrderStatusInput,
    handler=order_status,
)

SAMPLE_CALLS = (
    ToolCall("demo-1", "order_status", {"order_id": "ORD-20001", "customer_id": "CUST-1001"}),
    ToolCall("demo-2", "order_status", {"order_id": "ORD-20002", "customer_id": "CUST-1001"}),
    ToolCall("demo-3", "order_status", {"order_id": "ORD-20001"}),
    ToolCall(
        "demo-4",
        "order_status",
        {"order_id": "ORD-20001", "customer_id": "CUST-1001", "debug": True},
    ),
    ToolCall("demo-5", "order_status", "{not json"),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline demo, or the live loop when ``--provider`` is given."""
    return run_demo(
        SAMPLE_CALLS,
        "Where is order ORD-20001? My customer id is CUST-1001.",
        argv,
        description=__doc__ or "",
    )


if __name__ == "__main__":
    raise SystemExit(main())
