"""Tool A: customer lookup (read-only, fictional data).

Takes a customer id, returns a *minimised* profile. Design points worth explaining:

* The id is validated by a pattern, so ``"CUST-1001 OR 1=1"`` never reaches a lookup.
* The handler does a dictionary lookup on a fixed table: no query language is exposed to the model.
* The email is masked: return only what the model needs (data minimisation).
* A missing customer is a normal :class:`~..tool_schema.ToolFailureError` with a safe message.

All customers below are fictional (``example.com`` is a reserved domain).

Run offline (no keys, no network) from the ``03_function_calling`` directory::

    python -m src.examples.customer_lookup

Run live with a real model (billed)::

    python -m src.examples.customer_lookup --provider anthropic "Is CUST-1002 a gold customer?"
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from ..tool_executor import ToolCall
from ..tool_schema import Tool, ToolFailureError, ToolInput
from ._common import run_demo

_CUSTOMERS: dict[str, dict[str, str | int]] = {
    "CUST-1001": {"name": "Ada Example", "tier": "gold", "email": "ada@example.com", "since": 2019},
    "CUST-1002": {
        "name": "Ben Sample",
        "tier": "silver",
        "email": "ben@example.com",
        "since": 2022,
    },
    "CUST-1003": {
        "name": "Chen Placeholder",
        "tier": "bronze",
        "email": "chen@example.com",
        "since": 2024,
    },
}


class CustomerLookupInput(ToolInput):
    """Arguments for :func:`lookup_customer`."""

    customer_id: str = Field(
        pattern=r"^CUST-\d{4}$", description="Customer id in the form CUST-1234."
    )


class CustomerProfile(BaseModel):
    """What the model is allowed to know about a customer."""

    customer_id: str
    name: str
    tier: Literal["bronze", "silver", "gold"]
    email_masked: str
    customer_since: int


def _mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    return f"{local[:1]}***@{domain}"


def lookup_customer(args: CustomerLookupInput) -> CustomerProfile:
    """Return the profile for ``args.customer_id``.

    Raises:
        ToolFailureError: If no such customer exists.
    """
    record = _CUSTOMERS.get(args.customer_id)
    if record is None:
        raise ToolFailureError("No customer found with that id.")
    tier = str(record["tier"])
    assert tier in ("bronze", "silver", "gold")
    return CustomerProfile(
        customer_id=args.customer_id,
        name=str(record["name"]),
        tier=tier,  # type: ignore[arg-type]  # narrowed by the assert above
        email_masked=_mask_email(str(record["email"])),
        customer_since=int(record["since"]),
    )


TOOL = Tool(
    name="customer_lookup",
    description=(
        "Look up a customer's profile (name, loyalty tier, masked email, signup year) by customer "
        "id. "
        "Use when the user asks who a customer is or what tier they are. Read-only."
    ),
    input_model=CustomerLookupInput,
    handler=lookup_customer,
)

SAMPLE_CALLS = (
    ToolCall("demo-1", "customer_lookup", '{"customer_id": "CUST-1001"}'),
    ToolCall("demo-2", "customer_lookup", '{"customer_id": "CUST-9999"}'),
    ToolCall("demo-3", "customer_lookup", '{"customer_id": "CUST-1001 OR 1=1"}'),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline demo, or the live loop when ``--provider`` is given."""
    return run_demo(
        SAMPLE_CALLS,
        "Who is customer CUST-1002 and what tier are they?",
        argv,
        description=__doc__ or "",
    )


if __name__ == "__main__":
    raise SystemExit(main())
