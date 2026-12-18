"""Tool C: invoice calculator (pure computation, no data access).

Computes subtotal, tax and total from line items and a tax rate. Why it is a *tool* and not left to
the model: language models make arithmetic mistakes, and money must be exact. The tool uses
:class:`decimal.Decimal` (never ``float``), rounds half-up to cents, and returns amounts as strings
(JSON has no decimal type).

Input limits (item count, quantity, price, tax rate) bound the work an attacker-controlled prompt
can request.

Run offline (no keys, no network) from the ``03_function_calling`` directory::

    python -m src.examples.invoice_calculator

Run live with a real model (billed)::

    python -m src.examples.invoice_calculator --provider openai \
        "3 chairs at 49.99 and 1 desk at 199.00, 8.25% tax. What is the total?"
"""

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, Field

from ..tool_executor import ToolCall
from ..tool_schema import Tool, ToolInput
from ._common import run_demo

_CENT = Decimal("0.01")


class LineItem(ToolInput):
    """One invoice line."""

    description: str = Field(min_length=1, max_length=100)
    quantity: int = Field(ge=1, le=10_000, description="Number of units.")
    unit_price: Decimal = Field(
        ge=0,
        le=Decimal("10000000"),
        decimal_places=2,
        description="Price per unit, at most 2 decimals.",
    )


class InvoiceInput(ToolInput):
    """Arguments for :func:`calculate_invoice`."""

    items: list[LineItem] = Field(min_length=1, max_length=50)
    tax_rate_percent: Decimal = Field(
        ge=0, le=100, decimal_places=3, description="Tax rate as a percentage, e.g. 8.25 for 8.25%."
    )
    currency: Literal["USD", "EUR", "GBP"] = "USD"


class LineTotal(BaseModel):
    """A computed line."""

    description: str
    line_total: Decimal


class InvoiceTotals(BaseModel):
    """The computed invoice (Decimals serialise as exact strings)."""

    currency: str
    lines: list[LineTotal]
    subtotal: Decimal
    tax: Decimal
    total: Decimal


def calculate_invoice(args: InvoiceInput) -> InvoiceTotals:
    """Compute subtotal, tax (rounded half-up to cents) and total."""
    lines = [
        LineTotal(description=i.description, line_total=(i.unit_price * i.quantity).quantize(_CENT))
        for i in args.items
    ]
    subtotal = sum((line.line_total for line in lines), Decimal("0.00"))
    tax = (subtotal * args.tax_rate_percent / Decimal(100)).quantize(_CENT, rounding=ROUND_HALF_UP)
    return InvoiceTotals(
        currency=args.currency, lines=lines, subtotal=subtotal, tax=tax, total=subtotal + tax
    )


TOOL = Tool(
    name="invoice_calculator",
    description=(
        "Calculate an invoice: subtotal, tax and final total from line items (description, "
        "quantity, "
        "unit price) and a tax rate percentage. Always use this for money arithmetic instead of "
        "computing in your head."
    ),
    input_model=InvoiceInput,
    handler=calculate_invoice,
)

SAMPLE_CALLS = (
    ToolCall(
        "demo-1",
        "invoice_calculator",
        {
            "items": [
                {"description": "Chair", "quantity": 3, "unit_price": 49.99},
                {"description": "Desk", "quantity": 1, "unit_price": 199.00},
            ],
            "tax_rate_percent": 8.25,
        },
    ),
    ToolCall(
        "demo-2",
        "invoice_calculator",
        {
            "items": [{"description": "Widget", "quantity": -2, "unit_price": 5}],
            "tax_rate_percent": 10,
        },
    ),
    ToolCall("demo-3", "invoice_calculator", {"items": [], "tax_rate_percent": 10}),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline demo, or the live loop when ``--provider`` is given."""
    return run_demo(
        SAMPLE_CALLS,
        "3 chairs at 49.99 and 1 desk at 199.00 with 8.25% tax: what is the total?",
        argv,
        description=__doc__ or "",
    )


if __name__ == "__main__":
    raise SystemExit(main())
