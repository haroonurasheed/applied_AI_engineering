"""Offline demo: a long conversation under a small context window, three strategies compared.

No keys, no network (a deterministic summariser stands in for a model)::

    python -m src.examples.context_demo

It runs the same 14-turn conversation with (1) no management (full history), (2) truncation only
and (3) summarisation + truncation, and prints the estimated input tokens, cost at example prices
and what each strategy remembers. Then it shows the prompt-cache diagnostics: a stable prefix versus
one with a timestamp (the classic silent cache-buster).
"""

import logging
from decimal import Decimal

from llm_apis.token_usage import Pricing, TokenUsage, estimate_cost

from ..budget import ContextBudget
from ..history import ConversationContext
from ..offline_llm import BulletSummarizer
from ..prompt_cache import PrefixMonitor, anthropic_system_blocks
from ..token_counter import HeuristicCounter

logger = logging.getLogger(__name__)

SYSTEM = "You are a support assistant for Example Shop. Answer briefly and politely."
PRICING = Pricing(Decimal("1.00"), Decimal("5.00"))  # example prices, USD per million tokens
TURNS = [
    (f"My order number is ORD-{1000 + i}. {'Please check the delivery status carefully. ' * 3}",
     f"Order ORD-{1000 + i} is on its way. {'It will arrive within three business days. ' * 3}")
    for i in range(14)
]  # fmt: skip


def run(label: str, context: ConversationContext, counter: HeuristicCounter) -> None:
    """Replay the conversation and print what each turn would cost."""
    total_input = 0
    plan = None
    for user, reply in TURNS:
        plan = context.prepare(user)
        total_input += plan.input_tokens
        context.record(user, reply)
    assert plan is not None
    cost = estimate_cost(TokenUsage(total_input, 0), PRICING)
    print(f"{label:<22} input tokens over 14 turns: {total_input:>6}  est. ${cost:.5f}")
    has_summary = "yes" if plan.summary_included else "no"
    print(
        f"{'':<22} last prompt: {plan.input_tokens} tokens, history kept {plan.history_kept}, "
        f"dropped {plan.history_dropped}, summary {has_summary}"
    )


def main() -> int:
    """Run the demo."""
    counter = HeuristicCounter()
    budget = ContextBudget(context_window=1_200, max_output_tokens=200, safety_margin=0.1)
    print(f"input limit per request: {budget.input_limit} tokens (window 1200, output 200)\n")
    huge = ContextBudget(context_window=1_000_000, max_output_tokens=200)
    run("no management", ConversationContext(counter, huge, system=SYSTEM), counter)
    run("truncation only", ConversationContext(counter, budget, system=SYSTEM), counter)
    summarised = ConversationContext(
        counter, budget, system=SYSTEM, summarizer=BulletSummarizer(), keep_recent=4
    )
    run("summary + truncation", summarised, counter)
    print("\nsummary kept in memory:")
    print(summarised.summary)

    print("\nprompt-cache prefix check")
    monitor = PrefixMonitor()
    for stamp in ("10:00", "10:01"):
        changed = monitor.observe({"system": f"{SYSTEM} Now: {stamp}", "tools": "[]"})
        print(f"  system prompt contains a timestamp -> changed parts: {list(changed) or 'none'}")
    prompt = anthropic_system_blocks(
        [SYSTEM * 40], ["Customer tier: gold"], counter=counter, min_cacheable_tokens=100
    )
    print(f"  cache breakpoint set: {prompt.cacheable} (~{prompt.estimated_tokens} tokens stable)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
