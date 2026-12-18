"""Example: measure OpenAI and Anthropic side by side on identical prompts.

What it measures (all from real responses, nothing assumed):

* **Latency** of each successful call (min / median / max).
* **Token usage** as reported by each provider.
* **Reliability**: successful calls out of attempted calls.
* **Structured-output validity**: share of one-shot ``TicketTriage`` replies that passed schema
  validation (a *measurable* slice of "quality"; free-text quality is not scored automatically).

It deliberately **declares no winner**. Samples are tiny, tokens are not comparable across
different tokenizers, latency varies by time of day and region, and the two models are whatever
you configured in ``.env``. Use ``--show-text`` to read the answers yourself, and increase
``--runs`` for more stable numbers.

Needs credentials for at least one provider (both for a comparison). Makes real, billed calls.
Run from the ``02_llm_apis`` directory::

    python -m src.examples.compare_models --runs 3 --show-text
"""

import argparse
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ..anthropic_client import AnthropicClient
from ..base_client import ChatMessage, ConfigurationError, LLMClient, LLMError
from ..config import Settings
from ..openai_client import OpenAIClient
from ..structured_output import StructuredOutputError, TicketTriage, get_structured
from ..token_usage import Pricing, TokenUsage, UsageTracker, estimate_cost, sum_usage
from ._common import fail, load_settings, with_retries

PROMPTS: tuple[str, ...] = (
    "Explain the difference between a process and a thread in two sentences.",
    "Give three risks of retrying an API request that creates an order.",
    "Summarise why LLM output should be validated before use, in under 60 words.",
)
TICKETS: tuple[str, ...] = (
    "I was charged twice for my subscription this month. Please refund one payment.",
    "The mobile app crashes every time I open the reports page since the last update.",
    "How do I change the email address on my account?",
)
SYSTEM = "You are a concise assistant."

Task = Literal["answer", "triage"]


@dataclass(frozen=True, slots=True)
class Measurement:
    """The outcome of one provider call.

    Attributes:
        provider: Provider name.
        model: Model name reported by the provider (or configured, on failure).
        task: ``"answer"`` (free text) or ``"triage"`` (one-shot structured output).
        ok: Whether the call produced usable output.
        latency_s: Latency of a successful call, else ``None``.
        usage: Reported usage (also kept for calls that failed validation).
        text: Output text for successful calls.
        error: Error class name for failed calls.
        valid: For ``triage`` only: whether the reply passed schema validation.
    """

    provider: str
    model: str
    task: Task
    ok: bool
    latency_s: float | None
    usage: TokenUsage | None
    text: str | None = None
    error: str | None = None
    valid: bool | None = None


@dataclass(frozen=True, slots=True)
class ProviderSummary:
    """Aggregated measurements for one provider/model."""

    provider: str
    model: str
    calls: int
    successes: int
    latency_min_s: float | None
    latency_median_s: float | None
    latency_max_s: float | None
    usage: TokenUsage | None
    calls_without_usage: int
    triage_valid: int
    triage_total: int


def measure_answer(client: LLMClient, prompt: str, max_tokens: int) -> Measurement:
    """Run one free-text completion and capture the outcome (errors are recorded, not raised)."""
    try:
        response = client.complete(
            [ChatMessage("user", prompt)], system=SYSTEM, max_tokens=max_tokens
        )
    except LLMError as exc:
        return Measurement(
            client.provider, client.model, "answer", False, None, None, error=type(exc).__name__
        )
    return Measurement(
        response.provider,
        response.model,
        "answer",
        True,
        response.latency_s,
        response.usage,
        text=response.text,
    )


def measure_triage(client: LLMClient, ticket: str, max_tokens: int) -> Measurement:
    """Run one *one-shot* structured completion (no repair turns) and record validity."""
    try:
        result = get_structured(
            client, ticket, TicketTriage, max_tokens=max_tokens, max_repair_attempts=0
        )
    except StructuredOutputError as exc:
        usage = sum_usage(r.usage for r in exc.responses)
        latency = exc.responses[-1].latency_s if exc.responses else None
        return Measurement(
            client.provider,
            client.model,
            "triage",
            False,
            latency,
            usage,
            error="StructuredOutputError",
            valid=False,
        )
    except LLMError as exc:
        return Measurement(
            client.provider, client.model, "triage", False, None, None, error=type(exc).__name__
        )
    response = result.responses[-1]
    return Measurement(
        response.provider,
        response.model,
        "triage",
        True,
        response.latency_s,
        result.usage,
        text=result.value.model_dump_json(),
        valid=True,
    )


def run_comparison(
    clients: Sequence[LLMClient],
    *,
    runs: int = 1,
    max_tokens: int = 400,
    prompts: Sequence[str] = PROMPTS,
    tickets: Sequence[str] = TICKETS,
) -> list[Measurement]:
    """Send identical prompts to every client, ``runs`` times, and collect measurements."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    measurements: list[Measurement] = []
    for _ in range(runs):
        for prompt in prompts:
            measurements.extend(measure_answer(c, prompt, max_tokens) for c in clients)
        for ticket in tickets:
            measurements.extend(measure_triage(c, ticket, max_tokens) for c in clients)
    return measurements


def summarize(measurements: Sequence[Measurement]) -> list[ProviderSummary]:
    """Aggregate measurements per provider (in first-seen order)."""
    order: list[str] = []
    for m in measurements:
        if m.provider not in order:
            order.append(m.provider)
    summaries: list[ProviderSummary] = []
    for provider in order:
        rows = [m for m in measurements if m.provider == provider]
        latencies = [m.latency_s for m in rows if m.ok and m.latency_s is not None]
        tracker = UsageTracker()
        for m in rows:
            tracker.record(provider, m.model, m.usage)
        triage = [m for m in rows if m.task == "triage"]
        summaries.append(
            ProviderSummary(
                provider=provider,
                model=next((m.model for m in reversed(rows) if m.ok), rows[0].model),
                calls=len(rows),
                successes=sum(1 for m in rows if m.ok),
                latency_min_s=min(latencies) if latencies else None,
                latency_median_s=statistics.median(latencies) if latencies else None,
                latency_max_s=max(latencies) if latencies else None,
                usage=tracker.total(),
                calls_without_usage=tracker.calls_without_usage,
                triage_valid=sum(1 for m in triage if m.valid),
                triage_total=len(triage),
            )
        )
    return summaries


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1000:.0f} ms"


def format_report(summaries: Sequence[ProviderSummary], pricing: dict[str, Pricing | None]) -> str:
    """Render a plain-text report. It states measurements and caveats, never a verdict."""
    lines = ["", "=== Measured results (this run only) ==="]
    for s in summaries:
        lines.append(f"\n{s.provider} / {s.model}")
        lines.append(f"  successful calls : {s.successes}/{s.calls}")
        lines.append(
            "  latency          : "
            f"min {_ms(s.latency_min_s)}, median {_ms(s.latency_median_s)}, "
            f"max {_ms(s.latency_max_s)}"
        )
        if s.usage is None:
            lines.append("  tokens           : not reported")
        else:
            lines.append(
                f"  tokens (reported): {s.usage.input_tokens} in / {s.usage.output_tokens} out"
            )
        if s.calls_without_usage:
            lines.append(
                f"  (!) {s.calls_without_usage} call(s) reported no usage; totals are lower bounds"
            )
        lines.append(
            f"  triage JSON valid: {s.triage_valid}/{s.triage_total} (one-shot, no repair)"
        )
        price = pricing.get(s.provider)
        cost = estimate_cost(s.usage, price) if price is not None else None
        lines.append(
            "  est. cost        : "
            + ("set *_USD_PER_MILLION to estimate" if cost is None else f"${cost:.6f}")
        )
    lines += [
        "",
        "Notes: no winner is declared. Sample sizes are small, tokenizers differ (token counts are",
        "not comparable across providers), and latency depends on region, load, output length.",
        "Free-text quality is not scored automatically: use --show-text and judge it yourself.",
    ]
    return "\n".join(lines)


def _build_clients(settings: Settings) -> tuple[list[LLMClient], dict[str, Pricing | None]]:
    clients: list[LLMClient] = []
    pricing: dict[str, Pricing | None] = {}
    for provider, builder in (("openai", OpenAIClient), ("anthropic", AnthropicClient)):
        try:
            config = (
                settings.openai_config() if provider == "openai" else settings.anthropic_config()
            )
        except ConfigurationError as exc:
            print(f"skipping {provider}: {exc}")
            continue
        clients.append(with_retries(builder.from_config(config), settings))
        pricing[provider] = config.pricing
    return clients, pricing


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison and return a process exit code."""
    parser = argparse.ArgumentParser(
        description="Compare configured providers on identical prompts"
    )
    parser.add_argument("--runs", type=int, default=1, help="repetitions of the whole prompt set")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument(
        "--show-text", action="store_true", help="print every answer for manual review"
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    clients, pricing = _build_clients(settings)
    if not clients:
        fail("no provider is configured; set API keys and model names in .env")
    if len(clients) == 1:
        print("note: only one provider configured, so this is a measurement, not a comparison")

    measurements = run_comparison(clients, runs=args.runs, max_tokens=args.max_tokens)
    if args.show_text:
        for m in measurements:
            print(f"\n[{m.provider} | {m.task}] {m.text if m.ok else 'FAILED: ' + str(m.error)}")
    print(format_report(summarize(measurements), pricing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
