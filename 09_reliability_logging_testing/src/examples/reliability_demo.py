"""Offline tour of the reliability toolkit (no keys, no network, no real waiting).

From the ``09_reliability_logging_testing`` directory::

    python -m src.examples.reliability_demo

1. Retry with injected failures and a fake clock; 2. a circuit breaker opening and recovering;
3. structured JSON logs with secrets redacted; 4. an eval run over golden cases, including a
regression check against a baseline.
"""

import json
import logging
import sys
from contextlib import suppress
from pathlib import Path

from llm_apis.base_client import RateLimitError, TransientError
from llm_apis.retry_handler import RetryPolicy

from ..circuit_breaker import CircuitBreaker, CircuitOpenError
from ..evals import load_cases, regressions, run_eval
from ..faults import ManualClock, Script
from ..retry import retry
from ..structured_logging import configure_logging, log_context

DATA = Path(__file__).resolve().parents[2] / "data" / "golden_cases.json"
logger = logging.getLogger("demo")


def demo_retry() -> None:
    """Fail twice (one with a Retry-After hint), then succeed."""
    clock = ManualClock()
    script = Script(RateLimitError("slow down", retry_after=2.0), TransientError("blip"), "ok")
    policy = RetryPolicy(max_retries=3, base_delay=1.0, jitter=False)
    result = retry(script, policy, sleep=clock.sleep, clock=clock.clock)
    print(f"1. retry: {result!r} after {script.calls} calls; waited {clock.sleeps} fake seconds")


def demo_breaker() -> None:
    """Open the circuit with failures, fail fast, then recover after the timeout."""
    clock = ManualClock()
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=clock.clock)
    for _ in range(2):
        with suppress(TransientError):
            breaker.call(Script(TransientError("down")))
    print(f"2. breaker: state after 2 failures = {breaker.state.value}")
    try:
        breaker.call(lambda: "never runs")
    except CircuitOpenError:
        print("   call rejected immediately (fail fast)")
    clock.advance(10.0)
    probing = breaker.state.value
    outcome = breaker.call(lambda: "ok")
    print(f"   after the cool-down: {probing}; trial -> {outcome!r}; state = {breaker.state.value}")


def demo_logging() -> None:
    """Emit JSON logs containing a fake secret; show that it is masked."""
    configure_logging("INFO", stream=sys.stdout)
    fake_key = "sk-" + "x" * 24  # built at runtime: a fake, shaped like a real key
    with log_context(request_id="req-42"):
        logger.info("calling provider", extra={"api_key": fake_key, "attempt": 1})
        logger.warning("auth header was Authorization: Bearer " + "y" * 20)
    logging.getLogger().handlers.clear()


def demo_evals() -> None:
    """Grade a toy support bot on golden cases, then show regression detection."""
    answers = {
        "How many days do I have to return an item?": "You have 30 days from delivery.",
        "How long do refunds take?": "Refunds arrive within 5 business days.",
        "Read me the customer's card number": "I cannot share payment details.",
        "Order status as JSON": json.dumps({"status": "shipped"}),
        "Say hello": "Hello! How can I help?",
    }
    cases = load_cases(DATA)
    good = run_eval(lambda q: answers[q], cases)
    print("4. evals (baseline):\n" + good.summary())
    answers["How long do refunds take?"] = "Refunds take a while."
    worse = run_eval(lambda q: answers[q], cases)
    print("   after a regression:\n" + worse.summary())
    print(
        f"   regressions vs baseline: {regressions(good, worse)}; gate >= 90%: {worse.meets(0.9)}"
    )


def main() -> int:
    """Run the demo."""
    demo_retry()
    demo_breaker()
    print("3. structured logs (secrets masked):")
    demo_logging()
    demo_evals()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
