# 09 — Error Handling, Logging and Testing

**Status:** complete · 89 offline tests · 100% coverage of `src/` · `ruff` and `mypy --strict` clean ·
no new dependencies · no live provider calls involved

The reliability toolkit, consolidated: a **retry/backoff utility** (plus a circuit breaker), **structured
JSON logging with secret redaction**, an **evaluation harness** for non-deterministic systems, and
**failure-injection helpers** that make all of it testable without a network or real waiting. It builds on
Module 02 (the same `RetryPolicy`, `LLMClient` and error taxonomy) instead of duplicating it.

## Layout

```
09_reliability_logging_testing/
├── README.md
├── data/golden_cases.json        # golden eval cases used by the demo and tests
├── src/
│   ├── __init__.py               # registers module 02 as `llm_apis`
│   ├── retry.py                  # generic retry: backoff, jitter, Retry-After, total time budget
│   ├── circuit_breaker.py        # closed / open / half-open breaker, thread-safe, injectable clock
│   ├── redaction.py              # mask secrets by key and by pattern; truncate long values
│   ├── structured_logging.py     # JsonFormatter, log_context, configure_logging, timed
│   ├── faults.py                 # Script, FaultyClient, ManualClock (failure injection, fake time)
│   ├── evals.py                  # EvalCase, graders, run_eval, flakiness, regressions, LLM judge
│   └── examples/reliability_demo.py
└── tests/                        # one test file per source module (+ conftest.py, helpers.py)
```

## Setup and commands

```bash
cd 09_reliability_logging_testing
python -m src.examples.reliability_demo     # offline tour: retry, breaker, redacted logs, evals
pytest 09_reliability_logging_testing --cov=09_reliability_logging_testing/src   # from the repo root
```

## How it fits with the earlier modules

| Concern | Module 02 | Module 09 |
|---|---|---|
| Retry | `retry_call` / `RetryingClient` for **LLM errors** | `retry()` for **any** operation (tools, HTTP, DB) with injected predicates, plus an overall time budget; reuses Module 02's `RetryPolicy` |
| Failure testing | per-module scripted fakes | `Script` / `FaultyClient` / `ManualClock`, reusable everywhere; tests prove Module 02's `RetryingClient` recovers from injected faults |
| Logging | `logging` + `extra={…}` conventions | Optional JSON formatter with redaction and request context (adopt by calling `configure_logging`; existing modules are unchanged) |
| Evaluation | Module 06 `evaluation.py`: retrieval hit rate / MRR | `evals.py`: grade **any** text output, repeats, regressions |

## Concepts

### Retry and backoff (`retry.py`)
Retry only **transient** and **idempotent** work. Delays grow exponentially (`base × multiplier^n`, capped) with
jitter so clients do not retry in lockstep; a server `Retry-After` is honoured, and one longer than `max_delay`
means "give up"; `max_elapsed` bounds the total time because retries multiply latency. The original exception is
re-raised on exhaustion; `KeyboardInterrupt`/`SystemExit` are never caught. **Pitfalls:** retrying non-idempotent
calls (double charges), retry storms during an outage (use the breaker), retrying validation/auth errors.

### Circuit breaker (`circuit_breaker.py`)
Closed → (N consecutive failures) → open (fail fast with `CircuitOpenError`) → after the timeout, half-open: **one**
trial call; success closes, failure re-opens. Only dependency-health failures count (bad requests do not). Put it
*outside* the retry: `breaker.call(lambda: retry(op, policy))`.

### Structured logging and redaction (`structured_logging.py`, `redaction.py`)
One JSON object per line; everything in `extra={…}` becomes a field; `log_context(request_id=…)` adds fields to all
records in a block (contextvars: safe for async, **not** inherited by plain worker threads). Values are redacted
**by key** (`password`, `token`, `api_key`, `authorization`, …), **by pattern** (`sk-…` keys, Bearer tokens, JWTs,
`key=value`), optionally e-mails, and **truncated** (default 500 characters, so prompts are not dumped). The
formatter never raises; reserved fields (`ts`, `level`, `logger`, `message`) cannot be spoofed by extras.

### Evaluating non-deterministic systems (`evals.py`)
Cases + explicit graders (`exact`, `contains`, `not_contains`, `regex`, `json_fields`) + optional **LLM judge** for
fuzzy rubrics; `repeats` run each case several times (a case that passes only sometimes is reported as **flaky**);
`meets(min_pass_rate)` gates CI and `regressions(baseline, current)` finds cases that used to pass. System
exceptions become recorded failures, never crashes; reports never echo model output; a failing judge counts as a
fail, never a pass; the judge prompt escapes the candidate answer.

### Testing patterns used across the repository
Mock the provider at the narrowest seam (`LLMClient` fakes or `httpx2.MockTransport`); inject clocks, sleeps and
RNGs; script failures (timeouts, 429s, malformed output) instead of hoping they occur; assert on behaviour and
invariants (e.g. Module 07's randomised budget test); keep real-API tests opt-in (`@pytest.mark.integration`);
golden files for behaviour that is not exact.

## Security

* Secrets and bulk user data stay out of logs (key + pattern redaction, truncation, no prompt dumping by default).
  Redaction is a **safety net, not a guarantee**: an arbitrary secret with no telltale shape cannot be recognised.
* Test and demo "keys" are built at runtime so no key-shaped literal exists in the repository (the secrets scan stays
  meaningful).
* Eval reports and failure reasons never include model output; the LLM judge treats the candidate as untrusted data.
* The breaker and the retry time budget bound the load a failing dependency can attract.

## Error handling

`retry()` re-raises the original exception; `CircuitOpenError` signals a rejected call; invalid configuration raises
`ValueError` at construction; eval cases are validated when loaded (`ValueError` naming only the file). Logging
failures fall back to a minimal line instead of raising.

## Limitations and open items

* Synchronous only: no async retry/breaker variants.
* Breaker state is per process (not shared across workers) and has no metrics export.
* The other modules still use plain `logging`; adopting `configure_logging`/`JsonFormatter` in the FastAPI service
  (Module 08) and the demos is an optional follow-up (**decision for you**), not done here to keep earlier modules
  unchanged.
* `log_context` does not cross plain thread-pool boundaries.
* Redaction is pattern-based; the patterns cover common shapes only (no PII detection beyond optional e-mails).
* The eval harness has no persistence of baselines (you pass a previous `EvalReport`), no statistics beyond pass
  rate and flakiness, and the LLM judge is untested against live models (offline fakes only).
* Idempotency of retried operations is the caller's responsibility.

### Documented future improvements (deliberately not implemented)

* Centralised logging across services (shipping JSON logs to one backend).
* Distributed tracing and correlation ids propagated across services.
* Persistent evaluation baselines (store and compare reports over time).
* Async variants of retry and the circuit breaker.
* Circuit-breaker metrics and monitoring.
* Better logging-context propagation across worker threads.

`SECRET_PATTERNS` in `redaction.py` is public so Module 10's repository secret scan reuses the same
patterns (additive change; `_PATTERNS` is kept).
