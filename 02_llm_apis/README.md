# 02 — OpenAI and Anthropic Claude API Integration

**Status:** complete · 199 offline tests · 98% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**not yet verified against the live APIs** (see [Limitations](#limitations-and-open-items))

A provider-agnostic `LLMClient` with OpenAI and Anthropic adapters, typed configuration, a neutral error
taxonomy, bounded retries with exponential backoff, validated structured outputs, provider-reported token
accounting, and a measurement-only model comparison. Written against the official SDKs
(tested with `openai` 3.74 and `anthropic` 2.23, both built on `httpx2`).

## Layout

```
02_llm_apis/
├── README.md
├── src/
│   ├── __init__.py
│   ├── token_usage.py        # TokenUsage, Pricing, estimate_cost, UsageTracker (no dependencies)
│   ├── base_client.py        # LLMClient ABC, request/response types, error taxonomy
│   ├── config.py             # Settings (pydantic-settings), ProviderConfig
│   ├── openai_client.py      # OpenAIClient  (Chat Completions)
│   ├── anthropic_client.py   # AnthropicClient (Messages API)
│   ├── retry_handler.py      # RetryPolicy, retry_call, RetryingClient
│   ├── structured_output.py  # get_structured: schema prompt → validate → bounded repair
│   └── examples/
│       ├── _common.py        # shared helpers (settings, printing, clean exits)
│       ├── openai_chat.py
│       ├── anthropic_chat.py
│       └── compare_models.py
└── tests/
    ├── conftest.py           # package alias, env isolation, network blocker, HTTP-level fakes
    ├── test_config.py  test_base_client.py  test_openai_client.py  test_anthropic_client.py
    ├── test_token_usage.py  test_retry_handler.py  test_structured_output.py
    ├── test_compare_models.py        # comparison logic + example entry points, all mocked
    └── test_integration.py           # OPT-IN, real billed calls (skipped by default)
```

Dependency order (no cycles): `token_usage` ← `base_client` ← `config`, `retry_handler`, both clients,
`structured_output` ← `examples`. Two files go beyond your list: `examples/_common.py` (shared helpers) and
`tests/test_base_client.py` / `tests/test_compare_models.py` / `tests/test_integration.py`.

## Setup and commands

```bash
# from the repository root, with the venv active
pip install -r requirements-dev.txt          # adds openai, anthropic, pydantic-settings (+ httpx2 for tests)
cp .env.example .env                         # then fill in keys AND model names (see below)
```

Model names are deliberately **blank** in `.env.example`: look up current IDs in each provider's official
documentation and set `OPENAI_MODEL` / `ANTHROPIC_MODEL`. Optional `*_INPUT_USD_PER_MILLION` /
`*_OUTPUT_USD_PER_MILLION` enable cost estimates (copy numbers from the provider's pricing page).

Run the examples **from the `02_llm_apis` directory** (the package uses relative imports). They make
real, billed calls and exit with a clear message (status 2) if not configured:

```bash
cd 02_llm_apis
python -m src.examples.openai_chat "Explain idempotency in one paragraph."
python -m src.examples.openai_chat --structured "My card was charged twice, please help!"
python -m src.examples.anthropic_chat "Explain idempotency in one paragraph."
python -m src.examples.anthropic_chat --structured "My card was charged twice, please help!"
python -m src.examples.compare_models --runs 3 --show-text
```

Checks (from the repository root):

```bash
pytest 02_llm_apis                                   # 199 offline tests; integration tests deselected
pytest 02_llm_apis --cov=02_llm_apis/src --cov-report=term-missing
ruff check . && ruff format --check .
mypy 02_llm_apis/src                                 # strict; one run per module (see note below)
pytest -m integration 02_llm_apis                    # OPTIONAL: real calls, needs keys + models in .env
```

> **Why `mypy` runs per module:** every module has a package literally named `src`, so one `mypy .` sees
> duplicate modules. Use `scripts/typecheck.sh` to check all modules (module 03 imports this one as `llm_apis`).

## Offline testing strategy

* Provider tests run the **real SDKs** against `httpx2.MockTransport`. Responses are realistic JSON, so SDK
  parsing, headers, request bodies and exception types are exercised without any network or key.
* An autouse fixture makes `socket.connect` raise during unit tests, so an accidental real call fails loudly.
* `tests/test_integration.py` is double-guarded: `pyproject.toml` deselects the `integration` marker by
  default, and each test skips unless the key *and* model are configured.
* Tests build `Settings(_env_file=None)` and clear provider variables, so a developer's real `.env` cannot
  influence (or leak into) a test run.

## Provider differences the adapters hide (and the ones they cannot)

| | OpenAI (Chat Completions) | Anthropic (Messages) |
|---|---|---|
| System prompt | first message, `role: "system"` | top-level `system` parameter |
| Output limit | `max_completion_tokens` (optional) | `max_tokens` (**required**) |
| Reply shape | `choices[0].message.content` (string or `None`) | list of content blocks; join the `text` blocks |
| Usage fields | `prompt_tokens` / `completion_tokens` | `input_tokens` / `output_tokens` |
| Stop reason | `finish_reason`: `stop`, `length`, … | `stop_reason`: `end_turn`, `max_tokens`, `refusal`, … |
| `temperature` | optional; some models reject it (so only sent if set) | **not supported by this adapter**: the installed SDK's `messages.create` has no such parameter and current models reject sampling parameters; passing one raises `InvalidRequestError` rather than being silently ignored |
| Overload / outage | HTTP 5xx | HTTP 5xx including 529 |

---

## Concepts

### 1. Configuration ([`config.py`](src/config.py))

1. **What:** typed settings loaded from environment variables and the repo-root `.env`.
2. **How:** `pydantic-settings`; real env overrides `.env`; blank values count as unset; keys are `SecretStr`;
   `openai_config()` / `anthropic_config()` raise `ConfigurationError` naming the missing *variables*.
3. **Why it matters:** hardcoded keys leak and hardcoded model names break when models change. Failing at
   start-up is cheaper than a mysterious 401/404 mid-request. Presence is checked; **validity of a model name
   is the provider's call** and surfaces as `InvalidRequestError` with a hint.
4. **Implementation:** `Settings(_env_file=None)` in tests; `.env.example` is a tested contract (a test loads it
   and asserts it contains no secrets and parses inline comments).
5. **Production problems:** committed `.env` files, secrets in logs/tracebacks, drift between environments,
   half-configured providers, pricing that changes.
6. **Interview:** "Twelve-factor config: typed, validated once at start-up, secrets masked, no global state,
   and the code never assumes a model name is valid."

### 2. Provider abstraction and error taxonomy ([`base_client.py`](src/base_client.py))

1. **What:** the `LLMClient` interface, `ChatMessage` / `LLMRequest` / `LLMResponse`, and an error hierarchy.
2. **How:** template method: `complete()` validates the request, calls `_send()`, logs metadata (never prompts or
   keys). Errors are classified by *what the caller should do*: retry (`RateLimitError`, `TransientError`) or
   not (`AuthenticationError`, `InvalidRequestError`, `ConfigurationError`, `EmptyResponseError`, `ProviderError`).
3. **Why it matters:** application code, retries and tests shouldn't know vendor exception types.
4. **Implementation:** `error_from_status()` maps 401/403 → auth, 429 → rate limit (+`Retry-After`), 408/409/5xx →
   transient, other 4xx → invalid request. SDK exceptions are chained (`raise … from exc`).
5. **Production problems:** leaky abstractions (see the table above), swallowed refusals/empty replies,
   truncation (`LLMResponse.truncated`), vendor error text containing user data (truncated to 300 chars).
6. **Interview:** "I define the interface by what the application needs and key the error taxonomy on retryability."

### 3. OpenAI integration ([`openai_client.py`](src/openai_client.py))

1. **What:** `OpenAIClient` over `client.chat.completions.create`.
2. **How:** system prompt → leading system message; `max_completion_tokens`; `temperature` only when set;
   `timeout=` per request; SDK `max_retries=0`; `content is None` / refusal → `EmptyResponseError`.
3. **Why it matters:** the most common integration, and a good place to show exception translation.
4. **Implementation:** `OpenAIClient.from_config(settings.openai_config())`; `http_client` injectable for tests.
5. **Production problems:** parameter support varies by model; `finish_reason="length"` truncation;
   refusals returned as HTTP 200; request bodies contain user data (never log them at INFO).
6. **Interview:** "Thin adapter: build SDK arguments from a neutral request, time the call, normalise the
   response and usage, and translate every SDK exception into my taxonomy."

### 4. Anthropic integration ([`anthropic_client.py`](src/anthropic_client.py))

1. **What:** `AnthropicClient` over `client.messages.create`.
2. **How:** top-level `system`; required `max_tokens`; text = concatenated `text` blocks; `stop_reason` as
   finish reason; no text (e.g. `refusal`) → `EmptyResponseError` mentioning the stop reason.
3. **Why it matters:** same capabilities, different wire format; mistakes here are subtle.
4. **Implementation:** as OpenAI; `temperature` is rejected up front (see table).
5. **Production problems:** overload (5xx/529) bursts, refusals as HTTP 200, assuming `content[0]` is text,
   sampling parameters removed on newer models.
6. **Interview:** "Same interface, different wire format: I normalise once in the adapter and document the
   capability differences instead of hiding them."

### 5. Retry handling and idempotency ([`retry_handler.py`](src/retry_handler.py))

1. **What:** bounded retries with exponential backoff and jitter for recoverable errors only.
2. **How:** `RetryPolicy(max_retries=3)` ⇒ at most 4 attempts; delay = `min(max_delay, base × 2ⁿ⁻¹)`, equal jitter
   (50–100%); `Retry-After` honoured, and if it exceeds `max_delay` we give up rather than wait;
   authentication, invalid-request, empty-response and unknown errors are **never** retried. SDK retries are
   switched off so there is exactly one retry layer, visible in logs.
3. **Why it matters:** rate limits and brief outages are normal; naive retries amplify outages and cost money.
4. **Implementation:** `retry_call(op, policy, sleep=…, rng=…)` and the decorator `RetryingClient(inner, policy)`;
   injectable `sleep`/`rng` make tests instant and deterministic. Each attempt and each retry is logged.
5. **Production problems:** retry storms (no cap/jitter), layered retries multiplying (SDK × app × gateway),
   retrying past a request deadline, silent degradation, double billing.
6. **Idempotency:** a plain completion has no side effects, so retrying is safe, but it is only *semantically*
   idempotent: output may differ, and a request that timed out client-side may have been processed and
   **billed**, so you can pay twice. Retrying an action with side effects (send email, charge card, create
   order, as tool calls in modules 03/04 will) requires an idempotency key or a "did this already happen?" check
   first. This module does not add idempotency keys; verify provider support in their docs before relying on it.
7. **Interview:** "Retry only transient failures, bounded in attempts and delay, with backoff and jitter,
   honour Retry-After, make sure the operation is safe to repeat, and keep a single retry layer."

### 6. Structured outputs ([`structured_output.py`](src/structured_output.py))

1. **What:** schema-conforming JSON from a model, validated before use.
2. **How:** the Pydantic model's JSON Schema goes in the system prompt → clean the reply (fences/prose) →
   `model_validate_json` → on failure feed the field-level problems back for up to `max_repair_attempts` turns →
   otherwise raise `StructuredOutputError`. Unvalidated data is never returned.
3. **Why it matters:** model output is untrusted text; databases, tools and UIs need typed, constrained values.
4. **Implementation:** `get_structured(client, text, TicketTriage)`; returns `StructuredResult` with every
   response and summed usage. Provider-native structured outputs would constrain generation server-side and are
   the better production choice where available; this validate-and-repair loop is the portable safety net.
5. **Production problems:** truncated JSON (detected, not "repaired"), prompt injection (the schema is the
   allow-list; test included), repair turns costing real tokens (usage includes failed attempts), logging raw
   output (only a 300-char excerpt is kept; validation messages exclude input values).
6. **Interview:** "I never trust LLM output: validate every reply, bound the repair loop, fail closed with a
   typed error, and count the cost of failures."

### 7. Token usage and cost ([`token_usage.py`](src/token_usage.py))

1. **What:** tokens are the unit models read and write (≈3–4 English characters); providers bill per token.
2. **How:** `cost = input × input_price + output × output_price`. Usage is read **only** from the provider's
   response; anything missing or malformed is `None` (never `0`, never estimated). Chat APIs are stateless, so
   every turn re-sends history and input cost grows with conversation length; `max_tokens` bounds output.
3. **Why it matters:** cost, latency and context limits are all token-driven; most surprises are retries,
   repair turns and ever-growing histories.
4. **Implementation:** `usage_from_openai/anthropic`, `Pricing` (from config, never hardcoded), `estimate_cost`
   (returns `None` if usage unknown), `UsageTracker` (per provider+model, counts calls lacking usage).
5. **Production problems:** changing prices, reasoning/thinking tokens billed as output, cached-input pricing
   (not modelled until module 07), streaming usage opt-in, estimates ≠ invoices.
6. **Interview:** "I record provider-reported usage on every call, treat missing as unknown, compute cost from
   configurable prices, and include retry and repair calls in the totals."

### 8. Model comparison ([`examples/compare_models.py`](src/examples/compare_models.py))

1. **What:** the same prompts through every configured provider, with measured results.
2. **How:** per call it records latency, reported usage, success/failure and, for a one-shot structured task,
   schema validity. It reports min/median/max latency, token totals, success counts and validity rate.
3. **Why it matters:** model choice should rest on evidence from *your* workload.
4. **Implementation:** pure functions (`run_comparison`, `summarize`, `format_report`) tested with fakes; the CLI
   only wires configuration. Model names come from `.env`.
5. **Production problems:** tiny samples, run-to-run latency noise (region, load, output length), tokenizers that
   make token counts non-comparable, free-text quality needing human or LLM-judge scoring with a rubric.
6. **Interview:** "I measure, I don't assert: the report states numbers and caveats and deliberately declares no
   winner. A test enforces that the report contains no verdict words."

---

## Public hooks added for Module 03

Both clients expose `sdk` and `timeout_seconds` properties, and `openai_client.translate_openai_error` /
`anthropic_client.translate_anthropic_error` are public (same mapping as before, now reusable);
`token_usage.usage_from_openai_responses` reads Responses-API usage. Module 03 builds tool calling on these
instead of duplicating credentials, timeouts, error translation or accounting.

## Limitations and open items

* **No live-API verification.** No credentials were available, so every provider interaction is verified only
  against realistic mocked HTTP. Parameter acceptance (e.g. `max_completion_tokens`, the `system` role on your
  chosen model) is **unconfirmed until you run** `pytest -m integration 02_llm_apis` and the examples.
* **Model IDs are your input.** The code contains none; verify yours against the official documentation.
* The Anthropic adapter does not support `temperature` (explained above).
* Synchronous only; no streaming, async, tool calling or prompt caching (later modules).
* Idempotency keys are discussed, not implemented. Usage ignores cache/reasoning token breakdowns.
  `UsageTracker` is not thread-safe.
* `mypy` must be run per module because each module's package is named `src`.
* Quality comparison is measurement-only (validity rate, side-by-side text); no automated quality scoring.
