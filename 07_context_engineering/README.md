# 07 — Context Engineering and Token Optimization

**Status:** complete · 60 offline tests · 100% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**not yet verified against live provider caching** (see [Limitations](#limitations-and-open-items))

Control what goes into the context window and what it costs: a conservative token estimator, a budgeter that
**provably never exceeds the limit**, conversation memory that summarises old turns, and prompt-cache building
blocks and diagnostics. No new dependencies; the offline demo needs no keys.

## Layout

```
07_context_engineering/
├── README.md
├── src/
│   ├── __init__.py          # registers module 02 as `llm_apis`
│   ├── token_counter.py     # TokenCounter interface, HeuristicCounter, count_messages
│   ├── budget.py            # ContextBudget, build_context → ContextPlan, BudgetExceededError
│   ├── history.py           # summarize(), ConversationContext (compaction + truncation fallback)
│   ├── offline_llm.py       # BulletSummarizer: deterministic stand-in summariser
│   ├── prompt_cache.py      # PrefixMonitor, anthropic_system_blocks, CacheUsage, cached_cost
│   └── examples/context_demo.py
└── tests/                   # one test file per source module (+ conftest.py, helpers.py)
```

## Setup and commands

```bash
cd 07_context_engineering
python -m src.examples.context_demo          # offline; compares three strategies and shows cache diagnostics
pytest 07_context_engineering --cov=07_context_engineering/src   # from the repository root
```

## What the demo shows

A 14-turn conversation under a 1,200-token window (900-token input limit), estimated input tokens summed over
all turns: **no management 12,299** (and it would overflow), **truncation only 9,079**, **summary + truncation
7,016** (a deterministic summariser stands in for a model). Then a system prompt containing a timestamp is
flagged as a cache-buster. Token counts are estimates, costs use example prices.

## Concepts

### Token counting
Planning needs a number *before* the call. `HeuristicCounter` estimates `ceil(utf-8 bytes / 3)`: English is
about 4 bytes/token, so it over-counts (safe), and for non-Latin scripts bytes are a better proxy than
characters. `TokenCounter` is an interface so an exact counter (OpenAI `tiktoken`, Anthropic's token-counting
endpoint) can be plugged in without touching the budgeter. The provider-reported `usage` stays the source of
truth afterwards.

### Budgeting (`build_context`)
`input_limit = (window − max_output) × (1 − safety_margin)`. Priority order: **required** (system prompt +
current question; error if they do not fit, never silently cut) → **summary** (dropped if too big) →
**documents** in rank order, whole documents, up to `document_share` of the limit → **history** newest first.
The plan is re-measured on the exact final strings, so `plan.input_tokens <= input_limit` holds by
construction (and a 300-case randomised test checks it). Kept history always starts with a user turn.

### Memory (`ConversationContext`)
Recent turns stay verbatim. When history + summary exceed `compact_threshold` (60%) of the limit, everything but
the last `keep_recent` messages is summarised (previous summary folded in) and removed; the summary has a hard
size cap. If the summariser is missing or fails, the budgeter still truncates at planning time, so an outage
degrades quality, not correctness. **Trade-off:** truncation is free but forgets; summarisation keeps the gist
but costs a call and can lose exact details (IDs, numbers), so pin must-keep facts in the system prompt.

### Prompt caching (verified against current Anthropic and OpenAI docs)
* **Anthropic:** explicit `cache_control: {"type": "ephemeral"}` on a block; the prefix (tools → system →
  messages) up to it is cached; 5-minute default lifetime refreshed on use; prompts below a model-specific
  minimum are silently not cached; `usage.input_tokens` excludes cached tokens (total = input + cache read +
  cache creation); reads cost a fraction of the input price, writes a premium.
* **OpenAI:** automatic for long-enough prompts; cached tokens are reported in the usage details and are
  *included* in the input total.
* **Here:** order prompts stable-first (the budgeter does); `PrefixMonitor` reports which named prefix part
  changed between calls (timestamps, reordered tools, per-user text: the usual reasons for a 0% hit rate);
  `anthropic_system_blocks` places the breakpoint on the last stable block, or none below the minimum you pass
  in; `CacheUsage` / `cached_cost` split usage and price it with multipliers **from configuration**, because
  minimums and multipliers differ per model and change.

## Security

* Summaries and documents are untrusted: HTML-escaped, wrapped in tags, and the system prompt says they are
  data. The summariser prompt escapes the conversation it summarises (tested with hostile text). A poisoned
  message can still colour a summary — it is given no authority, but this is mitigation, not a guarantee.
* Bounded everything: summary size, document share, history, output tokens; no unbounded memory growth.
* No secrets handled; logs carry counts only, never message text.

## Error handling

`BudgetExceededError` (required parts too big), `SummarizationError` (blank summary), provider errors from
Module 02 (`LLMError`). A summariser failure is logged and falls back to truncation; invalid configuration
raises `ValueError` at construction.

## Limitations and open items

* **The token estimate is not exact.** Use a safety margin, or plug in an exact counter; image/tool-definition
  tokens are not counted.
* **Prompt caching is not wired into live requests.** Module 02's clients do not send `cache_control` or read
  cache fields yet; adding that touches an approved module (**decision for you**). The helpers are tested
  offline only, and the OpenAI `cached_tokens` field names were taken from docs/SDK and are unverified live.
* The offline summariser extracts first sentences; real summary quality needs a real model.
* A failing summariser is retried on every `prepare` (at most one wasted call per turn).
* `ConversationContext` is not thread-safe and keeps history in memory only (no persistence).
* No measurement of *answer quality* versus context size (belongs with evaluation in module 09).
