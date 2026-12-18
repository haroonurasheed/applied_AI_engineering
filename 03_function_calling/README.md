# 03 — LLM Function Calling and Tool Execution

**Status:** complete · 148 offline tests · 98% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**not yet verified against the live APIs** (see [Limitations](#limitations-and-open-items))

A provider-neutral tool layer (definitions → registry → validated, bounded execution) and a bounded
execution loop with an OpenAI adapter (Responses API **and** Chat Completions) and an Anthropic adapter.
Three practical tools use fictional data only. It reuses Module 02's clients, error taxonomy, retries and
token accounting instead of duplicating them.

## Layout

```
03_function_calling/
├── README.md
├── src/
│   ├── __init__.py               # registers module 02 as `llm_apis` (see "Reuse" below)
│   ├── tool_schema.py            # ToolInput, Tool, @tool, ToolFailureError; per-provider schemas
│   ├── tool_registry.py          # ToolRegistry: register / get / no duplicates / schema lists
│   ├── tool_validation.py        # parse_arguments, validate_arguments (untrusted model output)
│   ├── tool_executor.py          # ToolExecutor: bounded, timed, structured results
│   ├── execution_loop.py         # ToolLoop + ToolCallingAdapter ABC + loop limits/errors
│   ├── openai_function_calling.py  # OpenAIToolAdapter (responses | chat_completions)
│   ├── anthropic_tool_use.py     # AnthropicToolAdapter
│   └── examples/                 # customer_lookup, order_status, invoice_calculator (+ _common)
└── tests/                        # 7 required test files + test_example_tools.py; helpers.py, conftest.py
```

## Setup and commands

```bash
# from the repository root, with the venv active (no new dependencies in this module)
pip install -r requirements-dev.txt
cp .env.example .env     # only needed for live runs: keys AND model names (never hardcoded)
```

Offline demos (no keys, no network) execute sample calls directly, including invalid ones. Run them
**from the `03_function_calling` directory**:

```bash
cd 03_function_calling
python -m src.examples.customer_lookup
python -m src.examples.order_status
python -m src.examples.invoice_calculator
# live (billed) loop with a real model; exits with status 2 and a message if not configured
python -m src.examples.order_status --provider anthropic "Where is ORD-20001? I am CUST-1001."
python -m src.examples.invoice_calculator --provider openai --api chat_completions
```

Checks (from the repository root):

```bash
pytest 03_function_calling --cov=03_function_calling/src --cov-report=term-missing
ruff check . && ruff format --check .
scripts/typecheck.sh        # mypy --strict per module; shims module 02 as `llm_apis` for module 03
```

## Reuse of modules 01 and 02

* **Module 02 (imported):** `OpenAIClient` / `AnthropicClient` (credentials, model, timeout, SDK instance),
  the error taxonomy (`LLMError` family), `RetryPolicy` / `retry_call`, token accounting, the example
  helpers (`load_settings`, `require`, `fail`). Every module's package is literally named `src`, so
  `src/__init__.py` loads `02_llm_apis/src` under the alias `llm_apis` (the same trick 02's tests use).
  Module 02 got a small, additive, behaviour-preserving refactor so this is possible: public `sdk` and
  `timeout_seconds` properties, public `translate_openai_error` / `translate_anthropic_error`, and
  `usage_from_openai_responses`. Its tests were extended (204 pass).
* **Module 01 (patterns only):** its files are numbered (`01_…py`) and not importable, so nothing is
  imported. The *ideas* are reused: Pydantic models as the single source of truth for schema and
  validation, exception chaining (`raise … from exc`), and not echoing sensitive input.

## 1. What function calling is

The model cannot run code or read your database. **Function calling** is a protocol: you describe tools
(name, description, JSON Schema for the arguments); the model may answer with a *structured request*
("call `order_status` with these arguments"); **your code** runs the function and sends the result back;
the model then writes the final answer. The model never executes anything.

PHP analogy: the model is a client posting JSON to your controller. The controller (executor) must validate
the payload like any other untrusted request, then call a service, then return a response.

## 2. How an LLM selects a tool

Tool names, descriptions and schemas are put in the model's context. The model was trained to emit a
tool request when the user's need matches a description. So **descriptions are prompts**: say *when* to use
the tool and what the arguments mean. Selection is probabilistic: it can pick the wrong tool, invent
argument values, or skip tools entirely. Therefore: validate everything, keep tools few and distinct, and
never rely on the model for authorisation. This module leaves `tool_choice` on automatic (Anthropic's
current models reject forced tool choice, and "forcing" is rarely needed).

## 3. How tool execution works

```
user ─► model ─► tool request(s) ─► ToolExecutor ─► result(s) ─► model ─► …  ─► final text
                                     │ 1. registry lookup (allow-list; unknown ⇒ error result)
                                     │ 2. parse JSON, size limit
                                     │ 3. validate with the tool's Pydantic model (extra="forbid")
                                     │ 4. run handler in a bounded thread pool, with a timeout
                                     │ 5. serialise (JSON only), size-limit the result
```

* **Results are always structured:** `{"ok": true, "result": …}` or
  `{"ok": false, "error": {"type", "message", "problems"?}}`. Error types: `unknown_tool`,
  `invalid_arguments`, `timeout`, `tool_failure`, `tool_error`, `result_not_serializable`,
  `result_too_large`, `call_limit_exceeded`. The model reads them and can fix its arguments or apologise.
* **Safe vs internal failures:** a handler raising `ToolFailureError` is *meant* for the model (its message is
  shown, truncated). Any other exception is logged with a traceback server-side and the model only sees
  a generic message: stack traces and paths are not leaked.
* **The loop** (`ToolLoop`): ask the model; if it requests tools, append its turn **verbatim**, execute
  every call, append one result per call id, repeat. Bounded by `max_iterations` (5), calls per turn (8),
  total calls (20) and a wall-clock budget. Excess calls are *answered* with `call_limit_exceeded`,
  because providers reject histories with unanswered call ids. A reply cut off by the token limit is
  never executed (its arguments may be truncated).

## 4. OpenAI vs Anthropic tool calling

| Concern | OpenAI Responses API (default) | OpenAI Chat Completions | Anthropic Messages |
|---|---|---|---|
| Declaration | flat `{"type":"function","name","description","parameters"}` | `{"type":"function","function":{…}}` | `{"name","description","input_schema"}` |
| Request | output item `function_call` (`call_id`, `name`, `arguments`) | `message.tool_calls[]` | `tool_use` content block (`id`, `name`, `input`) |
| Arguments | JSON **string** | JSON **string** | parsed **object** |
| Result | input item `function_call_output` (`call_id`, `output`) | `{"role":"tool","tool_call_id","content"}` | `tool_result` block (`tool_use_id`, `content`, `is_error`) |
| Several calls | several output items | several `tool_calls` | several blocks; **all results in one user message** |
| Keep the model's turn | append `output` items unchanged (incl. reasoning) | append the assistant message | append `content` blocks unchanged (incl. thinking) |
| Stop signal | no function_call items | `finish_reason: "tool_calls"` | `stop_reason: "tool_use"` |

Notes: the user's brief mentions `tool_calls`, which is the Chat Completions field. OpenAI's current
documentation now presents the **Responses API** (and says newer models require it for tool calling), so
the adapter defaults to `api="responses"` and supports `api="chat_completions"` as well. Schemas are
non-strict (`strict: false`) because OpenAI's strict mode requires every field to be required; this module
validates locally instead.

## 5. Function calling vs MCP

| | Function calling | MCP (Model Context Protocol, module 05) |
|---|---|---|
| What it is | A model-API feature: tool schemas in the request, tool requests in the response | A protocol between an AI *application* and tool *servers* |
| Who runs the tool | Your application code, in-process | An MCP server (separate process or service) |
| Reuse | Tool definitions live in one app | One server serves many apps/models |
| Discovery | You hard-code the tool list | Client lists tools from the server at runtime |
| Relationship (built in module 05: `remote_tools`) | MCP does not replace it: an MCP client still passes the discovered tools to the model *via function calling* and relays the calls to the server |

## 6. Security considerations

* **Never execute arbitrary Python from a model.** There is no `eval`/`exec`/shell in this module. Only
  tools in the registry can run; the lookup is by exact name in a dictionary.
* **Validate every argument** with the tool's Pydantic model: types, ranges, string patterns, no unknown
  fields. Failures return field names and messages, never the supplied values.
* **No arbitrary queries.** Tools take typed ids and look up fixed data. `customer_id` must match
  `^CUST-\d{4}$`, so SQL-like input is rejected before any lookup.
* **Authorisation belongs in the handler.** `order_status` only returns an order owned by the given
  customer and gives the same answer for "missing" and "not yours". In production the customer id comes
  from the authenticated session, not from the model.
* **Timeouts and bounded execution:** per-call timeout, bounded worker pool, argument/result size limits,
  iteration/call/time budgets, bounded retries.
* **Credentials stay out of logs:** log records carry tool name, call id, outcome and duration only; no
  arguments, results or prompts. Keys live in `SecretStr` (module 02) and tests assert they never appear
  in request bodies.
* **Prompt injection:** tool results are data, not instructions. The system prompt says so, but the
  real defence is least privilege: tools here are read-only/pure, so an injected instruction cannot do harm.
  Destructive tools would need explicit human confirmation outside the model.

## 7. Production error handling

| Failure | Handling |
|---|---|
| Malformed / truncated JSON arguments | `invalid_arguments` result; model retries (bounded by `max_iterations`) |
| Missing or wrong-typed argument | field-level `problems` in the result |
| Unknown tool name | `unknown_tool` result listing available tools; nothing executed |
| Tool raises | `tool_failure` (safe message) or `tool_error` (generic); loop continues |
| Tool hangs | `timeout` result. **Caveat:** Python threads cannot be killed; the worker stays busy until the handler returns. The pool is bounded, so leaks are bounded; use process isolation for untrusted/hard-real-time tools |
| Huge or non-JSON result | `result_too_large` / `result_not_serializable` |
| Model loops forever | `MaxIterationsError` (carries the partial result), call and time budgets |
| Reply cut off mid tool call | `TruncatedToolCallError`, nothing executed |
| Rate limit / 5xx / timeout from provider | Module 02 error types; adapter retries with backoff when given a `RetryPolicy`; otherwise raised |
| 401 / 400 | Not retried; raised as `AuthenticationError` / `InvalidRequestError` |
| Empty final answer / refusal | `EmptyResponseError` |

Side-effecting tools need idempotency keys before they are ever retried (see Module 02, idempotency).

## 8. Interview Q&A

**Does the model call my function?** No. It emits a structured request; my code decides whether and how to
run it. That is why validation, allow-lists and authorisation are mine to enforce.

**What must be in the history for the second request to be valid?** The model's tool-request turn exactly
as returned (OpenAI: output items including reasoning; Anthropic: content blocks), then one result per
call id (Anthropic: all in a single user message, `tool_result` blocks first).

**How do you stop infinite loops and runaway cost?** Iteration cap, per-turn and total call caps, a wall-clock
budget, size limits on results, and loud errors that carry the partial result for debugging.

**What if the model sends invalid arguments?** Parse and validate with the same Pydantic model that generated
the schema. Return a structured error with field names, not values; the model usually corrects itself.
The loop's cap bounds the retries.

**Why not strict mode?** OpenAI strict schemas need all fields required and no defaults. I keep natural
schemas (optional fields, ranges) and validate server-side, which I need anyway because strict mode is
not a security boundary.

**How do you stop one user reading another's order?** The model is not an authorisation layer. The handler
checks ownership and returns an identical error for "missing" and "not yours".

**How would you test it without the APIs?** Real SDKs on `httpx2.MockTransport`: tests assert the exact
request bodies (tool declarations, history shape, `tool_result` grouping) and replay recorded-style
responses, including malformed arguments, 4xx/5xx, truncation and retries.

**When would you prefer MCP?** When tools are shared by several apps or owned by another team, or when you
want runtime discovery. Inside one app, plain function calling is simpler.

**Parallel tool calls?** Supported: all requests of one turn execute concurrently in the bounded pool and
results keep the request order. Handlers must therefore be thread-safe and independent.

## Limitations and open items

* **Not verified against live APIs** (no credentials were available). OpenAI Responses shapes were checked
  against OpenAI's current documentation and the installed SDK types; Chat Completions and Anthropic shapes
  against SDK types and Anthropic's tool-use guide. Run the offline demos with `--provider` and your keys
  to confirm before relying on it.
* A timed-out handler keeps running in its thread (see §7).
* The loop is synchronous and non-streaming; no streaming tool-call deltas, no server-side tools, no
  `pause_turn` handling, no forced `tool_choice`.
* History is re-sent whole each iteration; trimming/summarising is Module 07.
* No repeat-call detection (the model re-requesting the identical failing call) beyond the caps.
* Tools are in-memory fictional data; there is no persistence or real authentication.
