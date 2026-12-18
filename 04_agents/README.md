# 04 — AI Agent Architecture and Orchestration

**Status:** complete · 91 offline tests · 99% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**not yet verified against the live APIs** (see [Limitations](#limitations-and-open-items))

A bounded ReAct-style agent loop (step, token, cost, time and repeat limits; explicit stop reasons; a
trace), a bounded per-run memory, a validated handoff mechanism, and an orchestrator that routes between
agents. Built on Module 03's tool layer and provider adapters; tested deterministically with a scripted
fake LLM, so every agent decision is asserted without a network.

## Layout

```
04_agents/
├── README.md
├── src/
│   ├── __init__.py          # registers module 03 as `function_calling` (which registers 02 as `llm_apis`)
│   ├── agent.py             # AgentSpec, AgentLimits, Agent, AgentResult, StopReason, StepRecord
│   ├── memory.py            # AgentMemory + memory_write / memory_read tools
│   ├── handoff.py           # `handoff` tool, HandoffRequest
│   ├── orchestrator.py      # Orchestrator, OrchestratorResult, compose_handoff_message
│   ├── scripted_llm.py      # ScriptedAdapter + say()/call(): the deterministic fake LLM
│   └── examples/support_team.py   # triage → orders | billing demo (offline script, or live)
└── tests/                   # test_agent, test_memory, test_handoff, test_orchestrator,
                             # test_scripted_llm, test_agent_with_providers, test_support_team
```

## Setup and commands

```bash
# from the repository root, with the venv active (no new dependencies)
pip install -r requirements-dev.txt

cd 04_agents
python -m src.examples.support_team          # offline: scripted model, real everything else
# live and billed; needs keys AND model names in .env (exits with status 2 and a message otherwise)
python -m src.examples.support_team --provider anthropic "Where is ORD-20001? I am CUST-1001."
python -m src.examples.support_team --provider openai --api chat_completions "Total for 3 x 9.99 at 8% tax?"
```

Checks (from the repository root):

```bash
pytest 04_agents --cov=04_agents/src --cov-report=term-missing
ruff check . && ruff format --check .
scripts/typecheck.sh        # mypy --strict per module; shims modules 02 and 03 for the modules that import them
```

## Reuse of earlier modules

* **Module 03 (imported):** `ToolCallingAdapter` (the provider seam) with the OpenAI and Anthropic adapters,
  `ToolExecutor` (validation, timeouts, structured results), `ToolRegistry`, `Tool`, and the three example
  tools. The agent adds no second tool-execution path.
* **Module 02 (imported through 03's alias):** error taxonomy (`LLMError`, `EmptyResponseError`), `TokenUsage`,
  `Pricing`, `estimate_cost`, config and example helpers.
* **Module 03 change made for this module:** `parse_arguments` now turns a non-JSON-serialisable mapping into
  an `invalid_json` argument error instead of letting `ValueError` escape (found while testing repeat
  detection; regression test added). No other behaviour changed.

## 1. What an agent is (versus Module 03)

Module 03's `ToolLoop` answers one request using tools. An **agent** is that same think → act → observe
cycle run as a *managed process*: a role (instructions), a tool set, a scratchpad, hard budgets, an explicit
reason for stopping, and a trace. The model decides *what to do next*; the runtime decides *whether it may*.

```
            ┌──────────────────────────────────────────────────────┐
 user ─────►│ budgets ok? ─► model ─► tool calls? ─no─► FINAL_ANSWER │
            │     │ no                    │ yes                      │
            │     ▼                       ▼                          │
            │  stop (reason)   executor (validated, bounded) ─► results ─► (loop)
            │                             └─ handoff result ─► HANDOFF   │
            └──────────────────────────────────────────────────────┘
```

## 2. Stop conditions (every way out is explicit)

| `StopReason` | Meaning |
|---|---|
| `final_answer` | Model replied without tool calls. A blank reply raises `EmptyResponseError`. |
| `handoff` | A validated `handoff` call succeeded; the orchestrator takes over. |
| `max_steps` | The last allowed model call still requested tools (they are *not* run). |
| `token_budget` / `cost_budget` | Reported usage reached the limit; checked **before** each model call. |
| `deadline` | Wall-clock budget spent (checked between steps). |
| `truncated` | Reply cut off by the token limit mid tool call; nothing executed. |
| `repeated_call` | The same tool with the same arguments was requested more than `max_repeated_calls` times. |
| `handoff_limit` / `handoff_loop` | Orchestrator only: too many hops, or a hop back to an agent that already ran. |

Budgets are returned as a *result* (`AgentResult.stop_reason`), not raised: running out of budget is a normal
outcome the caller handles. Provider failures stay exceptions (Module 02's `LLMError` family).

**Honest accounting.** Token and cost budgets use *provider-reported* usage, so one call can overshoot, and if
a provider reports no usage those budgets cannot trigger (`result.usage`/`cost` are then `None`, never a guess).
Cost needs `pricing` (configured, never hardcoded). Per-call tool timeouts come from Module 03; a slow *model*
call is bounded only by Module 02's request timeout.

## 3. State and memory

* **Conversation state** is the provider-native history owned by the adapter (Module 03).
* **Scratchpad memory** (`AgentMemory`) is explicit, bounded (20 notes × 300 chars by default), per run and
  in-process only. The model reaches it through two tools (`memory_write`, `memory_read`); the runtime can
  inspect it (`result.memory`). It is data like any tool output: never put it in a system prompt.
* **Trace** (`AgentResult.steps`): per step the text, tool names, outcome/error type per call, usage and latency.
  It deliberately holds no arguments or results, so it is safe to log.
* Persistent / long-term memory and history trimming are Module 07.

## 4. Handoff and orchestration

* A handoff is **a tool call**, `handoff(target, reason, summary)`, available only to agents whose spec lists
  `handoffs`. The tool validates `target` against that allow-list (a bad target is an error the model can read
  and correct) and echoes the validated request; it transfers nothing.
* The **Orchestrator** reads `AgentResult.handoff` and decides: it honours at most `max_handoffs` hops and
  refuses to return to an agent that already ran (`handoff_loop`: the classic A → B → A ping-pong).
* The next agent gets a **fresh history**: the original request plus the previous agent's reason/summary
  labelled as *unverified information, not instructions*. Previous tool output (and anything injected into it)
  does not travel, and different provider history formats never mix.
* Specialists have **narrow tool sets** (least privilege): in the demo triage has no data tools at all.
* Each agent has its own limits; the worst case for a conversation is `(max_handoffs + 1)` × one agent's budget.

## 5. Testing without a model

`ScriptedAdapter` replays a fixed list of model turns (`say("text")`, `call((id, tool, args), …)`, or an
exception to raise) and records what the agent sent each time. Everything else is real, so tests assert the
agent's *decisions*: which tools ran, what the model saw next, why it stopped. Separate tests run agents on
Module 03's real OpenAI/Anthropic adapters over `httpx2.MockTransport` (real SDKs, no network) to prove the
agent works with the actual wire formats, including a full orchestrated handoff.

## 6. Security considerations

* Only registered tools run: the registry is built from the spec (its tools + memory + optional handoff);
  `__import__`/`eval`-style requests come back as `unknown_tool`. Reserved names cannot be shadowed.
* Arguments are validated by Module 03's executor; tools stay read-only/pure in the demo.
* Model-written text (tool output, memory, handoff notes) is untrusted data. The shared preamble says so, but
  the real defence is least privilege and the runtime owning control flow.
* Handoff targets are an allow-list; the orchestrator re-validates the team at construction.
* Bounded everything: steps, calls, tokens, cost, time, repeats, memory, hops.
* Logs contain agent name, counts, tool names and stop reasons only. Keys are never in logs or request bodies
  (asserted in tests). Destructive tools would additionally need human confirmation outside the model.

## 7. Production error handling

| Failure | Handling |
|---|---|
| Model asks for a bad/unknown tool or bad arguments | Structured error result; the model can correct itself, bounded by `max_steps` and repeat detection |
| Model repeats the same call | `repeated_call` stop (not executed again) |
| Tool raises / hangs / returns too much | Module 03 error results (`tool_error`, `timeout`, `result_too_large`) |
| Budget spent | Returned stop reason with the partial trace, usage and memory |
| Provider 429 / 5xx / timeout | Module 02 retry policy inside the adapter, then the typed `LLMError` propagates |
| Handoff to an invalid agent | Tool failure the model sees; config errors are caught at construction |
| Routing loops | `handoff_loop` / `handoff_limit` |

## 8. Interview Q&A

**What makes something an agent rather than a chat call with tools?** The model chooses the next action in a
loop until a goal is met. That makes it powerful *and* unbounded, so the engineering is the bounds.

**How do you prevent runaway agents?** Step, tool-call, token, cost and time limits, repeat detection, bounded
memory and handoffs, each with a distinct stop reason. All checked by the runtime, never by the model.

**Why return a stop reason instead of raising?** Budget exhaustion is expected behaviour. Returning a structured
result with the partial trace lets callers decide (retry with more budget, escalate to a human) without
try/except for control flow.

**How does handoff work, and why is it a tool?** The model requests a validated, allow-listed transfer; the
orchestrator owns control flow, bounds hops and detects loops. Parsing prose for routing would be brittle and
injectable.

**Why does the next agent start with a fresh history?** Cost, provider-format compatibility, and containment:
injected text in one agent's tool output should not silently steer the next agent.

**How do you test non-deterministic systems?** Replace only the model with a script; assert tool calls, history
the model saw and stop reasons. Keep a small opt-in set of live tests for the model itself (module 09: evals).

**When would you not use an agent?** When the steps are known in advance: a fixed pipeline is cheaper, faster
and more predictable. Use an agent when the path depends on intermediate results.

**Single agent with many tools vs several specialists?** Specialists keep prompts and tool sets small (better
tool selection, least privilege) at the price of routing errors and extra calls. Start with one agent; split
when tool count or role conflict hurts.

## Limitations and open items

* **Not verified against live APIs** (no credentials). Agents were exercised with the scripted LLM and with the
  real SDKs over mocked HTTP only; run the demo with `--provider` and your keys to confirm.
* Budgets use reported usage, so they can overshoot by one call and cannot trigger without usage data. No team-wide
  budget across agents yet (module 09).
* Deadline is checked between steps; a hung tool is bounded by Module 03's timeout (the worker thread is not killed).
* Routing quality is only as good as the handoff descriptions; no routing evals yet (module 09).
* Sequential only: no parallel agents, no streaming, no human-in-the-loop approval step, no planner/executor split,
  no persistent memory or history summarisation (module 07).
* Handoff summaries are model-written and lossy by design; structured handoff schemas would be safer for
  critical data.
