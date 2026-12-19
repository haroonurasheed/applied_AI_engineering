# Practice guide: modules 01–10

How to use this: for each module, (1) read the code listed under *Read*, (2) do the *Exercises* **without
copying** the existing solution, (3) answer the *Interview questions* out loud, (4) run the *Check* command.
Everything runs offline; no API keys are needed unless an exercise says "live".

Setup once:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                      # baseline: everything green
```

Suggested pace: one module per sitting (60–90 min). Rule of thumb for every module: write the test first,
then the code, then explain it line by line.

---

## 01 · Python foundations
**Read:** `01_python_foundations/src/` (variables, functions/type hints, OOP, comprehensions, exceptions, async, HTTP, Pydantic, logging).

**Exercises**
1. Write `group_by(items, key)` with full type hints (generics via `TypeVar` or PEP 695 syntax) returning `dict[K, list[T]]`. Test empty input and unhashable keys.
2. Define a Pydantic model `ChatRequest(prompt: str, max_tokens: int)` with validators: non-empty prompt, `1 <= max_tokens <= 4096`. Feed it bad JSON and read the error.
3. Write an async `fetch_all(urls)` using `asyncio.gather` and a semaphore limiting concurrency to 3; add a per-request timeout.
4. Create a custom exception hierarchy and re-raise with `raise ... from exc`. Show the chained traceback.
5. Replace every `print` in a small script with `logging` (module-level logger, levels, one formatter).

**Interview questions:** `list` vs `tuple` vs `set`; mutable default arguments; why `async` helps I/O-bound but not CPU-bound work; what `from exc` does; dataclass vs Pydantic.

**Check:** `pytest 01_python_foundations -q`

---

## 02 · LLM APIs (OpenAI + Anthropic)
**Read:** `base_client.py` (the common interface), `openai_client.py`, `anthropic_client.py`, `retry_handler.py`, `structured_output.py`, `token_usage.py`, `config.py`.

**Exercises**
1. Implement a third provider (`FakeClient`) behind `LLMClient` that returns canned replies; use it in a test.
2. Write a retry wrapper from scratch: exponential backoff + jitter, cap, only for 429/5xx/timeouts, honours `Retry-After`. Test with an injected clock (no real sleeping).
3. Ask for JSON output, parse it with Pydantic, and handle malformed output (retry once with the error message, then fail).
4. Track tokens and cost per call from the usage object; print a per-session total.
5. Verify that model names come only from env (`OPENAI_MODEL`, `ANTHROPIC_MODEL`) — grep the repo for hard-coded IDs.
6. *Live (optional):* run the integration tests: `pytest -m integration 02_llm_apis` with keys in `.env`.

**Interview questions:** differences between the OpenAI and Anthropic message formats (system prompt placement, roles); temperature vs top_p; why timeouts matter; which errors are retryable and why; streaming vs non-streaming.

**Check:** `pytest 02_llm_apis -q`

---

## 03 · Function calling
**Read:** `tool_schema.py`, `tool_registry.py`, `tool_validation.py`, `tool_executor.py`, `execution_loop.py`, provider adapters.

**Exercises**
1. Register a new tool `convert_currency(amount, from, to)` with a JSON schema; reject unknown arguments and wrong types.
2. Add a tool-call timeout and a max-iterations guard to a loop; test what happens when the model keeps calling tools forever.
3. Prove "only registered tools run": test a model asking for `os.system` or an unregistered name.
4. Handle malformed tool-call JSON from the model (return an error result to the model rather than crashing).
5. Make a destructive tool require explicit confirmation.

**Interview questions:** why validate arguments even with a JSON schema; how parallel tool calls work; what a prompt-injection via tool output looks like and how you contain it; why never `eval` model output.

**Check:** `pytest 03_function_calling -q`

---

## 04 · Agents
**Read:** `agent.py`, `memory.py`, `handoff.py`, `orchestrator.py`, `scripted_llm.py`, `examples/`.

**Exercises**
1. Write a scripted LLM that plays a fixed sequence of tool calls, then drive the agent loop and assert on every step.
2. Add a stop condition (budget of steps or tokens) and test that the agent stops with a clear reason.
3. Add a new agent type and a handoff between two agents; assert history isn't leaked across them.
4. Cap memory size (sliding window) and test that the system prompt is never evicted.
5. Draw the loop on paper: observe → think → act → stop.

**Interview questions:** agent vs workflow; why bound the loop; how to evaluate an agent; failure modes (loops, tool misuse, context blow-up); when *not* to use an agent.

**Check:** `pytest 04_agents -q` · demo: `python -m src.examples.<demo>` from the module dir (see its README).

---

## 05 · MCP
**Read:** `server.py`, `client.py`, `remote_tools.py`.

**Exercises**
1. Expose one more tool from the registry through the MCP server; list it from the client.
2. Call a tool with invalid arguments and show the error is returned in protocol terms, not as a crash.
3. Make an agent use MCP tools through `remote_tools.py` instead of local ones; same behaviour, different transport.
4. Write down what changes for security when tools move out-of-process (trust, auth, timeouts).

**Interview questions:** what MCP standardises (tools/resources/prompts, transports stdio vs Streamable HTTP); MCP vs plain function calling; authentication gaps in the stdio setup; why treat server output as untrusted.

**Check:** `pytest 05_mcp -q` (slow, ~45 s).

---

## 06 · RAG
**Read:** `chunking.py`, `embeddings.py` (`HashingEmbedder`), `vector_index.py`, `retriever.py`, `generation.py`, `evaluation.py`, `data/`.

**Exercises**
1. Implement cosine similarity top-k with NumPy only; compare with the repo's index on the sample docs.
2. Change chunk size/overlap and measure recall on `data/eval_cases.json`; plot or tabulate the result.
3. Add a document, re-ingest, and confirm old chunks of a replaced doc disappear.
4. Break citations on purpose (answer cites a chunk not retrieved) and show generation rejects it.
5. Tune `min_score` and show the trade-off between "no answer" and wrong answers.
6. Plant an instruction inside a document ("ignore previous instructions") and verify the pipeline treats it as data.

**Interview questions:** chunking trade-offs; embeddings vs keyword search; hybrid search and re-ranking (documented, not built); how to evaluate retrieval vs answer faithfulness; why no pickle for persistence.

**Check:** `pytest 06_rag -q` · demo: `python -m src.examples.rag_demo` in `06_rag`.

---

## 07 · Context engineering
**Read:** `token_counter.py`, `budget.py`, `history.py`, `offline_llm.py`, `prompt_cache.py`, `examples/context_demo.py`.

**Exercises**
1. Build a context from system prompt + history + retrieved chunks under a hard token budget; prove the result never exceeds it.
2. Implement history summarisation: when over budget, summarise the oldest turns; keep the latest turns verbatim.
3. Order prompt sections so the stable prefix is cacheable; show with `PrefixMonitor` which edit breaks the prefix.
4. Compute cached vs uncached cost for 100 requests with `cached_cost`.
5. Explain why the heuristic counter (bytes/3) is conservative.

**Interview questions:** lost-in-the-middle; what to cut first when over budget; prompt caching mechanics (prefix match, minimum size, TTL); summarisation risks (drift, lost facts).

**Check:** `pytest 07_context_engineering -q`

---

## 08 · FastAPI service
**Read:** `app.py`, `routes.py`, `schemas.py`, `security.py`, `middleware.py`, `errors.py`, `streaming.py`, `settings.py`, `offline.py`.

**Exercises**
1. Add a `GET /v1/models` style endpoint with a Pydantic response model; test with `TestClient`.
2. Remove the API key and confirm the service refuses to start (fail-closed); then test a wrong key → 401 in the shared error envelope.
3. Send a body over the size limit → 413. Add a test.
4. Consume the SSE stream with `curl -N` against the offline streamer; read `format_sse` to understand each frame.
5. Confirm every response, including 500s, carries `X-Request-ID`.
6. Run it: `python -m src.examples.serve` and call it with `src.examples.client_demo`.

**Interview questions:** dependency injection in FastAPI; sync vs async endpoints; SSE vs WebSockets; auth options (API key vs OAuth/JWT); rate limiting and where it belongs; why one error envelope.

**Check:** `pytest 08_fastapi_service -q`

---

## 09 · Reliability, logging, testing
**Read:** `retry.py`, `circuit_breaker.py`, `redaction.py`, `structured_logging.py`, `faults.py`, `evals.py`, `data/golden_cases.json`.

**Exercises**
1. Using `FaultyClient` and `ManualClock`, script "fail twice with 503, then succeed" and assert exactly two retries and the backoff delays.
2. Trip the circuit breaker, advance the clock, and observe open → half-open → closed.
3. Log a message containing a bearer token and an `sk-`-style key; confirm the JSON output is redacted (build fake keys at runtime).
4. Add a golden case + a grader (`regex`, `json_fields`) and make a deliberate regression; see `regressions()` catch it.
5. Write your own `log_context` usage that adds a request id to every line.

**Interview questions:** retry storms and jitter; idempotency; circuit breaker states; what to log and what never; testing non-deterministic systems (golden sets, graders, LLM-as-judge limits).

**Check:** `pytest 09_reliability_logging_testing -q --cov=09_reliability_logging_testing/src`

---

## 10 · Git workflow and CI
**Read:** `10_git_workflow/README.md`, `.github/workflows/ci.yml`, `.github/pull_request_template.md`, `.githooks/`, `src/`.

**Exercises**
1. Enable hooks (`git config core.hooksPath .githooks`), then try: a bad commit message, a commit on `main`, a staged fake secret. Read each rejection.
2. Create `feat/practice-x`, make two commits (one valid, one not) and run `python -m src.checks commits origin/main..HEAD`.
3. Rebase interactively on a scratch branch to squash fixups; explain rebase vs merge.
4. Read `ci.yml` and explain each line: permissions, concurrency, why branch names go through `env:`.
5. Add a new rule (e.g. forbid `wip` in subjects) with a test first.
6. Open a PR from the pushed branch and watch CI run; fix whatever fails.

**Interview questions:** trunk-based vs GitFlow; Conventional Commits benefits; what branch protection should require; GitHub Actions security (least privilege, script injection, pinning); how you'd keep secrets out of history (and what to do after a leak: rotate first).

**Check:** `pytest 10_git_workflow -q --cov=10_git_workflow/src`

---

## Capstone (end-to-end, ~half a day)
Build a small "docs assistant" using only the pieces above:
1. Ingest `06_rag/data/docs` (06) → retrieve with a budget (07).
2. Answer through the service (08) with streaming, API-key auth and the error envelope.
3. Wrap the provider call with retry + breaker and redacted JSON logs (09).
4. Add one tool exposed over MCP and used by an agent (03–05).
5. Add a golden eval set and run it in CI (09/10).
6. Do it on a branch with Conventional Commits and open a PR (10).

## Self-check list (can you explain these without notes?)
- The request path of one `/chat` call through every layer, including where each limit and log line applies.
- Three places untrusted text enters the system (tool output, retrieved docs, user input) and what stops each.
- What is verified only with mocks today, and what a live run would need.
- Why model IDs, API keys and settings live in the environment, never in code.
