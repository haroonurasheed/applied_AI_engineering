# Development Roadmap

Each phase ends with passing tests, a module README, and **owner approval** before the next begins.

| Phase | Module | Key deliverables | New dependencies | Done when |
|---|---|---|---|---|
| 0 | Scaffolding | Structure, `CLAUDE.md`, README, config files | `python-dotenv`, dev tooling | Env initializes locally ✅ |
| 1 | 01 Python foundations ✅ | Settings loader, shared types, logging setup | — | Tests pass; `mypy --strict` clean |
| 2 | 02 LLM APIs ✅ | `LLMClient` interface, OpenAI + Claude adapters, config, retries, structured output, token accounting, model comparison (streaming deferred) | `openai`, `anthropic`, `pydantic-settings` | Mocked unit tests + one opt-in integration test per vendor |
| 3 | 03 Function calling ✅ | Tool definitions/registry, validated bounded executor, execution loop, OpenAI (Responses + Chat) and Anthropic adapters, 3 practical tools | — (reuses module 02) | Mocked provider tests: parallel calls, bad args, unknown tools, failures, loop limits |
| 4 | 04 Agents ✅ | Bounded agent loop (step/token/cost/time/repeat limits, stop reasons, trace), scratchpad memory, validated handoff, orchestrator, scripted fake LLM | — (reuses modules 02–03) | Deterministic tests with scripted fake LLM; agents also run on the real SDK adapters over mocked HTTP |
| 5 | 05 MCP ✅ | MCP server over Module 03's registry (tools, resource, prompt); sync client; allow-listed remote tools bridged into agents | `mcp` (v2 SDK; `jsonschema`, `anyio` already transitive) | Server runs over real stdio; client lists/calls tools; agent uses them |
| 6 | 06 RAG ✅ | Idempotent ingestion, heading-aware chunking, hashing (offline) and OpenAI embedders, NumPy in-memory vector index, verified cited answers, retrieval tool for agents, hit-rate/MRR evaluation | `numpy` (in-memory index; Chroma is a possible later extension) | Retrieval test with known-answer fixtures (hit rate ≥ 0.9, MRR ≥ 0.85, abstention 1.0) |
| 7 | 07 Context engineering ✅ | Conservative token estimator (pluggable), budget planner with a hard guarantee, history summarisation with truncation fallback, prompt-cache layout/diagnostics/cost | none (`tiktoken` deliberately not added) | Budget never exceeded in tests (incl. randomised property test) |
| 8 | 08 FastAPI service ✅ | Endpoints for chat, tools, RAG; SSE streaming; error handlers (+ API-key auth, request ids, size limit, health/readiness) | `fastapi`, `uvicorn` (`httpx`/`httpx2` already present for `TestClient`) | `TestClient` suite passes (101 tests, 100% coverage) |
| 9 | 09 Reliability/logging/testing ✅ | Generic retry/backoff (+ circuit breaker), structured JSON logging with redaction, eval harness, failure-injection helpers | — (no new dependencies) | Retries tested with injected failures (89 tests, 100% coverage) |
| 10 | 10 Git workflow ✅ | Commit/branch/PR conventions, PR template, CI workflow (+ commit/branch validators, secret scan, git hooks) | — (standard library only) | CI workflow runs lint, format, mypy and tests on push/PR; helper tooling tested (77 tests, 100% coverage). The workflow itself has not yet run on GitHub |

Phases 9 and 10 are applied incrementally from phase 1; their directories consolidate the result.

## Immediate next step

All ten phases are implemented. Remaining: owner approval of Phase 10, push to GitHub to see the CI workflow run for the first time, and live-API verification. Phases 2–9 are verified only against
mocked HTTP, scripted models or local stdio servers; run `pytest -m integration 02_llm_apis`, the module
03/04/05 demos with `--provider`, and the module 06 demo with `--embedder openai --provider …` and real
credentials to confirm. Module 07's prompt-caching helpers are not wired into live requests, and Module 08's real provider streaming (OpenAI/Anthropic SDK) is verified only against mocked SSE. MCP over Streamable HTTP is untested.
