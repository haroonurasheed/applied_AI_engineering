# Development Roadmap

Each phase ends with passing tests, a module README, and **owner approval** before the next begins.

| Phase | Module | Key deliverables | New dependencies | Done when |
|---|---|---|---|---|
| 0 | Scaffolding | Structure, `CLAUDE.md`, README, config files | `python-dotenv`, dev tooling | Env initializes locally ✅ |
| 1 | 01 Python foundations ✅ | Settings loader, shared types, logging setup | — | Tests pass; `mypy --strict` clean |
| 2 | 02 LLM APIs ✅ | `LLMClient` interface, OpenAI + Claude adapters, config, retries, structured output, token accounting, model comparison (streaming deferred) | `openai`, `anthropic`, `pydantic-settings` | Mocked unit tests + one opt-in integration test per vendor |
| 3 | 03 Function calling ✅ | Tool definitions/registry, validated bounded executor, execution loop, OpenAI (Responses + Chat) and Anthropic adapters, 3 practical tools | — (reuses module 02) | Mocked provider tests: parallel calls, bad args, unknown tools, failures, loop limits |
| 4 | 04 Agents ✅ | Bounded agent loop (step/token/cost/time/repeat limits, stop reasons, trace), scratchpad memory, validated handoff, orchestrator, scripted fake LLM | — (reuses modules 02–03) | Deterministic tests with scripted fake LLM; agents also run on the real SDK adapters over mocked HTTP |
| 5 | 05 MCP | MCP server exposing tools; client consumed by the agent | `mcp` | Server runs and client lists/calls tools |
| 6 | 06 RAG | Ingestion, chunking, embeddings, NumPy in-memory vector index, cited answers | `numpy` (in-memory index; Chroma is a possible later extension) | Retrieval test with known-answer fixtures |
| 7 | 07 Context engineering | Token counting, budgeting, history summarization, prompt caching | `tiktoken` (maybe) | Budget never exceeded in tests |
| 8 | 08 FastAPI service | Endpoints for chat, tools, RAG; SSE streaming; error handlers | `fastapi`, `uvicorn`, `httpx` (dev) | `TestClient` suite passes |
| 9 | 09 Reliability/logging/testing | Retry/backoff utility, structured logging, eval harness | — | Retries tested with injected failures |
| 10 | 10 Git workflow | Commit/branch/PR conventions, PR template, CI workflow | — | CI runs lint + tests on push (GitHub Actions, built in this final phase) |

Phases 9 and 10 are applied incrementally from phase 1; their directories consolidate the result.

## Immediate next step

Phase 5 (module 05, MCP), pending approval of Phase 4. Phases 2–4 are verified only against
mocked HTTP or scripted models; run `pytest -m integration 02_llm_apis` and the module 03/04 demos with
`--provider` and real credentials to confirm.
