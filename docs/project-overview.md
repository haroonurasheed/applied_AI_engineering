# Project Overview

## Purpose

Show, with working and tested code, that I can build production-minded LLM applications.
The repository is the evidence behind each interview talking point.

## Design principles

1. **Small and explainable.** Each module is minimal and can be walked through in minutes.
2. **Provider-agnostic.** OpenAI and Anthropic sit behind one interface; core logic does not import vendor SDKs.
3. **Testable without network.** Unit tests mock the provider; real-API tests are opt-in.
4. **Secure by default.** Secrets from environment only; model output and retrieved text are untrusted.
5. **Observable.** Structured logging and clear exceptions on every external call.

## Module dependency map

```
01 Python foundations ──► 02 LLM APIs ──► 03 Function calling ──► 04 Agents ──► 05 MCP
                              │                                      ▲
                              ├──► 06 RAG ──► 07 Context engineering ┘
                              │
                              └──► 08 FastAPI service (exposes 02–07)

09 Reliability/logging/testing and 10 Git workflow apply to every module.
```

## Module purposes

| Module | Purpose | Planned deliverable (not yet built) |
|---|---|---|
| 01 | Establish typed config, models and logging setup reused later | `Settings` loader, shared types |
| 02 | Call both vendors' chat APIs uniformly | `LLMClient` protocol + two adapters, streaming |
| 03 | Let a model request tool execution safely | Tool registry, JSON-schema validation, executor |
| 04 | Orchestrate multi-step tasks | ReAct-style loop with step/cost limits |
| 05 | Expose and consume tools via MCP | MCP server + client wired into the agent |
| 06 | Ground answers in documents | Ingest → chunk → embed → retrieve → answer with citations |
| 07 | Control cost and quality of prompts | Token counter, budgeter, summarizing memory |
| 08 | Serve it | FastAPI app with typed endpoints, error mapping, SSE streaming |
| 09 | Make it dependable | Retry/backoff, logging config, mocked-LLM fixtures, eval harness |
| 10 | Work like a professional | Branch/commit/PR conventions, example PR template |

## Out of scope (for now)

Fine-tuning, frontend UI, deployment/infra, authentication beyond a simple API key check.
