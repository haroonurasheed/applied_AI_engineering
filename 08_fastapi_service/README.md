# 08 — FastAPI for AI Applications

**Status:** complete · 101 offline tests · 100% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**provider streaming verified only against mocked SSE; not yet verified against the live OpenAI/Anthropic APIs**
(see [Limitations](#limitations-and-open-items))

A typed, authenticated HTTP API over the earlier modules: **chat** (Module 02 clients + Module 07 context
budgeting), **SSE streaming**, **tools** (Module 03 registry/executor) and **RAG** (Module 06 retrieval and
verified citations). One error format, request ids, a request-size limit, health/readiness probes. Fully
functional offline: the default provider is a local echo model, so no credentials are needed.

## Layout

```
08_fastapi_service/
├── README.md
├── src/
│   ├── __init__.py       # registers module 06 as `rag_pipeline` and 07 as `context_eng` (→ 03, 02)
│   ├── app.py            # create_app(): settings, services, middleware, handlers, routers
│   ├── routes.py         # the endpoints (thin: validate → call service → shape response)
│   ├── schemas.py        # Pydantic request/response models (strict, size-limited)
│   ├── services.py       # build_services(): the only place that picks implementations (DI)
│   ├── streaming.py      # TextStreamer: real OpenAI/Anthropic streaming + simulated; SSE formatting
│   ├── errors.py         # one error envelope; mapping of library errors → HTTP statuses
│   ├── middleware.py     # request id, body-size limit, access log (pure ASGI, stream-safe)
│   ├── security.py       # X-API-Key dependency (hashed keys, constant-time compare)
│   ├── settings.py       # SERVICE_* configuration
│   ├── offline.py        # OfflineChatClient (echo) for credential-free runs
│   └── examples/         # serve.py (uvicorn), client_demo.py (in-process TestClient tour)
└── tests/                # test_settings_and_auth, test_middleware_and_errors, test_chat, test_streaming,
                          # test_tools_and_rag, test_services_and_examples (+ conftest.py, helpers.py)
```

## Setup and commands

```bash
# from the repository root, with the venv active
pip install -r requirements-dev.txt        # adds fastapi, uvicorn

cd 08_fastapi_service
python -m src.examples.client_demo          # offline tour of every endpoint, no server, no keys

SERVICE_API_KEYS=dev-key-change-me python -m src.examples.serve      # http://127.0.0.1:8000
curl -H 'X-API-Key: dev-key-change-me' -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}]}' http://127.0.0.1:8000/v1/chat
curl -N -H 'X-API-Key: dev-key-change-me' -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}]}' http://127.0.0.1:8000/v1/chat/stream

pytest 08_fastapi_service --cov=08_fastapi_service/src --cov-report=term-missing   # from the repo root
```

### Configuration (environment or `.env`; see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `SERVICE_API_KEYS` | none | Comma-separated accepted keys. **Required**: the app refuses to start without it |
| `SERVICE_AUTH_DISABLED` | `false` | Explicit opt-out for local experiments (logged as a warning) |
| `SERVICE_PROVIDER` | `offline` | `offline`, `openai` or `anthropic` (needs the Module 02 variables: key + model) |
| `SERVICE_EMBEDDER` | `hashing` | `hashing` or `openai` (needs `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL`) |
| `SERVICE_DOCS_ENABLED` | `false` | Serve `/docs` and `/openapi.json` |
| `SERVICE_MAX_REQUEST_BYTES` | `65536` | Request body limit |
| `SERVICE_CONTEXT_WINDOW` / `SERVICE_MAX_OUTPUT_TOKENS` | `8000` / `512` | Budgeting inputs (take the real window from your model's docs) |
| `SERVICE_RAG_DIR` | module 06 sample docs | Directory of `.md`/`.txt` files to index at startup |

## API

| Route | Auth | Purpose |
|---|---|---|
| `GET /health`, `GET /ready` | public | liveness; readiness (503 until the knowledge base is indexed) |
| `POST /v1/chat` | key | `{messages:[{role,content}…], max_tokens?}` → `{reply, provider, model, usage, context, request_id}` |
| `POST /v1/chat/stream` | key | same request, answer streamed as SSE: `meta`, many `delta`, `done` (or `error`) |
| `GET /v1/tools` | key | tool names, descriptions, JSON input schemas |
| `POST /v1/tools/{name}` | key | `{arguments:{…}}` → `{ok, result \| error}`; unknown tool 404, bad arguments 422, timeout 504, domain failure 200 `ok:false` |
| `POST /v1/rag/query` | key | grounded answer + verified citations, or a refusal (`no_context`, `not_answerable`, `uncited`) |
| `POST /v1/rag/search` | key | ranked passages only |

**Errors** all look like `{"error": {"code", "message", "request_id", "details"?}}`:

| Situation | Status | Code |
|---|---|---|
| Missing/invalid API key | 401 | `unauthorized` |
| Invalid request (schema, `max_tokens` over the cap) | 422 | `validation_error`, `max_tokens_too_large` |
| Body too large / prompt cannot fit the context budget | 413 | `payload_too_large`, `context_too_large` |
| Provider rate limit | 429 (+`Retry-After`) | `upstream_rate_limited` |
| Provider timeout/overload, or service misconfiguration | 503 | `upstream_unavailable`, `service_misconfigured` |
| Empty/unusable provider reply | 502 | `bad_upstream_response` |
| Anything unexpected | 500 | `internal_error` (generic message; details only in logs) |

## Design

* **Thin routes, injected services.** Routes only validate and shape; `Services` (built once in
  `build_services`) holds the clients, retriever, executor and budget. Tests swap fields on it; nothing is
  created at import time.
* **Sync endpoints in FastAPI's thread pool.** Provider SDKs, the tool executor and the NumPy index are blocking;
  plain `def` routes keep the event loop free without rewriting earlier modules as async.
* **Stateless chat.** The client sends the conversation; the server stores nothing (no memory growth, no session
  fixation, trivially scalable). Module 07's `build_context` trims old turns to the budget, so the prompt
  provably fits (413 if even the question cannot). Only `user`/`assistant` roles are accepted: a caller cannot
  inject a `system` message.
* **Streaming.** `TextStreamer` abstracts the source. `OpenAIStreamer`/`AnthropicStreamer` use the SDKs' real
  streaming; `ChunkedStreamer` completes the answer and then emits it in pieces (**simulated**: same wire
  format, no latency benefit) so offline runs and tests need no credentials. The first piece is fetched
  *before* the response starts, so a failure at the start still gets a real status code; a failure afterwards
  becomes an `event: error` (headers are already sent). The generator is closed on completion or disconnect.
* **One error format**, with fixed messages (never exception text) and the request id echoed in the body and
  the `X-Request-ID` header; library errors map to statuses as in the table above.
* **Reuse:** Module 02 (clients, retry, config, error taxonomy), 03 (tool registry/executor and example tools),
  06 (documents, embeddings, index, `RagAnswerer`), 07 (token counter, budget). Nothing was copied, and
  Modules 01–07 are unchanged.

## Security

* **Fail closed:** no API keys configured → startup error (unless auth is explicitly disabled). Keys are stored as
  SHA-256 digests and compared in constant time; missing and wrong keys are indistinguishable. Authentication
  runs before body validation.
* **Input hardening:** strict models (`extra="forbid"`), per-field and per-list size limits, body-size limit
  enforced on declared length *and* streamed chunks, request ids sanitised (no log/header injection).
* **Least privilege:** tool calls go through Module 03's executor (only registered tools, validated arguments,
  timeout, result-size cap); the RAG source filter is server-side only (the API accepts no `allowed_sources`);
  `/docs` is off by default.
* **No leaks:** error messages are fixed strings; access logs record method, path, status and duration only
  (no query string, headers or bodies); provider keys never appear in responses or logs.
* **Prompt injection:** RAG and context inputs get Module 06/07's escaping and data-not-instructions framing;
  chat roles are restricted. This is mitigation, not a guarantee.

## Limitations and open items

* **No live verification.** Real OpenAI/Anthropic streaming and non-streaming calls are tested only against mocked
  HTTP/SSE, not the live APIs.
* **No rate limiting or quotas** per key (put the service behind a gateway or add a limiter), no key rotation or
  scopes, no TLS (terminate it at a proxy), no CORS configuration.
* **No usage reporting in streams** and no streaming retry (retries apply to non-streaming calls only).
* **Stateless chat** means clients resend history (bounded by 50 messages × 8,000 characters and the budget).
* The RAG index is built at startup from a directory (a live embedder makes startup calls, and failure aborts
  startup); no hot reload or per-user document access control.
* The tool endpoint exposes the three Module 03 demo tools; there is no LLM-driven tool loop endpoint.
* `fastapi>=0.115` is the declared minimum; only 0.168 was tested. In the tested Starlette the `TestClient` uses
  `httpx2`, so the roadmap's "httpx (dev)" is covered by what is already installed.
* Requests are logged at INFO and not yet correlated into metrics/tracing (Module 09).
