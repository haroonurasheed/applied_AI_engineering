# 01 — Python Foundations for AI Engineering

**Status:** complete · 126 tests · `ruff` and `mypy --strict` clean

Practical Python for someone who already knows PHP/Laravel/Symfony. Each example is a small,
runnable file built around an AI-engineering task (prompts, tokens, tool calls, retries,
HTTP APIs, validation, logs) with PHP comparisons and interview talking points.
**No API keys or network access are needed.** Model names in examples are placeholders
(`example-model`); real model IDs always come from environment variables.

## Layout

```
01_python_foundations/
├── README.md                              # this guide
├── src/
│   ├── __init__.py
│   ├── 01_variables_and_data_types.py     # types, truthiness, Decimal, cosine similarity
│   ├── 02_functions_and_type_hints.py     # params, hints, generics, decorators, chunking
│   ├── 03_classes_and_oop.py              # ABC providers, dataclasses, Protocol, agent
│   ├── 04_list_dict_and_comprehensions.py # reshaping messages, ranking, batching
│   ├── 05_exceptions_and_error_handling.py# custom errors, chaining, retry with backoff
│   ├── 06_async_await.py                  # gather, semaphore, timeout, TaskGroup, streaming
│   ├── 07_http_requests.py                # httpx GET/POST, timeouts, MockTransport
│   ├── 08_pydantic_models.py              # validation, schemas, SecretStr config
│   └── 09_logging.py                      # JSON logs, request ids, secret redaction
└── tests/
    ├── conftest.py                        # `load_example` fixture (see "Design notes")
    ├── test_data_types.py   test_functions.py   test_collections.py
    ├── test_oop.py          test_exceptions.py  test_async.py
    ├── test_http.py         test_pydantic.py    test_logging.py
```

Every source file starts with a docstring covering **what it does, why it matters, a
practical example, the PHP comparison and how to explain it in an interview**; the same
points are summarised per topic below.

## Setup and commands

From the repository root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # httpx, pydantic, pytest, ruff, mypy, ...
```

Run every example (all offline):

```bash
python 01_python_foundations/src/01_variables_and_data_types.py
python 01_python_foundations/src/02_functions_and_type_hints.py
python 01_python_foundations/src/03_classes_and_oop.py
python 01_python_foundations/src/04_list_dict_and_comprehensions.py
python 01_python_foundations/src/05_exceptions_and_error_handling.py
python 01_python_foundations/src/06_async_await.py
python 01_python_foundations/src/07_http_requests.py     # mock transport, no network
python 01_python_foundations/src/08_pydantic_models.py
python 01_python_foundations/src/09_logging.py
```

Validate:

```bash
pytest 01_python_foundations                  # 126 tests
pytest 01_python_foundations --cov=01_python_foundations/src
ruff check . && ruff format --check .
mypy 01_python_foundations/src                # one run per module (each has a `src` package)
```

A single test: `pytest 01_python_foundations/tests/test_exceptions.py -k retry -v`.

---

## Topics

### 01 · Variables and data types — [`01_variables_and_data_types.py`](src/01_variables_and_data_types.py)

1. **What:** `str`, `int`, `float`, `bool`, `None`, `list`, `tuple`, `set`, `dict`, `Decimal`.
2. **Why in AI:** a chat request is a list of dicts; embeddings are `list[float]`; retrieved
   ids are deduplicated with sets; money must not be a float.
3. **Example:** `cosine_similarity(a, b)`, `estimate_cost_usd(...)` (prices passed in, never hardcoded).
4. **PHP:** strongly typed at runtime (`"5" + 1` is an error); **`"0"` is truthy**; `//` floors
   (`-7 // 2 == -4`, `intdiv` gives `-3`); no int overflow; tuple has no PHP equivalent;
   `dict` ~ associative array; `None` ~ `null`; `len` counts code points like `mb_strlen`.
5. **Interview:** "Built-ins map directly onto JSON. I use `Decimal` for money,
   `math.isclose` for floats, tuples for immutable records and sets for deduplication."

### 02 · Functions and type hints — [`02_functions_and_type_hints.py`](src/02_functions_and_type_hints.py)

1. **What:** positional/keyword-only/positional-only params, defaults, `*args`/`**kwargs`,
   `X | None`, generics (`def first[T]`), closures, decorators (`timed`), `functools.cache`.
2. **Why in AI:** pipelines are chains of small functions; hints are checked by `mypy` and later
   drive tool schemas (module 03).
3. **Example:** `build_prompt`, `estimate_tokens`, `truncate_to_budget`, `chunk_text` (RAG overlap),
   `make_message`.
4. **PHP:** hints are not enforced at runtime (mypy ≈ PHPStan); `str | None` ≈ `?string`;
   mutable defaults are evaluated once (use `None`); decorators ≈ middleware/attributes;
   objects are passed by reference.
5. **Interview:** "I annotate every public function, run `mypy --strict`, use keyword-only
   options, avoid mutable defaults and use decorators for cross-cutting concerns."

### 03 · Classes and OOP — [`03_classes_and_oop.py`](src/03_classes_and_oop.py)

1. **What:** `__init__`, inheritance with `super()`, `ABC`/`@abstractmethod`, encapsulation
   (`_internal`, `__mangled`, `@property`), frozen dataclasses, `Protocol`, dunder methods,
   `@classmethod`/`@staticmethod`, composition.
2. **Why in AI:** swap providers (OpenAI, Anthropic, fake) behind one interface; keep secrets out of `repr`.
3. **Example:** `LLMProvider` → `EchoProvider`/`ScriptedProvider`; `Conversation`; `SimpleAgent`.
4. **PHP:** `__init__` ≈ `__construct`; no `private` keyword (convention + name mangling);
   `@dataclass(frozen=True)` ≈ `readonly` promoted properties; `Protocol` ≈ an interface
   satisfied implicitly; `__repr__` ≈ debug output, `__str__` ≈ `__toString`.
5. **Interview:** "I code against an abstract provider and inject the concrete one, so tests use
   a scripted fake. Credentials stay private and out of `repr`. I prefer composition over inheritance."

### 04 · Lists, dicts and comprehensions — [`04_list_dict_and_comprehensions.py`](src/04_list_dict_and_comprehensions.py)

1. **What:** list/dict/set comprehensions, generators, `Counter`, `defaultdict`, `sorted`/`heapq`,
   `|` merging, `itertools.batched`, `enumerate`, shallow vs deep copy.
2. **Why in AI:** filter/group messages, index documents, rank retrieval scores, batch texts for embedding APIs.
3. **Example:** `extract_user_messages`, `group_by_role`, `index_by_id`, `top_k`, `rank_documents`, `batch`.
4. **PHP:** comprehension ≈ `array_map`+`array_filter`; `{d["id"]: d …}` ≈ `array_column($rows, null, 'id')`;
   `a | b` right side wins (PHP `+` keeps left); assignment shares the list (PHP arrays copy on write).
5. **Interview:** "Comprehensions for simple transforms, generators for large or streaming data,
   and I watch shallow-copy aliasing of nested messages."

### 05 · Exceptions and error handling — [`05_exceptions_and_error_handling.py`](src/05_exceptions_and_error_handling.py)

1. **What:** custom hierarchy (`LLMError` → `RateLimitError`, `InvalidResponseError`,
   `ToolExecutionError`), `try/except/else/finally`, `raise … from exc`, retry with exponential backoff.
2. **Why in AI:** rate limits, timeouts, malformed JSON and failing tools are routine. Retry transient
   errors, surface permanent ones, never swallow errors.
3. **Example:** `parse_tool_call`, `execute_tool` (wraps tool failures), `call_with_retry`
   (injectable `sleep`, honours `retry_after`).
4. **PHP:** same model; Python adds `else`; `raise … from` ≈ `$previous`; never use bare `except:`;
   EAFP style (try first, handle after).
5. **Interview:** "One base exception per domain, retry only transient errors with a cap and
   backoff, log each retry, and keep the original cause chained."

### 06 · Async/await — [`06_async_await.py`](src/06_async_await.py)

1. **What:** `async def`/`await`, `gather`, `Semaphore`, `asyncio.timeout`, `return_exceptions`,
   `TaskGroup` + `except*`, async generators (streaming), `asyncio.to_thread`.
2. **Why in AI:** LLM calls are slow I/O. Five 0.1 s calls take 0.50 s sequentially and 0.10 s concurrently
   (see the demo output). FastAPI and streaming are async.
3. **Example:** `fake_llm_call` simulates an API; `run_sequential` vs `run_concurrent` vs `run_bounded`.
4. **PHP:** PHP-FPM blocks per process; Python's event loop multiplexes tasks on one thread
   (≈ ReactPHP/Amp/Fibers). One blocking call freezes everything; `gather` ≈ `Promise\all`.
5. **Interview:** "Async overlaps I/O waits. I bound concurrency with a semaphore, put timeouts on
   every await, and use `TaskGroup` so failures cancel siblings."

### 07 · HTTP requests — [`07_http_requests.py`](src/07_http_requests.py)

1. **What:** `httpx.Client` with base URL, headers and explicit `Timeout`; GET/POST JSON;
   `raise_for_status`; mapping to `ApiTimeoutError` / `ApiConnectionError` / `ApiStatusError`
   (with `is_retryable`); `httpx.MockTransport`.
2. **Why in AI:** every provider, vector DB and MCP server is an HTTP call; hangs and 429/5xx must be handled;
   mock transports make tests free and deterministic.
3. **Example:** `get_json`, `post_json`, `create_chat_completion` against a fictional endpoint
   served by `demo_transport()`.
4. **PHP:** `httpx` ≈ Guzzle/Symfony HttpClient; `MockTransport` ≈ `MockHandler`/`MockHttpClient`;
   reuse one client for connection pooling; catch `TimeoutException` before its parent `TransportError`.
5. **Interview:** "I inject the transport so unit tests never touch the network, set connect and read
   timeouts on every call, map errors to domain exceptions, and never log headers."

### 08 · Pydantic models — [`08_pydantic_models.py`](src/08_pydantic_models.py)

1. **What:** `BaseModel`, `Field` constraints, `field_validator`, `model_validator`, `computed_field`,
   `frozen`, `SecretStr`, `model_dump(_json)`, `model_validate_json`, `model_json_schema`.
2. **Why in AI:** model output is untrusted; validation turns it into typed objects. The same models give
   the JSON Schema for tool definitions (module 03) and FastAPI request/response types (module 08).
3. **Example:** `ChatRequest`, `ToolCall` (rejects `"rm -rf /"` as a name), `tool_definition`, `AppConfig.from_env`.
4. **PHP:** ≈ DTO + Symfony Validator/Serializer or Laravel FormRequest in one declaration; `model_dump`
   ≈ `toArray`; `frozen` ≈ `readonly`; lax mode coerces `"0.2"` → `0.2`.
5. **Interview:** "I parse LLM output into Pydantic models and handle `ValidationError` by retrying or
   asking the model to correct itself, with one source of truth for schemas."

### 09 · Logging — [`09_logging.py`](src/09_logging.py)

1. **What:** stdlib `logging` with a `JsonFormatter`, `RequestIdFilter` (`contextvars`),
   `RedactingFilter`, `configure_logging`, `request_context`, `log_llm_call`.
2. **Why in AI:** debugging non-deterministic systems needs model/token/latency metadata and request
   correlation; logs are a prime place to leak keys.
3. **Example:** one JSON line per LLM call with `total_tokens` and `latency_ms`; keys masked as
   `sk-***REDACTED***`.
4. **PHP:** ≈ Monolog/PSR-3; `Filter` ≈ processor; `extra=` ≈ context; libraries create loggers, the
   application configures handlers once.
5. **Interview:** "I log metadata rather than prompts, emit JSON with a request id, and redact secrets
   with a filter as defence in depth."

---

## Design notes

- **Numbered files are not importable** (`import 01_variables…` is a syntax error). Examples are run as
  scripts; tests load them through the `load_example` fixture in [`tests/conftest.py`](tests/conftest.py)
  using `importlib`, registering the module in `sys.modules` first (dataclasses/Pydantic need that).
- **No `pytest-asyncio`:** async tests use `asyncio.run`, avoiding an extra dependency.
- **Demo output uses `print`**: allowed only in these teaching scripts' `main()` (noted in `CLAUDE.md`).
- **Test files beyond the four requested:** `test_data_types`, `test_collections`, `test_async`,
  `test_http`, `test_logging` cover the other five examples.
- **Coverage** is ~73% overall; the uncovered lines are the `main()` demos, which were run manually.
- **mypy** checks `src/` strictly; tests are excluded (untyped by design).

## Dependencies introduced

`httpx` (HTTP client) and `pydantic` (validation), both added to `requirements.txt`.
Everything else is the standard library.

## PHP → Python cheat sheet

| PHP | Python |
|---|---|
| `$this->x` / `__construct` | `self.x` / `__init__` |
| `?string` | `str \| None` |
| `array_map` / `array_filter` | comprehension |
| `array_column($a, null, 'id')` | `{d["id"]: d for d in a}` |
| `$a ?? $b` | `a if a is not None else b`, `d.get(k, b)` |
| `json_encode` / `json_decode($s, true)` | `json.dumps` / `json.loads` |
| `try/catch/finally` | `try/except/else/finally` |
| `new E($m, 0, $prev)` | `raise E(m) from prev` |
| Guzzle / Symfony HttpClient | `httpx` |
| Monolog | `logging` |
| Composer / `composer.json` | `pip` / `requirements.txt` / `pyproject.toml` |
| PHPUnit / PHPStan | `pytest` / `mypy` |
| Laravel FormRequest, Symfony Validator | Pydantic |

## Interview checklist

Be ready to explain: truthiness differences; `Decimal` vs `float`; mutable default arguments; ABC vs
Protocol; what `from exc` does; retry only transient errors; why `gather` is faster than sequential
awaits and when async does *not* help; timeouts on every network call; why validate LLM output;
what to log (metadata) and what not to (secrets, raw prompts).
