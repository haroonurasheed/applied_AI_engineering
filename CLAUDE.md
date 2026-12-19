# CLAUDE.md — Project Guide for `applied-ai-engineering`

## Project objectives

A practical portfolio for an Applied AI Engineer interview. Each numbered module is a
small, runnable, tested demonstration of one skill: Python for AI, OpenAI/Anthropic APIs,
function calling, agents, MCP, RAG, context engineering, FastAPI, reliability, and Git practice.

Priorities: **clarity and correctness over breadth**. Every module should be explainable
line by line in an interview.

## Repository layout

- `NN_module_name/` — one self-contained module per topic (see `README.md` for the list).
  Each has its own `README.md`, `src` code, and `tests/`.
- `docs/` — project overview and roadmap.
- Root files: `pyproject.toml` (tool config), `requirements*.txt`, `.env.example`, `.gitignore`.

Modules are built **one at a time, in order, only after the owner approves the previous one**.
Do not scaffold or implement later modules ahead of time.

## Coding standards

- Python **3.12+**, always inside a virtual environment (`.venv`).
- PEP 8, enforced by `ruff` (line length 100). Format with `ruff format`.
- Full type hints on all public functions; `mypy --strict` should pass.
- Google-style docstrings on every public module, class and function.
- Prefer small pure functions, dataclasses/Pydantic models for structured data, `pathlib` over `os.path`.
- No wildcard imports, no mutable default arguments, no bare `except:`.
- Keep code minimal: no speculative abstractions, no unused dependencies, no dead code.

## Architecture guidelines

- Separate concerns: provider clients, business logic, and I/O (CLI/HTTP) live in different modules.
- Provider access goes through a thin interface so OpenAI and Anthropic are swappable and mockable.
- Configuration is read once from environment variables (via `python-dotenv`) and passed explicitly;
  no hidden globals.
- Tool/function schemas, prompts and system messages are kept in dedicated files or constants,
  not scattered through logic.
- Each module may depend on earlier modules' *documented* behaviour, but must remain runnable on its own.
- **Model IDs are never hardcoded.** They come from `OPENAI_MODEL` / `ANTHROPIC_MODEL` and must be
  verified against the official provider documentation when implementing an integration.
- Add a dependency only in the module that needs it, and pin a minimum version in `requirements.txt`.
- Later modules reuse earlier ones through import aliases registered in their `src/__init__.py`
  (03 → `llm_apis`, 04 → `function_calling`, 05 → `agents`, 06 → `function_calling`, 07 → `llm_apis`, 08 → `rag_pipeline` and `context_eng`, 09 → `llm_apis`); tests alias their own module under a unique
  name (never `mcp`, which is the SDK). `scripts/typecheck.sh` shims the aliases for mypy.

## Security requirements

- **Never hardcode, print, or log API keys** or other secrets. Read from environment variables only.
- `.env` is git-ignored; only `.env.example` (empty values) is committed.
- Redact secrets and avoid logging full prompts/responses containing user data at INFO level.
- Validate and sanitize all external input (HTTP bodies, tool arguments, retrieved documents).
- Treat tool outputs and retrieved text as untrusted (prompt-injection risk); never `eval`/`exec` model output.
- Tools exposed to models follow least privilege; destructive actions require explicit confirmation.
- Before any commit, check `git diff --staged` for secrets.

## Error handling and logging

- Use the `logging` module (never `print`; the only exception is the `main()` demo output of the
  teaching scripts in `01_python_foundations/src/`) with a module-level `logger = logging.getLogger(__name__)`.
- Define specific exception types; catch narrowly, re-raise with context (`raise ... from exc`).
- Retry only transient failures (rate limit, timeout, 5xx) with exponential backoff and a cap.
- Set explicit timeouts on every network call.

## Testing instructions

```bash
pytest                       # unit tests only (integration tests are skipped by default)
pytest --cov                 # with coverage
pytest -m integration        # real API calls; requires credentials in .env
ruff check . && ruff format --check .
scripts/typecheck.sh   # mypy --strict per module (each package is named `src`; shims 02 as `llm_apis` and 03 as `function_calling`)
```

- Tests live in `NN_module/tests/` and are named `test_*.py`.
- Unit tests must **not** call real APIs: mock provider clients. Real-API tests are marked `@pytest.mark.integration`.
- Test the failure paths (timeouts, malformed model output, missing env vars), not just the happy path.
- New behaviour requires a test in the same commit.

## Git practices

- Default branch is `main`. CI (GitHub Actions) lives in `.github/workflows/ci.yml`; see `10_git_workflow/README.md` for the branch, commit, PR and hook conventions.
- Branch per module/feature: `feat/02-llm-apis`. Do not commit directly to `main` once the repo is public.
- Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:` (also `ci:`, `build:`, `perf:`, `style:`, `revert:`); validated by `10_git_workflow` (`python -m src.checks commit-msg|commits|branch|secrets`).
- Small, focused commits. Commit only when asked.

## Working agreement for Claude

1. Implement only what the current task asks for; stop and wait for approval between modules.
2. Surface decisions and trade-offs to the owner instead of silently choosing.
3. Run tests and linters before reporting a task as done, and report failures honestly.
