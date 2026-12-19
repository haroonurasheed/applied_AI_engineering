# applied-ai-engineering

A practical portfolio demonstrating the skills of an **Applied AI Engineer**: building
reliable, tested software around large language models.

> **Status:** scaffolding and modules 01–10 complete. Modules are implemented one at a time — see the
> [roadmap](docs/roadmap.md).

## What this repository demonstrates

| # | Module | Skill demonstrated |
|---|--------|--------------------|
| 01 | [`01_python_foundations`](01_python_foundations/) | Typed, modular Python for AI work: config, data models, async basics |
| 02 | [`02_llm_apis`](02_llm_apis/) | OpenAI and Anthropic Claude API integration behind a common interface |
| 03 | [`03_function_calling`](03_function_calling/) | Tool schemas, model-requested tool calls, safe execution |
| 04 | [`04_agents`](04_agents/) | Bounded agent loop, memory, handoff, orchestration, stop conditions |
| 05 | [`05_mcp`](05_mcp/) | MCP server over the tool registry, client, MCP tools used by agents |
| 06 | [`06_rag`](06_rag/) | Chunking, embeddings, NumPy vector search, grounded answers with verified citations, retrieval evaluation |
| 07 | [`07_context_engineering`](07_context_engineering/) | Token estimation, hard-guaranteed context budgets, history summarisation, prompt-cache diagnostics |
| 08 | [`08_fastapi_service`](08_fastapi_service/) | Authenticated FastAPI service: chat, SSE streaming, tools, RAG, uniform error handling |
| 09 | [`09_reliability_logging_testing`](09_reliability_logging_testing/) | Generic retry + circuit breaker, redacted JSON logging, failure injection, eval harness |
| 10 | [`10_git_workflow`](10_git_workflow/) | Branching, Conventional Commits, PR template, review checklist, CI workflow, git hooks, secret scan |

Modules 09 and 10 are *cross-cutting*: their practices apply from module 01 onward, and their
dedicated directories hold the shared utilities and write-ups.

## Repository structure

```
applied-ai-engineering/
├── CLAUDE.md                  # Standards and working rules for AI-assisted development
├── README.md                  # This file
├── LICENSE                    # MIT License
├── pyproject.toml             # pytest, ruff, mypy configuration (no packaging)
├── requirements.txt           # Runtime dependencies (kept minimal)
├── requirements-dev.txt       # Test and quality tooling
├── .env.example               # Template of required environment variables
├── .gitignore                 # Excludes secrets, venvs, caches
├── docs/
│   ├── project-overview.md    # Goals, design principles, module dependencies
│   └── roadmap.md             # Phased plan with acceptance criteria
└── NN_<module>/               # One directory per topic, each with its own README
```

## Getting started

Requirements: **Python 3.12+**, Git.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements-dev.txt

cp .env.example .env               # then add your API keys to .env
```

Verify the toolchain:

```bash
python --version                   # 3.12.x or later
pytest                             # offline unit tests for modules 01–10 (integration tests are opt-in)
ruff check .
```

## Configuration

All credentials come from environment variables, loaded from `.env` (git-ignored).
See [`.env.example`](.env.example) for the full list. Keys are never hardcoded or logged.

## Development workflow

1. Read [`CLAUDE.md`](CLAUDE.md) for coding, security and testing standards.
2. Work on one module per branch (`feat/02-llm-apis`).
3. Run `pytest`, `ruff check .`, `ruff format --check .` and `scripts/typecheck.sh` before committing.
4. Use Conventional Commits.
5. Optional local guard rails: `git config core.hooksPath .githooks` (see [`10_git_workflow`](10_git_workflow/)).
   CI (`.github/workflows/ci.yml`) runs the same checks on every push to `main` and every pull request.

## License

Released under the [MIT License](LICENSE).
