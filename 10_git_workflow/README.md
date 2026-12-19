# Module 10 — Git workflow and professional practice

**Status:** complete (awaiting approval). Cross-cutting: these practices apply from module 01.

Written conventions plus small, tested tooling that *enforces* them, locally (git hooks) and in CI
(GitHub Actions). Standard library only; no new dependencies.

## Conventions

### Branching

* `main` is the default, always-green branch. Work happens on short-lived branches and reaches `main`
  through a pull request.
* Name: `<type>/<kebab-case-description>`, e.g. `feat/02-llm-apis`, `fix/retry-after-header`. The type is one
  of the Conventional Commit types. Max 60 characters. Dependabot's own branches are accepted.

### Commits (Conventional Commits 1.0.0)

```
<type>[(scope)][!]: <description>

[body]

[footer(s)]
```

* Types: `feat`, `fix` (the only two the spec mandates) plus `docs`, `test`, `refactor`, `chore`, `ci`,
  `build`, `perf`, `style`, `revert`.
* `!` before the colon or a `BREAKING CHANGE:` footer (uppercase) marks a breaking change.
* House rules: lowercase type, header ≤ 72 characters, no trailing period, body lines ≤ 100 characters.
* Small, focused commits; one logical change each. Commit only when asked (agent rule in `CLAUDE.md`).

### Pull requests and review

Use [`.github/pull_request_template.md`](../.github/pull_request_template.md). It carries the review
checklist: tests incl. failure paths, ruff/mypy clean, no secrets or hard-coded model IDs, untrusted-input
handling, least privilege, logging redaction and timeouts, docs updated, conventions followed.
Anything that needs live OpenAI/Anthropic verification must be stated in the PR.

## Enforcement

| Where | What |
|---|---|
| `.githooks/commit-msg` | validates the message |
| `.githooks/pre-commit` | scans **staged content** for secrets / `.env`; refuses commits on `main` (override `ALLOW_COMMIT_TO_MAIN=1`); checks the branch name |
| `.github/workflows/ci.yml` | ruff, format check, `mypy --strict` (all modules), `pytest`, secret scan; on PRs also branch name and every commit message |

Enable the hooks once per clone (not done automatically): `git config core.hooksPath .githooks`.
Hooks need only `python3`; bypassing with `--no-verify` is possible, which is why CI repeats the checks.

CLI (run from this directory; exit 0 ok, 1 violations, 2 could not run):

```bash
python -m src.checks commit-msg .git/COMMIT_EDITMSG
python -m src.checks commits origin/main..HEAD
python -m src.checks branch            # or: branch feat/x
python -m src.checks secrets [--staged]
```

## Code

| File | Role |
|---|---|
| `src/conventional_commits.py` | parse/validate messages → `(ParsedCommit, problems)` |
| `src/branch_names.py` | branch-name validation |
| `src/secret_scan.py` | line scan for key shapes; Module 09's `SECRET_PATTERNS` reused (loaded by file path, so no LLM stack is imported) plus PEM, AWS and GitHub token shapes; reports file:line:kind only, never the match |
| `src/git_tools.py` | `git` wrappers: argument lists (no shell), timeout, errors → `GitError`, rejects option-like revision ranges |
| `src/checks.py` | argparse CLI used by hooks and CI |

## CI design notes

* `permissions: contents: read`; no `secrets.*`, no `pull_request_target`; checkout without persisted credentials.
* PR-controlled values (branch name, SHAs) reach the shell via `env:`, never `${{ }}` inside `run:` (script-injection guard).
* Runs offline: integration tests are deselected by `pyproject.toml`; no API keys exist in CI.
* `concurrency` cancels superseded runs; `timeout-minutes` bounds a hung job; pip cache keyed on `requirements-dev.txt`.
* Actions are pinned to major tags (`actions/checkout@v7`, `actions/setup-python@v7`, as listed in their READMEs when written).

## Tests

```bash
pytest 10_git_workflow --cov=10_git_workflow/src      # 77 tests, 100% coverage
```

Real throwaway git repositories (`tmp_path`) test the git wrappers and CLI. Fake secrets are built at runtime so
the repo scan stays clean. Guard tests assert on the workflow/hook/template text (least privilege, no secrets,
all gates present, env-based interpolation, executable hooks). The workflow has not run on GitHub yet.

## Limitations

* Secret scan is a tripwire of known shapes, not entropy- or history-based; use a dedicated scanner (and rotate
  anything that leaks) for more. `secret-scan: allow` suppresses a line.
* Actions are pinned to tags, not commit SHAs (SHA pinning is stronger against a compromised tag; Dependabot can maintain it).
* Branch protection, required reviews/status checks, and Dependabot config are GitHub settings, documented not code.
* No release automation or changelog generation (Conventional Commits makes it possible later).
* CI covers Linux and Python 3.12 only. Hooks are POSIX `sh`.
