## Summary

<!-- What changes and why, in a few sentences. Link the module / issue. -->

## Type of change

- [ ] `feat` new behaviour  - [ ] `fix` bug fix  - [ ] `docs`  - [ ] `test`  - [ ] `refactor`  - [ ] `chore` / `ci`

## How it was verified

- [ ] `pytest` passes (offline; no real API calls)
- [ ] `ruff check . && ruff format --check .` clean
- [ ] `scripts/typecheck.sh` (`mypy --strict`) clean
- [ ] New behaviour has tests, including failure paths
- [ ] Anything that needs live OpenAI/Anthropic verification is called out below

## Review checklist

- [ ] No secrets, keys, tokens, `.env` files or real user data in the diff (`git diff --staged`)
- [ ] No hard-coded model IDs (use `OPENAI_MODEL` / `ANTHROPIC_MODEL`)
- [ ] External input, tool arguments and retrieved text are validated and treated as untrusted
- [ ] No `eval`/`exec` of model output; new tools follow least privilege
- [ ] Logging uses `logging` and redacts sensitive values; network calls have timeouts
- [ ] Docs updated (module README, root README / roadmap / CLAUDE.md as needed)
- [ ] Commits follow Conventional Commits; branch is named `<type>/<kebab-case>`

## Notes for reviewers

<!-- Risks, trade-offs, follow-ups, decisions that need approval. -->
