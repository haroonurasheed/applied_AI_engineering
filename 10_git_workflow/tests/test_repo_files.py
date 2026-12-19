"""Guard tests for the workflow files (text assertions; no YAML dependency)."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
HOOKS = ROOT / ".githooks"


def test_ci_has_least_privilege_and_no_secrets() -> None:
    assert re.search(r"^permissions:\n  contents: read$", CI, re.MULTILINE)
    assert "secrets." not in CI
    assert "pull_request_target" not in CI
    assert "write" not in CI.replace("write-", "")
    assert "persist-credentials: false" in CI


def test_ci_runs_every_quality_gate() -> None:
    for command in (
        "ruff check .",
        "ruff format --check .",
        "scripts/typecheck.sh",
        "pytest",
        "python -m src.checks secrets",
        "python -m src.checks commits",
        "python -m src.checks branch",
    ):
        assert command in CI
    assert "-m integration" not in CI  # real-API tests never run in CI
    assert "requirements-dev.txt" in CI
    assert "cancel-in-progress: true" in CI
    assert "timeout-minutes:" in CI


def test_ci_untrusted_values_go_through_env() -> None:
    """Branch names and SHAs must reach shell steps via env vars, not ${{ }} interpolation."""
    for line in CI.splitlines():
        if line.strip().startswith("run:"):
            assert "${{" not in line


def test_ci_actions_are_pinned_to_a_major_version() -> None:
    uses = re.findall(r"uses:\s*(\S+)", CI)
    assert uses
    assert all(re.fullmatch(r"actions/[a-z\-]+@v\d+", u) for u in uses)


def test_pr_template_covers_the_review_checklist() -> None:
    template = (ROOT / ".github" / "pull_request_template.md").read_text().lower()
    for topic in ("secrets", "model ids", "untrusted", "least privilege", "tests", "conventional"):
        assert topic in template


@pytest.mark.parametrize("name", ["commit-msg", "pre-commit"])
def test_hooks_are_executable_posix_scripts(name: str) -> None:
    hook = HOOKS / name
    assert hook.read_text().startswith("#!/usr/bin/env sh\n")
    assert os.access(hook, os.X_OK)
    assert "set -eu" in hook.read_text()


def test_commit_msg_hook_end_to_end(tmp_path: Path) -> None:
    good = tmp_path / "good"
    good.write_text("feat: works\n")
    bad = tmp_path / "bad"
    bad.write_text("whatever\n")
    run = lambda f: subprocess.run(  # noqa: E731
        [str(HOOKS / "commit-msg"), str(f)], capture_output=True, text=True, check=False
    )
    assert run(good).returncode == 0
    assert run(bad).returncode == 1
