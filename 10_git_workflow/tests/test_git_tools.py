"""Tests for the git wrappers, using throwaway repositories."""

from collections.abc import Callable
from pathlib import Path

import pytest
from git_workflow import git_tools as gt

Repo = Callable[..., Path]


def test_root_branch_and_files(git_repo: Repo, tmp_path: Path) -> None:
    git_repo()
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    git_repo("add", "a.txt")
    git_repo("commit", "-qm", "feat: a")
    (tmp_path / "ignored.log").write_text("x")
    (tmp_path / ".gitignore").write_text("*.log\n")
    assert gt.repository_root(tmp_path) == tmp_path.resolve()
    assert gt.current_branch(tmp_path) == "main"
    assert gt.candidate_files(tmp_path) == [".gitignore", "a.txt", "b.txt"]
    git_repo("add", "b.txt")
    assert gt.staged_files(tmp_path) == ["b.txt"]
    (tmp_path / "b.txt").write_text("changed after staging")
    assert gt.staged_content(tmp_path, "b.txt") == "b"


def test_commit_messages(git_repo: Repo, tmp_path: Path) -> None:
    git_repo()
    for i, msg in enumerate(["feat: one", "fix: two\n\nbody here"]):
        (tmp_path / f"f{i}").write_text("x")
        git_repo("add", ".")
        git_repo("commit", "-qm", msg)
    found = gt.commit_messages(tmp_path, "HEAD")
    assert [m.strip() for _, m in found] == ["fix: two\n\nbody here", "feat: one"]
    assert all(sha for sha, _ in found)


def test_commit_messages_rejects_option_injection(tmp_path: Path) -> None:
    with pytest.raises(gt.GitError, match="must not start"):
        gt.commit_messages(tmp_path, "--output=/tmp/x")


def test_failure_is_wrapped(tmp_path: Path) -> None:
    with pytest.raises(gt.GitError, match="exit code"):
        gt.current_branch(tmp_path)


def test_missing_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(gt.GitError, match="cannot run git"):
        gt.run_git(["status"], tmp_path)


def test_detached_head_reports_head(git_repo: Repo, tmp_path: Path) -> None:
    git_repo()
    (tmp_path / "a").write_text("1")
    git_repo("add", ".")
    git_repo("commit", "-qm", "feat: a")
    git_repo("checkout", "-q", "--detach")
    assert gt.current_branch(tmp_path) == "HEAD"
