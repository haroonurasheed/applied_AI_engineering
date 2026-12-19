"""Tests for the command-line entry point (exit codes and output hygiene)."""

from collections.abc import Callable
from pathlib import Path

import pytest
from git_workflow import checks
from git_workflow import git_tools as gt

Repo = Callable[..., Path]
KEY = "sk-" + "a1B2" * 6


def test_commit_msg(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good"
    good.write_text("feat: ok\n")
    bad = tmp_path / "bad"
    bad.write_text("nonsense\n")
    assert checks.main(["commit-msg", str(good)]) == 0
    assert checks.main(["commit-msg", str(bad)]) == 1
    assert "header must look like" in capsys.readouterr().err


def test_commit_msg_unreadable(tmp_path: Path) -> None:
    binary = tmp_path / "bin"
    binary.write_bytes(b"\xff\xfe")
    huge = tmp_path / "huge"
    huge.write_text("x" * (checks.MAX_MESSAGE_BYTES + 1))
    assert checks.main(["commit-msg", str(tmp_path / "missing")]) == 2
    assert checks.main(["commit-msg", str(binary)]) == 2
    assert checks.main(["commit-msg", str(huge)]) == 2


def test_branch(
    monkeypatch: pytest.MonkeyPatch, git_repo: Repo, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = git_repo()
    monkeypatch.chdir(repo)
    assert checks.main(["branch", "feat/x"]) == 0
    assert checks.main(["branch", "Bad Name"]) == 1
    assert checks.main(["branch"]) == 0  # main is valid, with a note
    assert "protected" in capsys.readouterr().err
    git_repo("checkout", "-q", "-b", "oops")
    assert checks.main(["branch"]) == 1


def test_commits_range(
    monkeypatch: pytest.MonkeyPatch, git_repo: Repo, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = git_repo()
    monkeypatch.chdir(repo)
    (repo / "a").write_text("1")
    git_repo("add", ".")
    git_repo("commit", "-qm", "feat: good")
    (repo / "b").write_text("2")
    git_repo("add", ".")
    git_repo("commit", "-qm", "sloppy message")
    assert checks.main(["commits", "HEAD~1..HEAD"]) == 1
    assert "header must look like" in capsys.readouterr().err


def test_commits_clean(monkeypatch: pytest.MonkeyPatch, git_repo: Repo) -> None:
    repo = git_repo()
    monkeypatch.chdir(repo)
    (repo / "a").write_text("1")
    git_repo("add", ".")
    git_repo("commit", "-qm", "feat: good")
    assert checks.main(["commits", "HEAD"]) == 0


def test_secrets_worktree_and_staged(
    monkeypatch: pytest.MonkeyPatch, git_repo: Repo, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = git_repo()
    monkeypatch.chdir(repo)
    assert checks.main(["secrets"]) == 0
    (repo / "leak.py").write_text(f"k = '{KEY}'\n")
    (repo / "blob.bin").write_bytes(b"\xff\xfe\x00")
    (repo / ".env").write_text("A=1\n")
    git_repo("add", "-f", "leak.py", "blob.bin", ".env")
    assert checks.main(["secrets"]) == 1
    assert checks.main(["secrets", "--staged"]) == 1
    err = capsys.readouterr().err
    assert "leak.py:1: api-key" in err
    assert ".env:0: env-file" in err
    assert KEY not in err


def test_secrets_staged_clean(monkeypatch: pytest.MonkeyPatch, git_repo: Repo) -> None:
    repo = git_repo()
    monkeypatch.chdir(repo)
    (repo / "ok.py").write_text("x = 1\n")
    git_repo("add", ".")
    assert checks.main(["secrets", "--staged"]) == 0


def test_staged_content_error_is_skipped(monkeypatch: pytest.MonkeyPatch, git_repo: Repo) -> None:
    repo = git_repo()
    monkeypatch.chdir(repo)
    (repo / "ok.py").write_text("x = 1\n")
    git_repo("add", ".")

    def boom(root: Path, relative: str) -> str:
        raise gt.GitError("nope")

    monkeypatch.setattr(checks, "staged_content", boom)
    assert checks.main(["secrets", "--staged"]) == 0


def test_not_a_repository_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert checks.main(["secrets"]) == 2
    assert "error:" in capsys.readouterr().err


def test_usage_error() -> None:
    with pytest.raises(SystemExit) as info:
        checks.main([])
    assert info.value.code == 2
