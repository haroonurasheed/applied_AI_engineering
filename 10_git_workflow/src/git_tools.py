"""Thin, safe wrappers around the ``git`` command line.

Every call passes an argument *list* (never a shell string), has a timeout, and turns failures into
:class:`GitError`, so values that come from outside (branch names, ranges, file names) can never be
interpreted by a shell.
"""

import subprocess
from pathlib import Path

TIMEOUT_SECONDS = 30


class GitError(RuntimeError):
    """A git command failed or git is not available."""


def run_git(args: list[str], cwd: Path) -> str:
    """Run ``git <args>`` in ``cwd`` and return stdout.

    Raises:
        GitError: If git is missing, times out, or exits non-zero (message has no command output).
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed executable, argument list, no shell
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"cannot run git: {type(exc).__name__}") from exc
    if result.returncode != 0:
        raise GitError(f"git {args[0]} failed with exit code {result.returncode}")
    return result.stdout


def repository_root(cwd: Path) -> Path:
    """The top-level directory of the repository containing ``cwd``."""
    return Path(run_git(["rev-parse", "--show-toplevel"], cwd).strip())


def current_branch(cwd: Path) -> str:
    """The current branch name (``HEAD`` when detached)."""
    return run_git(["branch", "--show-current"], cwd).strip() or "HEAD"


def candidate_files(root: Path) -> list[str]:
    """Tracked files plus untracked-but-not-ignored files (what a ``git add .`` would stage)."""
    out = run_git(["ls-files", "--cached", "--others", "--exclude-standard", "-z"], root)
    return sorted(name for name in out.split("\0") if name)


def staged_files(root: Path) -> list[str]:
    """Files added, copied or modified in the index."""
    out = run_git(["diff", "--cached", "--name-only", "--diff-filter=ACM", "-z"], root)
    return sorted(name for name in out.split("\0") if name)


def staged_content(root: Path, relative: str) -> str:
    """The *staged* (index) content of a file, as UTF-8 text.

    Raises:
        GitError: If the file cannot be read from the index.
    """
    out = run_git(["show", f":{relative}"], root)
    return out


def commit_messages(root: Path, revision_range: str) -> list[tuple[str, str]]:
    """``(short_sha, message)`` for each non-merge commit in ``revision_range``."""
    if revision_range.startswith("-"):
        raise GitError("revision range must not start with '-'")
    out = run_git(["log", "--no-merges", "--format=%h%x1f%B%x1e", revision_range], root)
    pairs: list[tuple[str, str]] = []
    for record in out.split("\x1e"):
        if record.strip():
            sha, _, message = record.strip("\n").partition("\x1f")
            pairs.append((sha.strip(), message))
    return pairs
