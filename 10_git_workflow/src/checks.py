"""Command-line entry point used by the git hooks and by CI.

::

    python -m src.checks commit-msg <file>      # validate a commit message file (commit-msg hook)
    python -m src.checks commits <range>        # validate every commit in a range (CI on PRs)
    python -m src.checks branch [name]          # validate a branch name (default: current branch)
    python -m src.checks secrets [--staged]     # scan the working tree (or the index) for secrets

Exit status: ``0`` all good, ``1`` violations found, ``2`` could not run (bad usage, git missing).
Output goes to stderr and never contains matched secrets.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .branch_names import is_protected, validate_branch_name
from .conventional_commits import validate_commit_message
from .git_tools import (
    GitError,
    candidate_files,
    commit_messages,
    current_branch,
    repository_root,
    staged_content,
    staged_files,
)
from .secret_scan import Finding, scan_files, scan_text

MAX_MESSAGE_BYTES = 100_000


def _say(text: str) -> None:
    sys.stderr.write(text + "\n")


def _commit_msg(path: str) -> int:
    file = Path(path)
    try:
        if file.stat().st_size > MAX_MESSAGE_BYTES:
            _say("commit message file is unreasonably large")
            return 2
        message = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        _say("cannot read the commit message file")
        return 2
    problems = validate_commit_message(message)
    for problem in problems:
        _say(f"commit message: {problem}")
    return 1 if problems else 0


def _commits(revision_range: str) -> int:
    root = repository_root(Path.cwd())
    bad = 0
    for sha, message in commit_messages(root, revision_range):
        for problem in validate_commit_message(message):
            _say(f"{sha}: {problem}")
            bad += 1
    return 1 if bad else 0


def _branch(name: str | None) -> int:
    branch = name if name is not None else current_branch(Path.cwd())
    problems = validate_branch_name(branch)
    for problem in problems:
        _say(f"branch: {problem}")
    if not problems and is_protected(branch) and name is None:
        _say("note: you are on the protected branch; work on a feature branch")
    return 1 if problems else 0


def _secrets(staged: bool) -> int:
    root = repository_root(Path.cwd())
    findings: list[Finding]
    if staged:
        findings = []
        for relative in staged_files(root):
            if relative.rsplit("/", 1)[-1] == ".env" or relative.rsplit("/", 1)[-1].startswith(
                ".env."
            ):
                findings.extend(scan_files(root, [relative]))
                continue
            try:
                findings.extend(scan_text(staged_content(root, relative), relative))
            except (GitError, UnicodeDecodeError):
                continue  # binary or unreadable: skipped, like the working-tree scan
    else:
        findings = scan_files(root, candidate_files(root))
    for finding in findings:
        _say(f"possible secret: {finding}")
    return 1 if findings else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run a check; returns the exit status (see the module docstring)."""
    parser = argparse.ArgumentParser(prog="checks", description="Repository workflow checks.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("commit-msg", help="validate a commit message file").add_argument("file")
    sub.add_parser("commits", help="validate commits in a revision range").add_argument("range")
    sub.add_parser("branch", help="validate a branch name").add_argument("name", nargs="?")
    secrets = sub.add_parser("secrets", help="scan for committed secrets")
    secrets.add_argument("--staged", action="store_true", help="scan the index, not the work tree")
    args = parser.parse_args(argv)
    try:
        if args.command == "commit-msg":
            return _commit_msg(args.file)
        if args.command == "commits":
            return _commits(args.range)
        if args.command == "branch":
            return _branch(args.name)
        return _secrets(args.staged)
    except GitError as exc:
        _say(f"error: {exc}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
