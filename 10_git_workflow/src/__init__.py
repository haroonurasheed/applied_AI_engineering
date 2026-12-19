"""Module 10: Git workflow tooling (commit/branch conventions, secret scan, CI helpers).

This package is dependency-free (standard library only) so it can run inside a git hook or a bare
CI step. The one piece of reuse is Module 09's secret patterns, loaded **by file path** (see
:mod:`~.secret_scan`) so a commit hook never has to import the LLM client stack.

Run from the ``10_git_workflow`` directory: ``python -m src.checks --help``.
"""
