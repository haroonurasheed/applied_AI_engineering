"""Branch naming: ``<type>/<kebab-case-description>``, e.g. ``feat/02-llm-apis``.

The prefix reuses the Conventional Commit types, so a branch's purpose is visible in lists and the
type of its commits is predictable. ``main`` is the protected integration branch; branches created
by Dependabot (``dependabot/...``) are accepted because their names are not ours to choose.
"""

import re

from .conventional_commits import TYPES

PROTECTED = frozenset({"main"})
MAX_LENGTH = 60
_NAME = re.compile(r"^(?P<type>[a-z]+)/[a-z0-9]+(?:-[a-z0-9]+)*$")
_DEPENDABOT = re.compile(r"^dependabot/[A-Za-z0-9._/\-]+$")


def validate_branch_name(name: str) -> list[str]:
    """Return the problems with ``name`` (empty if valid)."""
    if name in PROTECTED or _DEPENDABOT.match(name):
        return []
    if not name or name == "HEAD":
        return ["not on a named branch (detached HEAD)"]
    if len(name) > MAX_LENGTH:
        return [f"branch name is {len(name)} characters; keep it at most {MAX_LENGTH}"]
    match = _NAME.match(name)
    if match is None:
        return [f"branch must look like '<type>/<kebab-case-description>' (got {name[:40]!r})"]
    if match["type"] not in TYPES:
        return [f"unknown branch type {match['type']!r}; use one of: {', '.join(TYPES)}"]
    return []


def is_protected(name: str) -> bool:
    """Whether direct commits to ``name`` are against the workflow (``main``)."""
    return name in PROTECTED
