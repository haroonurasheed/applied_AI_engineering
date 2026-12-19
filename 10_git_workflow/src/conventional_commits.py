"""Conventional Commits validation (spec 1.0.0) with this repository's house rules.

Format::

    <type>[(scope)][!]: <description>

    [body]

    [footer(s)]

What the spec requires: a type, an optional scope in parentheses, an optional ``!`` before the colon
to mark a breaking change, a colon and a space, then a description; a blank line before the body
and before the footers; footers shaped ``Token: value`` (or ``Token #value``); the breaking-change
footer is the **uppercase** ``BREAKING CHANGE`` (or ``BREAKING-CHANGE``). Only ``feat`` and ``fix``
are mandated types; others are allowed by convention.

House rules on top (all deliberate, all adjustable through arguments): the type must be one of
:data:`TYPES` (the ones in ``CLAUDE.md`` plus the common ``ci``, ``build``, ``perf``, ``style``,
``revert``), lowercase; header at most 72 characters; no trailing period; body lines at most 100
characters (lines containing a URL are exempt). Git-generated ``Merge ...`` messages are accepted,
and ``#`` comment lines (the editor template) are ignored.

Why enforce it: a predictable history can be read, searched, filtered (``git log --grep '^feat'``)
and turned into a changelog or a version bump automatically.
"""

import re
from dataclasses import dataclass

TYPES = (
    "feat",
    "fix",
    "docs",
    "test",
    "refactor",
    "chore",
    "ci",
    "build",
    "perf",
    "style",
    "revert",
)
MAX_HEADER = 72
MAX_BODY_LINE = 100

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[A-Za-z0-9._/\-]+)\))?(?P<bang>!)?: (?P<description>\S.*)$"
)
_FOOTER = re.compile(r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z\-]*)(?:: | #)(?P<value>\S.*)$")
_BAD_BREAKING = re.compile(r"^(?i:breaking[ -]change):")


@dataclass(frozen=True, slots=True)
class ParsedCommit:
    """A structurally valid commit message.

    Attributes:
        type: Commit type (``feat``, ``fix``, ...).
        scope: Optional scope.
        breaking: Whether it declares a breaking change (``!`` or a footer).
        description: The header text after ``: ``.
        body: Free-text body (may be empty).
        footers: ``(token, value)`` pairs in order.
    """

    type: str
    scope: str | None
    breaking: bool
    description: str
    body: str
    footers: tuple[tuple[str, str], ...]


def _clean(message: str) -> list[str]:
    lines = [line.rstrip() for line in message.splitlines() if not line.startswith("#")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _split_footers(rest: list[str]) -> tuple[list[str], list[str]]:
    """Split ``rest`` (what follows the header's blank line) into body lines and footer lines."""
    end = len(rest)
    start = end
    while start > 0 and rest[start - 1]:
        start -= 1
    paragraph = rest[start:end]
    if paragraph and all(_FOOTER.match(line) for line in paragraph):
        return rest[: max(start - 1, 0)], paragraph
    return rest, []


def check_commit_message(
    message: str, *, allowed_types: tuple[str, ...] = TYPES, allow_merge: bool = True
) -> tuple[ParsedCommit | None, list[str]]:
    """Parse and validate ``message``.

    Returns:
        ``(parsed, problems)``: ``parsed`` is ``None`` when the header is unusable; ``problems`` is
        empty exactly when the message is valid.
    """
    lines = _clean(message)
    if not lines:
        return None, ["the commit message is empty"]
    header = lines[0]
    if allow_merge and header.startswith("Merge "):
        return None, []
    match = _HEADER.match(header)
    if match is None:
        return None, [
            f"header must look like '<type>(<scope>): <description>' (got {header[:60]!r})"
        ]
    problems: list[str] = []
    commit_type = match["type"]
    if commit_type not in allowed_types:
        problems.append(f"unknown type {commit_type!r}; use one of: {', '.join(allowed_types)}")
    if len(header) > MAX_HEADER:
        problems.append(f"header is {len(header)} characters; keep it at most {MAX_HEADER}")
    if match["description"].endswith("."):
        problems.append("header must not end with a period")
    rest = lines[1:]
    if rest and rest[0]:
        problems.append("leave a blank line between the header and the body")
    rest = rest[1:] if rest else rest
    body_lines, footer_lines = _split_footers(rest)
    for line in body_lines + footer_lines:
        if _BAD_BREAKING.match(line) and not line.startswith(
            ("BREAKING CHANGE:", "BREAKING-CHANGE:")
        ):
            problems.append("the breaking-change footer must be uppercase: 'BREAKING CHANGE: ...'")
        if len(line) > MAX_BODY_LINE and "://" not in line:
            problems.append(f"body line is {len(line)} characters; wrap at {MAX_BODY_LINE}")
    footers = tuple((m["token"], m["value"]) for m in map(_FOOTER.match, footer_lines) if m)
    breaking = bool(match["bang"]) or any(
        t in {"BREAKING CHANGE", "BREAKING-CHANGE"} for t, _ in footers
    )
    parsed = ParsedCommit(
        commit_type,
        match["scope"],
        breaking,
        match["description"],
        "\n".join(body_lines).strip(),
        footers,
    )
    return parsed, problems


def validate_commit_message(message: str, **kwargs: object) -> list[str]:
    """Return the list of problems with ``message`` (empty if it is valid)."""
    return check_commit_message(message, **kwargs)[1]  # type: ignore[arg-type]
