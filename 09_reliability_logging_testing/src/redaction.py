"""Redaction: keep secrets and bulk user data out of logs.

What it is:
    Logs are copied to dashboards, tickets and chat. Anything written there should be assumed
    public, so secrets must never reach a log line, and prompts/responses (which contain user data)
    must not be dumped wholesale.

How it works:
    * **By key**: a field whose *name* looks sensitive (``password``, ``token``, ``api_key``,
      ``authorization``, ``cookie``, ...) is replaced entirely, whatever its value.
    * **By value**: strings are scanned for common secret shapes (``sk-...`` API keys,
      ``Bearer`` tokens, JWTs, ``key=value`` pairs); optionally e-mail addresses.
    * **By size**: long strings are truncated (default 500 characters), which also bounds log volume
      and accidental prompt dumps.
    * Containers are walked recursively to a bounded depth; unknown objects become ``str(obj)``.

Limits (be honest in interviews): pattern matching is a **safety net, not a guarantee**. It cannot
recognise an arbitrary secret with no telltale shape, so the real rule remains: *do not log secrets
or full prompts in the first place*.
"""

import re
from collections.abc import Mapping
from typing import Any

REDACTED = "[REDACTED]"
MAX_DEPTH = 6

_SENSITIVE_KEY = re.compile(
    r"pass(word|wd)?|secret|token|api[-_]?key|authorization|cookie|credential|private[-_]?key",
    re.IGNORECASE,
)
_KEY_VALUE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|passwd)(\s*[=:]\s*)([^\s,;&\"']+)"
)
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "api-key": re.compile(r"sk-(?:ant-)?[A-Za-z0-9_\-]{8,}"),
    "bearer-token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{8,}"),
    "jwt": re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"),
}
"""Named secret shapes (public so other tools, e.g. Module 10's repository scan, reuse them)."""
_PATTERNS = tuple(SECRET_PATTERNS.values())
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def is_sensitive_key(name: str) -> bool:
    """Whether a field name suggests its value is a secret."""
    return bool(_SENSITIVE_KEY.search(name))


def redact_text(text: str, *, redact_emails: bool = False, max_chars: int | None = 500) -> str:
    """Mask secret-looking substrings, then truncate to ``max_chars`` (``None`` = no limit)."""
    cleaned = _KEY_VALUE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    for pattern in _PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    if redact_emails:
        cleaned = _EMAIL.sub(REDACTED, cleaned)
    if max_chars is not None and len(cleaned) > max_chars:
        cleaned = f"{cleaned[:max_chars]}…[truncated {len(cleaned) - max_chars} chars]"
    return cleaned


def redact_value(
    value: object,
    *,
    key: str | None = None,
    redact_emails: bool = False,
    max_chars: int | None = 500,
    _depth: int = 0,
) -> Any:
    """Return a JSON-friendly, redacted copy of ``value`` (see the module docstring)."""
    if key is not None and is_sensitive_key(key):
        return REDACTED
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return redact_text(value, redact_emails=redact_emails, max_chars=max_chars)
    if _depth >= MAX_DEPTH:
        return "[max depth]"
    if isinstance(value, Mapping):
        return {
            str(k): redact_value(
                v, key=str(k), redact_emails=redact_emails, max_chars=max_chars, _depth=_depth + 1
            )
            for k, v in value.items()
        }
    if isinstance(value, list | tuple | set | frozenset):
        return [
            redact_value(v, redact_emails=redact_emails, max_chars=max_chars, _depth=_depth + 1)
            for v in value
        ]
    return redact_text(str(value), redact_emails=redact_emails, max_chars=max_chars)
