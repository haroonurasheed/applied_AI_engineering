"""Repository secret scan: a cheap tripwire for committed credentials.

What it checks (line by line, text files only):

* key-shaped strings: API keys, Bearer tokens and JWTs (the patterns are **Module 09's**, loaded
  by file path so this package stays standard-library-only), plus private-key PEM headers, AWS
  access-key ids and GitHub tokens defined here;
* a tracked ``.env`` file (only ``.env.example`` belongs in git).

Findings contain the file, the line number and the *kind* of secret, **never the matched text**,
so the scan output itself cannot leak the secret into CI logs.

Silence a deliberate false positive with ``secret-scan: allow`` on the same line (use sparingly:
build test fixtures at runtime instead, e.g. ``"sk-" + "x" * 24``).

Limits: pattern matching finds *shapes*, not every secret; it is the last tripwire, after
``.gitignore`` and not putting secrets in files at all. For deeper coverage (entropy checks, history
scans) use a dedicated scanner in addition. Files above ``max_bytes``, binary files and symlinks are
skipped.
"""

import importlib.util
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ALLOW_MARKER = "secret-scan: allow"
MAX_BYTES = 1_000_000
MIN_BEARER_LENGTH = 20  # real bearer tokens are long; shorter matches are almost always examples


def _load_module_09_patterns() -> dict[str, re.Pattern[str]]:
    path = (
        Path(__file__).resolve().parents[2]
        / "09_reliability_logging_testing"
        / "src"
        / "redaction.py"
    )
    spec = importlib.util.spec_from_file_location("_module09_redaction", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    patterns: dict[str, re.Pattern[str]] = module.SECRET_PATTERNS
    return patterns


PATTERNS: dict[str, re.Pattern[str]] = {
    **_load_module_09_patterns(),
    "private-key": re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    "aws-access-key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github-token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
}


@dataclass(frozen=True, slots=True)
class Finding:
    """One suspected secret (never includes the secret itself).

    Attributes:
        path: File path as given to the scanner.
        line: 1-based line number (0 for whole-file findings).
        kind: Kind of secret (``api-key``, ``jwt``, ``env-file``, ...).
    """

    path: str
    line: int
    kind: str

    def __str__(self) -> str:
        """Render as ``path:line: kind``."""
        return f"{self.path}:{self.line}: {self.kind}"


def scan_text(text: str, path: str = "<text>") -> list[Finding]:
    """Scan ``text`` and return findings (at most one per kind per line)."""
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if ALLOW_MARKER in line:
            continue
        for kind, pattern in PATTERNS.items():
            match = pattern.search(line)
            if match is None:
                continue
            if kind == "bearer-token" and len(match.group().split()[-1]) < MIN_BEARER_LENGTH:
                continue  # prose or short placeholders such as "Bearer token-123"
            findings.append(Finding(path, number, kind))
    return findings


def scan_files(root: Path, relative_paths: Iterable[str]) -> list[Finding]:
    """Scan the given files (relative to ``root``) plus the ``.env`` rule."""
    findings: list[Finding] = []
    for relative in relative_paths:
        path = root / relative
        name = Path(relative).name
        if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
            findings.append(Finding(relative, 0, "env-file"))
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            if path.stat().st_size > MAX_BYTES:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue  # unreadable or binary
        findings.extend(scan_text(text, relative))
    return findings
