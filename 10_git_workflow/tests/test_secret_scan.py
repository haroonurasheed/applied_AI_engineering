"""Tests for the secret scanner (fixtures are built at runtime so this file is clean)."""

from pathlib import Path

from git_workflow import secret_scan as ss

KEY = "sk-" + "a1B2" * 6
ANTHROPIC = "sk-" + "ant-" + "Zz9" * 8
JWT = "eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 8
BEARER = "Bearer " + "x1" * 15
PEM = "-----BEGIN " + "RSA PRIVATE KEY-----"
AWS = "AKIA" + "ABCDEFGHIJKLMNOP"
GH = "ghp_" + "A1" * 18


def kinds(text: str) -> set[str]:
    return {f.kind for f in ss.scan_text(text)}


def test_detects_each_kind() -> None:
    assert kinds(f"k = '{KEY}'") == {"api-key"}
    assert kinds(f"k = '{ANTHROPIC}'") == {"api-key"}
    assert kinds(JWT) == {"jwt"}
    assert kinds(f"Authorization: {BEARER}") == {"bearer-token"}
    assert kinds(PEM) == {"private-key"}
    assert kinds(f"id={AWS}") == {"aws-access-key"}
    assert kinds(GH) == {"github-token"}


def test_clean_text_and_prose() -> None:
    assert ss.scan_text("Use Bearer authentication; token=token; sk-short") == []
    assert ss.scan_text('headers = {"authorization": "Bearer token-123"}') == []


def test_line_numbers_and_no_secret_in_output() -> None:
    found = ss.scan_text(f"a\nb\nkey {KEY}\n", "x.py")
    assert [(f.path, f.line) for f in found] == [("x.py", 3)]
    assert KEY not in str(found[0])
    assert str(found[0]) == "x.py:3: api-key"


def test_allow_marker() -> None:
    assert ss.scan_text(f"{KEY}  # secret-scan: allow") == []


def test_scan_files(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text(f"k='{KEY}'\n")
    (tmp_path / "ok.py").write_text("print('hi')\n")
    (tmp_path / ".env").write_text("X=1\n")
    (tmp_path / ".env.example").write_text("X=\n")
    (tmp_path / ".env.local").write_text("X=1\n")
    (tmp_path / "big.txt").write_text(KEY + "\n" * 2 + "x" * ss.MAX_BYTES)
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe\x00" + KEY.encode())
    (tmp_path / "link.py").symlink_to(tmp_path / "bad.py")
    found = ss.scan_files(
        tmp_path,
        [
            "bad.py",
            "ok.py",
            ".env",
            ".env.example",
            ".env.local",
            "big.txt",
            "bin.dat",
            "link.py",
            "missing.py",
        ],
    )
    assert sorted((f.path, f.kind) for f in found) == [
        (".env", "env-file"),
        (".env.local", "env-file"),
        ("bad.py", "api-key"),
    ]


def test_module_09_patterns_are_reused() -> None:
    assert {"api-key", "bearer-token", "jwt"} <= set(ss.PATTERNS)
