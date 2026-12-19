"""Tests for the Conventional Commits validator."""

import pytest
from git_workflow import conventional_commits as cc


def problems(message: str) -> list[str]:
    return cc.validate_commit_message(message)


@pytest.mark.parametrize(
    "message",
    [
        "feat: add retry",
        "fix(parser): handle empty input",
        "feat(api)!: drop the v1 endpoint",
        "docs: update readme\n\nLonger body.\n",
        "chore: bump\n\nBody paragraph.\n\nRefs: #12",
        "fix: x\n\nBREAKING CHANGE: removes y",
        "fix: x\n\nBREAKING-CHANGE: removes y",
        "Merge branch 'main' into feat/x",
        "# comment\nfeat: with editor comment\n# another",
        "\n\nfeat: leading blank lines\n\n",
        "revert: undo\n\nReverts: abc123",
        "fix: long link\n\n" + "see https://example.com/" + "a" * 120,
    ],
)
def test_valid(message: str) -> None:
    assert problems(message) == []


@pytest.mark.parametrize(
    ("message", "needle"),
    [
        ("", "empty"),
        ("# only a comment", "empty"),
        ("added stuff", "header must look like"),
        ("feat:no space", "header must look like"),
        ("feat(): empty scope", "header must look like"),
        ("Feat: capital type", "unknown type"),
        ("wip: not allowed", "unknown type"),
        ("feat: ends with a period.", "period"),
        ("feat: " + "x" * 80, "header is"),
        ("feat: x\nbody without blank line", "blank line"),
        ("feat: x\n\nbreaking change: lower case", "uppercase"),
        ("feat: x\n\n" + "w" * 101, "body line"),
    ],
)
def test_invalid(message: str, needle: str) -> None:
    found = problems(message)
    assert found
    assert any(needle in p for p in found)


def test_parse_details() -> None:
    parsed, found = cc.check_commit_message(
        "feat(api)!: new thing\n\nBody text\nmore.\n\nRefs: #1\nReviewed-by: Z"
    )
    assert found == []
    assert parsed is not None
    assert (parsed.type, parsed.scope, parsed.breaking) == ("feat", "api", True)
    assert parsed.description == "new thing"
    assert parsed.body == "Body text\nmore."
    assert parsed.footers == (("Refs", "#1"), ("Reviewed-by", "Z"))


def test_breaking_via_footer() -> None:
    parsed, _ = cc.check_commit_message("fix: x\n\nBREAKING CHANGE: y")
    assert parsed is not None
    assert parsed.breaking


def test_body_that_is_not_footer_stays_body() -> None:
    parsed, found = cc.check_commit_message("fix: x\n\nJust prose here.\nNot a footer")
    assert found == []
    assert parsed is not None
    assert parsed.footers == ()
    assert "Just prose" in parsed.body


def test_custom_types_and_merge_toggle() -> None:
    assert problems("feat: a") == []
    assert cc.validate_commit_message("feat: a", allowed_types=("fix",))
    assert cc.validate_commit_message("Merge x", allow_merge=False)


def test_merge_returns_no_parse() -> None:
    assert cc.check_commit_message("Merge branch 'x'") == (None, [])
