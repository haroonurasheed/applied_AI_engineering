"""Tests for branch-name validation."""

import pytest
from git_workflow import branch_names as bn


@pytest.mark.parametrize(
    "name",
    [
        "main",
        "feat/02-llm-apis",
        "fix/retry-after-header",
        "docs/readme",
        "chore/deps",
        "dependabot/pip/numpy-2.5",
    ],
)
def test_valid(name: str) -> None:
    assert bn.validate_branch_name(name) == []


@pytest.mark.parametrize(
    ("name", "needle"),
    [
        ("", "detached"),
        ("HEAD", "detached"),
        ("my-branch", "must look like"),
        ("feat/Upper", "must look like"),
        ("feat/with_underscore", "must look like"),
        ("feat/", "must look like"),
        ("feat//x", "must look like"),
        ("feat/x/y", "must look like"),
        ("feature/x", "unknown branch type"),
        ("feat/" + "x" * 80, "characters"),
        ("feat/x;rm -rf", "must look like"),
    ],
)
def test_invalid(name: str, needle: str) -> None:
    found = bn.validate_branch_name(name)
    assert found
    assert needle in found[0]


def test_protected() -> None:
    assert bn.is_protected("main")
    assert not bn.is_protected("feat/x")
