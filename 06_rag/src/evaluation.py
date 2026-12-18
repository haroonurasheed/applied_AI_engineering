"""Retrieval evaluation against known-answer fixtures.

You cannot tune chunk sizes, embedders or thresholds by feel. A **known-answer fixture** says:
"for this question, a correct retrieval returns a chunk from *this* document containing *this*
phrase" (or, for out-of-scope questions, returns nothing). Running the set gives numbers to compare
configurations.

Metrics:
    * **hit rate @k**: fraction of answerable questions with a correct chunk in the top k.
    * **MRR** (mean reciprocal rank): mean of 1/rank of the first correct chunk (0 if absent);
      rewards
      putting the right chunk first.
    * **abstention rate**: fraction of out-of-scope questions for which nothing was returned.

Limitations: these measure retrieval, not answer quality; a small fixture set overfits easily;
phrase matching is a proxy for relevance judged by a human or an LLM grader (module 09).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, model_validator

from .retriever import Retriever


class EvalCase(BaseModel):
    """One known-answer question.

    Attributes:
        question: The question to ask.
        expected_source: Document that should be retrieved (``None`` for an out-of-scope question).
        must_contain: Phrase a correct chunk must contain (case-insensitive).
    """

    question: str = Field(min_length=1)
    expected_source: str | None = None
    must_contain: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "EvalCase":
        if (self.expected_source is None) != (self.must_contain is None):
            raise ValueError("expected_source and must_contain must be given together")
        return self

    @property
    def answerable(self) -> bool:
        """Whether the knowledge base should be able to answer."""
        return self.expected_source is not None


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Outcome for one case.

    Attributes:
        case: The case.
        rank: 1-based rank of the first correct chunk (``None`` if none, or out-of-scope).
        returned: Number of chunks retrieved.
        passed: Hit for answerable cases; nothing returned for out-of-scope ones.
    """

    case: EvalCase
    rank: int | None
    returned: int
    passed: bool


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregate retrieval metrics."""

    results: tuple[CaseResult, ...]

    @property
    def hit_rate(self) -> float:
        """Hit rate over answerable cases (1.0 if there are none)."""
        answerable = [r for r in self.results if r.case.answerable]
        return sum(r.passed for r in answerable) / len(answerable) if answerable else 1.0

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank over answerable cases (1.0 if there are none)."""
        answerable = [r for r in self.results if r.case.answerable]
        if not answerable:
            return 1.0
        return sum(1 / r.rank if r.rank else 0.0 for r in answerable) / len(answerable)

    @property
    def abstention_rate(self) -> float:
        """Share of out-of-scope questions that correctly returned nothing (1.0 if none exist)."""
        outside = [r for r in self.results if not r.case.answerable]
        return sum(r.passed for r in outside) / len(outside) if outside else 1.0


def load_cases(path: Path) -> list[EvalCase]:
    """Load cases from a JSON list.

    Raises:
        ValueError: If the file is not valid JSON or a case is malformed.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [EvalCase.model_validate(item) for item in raw]
    except (OSError, json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise ValueError(f"cannot load evaluation cases from {path.name!r}") from exc


def evaluate(retriever: Retriever, cases: list[EvalCase]) -> EvalReport:
    """Run every case through ``retriever`` and score it."""
    results: list[CaseResult] = []
    for case in cases:
        retrieved = retriever.retrieve(case.question)
        if not case.answerable:
            results.append(CaseResult(case, None, len(retrieved), not retrieved))
            continue
        phrase = (case.must_contain or "").lower()
        rank = next(
            (
                r.rank
                for r in retrieved
                if r.chunk.source == case.expected_source and phrase in r.chunk.text.lower()
            ),
            None,
        )
        results.append(CaseResult(case, rank, len(retrieved), rank is not None))
    return EvalReport(tuple(results))
