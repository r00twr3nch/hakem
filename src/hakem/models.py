"""The data that moves between the parts of hakem."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

Side = Literal["a", "b"]
Winner = Literal["a", "b", "tie"]
Status = Literal["ok", "refused", "truncated", "empty"]


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    rules: tuple[dict[str, Any], ...] = ()
    judge: bool = True
    reference: str | None = None
    relevant: tuple[str, ...] = ()
    passages: tuple[Passage, ...] | None = None


@dataclass(frozen=True)
class Answer:
    text: str
    status: Status = "ok"
    # None means the version did not say what it retrieved; () means it found nothing.
    passages: tuple[Passage, ...] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class RuleResult:
    rule: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Comparison:
    """How one question went. `winner` is None when the judge gave no usable verdict."""

    question: Question
    a: Answer
    b: Answer
    winner: Winner | None
    decided_by: Literal["rules", "judge", "identical", "no answer"]
    rules_a: tuple[RuleResult, ...] = ()
    rules_b: tuple[RuleResult, ...] = ()
    # The winner named with (a first, b first). They differ when order swayed the judge.
    verdicts: tuple[Winner, ...] = field(default=())
    reasons: tuple[str, ...] = field(default=())
