"""Turn the settled questions into numbers and one verdict."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from hakem.errors import HakemError
from hakem.labels import Agreement, Labels, measure
from hakem.models import Answer, Comparison, Question, RuleResult, Side
from hakem.stats import Interval, bootstrap, sign_test


@dataclass(frozen=True)
class Blame:
    """Answers that broke a rule, split by where things went wrong."""

    search: int
    model: int


@dataclass(frozen=True)
class Retrieval:
    questions: int
    checked: int  # questions with rules, the only ones where an answer can be called wrong
    recall_a: float
    recall_b: float
    difference: Interval
    blame_a: Blame
    blame_b: Blame


@dataclass(frozen=True)
class Summary:
    better: int
    worse: int
    tie: int
    unjudged: int
    difference: Interval
    chance: float
    verdict: Literal["better", "worse", "no difference shown"]
    judged: int
    swayed: int
    # Rule name -> (passed by a, passed by b, number of checks)
    rules: dict[str, tuple[int, int, int]]
    unanswered: dict[Side, dict[str, int]]
    agreement: Agreement | None
    retrieval: Retrieval | None


def recall(question: Question, answer: Answer) -> float:
    found = {passage.id for passage in answer.passages or ()}
    return sum(identifier in found for identifier in question.relevant) / len(question.relevant)


def _blame(rows: Sequence[tuple[Question, Answer, tuple[RuleResult, ...]]]) -> Blame:
    wrong = [(q, a) for q, a, results in rows if not all(result.passed for result in results)]
    search = sum(recall(question, answer) < 1 for question, answer in wrong)
    return Blame(search, len(wrong) - search)


def score_retrieval(comparisons: Sequence[Comparison]) -> Retrieval | None:
    """Only questions that list their relevant passages, where both versions report theirs."""
    rows = [
        c
        for c in comparisons
        if c.question.relevant and c.a.passages is not None and c.b.passages is not None
    ]
    if not rows:
        return None
    a = [recall(c.question, c.a) for c in rows]
    b = [recall(c.question, c.b) for c in rows]
    return Retrieval(
        len(rows),
        sum(bool(c.question.rules) for c in rows),
        sum(a) / len(rows),
        sum(b) / len(rows),
        bootstrap([after - before for before, after in zip(a, b, strict=True)]),
        _blame([(c.question, c.a, c.rules_a) for c in rows]),
        _blame([(c.question, c.b, c.rules_b) for c in rows]),
    )


def summarize(comparisons: Sequence[Comparison], labels: Labels | None = None) -> Summary:
    settled = [c for c in comparisons if c.winner is not None]
    if not settled:
        raise HakemError("the judge gave no usable verdict on any question")
    better = sum(c.winner == "b" for c in settled)
    worse = sum(c.winner == "a" for c in settled)
    points = {"b": 1.0, "a": -1.0, "tie": 0.0}
    difference = bootstrap([points[c.winner] for c in settled if c.winner])
    chance = sign_test(better, worse)
    # The bootstrap is too sure of itself when few pairs are decided: three wins out of three
    # give an interval of zero width. The exact test has to agree before we claim anything.
    verdict: Literal["better", "worse", "no difference shown"] = "no difference shown"
    if not difference.includes_zero and chance < 0.05:
        verdict = "better" if difference.mean > 0 else "worse"

    rules: dict[str, tuple[int, int, int]] = {}
    for c in comparisons:
        for one, two in zip(c.rules_a, c.rules_b, strict=True):
            a, b, total = rules.get(one.rule, (0, 0, 0))
            rules[one.rule] = (a + one.passed, b + two.passed, total + 1)
    unanswered: dict[Side, dict[str, int]] = {"a": {}, "b": {}}
    for c in comparisons:
        for side, answer in (("a", c.a), ("b", c.b)):
            if not answer.ok:
                counts = unanswered[side]  # type: ignore[index]
                counts[answer.status] = counts.get(answer.status, 0) + 1
    judged = [c for c in settled if c.decided_by == "judge"]
    return Summary(
        better=better,
        worse=worse,
        tie=len(settled) - better - worse,
        unjudged=len(comparisons) - len(settled),
        difference=difference,
        chance=chance,
        verdict=verdict,
        judged=len(judged),
        swayed=sum(len(set(c.verdicts)) > 1 for c in judged),
        rules=rules,
        unanswered=unanswered,
        agreement=measure(comparisons, labels) if judged and labels else None,
        retrieval=score_retrieval(comparisons),
    )
