"""Ask both versions everything, then settle each question."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

from hakem.cache import Cache
from hakem.judge import Judge
from hakem.models import Answer, Comparison, Question, Winner
from hakem.rules import check_rules
from hakem.versions import Version

In = TypeVar("In")
Out = TypeVar("Out")
Progress = Callable[[str, int, int], None]


def _parallel(
    work: Callable[[In], Out], items: Iterable[In], jobs: int, step: str, progress: Progress
) -> list[Out]:
    """Run in threads and keep the order. The first error stops what has not started yet."""
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        futures = [pool.submit(work, item) for item in items]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            progress(step, done, len(futures))
        return [future.result() for future in futures]
    finally:
        pool.shutdown(cancel_futures=True)


def compare(question: Question, a: Answer, b: Answer, judge: Judge, cache: Cache) -> Comparison:
    rules_a, rules_b = check_rules(question, a), check_rules(question, b)

    def settle(winner: Winner, by: str) -> Comparison:
        return Comparison(question, a, b, winner, by, rules_a, rules_b)  # type: ignore[arg-type]

    if not (a.ok and b.ok):
        return settle("a" if a.ok else "b" if b.ok else "tie", "no answer")
    if question.rules:
        pass_a, pass_b = (all(r.passed for r in results) for results in (rules_a, rules_b))
        if pass_a != pass_b:
            return settle("a" if pass_a else "b", "rules")
        if not pass_a or not question.judge:
            return settle("tie", "rules")
    if a.text.strip() == b.text.strip():
        return settle("tie", "identical")
    ruling = judge.compare(question, a.text, b.text, cache)
    return Comparison(
        question, a, b, ruling.winner, "judge", rules_a, rules_b, ruling.verdicts, ruling.reasons
    )


def run(
    questions: Sequence[Question],
    a: Version,
    b: Version,
    judge: Judge,
    cache: Cache,
    jobs: int = 8,
    progress: Progress = lambda step, done, total: None,
) -> list[Comparison]:
    asks = [(version, question) for question in questions for version in (a, b)]
    answers = _parallel(lambda ask: ask[0].answer(ask[1], cache), asks, jobs, "answering", progress)
    pairs = list(zip(questions, answers[::2], answers[1::2], strict=True))
    return _parallel(lambda pair: compare(*pair, judge, cache), pairs, jobs, "judging", progress)
