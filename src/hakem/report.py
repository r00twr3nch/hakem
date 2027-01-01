"""The report on the terminal, and the run file with every answer behind it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hakem.errors import HakemError
from hakem.models import Answer, Comparison, Passage, Question, RuleResult
from hakem.stats import Interval
from hakem.summary import Blame, Summary

LOW_KAPPA = 0.6
FEW_LABELS = 20
FORMAT = 1


def _points(interval: Interval) -> str:
    mean, low, high = (f"{100 * x:+.1f}" for x in (interval.mean, interval.low, interval.high))
    return f"{mean} points   (95% interval: {low} to {high})"


def _judge_lines(summary: Summary) -> list[str]:
    """Whether to trust the judge. This comes before any score."""
    if not summary.judged:
        return []
    agreement = summary.agreement
    if agreement is None or not agreement.labels:
        lines = ["judge not checked against a person. Run `hakem label` to check it."]
        if agreement and agreement.stale:
            lines.append(f"  none of the {agreement.stale} labels match the answers in this run")
        return lines
    score = "undefined" if agreement.kappa is None else f"{agreement.kappa:.2f}"
    lines = [f"judge agreement with {agreement.labels} human labels: kappa {score}"]
    if agreement.kappa is None:
        lines.append("  every label is the same, so agreement beyond chance cannot be measured")
    elif agreement.kappa < LOW_KAPPA:
        lines.insert(0, "WARNING: the judge often disagrees with you. Do not rely on the score.")
    if agreement.labels < FEW_LABELS:
        lines.append(f"  fewer than {FEW_LABELS} labels make this a rough guess")
    return lines


def _blame(blame: Blame) -> str:
    total = blame.search + blame.model
    return f"{total} ({blame.search} search, {blame.model} model)" if total else "0"


def render(summary: Summary, a: str, b: str) -> str:
    lines = _judge_lines(summary)
    if lines:
        lines.append("")
    title = f"{b} vs {a}"
    width = max(len(title), len("difference"))
    lines += [
        f" {'':{width}}  {'better':>7} {'worse':>7} {'tie':>6}",
        f" {title:{width}}  {summary.better:>7} {summary.worse:>7} {summary.tie:>6}",
        f" {'difference':{width}}  {_points(summary.difference)}",
        "",
    ]
    if summary.verdict == "no difference shown":
        lines.append("no difference shown")
        if not summary.difference.includes_zero:
            lines.append(
                f"  only {summary.better + summary.worse} questions were won by either side; "
                f"luck alone does this {100 * summary.chance:.0f}% of the time"
            )
    else:
        lines.append(f"{b} is {summary.verdict}")

    left = max(len(a), 5)
    right = max(len(b), 5)
    if summary.rules:
        widest = max(10, *(len(rule) for rule in summary.rules))
        lines += ["", f" {'rules passed':{widest + 2}}  {a:>{left}}  {b:>{right}}"]
        for rule, (pass_a, pass_b, total) in summary.rules.items():
            lines.append(f"   {rule:{widest}}  {pass_a:>{left}}  {pass_b:>{right}}  of {total}")
    if retrieval := summary.retrieval:
        lines += [
            "",
            f" retrieval, {retrieval.questions} questions",
            f"   recall         {a} {retrieval.recall_a:.0%}, {b} {retrieval.recall_b:.0%}",
            f"   difference     {_points(retrieval.difference)}",
        ]
        if retrieval.checked:
            wrong_a, wrong_b = _blame(retrieval.blame_a), _blame(retrieval.blame_b)
            lines.append(f"   wrong answers  {a} {wrong_a}, {b} {wrong_b}")
    notes = []
    if summary.swayed:
        notes.append(
            f"the judge changed its mind on {summary.swayed} of {summary.judged} pairs when the "
            "order was swapped; they count as ties"
        )
    if summary.unjudged:
        notes.append(f"{summary.unjudged} pairs left out: the judge gave no usable verdict")
    for name, counts in ((a, summary.unanswered["a"]), (b, summary.unanswered["b"])):
        if counts:
            detail = ", ".join(f"{count} {status}" for status, count in counts.items())
            notes.append(f"{name} gave no full answer to {sum(counts.values())}: {detail}")
    if notes:
        lines += ["", *(f" note: {note}" for note in notes)]
    return "\n".join(lines)


def save_run(
    path: Path, a: str, b: str, comparisons: Sequence[Comparison], summary: Summary
) -> None:
    data = {
        "format": FORMAT,
        "a": a,
        "b": b,
        "summary": asdict(summary),
        "questions": [asdict(comparison) for comparison in comparisons],
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as error:
        raise HakemError(f"cannot write {path}: {error}") from error


def _passages(value: list[dict[str, str]] | None) -> tuple[Passage, ...] | None:
    return None if value is None else tuple(Passage(**passage) for passage in value)


def _answer(value: dict[str, Any]) -> Answer:
    return Answer(value["text"], value["status"], _passages(value["passages"]))


def load_run(path: Path) -> list[Comparison]:
    if not path.exists():
        raise HakemError(f"{path} does not exist. Run `hakem run` first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format"] != FORMAT:
            raise ValueError(f"format {data['format']} is not supported")
        return [_comparison(row) for row in data["questions"]]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise HakemError(f"{path} is not a run file: {error}") from error


def _comparison(row: dict[str, Any]) -> Comparison:
    question = row["question"]
    return Comparison(
        question=Question(
            **{
                **question,
                "rules": tuple(question["rules"]),
                "relevant": tuple(question["relevant"]),
                "passages": _passages(question["passages"]),
            }
        ),
        a=_answer(row["a"]),
        b=_answer(row["b"]),
        winner=row["winner"],
        decided_by=row["decided_by"],
        rules_a=tuple(RuleResult(**result) for result in row["rules_a"]),
        rules_b=tuple(RuleResult(**result) for result in row["rules_b"]),
        verdicts=tuple(row["verdicts"]),
        reasons=tuple(row["reasons"]),
    )
