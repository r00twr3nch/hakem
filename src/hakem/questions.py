"""Reading the question file. Every mistake is reported with its line number."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hakem.errors import HakemError
from hakem.models import Passage, Question
from hakem.rules import prepare_rule

FIELDS = {"id", "question", "rules", "judge", "reference", "relevant", "passages"}


def parse_passages(value: Any) -> tuple[Passage, ...]:
    """Turn a JSON list of {"id", "text"} objects into passages."""
    if not isinstance(value, list):
        raise HakemError('passages must be a list of {"id": ..., "text": ...} objects')
    passages = []
    for item in value:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("text"), str)
        ):
            raise HakemError('each passage needs a string "id" and a string "text"')
        passages.append(Passage(item["id"], item["text"]))
    return tuple(passages)


def _parse(row: Any, number: int, folder: Path) -> Question:
    if not isinstance(row, dict):
        raise HakemError("expected a JSON object")
    if unknown := sorted(set(row) - FIELDS):
        raise HakemError(f"unknown field {unknown[0]!r} (known: {', '.join(sorted(FIELDS))})")
    text = row.get("question")
    if not isinstance(text, str) or not text.strip():
        raise HakemError('"question" must be a non-empty string')
    identifier = row.get("id", str(number))
    if not isinstance(identifier, str | int) or isinstance(identifier, bool):
        raise HakemError('"id" must be a string or a whole number')
    rules = row.get("rules", [])
    if not isinstance(rules, list):
        raise HakemError('"rules" must be a list')
    prepared = tuple(prepare_rule(rule, folder) for rule in rules)
    # Anything code can check, code settles. Ask for the judge as well with "judge": true.
    judge = row.get("judge", not prepared)
    if not isinstance(judge, bool):
        raise HakemError('"judge" must be true or false')
    if not judge and not prepared:
        raise HakemError('"judge" is false and there are no rules, so nothing can decide this')
    reference = row.get("reference")
    if reference is not None and not isinstance(reference, str):
        raise HakemError('"reference" must be a string')
    relevant = row.get("relevant", [])
    if not isinstance(relevant, list) or not all(isinstance(item, str) for item in relevant):
        raise HakemError('"relevant" must be a list of passage ids')
    return Question(
        id=str(identifier),
        question=text,
        rules=prepared,
        judge=judge,
        reference=reference,
        relevant=tuple(dict.fromkeys(relevant)),
        passages=parse_passages(row["passages"]) if "passages" in row else None,
    )


def load_questions(path: Path) -> list[Question]:
    try:
        lines = path.read_text(encoding="utf-8-sig").split("\n")
    except (OSError, UnicodeDecodeError) as error:
        raise HakemError(f"cannot read {path}: {error}") from error
    questions: list[Question] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            question = _parse(json.loads(line), number, path.parent)
            if question.id in seen:
                raise HakemError(f"id {question.id!r} is used twice")
        except json.JSONDecodeError as error:
            raise HakemError(f"{path}:{number}: not valid JSON: {error.msg}") from error
        except HakemError as error:
            raise HakemError(f"{path}:{number}: {error}") from error
        seen.add(question.id)
        questions.append(question)
    if not questions:
        raise HakemError(f"{path} has no questions")
    return questions
