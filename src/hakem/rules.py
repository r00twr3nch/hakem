"""Checks that code can make. They are cheap and give the same result every time."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema

from hakem.errors import HakemError
from hakem.models import Answer, Question, RuleResult

# [id] or [id1, id2], but not a Markdown link such as [text](url).
CITATION = r"\[([^\[\]]+)\](?!\()"

OPTIONS = {
    "exact": {"value", "ignore_case"},
    "contains": {"value", "ignore_case"},
    "json": set[str](),
    "json_schema": {"schema"},
    "citations": {"pattern"},
}


def prepare_rule(value: Any, folder: Path) -> dict[str, Any]:
    """Validate a rule from the question file, and load its schema if it names a file."""
    if not isinstance(value, dict):
        raise HakemError('a rule must be an object such as {"type": "exact", "value": "42"}')
    rule: dict[str, Any] = dict(value)
    kind = rule.get("type")
    if not isinstance(kind, str) or kind not in OPTIONS:
        raise HakemError(f"unknown rule type {kind!r} (known: {', '.join(OPTIONS)})")
    if unknown := sorted(set(rule) - OPTIONS[kind] - {"type"}):
        raise HakemError(f"rule {kind!r} has no option {unknown[0]!r}")
    if not isinstance(rule.get("ignore_case", False), bool):
        raise HakemError('"ignore_case" must be true or false')
    if kind == "exact" and not isinstance(rule.get("value"), str):
        raise HakemError('rule "exact" needs a string "value"')
    if kind == "contains":
        wanted = rule.get("value")
        values = [wanted] if isinstance(wanted, str) else wanted
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(item, str) and item for item in values)
        ):
            raise HakemError('rule "contains" needs "value": a string or a list of strings')
        rule["value"] = values
    if kind == "json_schema":
        rule["schema"] = _load_schema(rule.get("schema"), folder)
    if kind == "citations":
        try:
            pattern = re.compile(rule.get("pattern", CITATION))
        except (re.error, TypeError) as error:
            raise HakemError(f"citation pattern is not a valid regex: {error}") from error
        if pattern.groups != 1:
            raise HakemError("citation pattern needs exactly one group, around the passage id")
    return rule


def _load_schema(schema: Any, folder: Path) -> dict[str, Any]:
    if isinstance(schema, str):
        path = folder / schema
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise HakemError(f"cannot read schema {path}: {error}") from error
    if not isinstance(schema, dict):
        raise HakemError('rule "json_schema" needs "schema": an object or a file path')
    try:
        jsonschema.validators.validator_for(schema).check_schema(schema)
    except jsonschema.SchemaError as error:
        raise HakemError(f"invalid JSON schema: {error.message}") from error
    return schema


def check_rules(question: Question, answer: Answer) -> tuple[RuleResult, ...]:
    return tuple(_check(rule, answer) for rule in question.rules)


def _check(rule: dict[str, Any], answer: Answer) -> RuleResult:
    kind = rule["type"]
    problem = f"no answer ({answer.status})" if not answer.ok else CHECKS[kind](rule, answer)
    return RuleResult(kind, not problem, problem)


def _fold(text: str, rule: dict[str, Any]) -> str:
    return text.casefold() if rule.get("ignore_case") else text


def _exact(rule: dict[str, Any], answer: Answer) -> str:
    same = _fold(answer.text.strip(), rule) == _fold(rule["value"].strip(), rule)
    return "" if same else f"expected {rule['value']!r}"


def _contains(rule: dict[str, Any], answer: Answer) -> str:
    text = _fold(answer.text, rule)
    missing = [value for value in rule["value"] if _fold(value, rule) not in text]
    return f"missing {missing[0]!r}" if missing else ""


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _json(rule: dict[str, Any], answer: Answer) -> str:
    try:
        value = json.loads(answer.text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        return f"not valid JSON: {error}"
    if "schema" not in rule:
        return ""
    schema = rule["schema"]
    validator = jsonschema.validators.validator_for(schema)(schema)
    broken = jsonschema.exceptions.best_match(validator.iter_errors(value))
    return f"{broken.json_path}: {broken.message}" if broken else ""


def _citations(rule: dict[str, Any], answer: Answer) -> str:
    groups = re.findall(rule.get("pattern", CITATION), answer.text)
    cited = [part.strip() for group in groups for part in group.split(",") if part.strip()]
    if not cited:
        return "no citation"
    known = {passage.id for passage in answer.passages or ()}
    unknown = [identifier for identifier in cited if identifier not in known]
    return f"[{unknown[0]}] is not a retrieved passage" if unknown else ""


CHECKS = {
    "exact": _exact,
    "contains": _contains,
    "json": _json,
    "json_schema": _json,
    "citations": _citations,
}
