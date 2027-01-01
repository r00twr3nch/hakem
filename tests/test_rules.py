import pytest

from conftest import passages, question
from hakem.errors import HakemError
from hakem.models import Answer
from hakem.rules import check_rules


def passed(rule, text, **answer):
    (result,) = check_rules(question(rules=[rule]), Answer(text, **answer))
    return result.passed


SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


@pytest.mark.parametrize(
    ("rule", "text", "expected"),
    [
        ({"type": "exact", "value": "42"}, " 42\n", True),
        ({"type": "exact", "value": "42"}, "It is 42", False),
        ({"type": "exact", "value": "Paris"}, "paris", False),
        ({"type": "exact", "value": "Paris", "ignore_case": True}, "paris", True),
        ({"type": "contains", "value": "refund"}, "A refund takes 5 days", True),
        ({"type": "contains", "value": ["refund", "14 days"]}, "A refund takes 5 days", False),
        ({"type": "json"}, '{"a": 1}', True),
        ({"type": "json"}, '```json\n{"a": 1}\n```', False),
        ({"type": "json"}, '{"a": NaN}', False),
        ({"type": "json_schema", "schema": SCHEMA}, '{"n": 1}', True),
        ({"type": "json_schema", "schema": SCHEMA}, '{"n": "1"}', False),
        ({"type": "json_schema", "schema": SCHEMA}, "n is 1", False),
    ],
)
def test_text_rules(rule, text, expected):
    assert passed(rule, text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes [p1].", True),
        ("Yes [p1, p2].", True),
        ("Yes [p1][p9].", False),
        ("Yes.", False),
        ("See [the docs](https://example.com).", False),
        ("See [the docs](https://example.com) [p1].", True),
    ],
)
def test_citations_must_point_to_retrieved_passages(text, expected):
    assert passed({"type": "citations"}, text, passages=passages("p1", "p2")) is expected


def test_citation_pattern_can_be_changed():
    rule = {"type": "citations", "pattern": r"\(source: (\w+)\)"}
    assert passed(rule, "Yes (source: p1)", passages=passages("p1"))


def test_an_unfinished_answer_passes_nothing():
    assert not passed({"type": "contains", "value": "a"}, "a", status="truncated")


@pytest.mark.parametrize(
    "rule",
    [
        "exact",
        {"type": "regex"},
        {"type": ["exact"]},
        {"type": "exact"},
        {"type": "exact", "value": 42},
        {"type": "exact", "value": "a", "ignorecase": True},
        {"type": "contains", "value": []},
        {"type": "contains", "value": ""},
        {"type": "json_schema", "schema": "missing.json"},
        {"type": "json_schema", "schema": {"type": "nonsense"}},
        {"type": "citations", "pattern": "("},
        {"type": "citations", "pattern": "no group"},
    ],
)
def test_broken_rules_are_refused(rule):
    with pytest.raises(HakemError):
        question(rules=[rule])
