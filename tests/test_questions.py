import json

import pytest

from hakem.errors import HakemError
from hakem.questions import load_questions


def write(tmp_path, *rows):
    path = tmp_path / "q.jsonl"
    path.write_text(
        "\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows),
        encoding="utf-8",
    )
    return path


def test_defaults(tmp_path):
    rule = {"type": "json"}
    first, second, third = load_questions(
        write(
            tmp_path,
            {"question": "Open?"},
            "",
            {"id": "x", "question": "Closed?", "rules": [rule]},
            {"question": "Both?", "rules": [rule], "judge": True},
        )
    )
    assert (first.id, first.judge) == ("1", True)
    assert (second.id, second.judge) == ("x", False)
    assert (third.id, third.judge) == ("4", True)


def test_a_line_separator_inside_a_string_does_not_split_the_line(tmp_path):
    (only,) = load_questions(write(tmp_path, '{"question": "one\u2028two"}'))
    assert only.question == "one\u2028two"


def test_schema_file_is_found_next_to_the_questions(tmp_path):
    (tmp_path / "s.json").write_text('{"type": "object"}')
    rule = {"type": "json_schema", "schema": "s.json"}
    (only,) = load_questions(write(tmp_path, {"question": "Q", "rules": [rule]}))
    assert only.rules[0]["schema"] == {"type": "object"}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("{", "not valid JSON"),
        ("[]", "JSON object"),
        ({"question": " "}, "non-empty"),
        ({"question": "Q", "refrence": "x"}, "refrence"),
        ({"question": "Q", "judge": False}, "nothing can decide"),
        ({"question": "Q", "relevant": "p1"}, "relevant"),
        ({"question": "Q", "passages": [{"id": "p"}]}, "passage"),
        ({"id": "1", "question": "Q"}, "used twice"),
    ],
)
def test_mistakes_name_the_line(tmp_path, row, message):
    with pytest.raises(HakemError, match=message) as error:
        load_questions(write(tmp_path, {"id": 1, "question": "fine"}, row))
    assert "q.jsonl:2:" in str(error.value)


def test_empty_file(tmp_path):
    with pytest.raises(HakemError, match="no questions"):
        load_questions(write(tmp_path))
