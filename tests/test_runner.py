import pytest

from conftest import FakeModel, question, verdict
from hakem.errors import HakemError
from hakem.judge import Judge
from hakem.models import Answer
from hakem.runner import compare, run
from hakem.versions import PromptVersion

CONTAINS_X = {"type": "contains", "value": "x"}


def settle(cache, q, a, b, reply=lambda prompt: verdict("tie")):
    model = FakeModel(reply)
    result = compare(q, a, b, Judge(model), cache)
    return result.winner, result.decided_by, len(model.seen)


@pytest.mark.parametrize(
    ("a", "b", "winner"), [("x", "y", "a"), ("y", "x", "b"), ("x", "xx", "tie"), ("y", "z", "tie")]
)
def test_rules_settle_without_the_judge(cache, a, b, winner):
    q = question(rules=[CONTAINS_X])
    assert settle(cache, q, Answer(a), Answer(b)) == (winner, "rules", 0)


def test_judge_only_sees_pairs_where_both_pass(cache):
    q = question(rules=[CONTAINS_X], judge=True)
    assert settle(cache, q, Answer("x1"), Answer("x2")) == ("tie", "judge", 2)
    assert settle(cache, q, Answer("y1"), Answer("y2")) == ("tie", "rules", 0)


def test_identical_answers_need_no_judge(cache):
    assert settle(cache, question(), Answer("same"), Answer("same\n")) == ("tie", "identical", 0)


def test_a_refusal_loses_to_an_answer(cache):
    refused = Answer("", "refused")
    assert settle(cache, question(), refused, Answer("x")) == ("b", "no answer", 0)
    assert settle(cache, question(), refused, refused) == ("tie", "no answer", 0)


def test_run_keeps_answers_with_their_question(cache):
    a = PromptVersion("a", "A", FakeModel(lambda prompt: f"a:{prompt}", "a"))
    b = PromptVersion("b", "B", FakeModel(lambda prompt: f"b:{prompt}", "b"))
    questions = [question(str(number), id=str(number)) for number in range(50)]
    results = run(questions, a, b, Judge(FakeModel(lambda prompt: verdict("tie"))), cache)
    assert [(c.question.id, c.a.text, c.b.text) for c in results] == [
        (str(n), f"a:{n}", f"b:{n}") for n in range(50)
    ]


def test_an_error_stops_the_run(cache):
    def fail(prompt):
        raise HakemError("no credit")

    version = PromptVersion("a", "A", FakeModel(fail))
    with pytest.raises(HakemError, match="no credit"):
        run([question()] * 3, version, version, Judge(FakeModel(fail)), cache)
