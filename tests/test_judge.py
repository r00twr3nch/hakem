import pytest

from conftest import FakeModel, question, verdict
from hakem.judge import Judge
from hakem.providers.base import Reply


def prefers(text):
    return lambda prompt: verdict("1" if f"<answer_1>\n{text}" in prompt else "2")


@pytest.mark.parametrize(("favourite", "winner"), [("good", "a"), ("bad", "b")])
def test_consistent_judge_picks_the_answer(cache, favourite, winner):
    ruling = Judge(FakeModel(prefers(favourite))).compare(question(), "good", "bad", cache)
    assert ruling.winner == winner
    assert ruling.verdicts == (winner, winner)


def test_a_judge_that_favours_a_position_makes_ties(cache):
    ruling = Judge(FakeModel(lambda prompt: verdict("1"))).compare(question(), "x", "y", cache)
    assert ruling.winner == "tie"
    assert ruling.verdicts == ("a", "b")


def test_win_in_one_order_and_tie_in_the_other_is_a_tie(cache):
    model = FakeModel(lambda prompt: verdict("1" if "<answer_1>\nx" in prompt else "tie"))
    assert Judge(model).compare(question(), "x", "y", cache).winner == "tie"


def test_unusable_reply_is_retried_once_and_never_stored(cache):
    model = FakeModel(lambda prompt: "I like the first one")
    assert Judge(model).compare(question(), "x", "y", cache).winner is None
    assert len(model.seen) == 4
    Judge(model).compare(question(), "x", "y", cache)
    assert len(model.seen) == 8

    replies = iter([Reply("", "refused"), verdict("1"), verdict("2")])
    recovering = FakeModel(lambda prompt: next(replies), "other")
    assert Judge(recovering).compare(question(), "x", "y", cache).winner == "a"


def test_reference_and_criteria_reach_the_judge(cache):
    model = FakeModel(lambda prompt: verdict("tie"))
    Judge(model, "Short is good.").compare(question(reference="the truth"), "x", "y", cache)
    prompt, system, schema = model.seen[0]
    assert "the truth" in prompt
    assert "Short is good." in system
    assert schema["properties"]["winner"]["enum"] == ["1", "2", "tie"]
