import json

import pytest

from conftest import passages, question
from hakem.errors import HakemError
from hakem.labels import label_pairs, load_labels, measure
from hakem.models import Answer, Comparison, RuleResult
from hakem.report import load_run, render, save_run
from hakem.summary import summarize


def pair(winner, number=0, by="judge", **fields):
    return Comparison(
        question(id=str(number)),
        Answer(f"a{number}"),
        Answer(f"b{number}"),
        winner,
        by,
        **fields,
    )


def pairs(better, worse, tie):
    winners = ["b"] * better + ["a"] * worse + ["tie"] * tie
    return [pair(winner, number) for number, winner in enumerate(winners)]


@pytest.mark.parametrize(
    ("counts", "verdict"),
    [
        ((41, 22, 57), "better"),
        ((22, 41, 57), "worse"),
        ((12, 10, 20), "no difference shown"),
        ((0, 0, 5), "no difference shown"),
        ((6, 0, 0), "better"),
        ((5, 0, 0), "no difference shown"),
    ],
)
def test_verdict(counts, verdict):
    assert summarize(pairs(*counts)).verdict == verdict


def test_report_explains_why_a_small_sweep_is_not_enough():
    text = render(summarize(pairs(3, 0, 0)), "v1", "v2")
    assert "no difference shown" in text
    assert "only 3 questions" in text
    assert "25% of the time" in text


def test_unjudged_pairs_are_left_out_and_reported():
    summary = summarize([*pairs(1, 1, 1), pair(None, 9)])
    assert (summary.better, summary.worse, summary.tie, summary.unjudged) == (1, 1, 1, 1)
    assert "1 pairs left out" in render(summary, "v1", "v2")
    with pytest.raises(HakemError):
        summarize([pair(None)])


def test_low_agreement_is_reported_before_the_score(tmp_path):
    comparisons = pairs(20, 10, 0)
    path = tmp_path / "labels.jsonl"
    rows = [
        {"id": c.question.id, "answers": [c.a.digest, c.b.digest], "winner": side.digest}
        for number, c in enumerate(comparisons)
        for side in [c.a if number % 2 else c.b]
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    text = render(summarize(comparisons, load_labels(path)), "v1", "v2")
    assert text.startswith("WARNING")
    assert text.index("kappa") < text.index("better")


def label(comparisons, path, answers, count=40):
    shown = []
    replies = iter(answers)
    done = label_pairs(comparisons, path, count, lambda _: next(replies), shown.append)
    return done, "\n".join(shown)


def test_labels_follow_the_text_not_the_side(tmp_path):
    path = tmp_path / "labels.jsonl"
    comparisons = pairs(1, 0, 0)
    done, shown = label(comparisons, path, ["what", "1"])
    assert done == 1
    picked = shown.split("--- ANSWER 1 ---\n")[1][:2]
    (winner,) = load_labels(path).values()
    original = comparisons[0]
    assert winner == (original.a if picked == "a0" else original.b).digest

    swapped = Comparison(original.question, original.b, original.a, "a", "judge")
    before = measure(comparisons, load_labels(path))
    after = measure([swapped], load_labels(path))
    assert before.labels == after.labels == 1
    assert before.kappa == after.kappa

    changed = Comparison(original.question, Answer("new"), original.b, "a", "judge")
    assert measure([changed], load_labels(path)).stale == 1


def test_labelling_resumes_and_stops(tmp_path):
    path = tmp_path / "labels.jsonl"
    comparisons = pairs(5, 0, 0)
    assert label(comparisons, path, ["1", "2", "q"])[0] == 2
    assert label(comparisons, path, ["t"], count=3)[0] == 1
    assert label(comparisons, path, [], count=3)[0] == 0
    assert measure(comparisons, load_labels(path)).labels == 3
    with pytest.raises(HakemError, match="nothing to label"):
        label([pair("a", by="rules")], path, [])


def test_bad_label_file(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"id": "1", "answers": ["x", "y"], "winner": "z"}')
    with pytest.raises(HakemError, match=r"labels.jsonl:1"):
        load_labels(path)


def rag(number, found_a, found_b, pass_a, pass_b):
    return Comparison(
        question(id=str(number), rules=[{"type": "citations"}], relevant=("p1", "p2")),
        Answer("a", passages=passages(*found_a)),
        Answer("b", passages=passages(*found_b)),
        "tie",
        "rules",
        (RuleResult("citations", pass_a),),
        (RuleResult("citations", pass_b),),
    )


def test_retrieval_is_scored_apart_from_the_answer():
    summary = summarize(
        [
            rag(1, ["p1"], ["p1", "p2"], False, False),
            rag(2, ["x"], ["p2", "p1", "x"], False, True),
            pair("tie", 3),
        ]
    )
    found = summary.retrieval
    assert found.questions == 2
    assert (found.recall_a, found.recall_b) == (0.25, 1.0)
    assert (found.blame_a.search, found.blame_a.model) == (2, 0)
    assert (found.blame_b.search, found.blame_b.model) == (0, 1)
    assert "v1 2 (2 search, 0 model), v2 1 (0 search, 1 model)" in render(summary, "v1", "v2")


def test_no_retrieval_section_when_a_version_does_not_report_passages():
    c = Comparison(
        question(relevant=("p1",)), Answer("a"), Answer("b", passages=passages("p1")), "a", "judge"
    )
    assert summarize([c]).retrieval is None


def test_run_file_round_trip(tmp_path):
    comparisons = [pair("a", 1, verdicts=("a", "a"), reasons=("r", "s")), rag(2, ["p1"], [], 1, 0)]
    path = tmp_path / "deep" / "run.json"
    save_run(path, "v1", "v2", comparisons, summarize(comparisons))
    assert load_run(path) == comparisons
    path.write_text("{}")
    with pytest.raises(HakemError, match="not a run file"):
        load_run(path)
