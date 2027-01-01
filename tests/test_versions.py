import json
import sys

import pytest

from conftest import FakeModel, passages, question
from hakem.cache import Cache
from hakem.errors import HakemError
from hakem.providers.base import Reply
from hakem.versions import (
    PromptVersion,
    load_judge_model,
    load_version,
    name_versions,
    render,
)


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_render():
    assert render("Be brief.", "Q?", None, "v") == ("Be brief.", "Q?")
    assert render("Answer: {{question}}", "Q?", None, "v") == (None, "Answer: Q?")
    system, prompt = render("Use:\n{{ passages }}", "Q?", passages("p1"), "v")
    assert system == "Use:\n[p1] text of p1"
    assert prompt == "Q?"


def test_a_question_cannot_expand_a_placeholder():
    _, prompt = render("{{passages}} {{question}}", "{{passages}}", passages("p1"), "v")
    assert prompt == "[p1] text of p1 {{passages}}"


def test_passages_are_never_dropped_or_missing_in_silence():
    with pytest.raises(HakemError, match="has no"):
        render("Hi", "Q", passages("p1"), "v")
    with pytest.raises(HakemError, match="nothing provides"):
        render("{{passages}}", "Q", None, "v")


def test_second_run_costs_nothing_and_a_new_prompt_does(cache):
    model = FakeModel(lambda prompt: "answer")
    PromptVersion("v1", "One", model).answer(question(), cache)
    PromptVersion("renamed", "One", model).answer(question(), cache)
    assert len(model.seen) == 1
    PromptVersion("v2", "Two", model).answer(question(), cache)
    assert len(model.seen) == 2


def test_refresh_and_damaged_files_call_again(cache):
    model = FakeModel(lambda prompt: "answer")
    version = PromptVersion("v", "One", model)
    version.answer(question(), cache)
    version.answer(question(), Cache(cache.folder, refresh=True))
    assert len(model.seen) == 2
    (stored,) = cache.folder.rglob("*.json")
    stored.write_text("{")
    version.answer(question(), cache)
    assert len(model.seen) == 3


def test_status_survives_and_blank_text_is_empty(cache):
    refused = FakeModel(lambda prompt: Reply("", "refused"), "r")
    assert PromptVersion("v", "P", refused).answer(question(), cache).status == "refused"
    blank = FakeModel(lambda prompt: " \n", "b")
    assert PromptVersion("v", "P", blank).answer(question(), cache).status == "empty"


PIPELINE = """
import json, sys
q = json.load(sys.stdin)
assert set(q) == {"id", "question"}, q
print(json.dumps({"answer": q["question"].upper(), "passages": [{"id": "p1", "text": "t"}]}))
"""


def command_toml(folder, extra='output = "json"', key="command"):
    argv = json.dumps([sys.executable, "pipe.py"])
    return write(folder / "v.toml", f"{key} = {argv}\n{extra}")


def test_command_gets_only_the_question_and_returns_passages(tmp_path, cache):
    write(tmp_path / "pipe.py", PIPELINE)
    version = load_version(command_toml(tmp_path), "v")
    answer = version.answer(question("hi", reference="secret", relevant=("p1",)), cache)
    assert answer.text == "HI"
    assert [p.id for p in answer.passages] == ["p1"]


def test_plain_command_output_is_the_answer_even_when_it_is_json(tmp_path, cache):
    write(tmp_path / "pipe.py", "print('{\"answer\": 1}')")
    answer = load_version(command_toml(tmp_path, ""), "v").answer(question(), cache)
    assert answer.text == '{"answer": 1}'
    assert answer.passages is None


def test_editing_the_program_or_its_dependencies_misses_the_cache(tmp_path, cache):
    write(tmp_path / "pipe.py", "print(open('data.txt').read())")
    write(tmp_path / "data.txt", "one")
    toml = command_toml(tmp_path, 'depends = ["*.txt"]')
    assert load_version(toml, "v").answer(question(), cache).text == "one"
    write(tmp_path / "data.txt", "two")
    assert load_version(toml, "v").answer(question(), cache).text == "two"
    write(tmp_path / "pipe.py", "print('three')")
    assert load_version(toml, "v").answer(question(), cache).text == "three"


def test_retrieve_fills_the_prompt(tmp_path, cache):
    write(tmp_path / "pipe.py", 'print(\'[{"id": "p7", "text": "found"}]\')')
    write(tmp_path / "p.md", "Use {{passages}}")
    loaded = load_version(command_toml(tmp_path, 'prompt = "p.md"', "retrieve"), "v")
    model = FakeModel(lambda prompt: "ok")
    version = PromptVersion("v", loaded.template, model, loaded.retrieve)
    assert version.answer(question(), cache).passages[0].id == "p7"
    assert model.seen[0][1] == "Use [p7] found"


@pytest.mark.parametrize(
    ("program", "message"),
    [
        ("import sys; sys.exit('boom')", "boom"),
        ("print('text')", "not valid JSON"),
        ("print('{}')", "expected"),
    ],
)
def test_broken_programs_stop_the_run(tmp_path, cache, program, message):
    write(tmp_path / "pipe.py", program)
    with pytest.raises(HakemError, match=message):
        load_version(command_toml(tmp_path), "v").answer(question(), cache)


def test_slow_and_missing_programs(tmp_path, cache):
    write(tmp_path / "pipe.py", "import time; time.sleep(5)")
    with pytest.raises(HakemError, match="longer than"):
        load_version(command_toml(tmp_path, "timeout = 0.2"), "v").answer(question(), cache)
    toml = write(tmp_path / "x.toml", 'command = ["no-such-program"]')
    with pytest.raises(HakemError, match="cannot run"):
        load_version(toml, "v").answer(question(), cache)


@pytest.mark.parametrize(
    "text",
    [
        "model = 'x'",
        "prompt = 'missing.md'",
        "command = []",
        "command = 'python x.py'",
        "command = ['x']\nmodel = 'm'",
        "command = ['x']\noutput = 'xml'",
        "command = ['x']\ndepends = ['nothing-*']",
        "command = ['x']\ntimeout = 0",
        "prompt = 'p.md'\nmax_tokens = 0",
        "prompt = 'p.md'\ntimeout = 3",
        "prompt = 'p.md'\ntemperature = 1",
        "not toml",
    ],
)
def test_bad_version_files(tmp_path, text):
    write(tmp_path / "p.md", "hi")
    with pytest.raises(HakemError):
        load_version(write(tmp_path / "v.toml", text), "v")


def test_model_settings(tmp_path):
    write(tmp_path / "p.md", "hi")
    toml = write(tmp_path / "v.toml", 'prompt = "p.md"\nmodel = "m"\neffort = "low"')
    assert load_version(toml, "v").model.identity()["effort"] == "low"
    assert load_version(tmp_path / "p.md", "v", "other").model.identity()["model"] == "other"
    assert load_judge_model("some-model").identity()["model"] == "some-model"


def test_names(tmp_path):
    assert name_versions(tmp_path / "v1.md", tmp_path / "v2.md") == ("v1", "v2")
    one, two = tmp_path / "x" / "p.md", tmp_path / "y" / "p.md"
    assert name_versions(one, two) == (str(one), str(two))
    assert name_versions(one, one) == ("p (a)", "p (b)")
