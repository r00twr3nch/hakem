"""The whole program, with programs in place of models."""

import json
import sys
from pathlib import Path

import pytest

from hakem.cli import main

EXAMPLE = Path(__file__).parent.parent / "examples" / "rag"
JUDGE = """
import json, sys
prompt = json.load(sys.stdin)["prompt"]
one, two = prompt.index("good"), prompt.index("bad")
print(json.dumps({"reason": "r", "winner": "1" if one < two else "2"}))
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("judge.py").write_text(JUDGE)
    for name, program in {"good": "print('good')", "bad": "print('bad')"}.items():
        Path(f"{name}.py").write_text(program)
    for name in ("good", "bad", "judge"):
        Path(f"{name}.toml").write_text(f"command = {json.dumps([sys.executable, f'{name}.py'])}")
    Path("q.jsonl").write_text("\n".join(json.dumps({"question": f"Q{n}"}) for n in range(8)))
    return tmp_path


def run(a, b, *extra):
    return main(["run", "q.jsonl", "--a", a, "--b", b, "--judge", "judge.toml", *extra])


def test_better_worse_and_cache(project, capsys):
    assert run("bad.toml", "good.toml") == 0
    first = capsys.readouterr()
    assert "good is better" in first.out
    assert first.err.startswith("\n32 calls, 0 from cache")
    assert run("bad.toml", "good.toml") == 0
    second = capsys.readouterr()
    assert second.out == first.out
    assert second.err.startswith("\n0 calls, 32 from cache")
    assert run("good.toml", "bad.toml") == 1
    assert "bad is worse" in capsys.readouterr().out


def test_label_then_report_agreement(project, capsys, monkeypatch):
    run("bad.toml", "good.toml")
    assert "not checked" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "t")
    assert main(["label", "--count", "3"]) == 0
    assert "3 labels added" in capsys.readouterr().out
    run("bad.toml", "good.toml")
    assert "3 human labels" in capsys.readouterr().out


def test_errors_exit_with_two(project, capsys):
    assert run("bad.toml", "missing.toml") == 2
    assert "missing.toml" in capsys.readouterr().err
    assert main(["label", "none.json"]) == 2


def test_rag_example(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    questions, old, new = (
        str(EXAMPLE / name) for name in ("questions.jsonl", "old.toml", "new.toml")
    )
    assert main(["run", questions, "--a", old, "--b", new]) == 0
    out = capsys.readouterr().out
    assert "retrieval, 10 questions" in out
    assert "new is better" in out
