from __future__ import annotations

import json
from pathlib import Path

import pytest

from hakem.cache import Cache
from hakem.models import Passage, Question
from hakem.providers.base import Reply
from hakem.rules import prepare_rule


class FakeModel:
    """Answers from a function and remembers what it was asked."""

    def __init__(self, reply, name="fake"):
        self.reply = reply
        self.name = name
        self.seen = []

    def identity(self):
        return {"provider": "fake", "model": self.name}

    def complete(self, prompt, system, schema):
        self.seen.append((prompt, system, schema))
        reply = self.reply(prompt)
        return reply if isinstance(reply, Reply) else Reply(reply)


def verdict(winner):
    return json.dumps({"reason": "because", "winner": winner})


def question(text="Q?", rules=(), **fields):
    prepared = tuple(prepare_rule(rule, Path(".")) for rule in rules)
    return Question(
        **{"id": "q", "question": text, "rules": prepared, "judge": not rules, **fields}
    )


def passages(*ids):
    return tuple(Passage(identifier, f"text of {identifier}") for identifier in ids)


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache")
