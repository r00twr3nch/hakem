"""A version of the feature under test: a prompt file, or a TOML file that says more."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hakem.cache import Cache
from hakem.errors import HakemError
from hakem.models import Answer, Passage, Question, Status
from hakem.providers.anthropic import AnthropicModel
from hakem.providers.base import Model
from hakem.providers.command import Command
from hakem.questions import parse_passages

DEFAULT_MODEL = "claude-opus-5-6"
PLACEHOLDER = re.compile(r"\{\{\s*(question|passages)\s*\}\}")
MODEL_KEYS = {"model", "effort", "max_tokens"}
COMMAND_KEYS = {"command", "depends", "timeout"}


@dataclass(frozen=True)
class PromptVersion:
    """A prompt sent to a model, with an optional retrieval command in front of it."""

    name: str
    template: str
    model: Model
    retrieve: Command | None = None

    def answer(self, question: Question, cache: Cache) -> Answer:
        passages = question.passages
        if self.retrieve:
            passages = _search(self.retrieve, question, cache)
        system, prompt = render(self.template, question.question, passages, self.name)
        key = {"model": self.model.identity(), "system": system, "prompt": prompt}

        def call() -> dict[str, Any]:
            reply = self.model.complete(prompt, system, None)
            return {"text": reply.text, "status": reply.status}

        stored = cache.fetch(key, call)
        return _answer(stored["text"], stored["status"], passages)


@dataclass(frozen=True)
class CommandVersion:
    """A program that does everything itself, such as a whole RAG pipeline."""

    name: str
    command: Command
    output: str = "text"

    def answer(self, question: Question, cache: Cache) -> Answer:
        payload = _payload(question)
        key = {**self.command.identity(), "input": payload}
        text = cache.fetch(key, lambda: {"text": self.command.run(payload)})["text"]
        passages = question.passages
        if self.output == "json":
            reply = _load_json(text, self.name)
            if not isinstance(reply, dict) or not isinstance(reply.get("answer"), str):
                raise HakemError(f'{self.name}: expected {{"answer": "..."}}, got {text[:200]!r}')
            text = reply["answer"]
            if "passages" in reply:
                passages = parse_passages(reply["passages"])
        return _answer(text, "ok", passages)


Version = PromptVersion | CommandVersion


def _answer(text: str, status: Status, passages: tuple[Passage, ...] | None) -> Answer:
    return Answer(text, "empty" if status == "ok" and not text.strip() else status, passages)


def _payload(question: Question) -> dict[str, Any]:
    """What a program may see. The reference, rules and relevant ids would give answers away."""
    payload: dict[str, Any] = {"id": question.id, "question": question.question}
    if question.passages is not None:
        payload["passages"] = [{"id": p.id, "text": p.text} for p in question.passages]
    return payload


def _load_json(text: str, name: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as error:
        raise HakemError(f"{name}: output is not valid JSON: {text[:200]!r}") from error


def _search(command: Command, question: Question, cache: Cache) -> tuple[Passage, ...]:
    payload = _payload(question)
    key = {**command.identity(), "input": payload}
    text = cache.fetch(key, lambda: {"text": command.run(payload)})["text"]
    return parse_passages(_load_json(text, " ".join(command.argv)))


def render(
    template: str, question: str, passages: tuple[Passage, ...] | None, name: str
) -> tuple[str | None, str]:
    """Fill the template. Without {{question}} it is a system prompt and the question follows."""
    used = set(PLACEHOLDER.findall(template))
    if passages is not None and "passages" not in used:
        raise HakemError(f"{name}: there are passages but the prompt has no {{{{passages}}}}")
    if passages is None and "passages" in used:
        raise HakemError(f"{name}: the prompt uses {{{{passages}}}} but nothing provides any")
    values = {
        "question": question,
        "passages": "\n\n".join(f"[{p.id}] {p.text}" for p in passages or ()),
    }
    # One pass, so a question that contains "{{passages}}" stays as the user wrote it.
    filled = PLACEHOLDER.sub(lambda match: values[match[1]], template)
    return (None, filled) if "question" in used else (filled, question)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise HakemError(f"cannot read {path}: {error}") from error


def _read_toml(path: Path, known: set[str]) -> dict[str, Any]:
    try:
        config = tomllib.loads(_read(path))
    except tomllib.TOMLDecodeError as error:
        raise HakemError(f"{path}: {error}") from error
    if unknown := sorted(set(config) - known):
        raise HakemError(f"{path}: unknown key {unknown[0]!r} (known: {', '.join(sorted(known))})")
    return config


def _strings(config: dict[str, Any], key: str, path: Path) -> list[str]:
    value = config.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise HakemError(f"{path}: {key!r} must be a list of strings")
    return value


def _command(config: dict[str, Any], key: str, path: Path) -> Command:
    argv = _strings(config, key, path)
    if not argv:
        raise HakemError(f"{path}: {key!r} is empty")
    timeout = config.get("timeout", 120)
    if not isinstance(timeout, int | float) or isinstance(timeout, bool) or timeout <= 0:
        raise HakemError(f"{path}: 'timeout' must be a number of seconds")
    return Command(argv, path.parent.resolve(), _strings(config, "depends", path), timeout)


def _model(config: dict[str, Any], path: Path, default: str) -> Model:
    model, effort = config.get("model", default), config.get("effort")
    max_tokens = config.get("max_tokens", 16000)
    if not isinstance(model, str) or not isinstance(effort, str | None):
        raise HakemError(f"{path}: 'model' and 'effort' must be strings")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise HakemError(f"{path}: 'max_tokens' must be a positive whole number")
    return AnthropicModel(model, effort, max_tokens)


def _only(config: dict[str, Any], allowed: set[str], path: Path) -> None:
    if extra := sorted(set(config) - allowed):
        raise HakemError(f"{path}: {extra[0]!r} has no effect together with 'command'")


def load_version(path: Path, name: str, default_model: str = DEFAULT_MODEL) -> Version:
    if path.suffix != ".toml":
        return PromptVersion(name, _read(path), AnthropicModel(default_model))
    config = _read_toml(path, MODEL_KEYS | COMMAND_KEYS | {"prompt", "retrieve", "output"})
    if "command" in config:
        _only(config, COMMAND_KEYS | {"output"}, path)
        output = config.get("output", "text")
        if output not in ("text", "json"):
            raise HakemError(f'{path}: \'output\' must be "text" or "json"')
        return CommandVersion(name, _command(config, "command", path), output)
    if not isinstance(config.get("prompt"), str):
        raise HakemError(f"{path}: needs 'prompt' (a file) or 'command' (a program)")
    if "output" in config:
        raise HakemError(f"{path}: 'output' only applies to 'command'")
    if "retrieve" not in config and (extra := sorted(set(config) & COMMAND_KEYS)):
        raise HakemError(f"{path}: {extra[0]!r} only applies to 'command' or 'retrieve'")
    return PromptVersion(
        name,
        _read(path.parent / config["prompt"]),
        _model(config, path, default_model),
        _command(config, "retrieve", path) if "retrieve" in config else None,
    )


def load_judge_model(value: str) -> Model:
    """The judge is a model name, or a TOML file with a model or a command."""
    if not value.endswith(".toml"):
        return AnthropicModel(value)
    path = Path(value)
    config = _read_toml(path, MODEL_KEYS | COMMAND_KEYS)
    if "command" in config:
        _only(config, COMMAND_KEYS, path)
        return _command(config, "command", path)
    return _model(config, path, DEFAULT_MODEL)


def name_versions(a: Path, b: Path) -> tuple[str, str]:
    """Short names for the report, longer ones when the short ones collide."""
    if a.stem != b.stem:
        return a.stem, b.stem
    if a != b:
        return str(a), str(b)
    return f"{a.stem} (a)", f"{b.stem} (b)"
