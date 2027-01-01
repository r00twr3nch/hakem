"""Labels made by a person, and how often the judge agrees with them."""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from hakem.errors import HakemError
from hakem.models import Comparison, Winner
from hakem.stats import kappa

# A label names the winning text, not "a" or "b". It stays right when the versions trade
# places, and stops applying as soon as either answer changes.
Labels = dict[tuple[str, frozenset[str]], str]


@dataclass(frozen=True)
class Agreement:
    labels: int
    kappa: float | None
    stale: int = 0


def _key(comparison: Comparison) -> tuple[str, frozenset[str]]:
    answers = frozenset((comparison.a.digest, comparison.b.digest))
    return comparison.question.id, answers


def load_labels(path: Path) -> Labels:
    labels: Labels = {}
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as error:
        raise HakemError(f"cannot read {path}: {error}") from error
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            answers, winner = frozenset(row["answers"]), row["winner"]
            if winner != "tie" and winner not in answers:
                raise ValueError("winner is not one of the answers")
            labels[row["id"], answers] = winner
        except (ValueError, KeyError, TypeError) as error:
            raise HakemError(f"{path}:{number}: not a label: {error}") from error
    return labels


def measure(comparisons: Sequence[Comparison], labels: Labels) -> Agreement:
    pairs: list[tuple[str, str]] = []
    used = set()
    for comparison in comparisons:
        key = _key(comparison)
        if comparison.decided_by != "judge" or comparison.winner is None or key not in labels:
            continue
        used.add(key)
        sides = {comparison.a.digest: "a", comparison.b.digest: "b", "tie": "tie"}
        pairs.append((comparison.winner, sides[labels[key]]))
    return Agreement(len(pairs), kappa(pairs), len(labels) - len(used))


def label_pairs(
    comparisons: Sequence[Comparison],
    path: Path,
    count: int,
    ask: Callable[[str], str],
    show: Callable[[str], None],
) -> int:
    """Show judged pairs in random order, without the judge's view, and store each choice."""
    labels = load_labels(path) if path.exists() else {}
    judged = [c for c in comparisons if c.decided_by == "judge" and c.winner is not None]
    if not judged:
        raise HakemError("this run has no pairs the judge decided, so there is nothing to label")
    todo = [c for c in judged if _key(c) not in labels]
    wanted = max(0, min(count - (len(judged) - len(todo)), len(todo)))
    sample = random.sample(todo, wanted)
    done = 0
    for number, comparison in enumerate(sample, 1):
        sides: list[Winner] = ["a", "b"]
        random.shuffle(sides)
        first, second = (getattr(comparison, side) for side in sides)
        show(f"\n{'=' * 72}\n{number} of {wanted}\n\nQUESTION\n{comparison.question.question}")
        if comparison.question.reference:
            show(f"\nREFERENCE\n{comparison.question.reference}")
        show(f"\n--- ANSWER 1 ---\n{first.text}\n\n--- ANSWER 2 ---\n{second.text}\n")
        try:
            choice = ""
            while choice not in ("1", "2", "t", "q"):
                choice = ask("Better answer? [1 / 2 / t = tie / q = stop] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "q"
        if choice == "q":
            break
        winner = {"1": first.digest, "2": second.digest, "t": "tie"}[choice]
        identifier, answers = _key(comparison)
        row = {"id": identifier, "answers": sorted(answers), "winner": winner}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        done += 1
    return done
