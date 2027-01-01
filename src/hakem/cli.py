"""The command line. Exit codes: 0 fine, 1 measurably worse, 2 something went wrong."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from hakem import __version__
from hakem.cache import Cache
from hakem.errors import HakemError
from hakem.judge import Judge
from hakem.labels import label_pairs, load_labels, measure
from hakem.questions import load_questions
from hakem.report import load_run, render, save_run
from hakem.runner import run
from hakem.summary import summarize
from hakem.versions import DEFAULT_MODEL, load_judge_model, load_version, name_versions

RUN_FILE = Path(".hakem/last-run.json")
CACHE = Path(".hakem/cache")
LABELS = Path("hakem-labels.jsonl")


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise ValueError
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hakem", description="Is the new version of your LLM feature really better?"
    )
    parser.add_argument("--version", action="version", version=f"hakem {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    compare = commands.add_parser(
        "run",
        help="compare two versions on the same questions",
        epilog="Exits with 1 when version b is measurably worse, and with 2 on an error.",
    )
    compare.add_argument("questions", type=Path, help="JSONL file, one question per line")
    compare.add_argument("--a", type=Path, required=True, help="current version: .md or .toml")
    compare.add_argument("--b", type=Path, required=True, help="new version: .md or .toml")
    compare.add_argument(
        "--model", default=DEFAULT_MODEL, help="model for versions that name none (%(default)s)"
    )
    compare.add_argument(
        "--judge", default=DEFAULT_MODEL, help="judge: a model or a .toml file (%(default)s)"
    )
    compare.add_argument("--criteria", type=Path, help="text file: what a good answer is here")
    compare.add_argument("--labels", type=Path, help=f"human labels ({LABELS} if it exists)")
    compare.add_argument("--out", type=Path, default=RUN_FILE, help="run file (%(default)s)")
    compare.add_argument("--cache", type=Path, default=CACHE, help="cache folder (%(default)s)")
    compare.add_argument("--refresh", action="store_true", help="ignore stored answers")
    compare.add_argument("--jobs", type=_positive, default=8, help="calls at once (%(default)s)")

    label = commands.add_parser("label", help="label pairs by hand to check the judge")
    label.add_argument("run", type=Path, nargs="?", default=RUN_FILE, help="(%(default)s)")
    label.add_argument("--labels", type=Path, default=LABELS, help="(%(default)s)")
    label.add_argument(
        "--count", type=_positive, default=40, help="labels to reach for this run (%(default)s)"
    )
    return parser


def _progress(step: str, done: int, total: int) -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r{step} {done}/{total}", end=end, file=sys.stderr, flush=True)


def _run(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    name_a, name_b = name_versions(args.a, args.b)
    a = load_version(args.a, name_a, args.model)
    b = load_version(args.b, name_b, args.model)
    criteria = None
    if args.criteria:
        try:
            criteria = args.criteria.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise HakemError(f"cannot read {args.criteria}: {error}") from error
    judge = Judge(load_judge_model(args.judge), criteria)
    # Read before any paid call, so a broken file costs nothing.
    labels_path = args.labels or (LABELS if LABELS.exists() else None)
    labels = load_labels(labels_path) if labels_path else None

    cache = Cache(args.cache, args.refresh)
    comparisons = run(questions, a, b, judge, cache, args.jobs, _progress)
    summary = summarize(comparisons, labels)
    save_run(args.out, name_a, name_b, comparisons, summary)
    print(render(summary, name_a, name_b))
    print(f"\n{cache.calls} calls, {cache.hits} from cache. Details: {args.out}", file=sys.stderr)
    return 1 if summary.verdict == "worse" else 0


def _label(args: argparse.Namespace) -> int:
    comparisons = load_run(args.run)
    added = label_pairs(comparisons, args.labels, args.count, input, print)
    print(f"\n{added} labels added to {args.labels}")
    if args.labels.exists():
        agreement = measure(comparisons, load_labels(args.labels))
        score = "undefined" if agreement.kappa is None else f"{agreement.kappa:.2f}"
        print(f"judge agreement with {agreement.labels} human labels: kappa {score}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args) if args.command == "run" else _label(args)
    except HakemError as error:
        print(f"hakem: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nhakem: stopped. Finished answers are in the cache.", file=sys.stderr)
        return 130
