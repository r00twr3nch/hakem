# hakem

**You changed the prompt and the answers look better. hakem tells you whether they are.**

hakem compares two versions of an LLM feature on the same questions and reports which one is better, by how much, and how sure it is. A version can differ in its prompt, its model or its retrieval step. *Hakem* is Turkish for referee.

## Why not just read a few answers

Reading ten answers after a change is how regressions ship. You remember the question you were fixing, you know which answer is new, and ten is too few to tell a real change from luck.

## How it judges

**Rules first.** Anything code can check, code checks: valid JSON, an exact value, a citation that points to a retrieved passage. These checks are cheap and give the same result every time.

**Then a blind comparison.** For open answers a model picks the better of two without knowing which version wrote which. Every pair is judged twice with the order swapped, because judges tend to favour a position. If the two verdicts disagree, the pair counts as a tie.

**Then a check on the judge.** You label a small sample by hand and hakem reports how often the judge agrees with you beyond chance. If agreement is low, the report says so before it shows any score.

**A range, not one number.** Results come with a bootstrap confidence interval. If the interval includes zero, the verdict is "no difference shown". Small samples get a second check: three wins out of three look certain to a bootstrap, so an exact sign test has to agree before hakem calls a winner.

## Install

Python 3.11 or newer. hakem is not on PyPI yet.

```sh
pip install "hakem[anthropic] @ git+https://github.com/r00twr3nch/hakem"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

To see a report without an account, clone the repository and run the [offline RAG example](examples/rag).

## Usage

```sh
hakem run questions.jsonl --a prompts/v1.md --b prompts/v2.md
```

```
judge agreement with 40 human labels: kappa 0.71

              better   worse    tie
 v2 vs v1         41      22     57
 difference  +15.8 points   (95% interval: +3.3 to +28.3)

v2 is better
```

*The numbers above are made up to show the format.*

Every answer is cached in `.hakem/`, so a rerun costs nothing. The last run, with every answer and the judge's reasons, is in `.hakem/last-run.json`. `hakem run --help` lists the options, such as `--judge` for another judge model and `--criteria` for a text file that says what a good answer is for you.

### Questions

One JSON object per line. Only `question` is required.

```json
{"question": "What should I do if I ordered the wrong size?"}
{"id": "vat", "question": "What is 20% VAT on 50 TL? Number only.", "rules": [{"type": "exact", "value": "10"}]}
{"id": "refund", "question": "When do I get my refund?", "relevant": ["policy-3"], "rules": [{"type": "citations"}], "judge": true}
```

| Field | Meaning |
|---|---|
| `id` | A name for the question. The line number if left out. |
| `rules` | Checks that code makes, see below. |
| `judge` | Whether the judge compares answers that pass every rule. On when there are no rules, off when there are. |
| `reference` | A correct answer, shown to the judge. Never shown to the versions. |
| `passages` | Fixed passages, `[{"id": "...", "text": "..."}]`, if neither version searches for its own. |
| `relevant` | Ids of the passages a good search should find. |

| Rule | Passes when |
|---|---|
| `{"type": "exact", "value": "10"}` | The answer is this text, ignoring space around it. |
| `{"type": "contains", "value": ["14 days", "receipt"]}` | Every text appears in it. |
| `{"type": "json"}` | It is valid JSON and nothing else. |
| `{"type": "json_schema", "schema": "order.schema.json"}` | It is JSON that fits the schema, given as a file or inline. |
| `{"type": "citations"}` | It cites at least one passage, as `[id]`, and every cited id was retrieved. |

`exact` and `contains` accept `"ignore_case": true`. `citations` accepts a `"pattern"` with one group for other citation styles.

A version that passes every rule beats one that does not. If both fail, the question is a tie. A refused, cut-off or empty answer loses to a full one.

### Versions

A **prompt file** is used as the system prompt, and the question follows as the user message. To place the question yourself, write `{{question}}`. Retrieved passages go where you write `{{passages}}`.

A **TOML file** can change more than the prompt:

```toml
prompt = "v2.md"
model = "claude-opus-5-6"
effort = "low"
retrieve = ["python3", "search.py"]   # optional
depends = ["index/*.json"]            # files that make cached results stale when they change
```

`retrieve` is any program that reads `{"id", "question"}` as JSON on stdin and prints `[{"id": "...", "text": "..."}]`.

If your feature is already a program, run all of it. This is also how to use another provider:

```toml
command = ["python3", "pipeline.py"]
output = "json"     # prints {"answer": "...", "passages": [...]}; leave out for plain text
```

Programs run from the folder of the TOML file. hakem notices when the program file itself changes, but not when something it imports does: list that in `depends`, or run with `--refresh`.

### Checking the judge

```sh
hakem label
```

shows pairs from the last run in random order, without saying which version or what the judge thought, and saves your choices to `hakem-labels.jsonl`. The next `hakem run` picks that file up and prints the agreement above the score. Below a kappa of 0.6 it warns you. A label counts only while both answers stay the same.

### RAG

When questions have `relevant` ids and both versions report passages, the report adds a section on the search alone:

```
 retrieval, 10 questions
   recall         old 30%, new 90%
   difference     +60.0 points   (95% interval: +30.0 to +90.0)
   wrong answers  old 7 (7 search, 0 model), new 1 (1 search, 0 model)
```

A wrong answer is one that broke a rule. It is put down to the search if a relevant passage was missing, and to the model if all of them were there.

### CI

`hakem run` exits with 1 when the new version is measurably worse, 0 otherwise, and 2 when something went wrong, such as a failed call.

## Limits

- Each version answers each question once. The interval covers the choice of questions, not how much an answer varies between calls.
- The built-in provider is Anthropic's. Others work through `command`, for the versions and for the judge.

## Not planned

- A leaderboard of models. The only question here is whether *your* change helped on *your* data.
- A hosted service. Questions and answers stay on your machine, apart from the calls to the model you choose.

## Stack

Python, with provider adapters kept separate from the core.

```sh
pip install -e ".[anthropic]" mypy pytest ruff types-jsonschema
ruff check . && mypy && pytest
```

## License

[MIT](LICENSE)

## Türkçe

hakem, bir yapay zekâ özelliğinin iki sürümünü aynı sorularla karşılaştırır ve hangisinin ne kadar iyi olduğunu, bundan ne kadar emin olduğuyla birlikte söyler. Yargıç modelin insanla ne kadar uyuştuğunu da ölçer. Anahtar gerektirmeyen bir örnek için [examples/rag](examples/rag) klasörüne bakabilirsin.

[Yunus Emre Durak](https://yunusemredurak.com.tr)
