# hakem

**You changed the prompt and the answers look better. hakem will tell you whether they are.**

> **Status: planned.** There is no code here yet. This page is the design I am going to build against.

hakem will compare two versions of an LLM feature on the same questions and report which one is better, by how much, and how sure it is. A version can differ in its prompt, its model or its retrieval step. *Hakem* is Turkish for referee.

## Why not just read a few answers

Reading ten answers after a change is how regressions ship. You remember the question you were fixing, you know which answer is new, and ten is too few to tell a real change from luck.

## How it will judge

**Rules first.** Anything code can check, code checks: valid JSON, an exact value, a citation that points to a retrieved passage. These checks are cheap and give the same result every time.

**Then a blind comparison.** For open answers a model picks the better of two without knowing which version wrote which. Every pair is judged twice with the order swapped, because judges tend to favour a position. If the two verdicts disagree, the pair counts as a tie.

**Then a check on the judge.** You label a small sample by hand and hakem reports how often the judge agrees with you beyond chance. If agreement is low, the report says so before it shows any score.

**A range, not one number.** Results come with a bootstrap confidence interval. If the interval includes zero, the verdict is "no difference shown".

## Planned usage

```sh
hakem run questions.jsonl --a prompts/v1.md --b prompts/v2.md
```

```
            better   worse    tie
 v2 vs v1       41      22     57
 difference  +15.8 points   (95% interval: +3.3 to +28.3)
 judge agreement with 40 human labels: kappa 0.71
```

*The numbers above are made up to show the format.*

## Milestones

1. **Runner.** Read a question file, call two versions, cache every answer so a rerun costs nothing.
2. **Rules.** JSON schema, exact match, contains, citation check.
3. **Blind judge.** Pairwise comparison with swapped order.
4. **Statistics.** Bootstrap intervals and agreement with human labels.
5. **RAG.** Score retrieval separately, so a wrong answer can be traced to the search or to the model.
6. **CI.** Exit with an error when a change makes things measurably worse.

## Not planned

- A leaderboard of models. The only question here is whether *your* change helped on *your* data.
- A hosted service. Questions and answers stay on your machine, apart from the calls to the model you choose.

## Stack

Python, with provider adapters kept separate from the core.

## Türkçe

hakem, bir yapay zekâ özelliğinin iki sürümünü aynı sorularla karşılaştıracak ve hangisinin ne kadar iyi olduğunu, bundan ne kadar emin olduğuyla birlikte söyleyecek. Yargıç modelin insanla ne kadar uyuştuğunu da ölçecek. Henüz kod yok, bu sayfa tasarımı anlatıyor.

[Yunus Emre Durak](https://yunusemredurak.com.tr)
