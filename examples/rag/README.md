# Compare two retrieval steps, offline

A toy pipeline over six notes. `old.toml` and `new.toml` differ only in how they search: the old one matches whole words, the new one matches word beginnings. Both use the same trivial "model", which quotes the best passage. No API key is needed.

```sh
hakem run examples/rag/questions.jsonl --a examples/rag/old.toml --b examples/rag/new.toml
```
