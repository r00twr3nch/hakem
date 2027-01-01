"""Read a question on stdin, print the answer and the passages it was based on."""

import json
import re
import sys
from pathlib import Path

COMMON = {"a", "an", "are", "do", "does", "how", "i", "is", "my", "of", "the", "to", "when"}


def words(text: str, prefix: bool) -> set[str]:
    found = set(re.findall(r"\w+", text.lower())) - COMMON
    return {word[:5] for word in found} if prefix else found


prefix = sys.argv[1] == "prefix"
question = words(json.load(sys.stdin)["question"], prefix)
notes = json.loads(Path("notes.json").read_text(encoding="utf-8"))
ranked = sorted(notes, key=lambda note: -len(question & words(note["text"], prefix)))
found = [note for note in ranked if question & words(note["text"], prefix)][:2]
answer = f"{found[0]['text']} [{found[0]['id']}]" if found else "I do not know."
print(json.dumps({"answer": answer, "passages": found}))
