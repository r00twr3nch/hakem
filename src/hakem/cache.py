"""One small JSON file per call, named after everything that went into the call."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any


class Cache:
    def __init__(self, folder: Path, refresh: bool = False) -> None:
        self.folder = folder
        self.refresh = refresh
        self.hits = 0
        self.calls = 0
        self._lock = threading.Lock()

    def fetch(
        self,
        key: dict[str, Any],
        call: Callable[[], dict[str, Any]],
        keep: Callable[[dict[str, Any]], bool] = lambda value: True,
    ) -> dict[str, Any]:
        """Return the stored value for `key`, or make the call and store it if `keep` agrees."""
        name = hashlib.sha256(
            json.dumps(key, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        path = self.folder / name[:2] / f"{name}.json"
        if not self.refresh and (stored := _read(path)) is not None:
            with self._lock:
                self.hits += 1
            return stored
        with self._lock:
            self.calls += 1
        value = call()
        if keep(value):
            _write(path, value)
        return value


def _read(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # missing or damaged: call again
    return value if isinstance(value, dict) else None


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False)
    os.replace(temporary, path)
