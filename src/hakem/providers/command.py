"""Any program that reads JSON on stdin and prints its result on stdout."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from hakem.errors import HakemError
from hakem.providers.base import Reply


class Command:
    """A program, run from the folder of the file that names it."""

    def __init__(
        self, argv: list[str], folder: Path, depends: list[str] | None = None, timeout: float = 120
    ) -> None:
        self.argv = argv
        self.folder = folder
        self.timeout = timeout
        self.files = self._hash_files(depends or [])

    def _hash_files(self, depends: list[str]) -> dict[str, str]:
        """Hash the program's own files, so that editing them makes the cache miss."""
        paths = {path for arg in self.argv if (path := self.folder / arg).is_file()}
        for pattern in depends:
            try:
                found = {path for path in self.folder.glob(pattern) if path.is_file()}
            except (ValueError, NotImplementedError) as error:
                raise HakemError(f"bad pattern {pattern!r} in depends: {error}") from error
            if not found:
                raise HakemError(f"depends: nothing matches {pattern!r} in {self.folder}")
            paths |= found
        return {
            str(path.relative_to(self.folder) if path.is_relative_to(self.folder) else path): (
                hashlib.sha256(path.read_bytes()).hexdigest()
            )
            for path in paths
        }

    def identity(self) -> dict[str, Any]:
        return {"provider": "command", "argv": self.argv, "files": self.files}

    def run(self, payload: dict[str, Any]) -> str:
        name = " ".join(self.argv)
        try:
            result = subprocess.run(
                self.argv,
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                encoding="utf-8",
                cwd=self.folder,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise HakemError(f"`{name}` took longer than {self.timeout:g} seconds") from error
        except (OSError, UnicodeDecodeError) as error:
            raise HakemError(f"cannot run `{name}`: {error}") from error
        if result.returncode:
            detail = result.stderr.strip()[-500:]
            raise HakemError(f"`{name}` exited with {result.returncode}: {detail}")
        return result.stdout.strip()

    def complete(self, prompt: str, system: str | None, schema: dict[str, Any] | None) -> Reply:
        """Act as a model, which lets a program be the judge."""
        text = self.run({"prompt": prompt, "system": system, "schema": schema})
        return Reply(text, "ok" if text else "empty")
