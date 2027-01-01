from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from hakem.models import Status


@dataclass(frozen=True)
class Reply:
    text: str
    status: Status = "ok"


class Model(Protocol):
    """Anything that can turn a prompt into text."""

    def identity(self) -> dict[str, Any]:
        """Everything that can change the reply, for the cache key."""
        ...

    def complete(self, prompt: str, system: str | None, schema: dict[str, Any] | None) -> Reply:
        """Answer a prompt. Raise HakemError when the call itself fails."""
        ...
