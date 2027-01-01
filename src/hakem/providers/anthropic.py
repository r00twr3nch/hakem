"""Claude through the official SDK (`pip install "hakem[anthropic]"`)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from hakem.errors import HakemError
from hakem.models import Status
from hakem.providers.base import Reply

if TYPE_CHECKING:
    import anthropic

STATUS: dict[str, Status] = {
    "end_turn": "ok",
    "stop_sequence": "ok",
    "refusal": "refused",
    "max_tokens": "truncated",
    "model_context_window_exceeded": "truncated",
}


class AnthropicModel:
    def __init__(
        self,
        model: str,
        effort: str | None = None,
        max_tokens: int = 16000,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client
        self._lock = threading.Lock()

    def identity(self) -> dict[str, Any]:
        return {
            "provider": "anthropic",
            "model": self.model,
            "effort": self.effort,
            "max_tokens": self.max_tokens,
        }

    def _connect(self) -> anthropic.Anthropic:
        with self._lock:
            if self._client is None:
                try:
                    import anthropic
                except ImportError as error:
                    raise HakemError(
                        f"{self.model} needs the Anthropic SDK: pip install 'hakem[anthropic]'"
                    ) from error
                try:
                    self._client = anthropic.Anthropic(max_retries=4)
                except anthropic.AnthropicError as error:
                    raise HakemError(f"Anthropic: {error}") from error
            return self._client

    def complete(self, prompt: str, system: str | None, schema: dict[str, Any] | None) -> Reply:
        client = self._connect()
        import anthropic

        output: dict[str, Any] = {}
        if self.effort:
            output["effort"] = self.effort
        if schema:
            output["format"] = {"type": "json_schema", "schema": schema}
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            request["system"] = system
        if output:
            request["output_config"] = output
        # The API can hand a refused request to a fallback model. That stays off on purpose:
        # the answer has to come from the model under test, and a refusal is a result.
        try:
            with client.messages.stream(**request) as stream:
                message = stream.get_final_message()
        except anthropic.AuthenticationError as error:
            raise HakemError(
                "Anthropic rejected the credentials. Run `ant auth login` or set ANTHROPIC_API_KEY."
            ) from error
        except anthropic.NotFoundError as error:
            raise HakemError(f"Anthropic does not know the model {self.model!r}") from error
        except anthropic.APIStatusError as error:
            raise HakemError(f"Anthropic returned {error.status_code}: {error.message}") from error
        except anthropic.AnthropicError as error:
            raise HakemError(f"Anthropic: {error}") from error
        except TypeError as error:
            # Raised by the SDK when it finds no credentials at all.
            if "authentication" not in str(error):
                raise
            raise HakemError(
                "no Anthropic credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY."
            ) from error
        text = "".join(block.text for block in message.content if block.type == "text")
        # An unknown stop reason is not a finished answer.
        return Reply(text, STATUS.get(message.stop_reason or "", "truncated"))
