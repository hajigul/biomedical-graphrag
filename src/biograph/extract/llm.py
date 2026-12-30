"""The language-model interface, and two implementations.

`ExtractiveLLM` writes answers by assembling the retrieved evidence with no
model at all.  It is the default because it makes the service runnable and
testable anywhere, and because it is the honest baseline that any generative
answer has to beat in the evaluation.

`OllamaLLM` talks to a local Ollama server, so nothing leaves the machine and
no API key is needed.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol, runtime_checkable

import httpx

log = logging.getLogger(__name__)


@runtime_checkable
class LLM(Protocol):
    name: str
    #: False for generators that compose text without a model, so callers can
    #: branch on capability rather than on the concrete class.
    generative: bool

    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> str: ...
    def complete_json(self, prompt: str, system: str = "",
                      temperature: float = 0.0) -> dict[str, Any]: ...
    def available(self) -> bool: ...


class ExtractiveLLM:
    """Deterministic, model-free generator.

    `complete` returns the prompt's own evidence block, lightly reflowed; the
    answer builder detects this generator and composes the final text itself.
    """

    name = "extractive"
    generative = False

    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> str:
        return ""

    def complete_json(self, prompt: str, system: str = "",
                      temperature: float = 0.0) -> dict[str, Any]:
        return {}

    def available(self) -> bool:
        return True


class OllamaLLM:
    """Local generation through Ollama's HTTP API."""

    def __init__(self, host: str = "http://localhost:11434", model: str = "llama3.2:3b",
                 timeout: float = 120.0) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"ollama:{model}"
        self.generative = True

    def available(self) -> bool:
        """True when the server answers and the model is pulled."""
        try:
            response = httpx.get(f"{self.host}/api/tags", timeout=5.0)
            response.raise_for_status()
        except Exception as error:  # noqa: BLE001 - availability probe
            log.warning("Ollama not reachable at %s (%s)", self.host, error)
            return False
        names = [m.get("name", "") for m in response.json().get("models", [])]
        base = self.model.split(":")[0]
        if not any(name == self.model or name.startswith(base) for name in names):
            log.warning("Ollama is running but %r is not pulled. Run: ollama pull %s",
                        self.model, self.model)
            return False
        return True

    def _generate(self, prompt: str, system: str, temperature: float,
                  json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"
        response = httpx.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> str:
        return self._generate(prompt, system, temperature, json_mode=False)

    def complete_json(self, prompt: str, system: str = "",
                      temperature: float = 0.0) -> dict[str, Any]:
        raw = self._generate(prompt, system, temperature, json_mode=True)
        return _loads_lenient(raw)


def _loads_lenient(raw: str) -> dict[str, Any]:
    """Parse JSON from a model that may have wrapped it in prose or fences."""
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {"items": value}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            log.warning("model returned text that is not valid JSON")
    return {}


def build_llm(settings: Any) -> LLM:
    """Pick an implementation from settings, falling back when Ollama is absent."""
    if settings.llm == "ollama":
        llm = OllamaLLM(settings.ollama_host, settings.ollama_model, settings.ollama_timeout_s)
        if llm.available():
            return llm
        log.warning("falling back to the extractive generator")
    return ExtractiveLLM()
