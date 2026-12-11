"""LLM client interface, Ollama implementation, and a scripted fake for tests (5.3, 5.7)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Protocol, Sequence, Union


@dataclass
class LLMReply:
    text: str
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    def chat(self, messages: Sequence[dict]) -> LLMReply: ...


LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def assert_local_model(url: str, model: str) -> None:
    """The real path is local Ollama only (D-033): no remote host, no Ollama cloud model, no other provider."""
    from urllib.parse import urlparse
    from .integrity import IntegrityError
    u = urlparse(url)
    if u.scheme != "http" or u.hostname not in LOCAL_HOSTS:
        raise IntegrityError(f"LLM endpoint {url!r} is not a local Ollama server (allowed hosts: {LOCAL_HOSTS}).")
    tag = model.split(":", 1)[1] if ":" in model else ""
    if tag == "cloud" or tag.endswith("-cloud") or model.endswith("-cloud"):
        raise IntegrityError(f"Model {model!r} is an Ollama cloud model; only locally installed models are allowed.")


def ollama_environment(url: str, model: str, timeout: float = 5.0) -> dict:
    """Facts about the serving stack, read from the local Ollama API at collection time (for provenance)."""
    import platform, sys, requests
    assert_local_model(url, model)
    out = {"model": model, "ollama_url": url, "python": sys.version.split()[0], "os": platform.platform()}
    try:
        out["ollama_version"] = requests.get(url.rstrip("/") + "/api/version", timeout=timeout).json().get("version")
    except Exception:  # noqa: BLE001
        out["ollama_version"] = None
    try:
        tags = requests.get(url.rstrip("/") + "/api/tags", timeout=timeout).json().get("models", [])
        out["model_digest"] = next((m.get("digest") for m in tags if m.get("name") == model), None)
    except Exception:  # noqa: BLE001
        out["model_digest"] = None
    return out


class OllamaClient:
    """Ollama /api/chat, temperature 0, fixed seed, 120 s timeout (5.3). Needs a running server."""

    def __init__(self, model: str, url: str = "http://localhost:11434",
                 timeout_s: float = 120.0, seed: int = 42, temperature: float = 0.0):
        assert_local_model(url, model)
        self.model, self.url, self.timeout_s = model, url.rstrip("/"), timeout_s
        self.seed, self.temperature = seed, temperature

    def chat(self, messages: Sequence[dict]) -> LLMReply:
        import requests
        r = requests.post(
            f"{self.url}/api/chat", timeout=self.timeout_s,
            json={"model": self.model, "messages": list(messages), "stream": False,
                  "options": {"temperature": self.temperature, "seed": self.seed}})
        r.raise_for_status()
        j = r.json()
        return LLMReply(j["message"]["content"], int(j.get("prompt_eval_count", 0)),
                        int(j.get("eval_count", 0)))


class FakeLLM:
    """Scripted replies for tests. `script` is a list of strings or a callable(messages)->str."""

    def __init__(self, script: Union[List[str], Callable[[Sequence[dict]], str]]):
        self.script, self.calls = script, 0

    def chat(self, messages: Sequence[dict]) -> LLMReply:
        self.calls += 1
        text = self.script(messages) if callable(self.script) else self.script.pop(0)
        words = sum(len(m["content"].split()) for m in messages)
        return LLMReply(text, words, len(text.split()))


class MockLLM:
    """OFFLINE DRY-RUN ONLY. Not a language model: follows the prompt formats with fixed replies so the
    serving flow (routing, tools, trace, logging) can be exercised without Ollama. Its answers are
    placeholders and must never be presented as model output."""

    def chat(self, messages: Sequence[dict]) -> LLMReply:
        last = messages[-1]["content"]
        if "Break this question" in last:
            text = "1. Find the facts the question asks about\n2. Combine or compare the facts"
        elif "Is the answer supported" in last:
            text = "SUPPORTED"
        elif "Findings:" in last or "Observation:" in last or "Tool budget used" in last or "was rejected" in last:
            text = "Final Answer: (mock answer)"
        else:
            q = last.split("Question:")[-1].strip().splitlines()[0] if "Question:" in last else last[:80]
            text = f"Action: search[{q}]"
        words = sum(len(m["content"].split()) for m in messages)
        return LLMReply(text, words, len(text.split()))
