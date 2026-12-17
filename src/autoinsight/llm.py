"""LLM access: Groq with Gemini failover, and a no-LLM mode.

Agents only use `LLMClient.ask_json`. It returns a dict or None; None means "no usable
answer" and every agent then falls back to its deterministic rule.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import autoinsight.config  # noqa: F401  (loads .env before keys are read)

logger = logging.getLogger("autoinsight.llm")

BACKENDS = ("auto", "groq", "gemini", "none")
MAX_PROMPT_CHARS = 24_000  # roughly 6k tokens


def _groq() -> tuple[str, Any] | None:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    from langchain_groq import ChatGroq

    model = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
    return f"groq/{model}", ChatGroq(model=model, api_key=key, temperature=0, max_tokens=4096, timeout=60)


def _gemini() -> tuple[str, Any] | None:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = os.getenv("GEMINI_MODEL") or "gemini-3.6-flash"
    return f"gemini/{model}", ChatGoogleGenerativeAI(
        model=model, google_api_key=key, temperature=0, max_output_tokens=4096, timeout=60
    )


def _text(content: Any) -> str:
    """Some providers return a list of content parts instead of a string."""
    if isinstance(content, str):
        return content
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in content)


def parse_json(text: str) -> dict[str, Any]:
    """Extract the JSON object from a reply that may be fenced or wrapped in prose."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in the reply")
    return json.loads(match.group(0))


class LLMClient:
    """Ordered list of chat models; each call uses the first one that answers."""

    def __init__(self, models: list[tuple[str, Any]]) -> None:
        self.models = models

    @property
    def available(self) -> bool:
        return bool(self.models)

    @property
    def name(self) -> str:
        return " -> ".join(n for n, _ in self.models) or "none (deterministic rules)"

    def ask_json(self, purpose: str, system: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.models:
            return None
        body = json.dumps(payload, default=str, separators=(",", ":"))
        if len(body) > MAX_PROMPT_CHARS:
            logger.warning("%s: prompt cut from %d to %d chars", purpose, len(body), MAX_PROMPT_CHARS)
            body = body[:MAX_PROMPT_CHARS]
        for name, model in self.models:
            try:
                reply = model.invoke([("system", system), ("human", body)])
                answer = parse_json(_text(reply.content))
                logger.info("%s: answered by %s (%d chars sent)", purpose, name, len(body))
                return answer
            except Exception as exc:
                logger.warning("%s: %s failed: %s", purpose, name, str(exc)[:200])
        logger.warning("%s: no usable LLM answer, using deterministic rules", purpose)
        return None


def get_llm(backend: str = "auto") -> LLMClient:
    """Build a client. "auto" runs without an LLM when no key is set; a named backend must work."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown LLM backend '{backend}'. Choose from {', '.join(BACKENDS)}.")
    factories = {"auto": (_groq, _gemini), "groq": (_groq,), "gemini": (_gemini,), "none": ()}[backend]
    models = [m for m in (factory() for factory in factories) if m]
    if not models and backend in ("groq", "gemini"):
        raise RuntimeError(f"LLM backend '{backend}' needs {backend.upper()}_API_KEY. Set it in .env.")
    if not models and backend == "auto":
        logger.warning("No GROQ_API_KEY or GEMINI_API_KEY set: running on deterministic rules only.")
    client = LLMClient(models)
    logger.info("LLM: %s", client.name)
    return client
