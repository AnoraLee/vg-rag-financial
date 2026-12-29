"""OpenAI-compatible LLM client supporting local Ollama (qwen3:4b) and Gemini API."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from openai import OpenAI

from vg_rag.config import LLMConfig

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class LLMClientProtocol(Protocol):
    """Minimal LLM interface used by RAG pipelines and unit tests."""

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str: ...

    def generate_json(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]: ...


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` blocks emitted by reasoning models such as Qwen3."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Defensively parse the first JSON object from an LLM response."""
    cleaned = strip_thinking_blocks(text)
    if not cleaned:
        return {}

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {}


class OpenAICompatibleLLMClient:
    """Client wrapping any OpenAI-compatible endpoint (Ollama, Gemini, OpenAI)."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        api_key = config.api_key or "unused"
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
        )

    def _prepare_user_prompt(self, user_prompt: str) -> str:
        if self.config.disable_thinking and self.config.model.lower().startswith("qwen3"):
            if not user_prompt.lstrip().startswith("/no_think"):
                return f"/no_think\n{user_prompt}"
        return user_prompt

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": self._prepare_user_prompt(user_prompt)})

        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.config.temperature if temperature is None else temperature,
            max_tokens=self.config.max_tokens if max_tokens is None else max_tokens,
        )
        content = response.choices[0].message.content or ""
        return strip_thinking_blocks(content)

    def generate_json(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        raw = self.generate(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed = extract_json_object(raw)
        if not parsed and raw:
            return {"answer_text": raw}
        return parsed
