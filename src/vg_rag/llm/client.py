"""OpenAI-compatible LLM client supporting local Ollama (qwen3:4b) and Gemini API."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

import openai
from openai import OpenAI

from vg_rag.config import LLMConfig

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class LLMClientProtocol(Protocol):
    """Minimal LLM interface used by RAG pipelines and unit tests."""

    def _call_with_backoff(
        self,
        kwargs: dict[str, Any],
        max_retries: int = 4,
        base_delay: float = 2.0,
    ) -> Any:
        for attempt in range(max_retries + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except (openai.RateLimitError, openai.APIConnectionError):
                if attempt >= max_retries:
                    return None
                time.sleep(base_delay * (2**attempt))
        return None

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


def _recover_truncated_json(text: str) -> dict[str, Any]:
    """Best-effort recovery of top-level fields from a truncated JSON response."""
    recovered: dict[str, Any] = {}
    m_ans = re.search(r'"answer_text"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if m_ans:
        recovered["answer_text"] = m_ans.group(1).replace('\\"', '"').replace("\\n", " ").strip()

    m_num = re.search(r'"numeric_answer"\s*:\s*(-?\d+(?:\.\d+)?|null)', text)
    if m_num and m_num.group(1) != "null":
        recovered["numeric_answer"] = float(m_num.group(1))

    for key in ("unit", "currency", "formula"):
        m_str = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)"', text)
        if m_str:
            recovered[key] = m_str.group(1)

    m_cited = re.search(r'"cited_chunk_ids"\s*:\s*\[([^\]]*)\]', text)
    if m_cited:
        recovered["cited_chunk_ids"] = re.findall(r'"([^"]+)"', m_cited.group(1))
    else:
        fact_cids = re.findall(r'"chunk_id"\s*:\s*"([^"]+)"', text)
        if fact_cids:
            recovered["cited_chunk_ids"] = list(dict.fromkeys(fact_cids))

    return recovered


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

    def _call_with_backoff(
        self,
        kwargs: dict[str, Any],
        max_retries: int = 4,
        base_delay: float = 2.0,
    ) -> Any:
        for attempt in range(max_retries + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except (openai.RateLimitError, openai.APIConnectionError):
                if attempt >= max_retries:
                    return None
                time.sleep(base_delay * (2**attempt))
        return None

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        eff_temp = self.config.temperature if temperature is None else temperature
        eff_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
        }
        extra_body: dict[str, Any] = {}
        if self.config.disable_thinking:
            kwargs["reasoning_effort"] = "none"
            if self.config.provider == "ollama":
                extra_body["think"] = False
        if self.config.provider == "ollama":
            ollama_options: dict[str, Any] = {}
            if self.config.num_ctx is not None:
                ollama_options["num_ctx"] = self.config.num_ctx
            if self.config.repeat_penalty is not None:
                ollama_options["repeat_penalty"] = self.config.repeat_penalty
            if ollama_options:
                extra_body["options"] = ollama_options
        if extra_body:
            kwargs["extra_body"] = extra_body
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._call_with_backoff(kwargs)
        except openai.BadRequestError:
            # Non-thinking Ollama models (e.g. gemma3, llama3.2, qwen2.5) may reject
            # `think: false` or `reasoning_effort`. Strip those first while keeping JSON mode.
            stripped_thinking = False
            if "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort", None)
                stripped_thinking = True
            if isinstance(kwargs.get("extra_body"), dict) and "think" in kwargs["extra_body"]:
                eb = dict(kwargs["extra_body"])
                eb.pop("think", None)
                if eb:
                    kwargs["extra_body"] = eb
                else:
                    kwargs.pop("extra_body", None)
                stripped_thinking = True

            if stripped_thinking:
                try:
                    response = self._call_with_backoff(kwargs)
                except openai.BadRequestError:
                    if not json_mode:
                        raise
                    kwargs.pop("response_format", None)
                    try:
                        response = self._call_with_backoff(kwargs)
                    except (openai.InternalServerError, openai.APITimeoutError):
                        return ""
                except (openai.InternalServerError, openai.APITimeoutError):
                    return ""
            else:
                if not json_mode:
                    raise
                kwargs.pop("response_format", None)
                try:
                    response = self._call_with_backoff(kwargs)
                except (openai.InternalServerError, openai.APITimeoutError):
                    return ""
        except (openai.InternalServerError, openai.APITimeoutError):
            # Retry once with higher temperature and shorter output budget to break repetition loops.
            retry_kwargs = dict(kwargs)
            retry_kwargs["temperature"] = max(0.25, eff_temp + 0.15)
            retry_kwargs["max_tokens"] = min(512, eff_max_tokens)
            try:
                response = self._call_with_backoff(retry_kwargs)
            except (openai.InternalServerError, openai.APITimeoutError):
                return ""

        if response is None:
            return ""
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
            json_mode=True,
        )
        parsed = extract_json_object(raw)
        if not parsed and raw:
            if raw.lstrip().startswith("{"):
                return _recover_truncated_json(raw)
            return {"answer_text": raw}
        return parsed
