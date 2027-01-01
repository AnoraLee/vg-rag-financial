"""Ask the configured model one slot question and report how the server really ran it.

The run scripts only show the model's final text. This check shows what lies behind it:

  1. Is the model reasoning before it answers, although the config turns thinking off?
  2. How many tokens does one call produce, and how long does it take?
  3. Which context length is the model loaded with (Ollama only)? Ollama's
     OpenAI-compatible endpoint has no field for it, so the `num_ctx` in the config only
     takes effect when the server itself is started with that context length.

The request is built the same way as `OpenAICompatibleLLMClient.generate` builds it.

Usage:
    uv run python scripts/09_check_llm.py --llm-config configs/llm_ollama.yaml

A call that gets no reply is printed as "the call failed" and the script still ends with
status 0, so a notebook cell goes on. With `--strict` it ends with status 1 instead: use that
where a later step must not start without a working model.
"""

from __future__ import annotations

import argparse
import json
import textwrap
import time
import urllib.error
import urllib.request
from typing import Any

from vg_rag.agent.slots import DECOMPOSE_SYSTEM, build_decompose_prompt
from vg_rag.config import LLMConfig, load_config

QUESTION = (
    "What is the FY2019 fixed asset turnover ratio for Activision Blizzard? Fixed asset "
    "turnover ratio is defined as: FY2019 revenue / (average PP&E between FY2018 and FY2019)."
)
TICKERS = ["3M", "Activision Blizzard", "Adobe"]
WIDTH = 64


def show(label: str, text: str) -> None:
    print(
        textwrap.fill(
            " ".join(str(text).split()) or "(empty)",
            width=WIDTH,
            initial_indent=label,
            subsequent_indent=" " * len(label),
        )
    )


def request_body(config: LLMConfig, json_mode: bool) -> dict[str, Any]:
    """The body `OpenAICompatibleLLMClient.generate` sends for one JSON call."""
    body: dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            {"role": "user", "content": build_decompose_prompt(QUESTION, TICKERS)},
        ],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.disable_thinking:
        body["reasoning_effort"] = "none"
        if config.provider == "ollama":
            body["think"] = False
    if config.provider == "ollama":
        options = {
            key: value
            for key, value in (
                ("num_ctx", config.num_ctx),
                ("repeat_penalty", config.repeat_penalty),
            )
            if value is not None
        }
        if options:
            body["options"] = options
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    return body


def post(url: str, body: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def one_call(config: LLMConfig, json_mode: bool) -> bool:
    """Make one call and print what came back. False when the call got no reply."""
    label = "JSON mode" if json_mode else "plain text"
    started = time.perf_counter()
    try:
        reply = post(
            config.base_url.rstrip("/") + "/chat/completions",
            request_body(config, json_mode),
            config.api_key or "unused",
            config.timeout_seconds,
        )
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        print(f"\n--- {label}: the call failed: {error}")
        return False
    seconds = time.perf_counter() - started
    message = (reply.get("choices") or [{}])[0].get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    usage = reply.get("usage") or {}

    print(f"\n--- {label}: {seconds:.1f} s")
    print(
        f"prompt tokens {usage.get('prompt_tokens', '?')} | "
        f"output tokens {usage.get('completion_tokens', '?')} | "
        f"answer {len(content)} chars | reasoning field {len(reasoning)} chars | "
        f"<think> in answer: {'yes' if '<think>' in content else 'no'}"
    )
    if reasoning:
        show("reasoning: ", reasoning[:300])
    show("answer:    ", content[:700])
    return True


def loaded_context(config: LLMConfig) -> None:
    """Ollama only: the context length the model is loaded with, next to the configured one."""
    base = config.base_url.rstrip("/")
    base = base[: -len("/v1")] if base.endswith("/v1") else base
    try:
        with urllib.request.urlopen(base + "/api/ps", timeout=10) as response:
            models = json.loads(response.read().decode("utf-8")).get("models") or []
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        print(f"\nCould not read the loaded models: {error}")
        return
    print()
    for model in models:
        loaded = model.get("context_length")
        print(f"loaded: {model.get('name')} | context length {loaded or 'not reported'}")
        if loaded and config.num_ctx and int(loaded) != int(config.num_ctx):
            print(
                f"WARNING: the config asks for num_ctx={config.num_ctx}, the model runs with "
                f"{loaded}. Start the server with OLLAMA_CONTEXT_LENGTH={config.num_ctx}."
            )
    if not models:
        print("No model is loaded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check how the configured LLM really runs.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--llm-config", default="configs/llm_ollama.yaml")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="End with status 1 when a call gets no reply (default: report it and end with 0).",
    )
    args = parser.parse_args()

    config = load_config(base_config_path=args.base_config, llm_config_path=args.llm_config).llm
    print(
        f"[09] {config.provider} | {config.model} | temperature {config.temperature} | "
        f"max_tokens {config.max_tokens} | thinking off: {config.disable_thinking} | "
        f"num_ctx {config.num_ctx} | repeat_penalty {config.repeat_penalty}"
    )
    replied = [one_call(config, json_mode=True), one_call(config, json_mode=False)]
    if config.provider == "ollama":
        loaded_context(config)
    if args.strict and not all(replied):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
