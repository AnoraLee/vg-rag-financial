"""Offline tests for the exit status of the LLM check script.

The setup script must not report a machine as ready when the test call got no reply, and a
notebook cell that runs the check without `--strict` must keep going as before.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPLY = {
    "choices": [{"message": {"content": '{"slots": []}'}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
}
LLM = SimpleNamespace(
    provider="ollama",
    model="test-model",
    base_url="http://127.0.0.1:1/v1",
    api_key=None,
    temperature=0.0,
    max_tokens=64,
    timeout_seconds=1,
    disable_thinking=True,
    num_ctx=6144,
    repeat_penalty=None,
)


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_llm", ROOT / "scripts" / "09_check_llm.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_check(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any], *flags: str) -> None:
    """Run the script's main with one prepared outcome per call: a reply, or an error to raise."""
    module = load_script()
    pending = list(outcomes)

    def fake_post(url: str, body: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
        outcome = pending.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(module, "post", fake_post)
    monkeypatch.setattr(module, "load_config", lambda **_: SimpleNamespace(llm=LLM))
    monkeypatch.setattr(module, "loaded_context", lambda config: None)
    monkeypatch.setattr(sys, "argv", ["09_check_llm.py", *flags])
    module.main()
    assert not pending, "the check must make both calls"


def test_strict_ends_with_status_1_when_both_calls_fail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stop:
        run_check(monkeypatch, [TimeoutError("timed out"), TimeoutError("timed out")], "--strict")
    assert stop.value.code == 1
    assert capsys.readouterr().out.count("the call failed: timed out") == 2


@pytest.mark.parametrize(
    "outcomes",
    [[TimeoutError("timed out"), REPLY], [REPLY, TimeoutError("timed out")]],
    ids=["json-call-fails", "plain-call-fails"],
)
def test_strict_ends_with_status_1_when_one_call_fails(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]
) -> None:
    with pytest.raises(SystemExit) as stop:
        run_check(monkeypatch, outcomes, "--strict")
    assert stop.value.code == 1


def test_strict_ends_normally_when_both_calls_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    run_check(monkeypatch, [REPLY, REPLY], "--strict")


def test_without_strict_a_failed_call_is_reported_but_not_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_check(monkeypatch, [TimeoutError("timed out"), TimeoutError("timed out")])
    assert "the call failed" in capsys.readouterr().out


def test_setup_script_runs_the_check_in_strict_mode() -> None:
    script = (ROOT / "scripts" / "colab_setup.sh").read_text(encoding="utf-8")
    assert "09_check_llm.py" in script
    line = next(line for line in script.splitlines() if "09_check_llm.py" in line and "$PY" in line)
    assert "--strict" in line
