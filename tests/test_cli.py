"""Offline unit tests for `pyproject.toml` CLI configuration and command construction."""

from __future__ import annotations

import tomllib

import pytest

from vg_rag.cli import (
    build_preset_command,
    find_repo_root,
    load_cli_settings,
    main,
    resolve_eval_file,
    resolve_llm_config,
)


def test_pyproject_defines_vg_rag_entrypoint_and_valid_scripts() -> None:
    root = find_repo_root()
    with (root / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)

    assert pyproject["project"]["scripts"]["vg-rag"] == "vg_rag.cli:main"

    settings = load_cli_settings(root)
    presets = settings["presets"]
    assert set(settings["default_suite"]).issubset(presets.keys())

    for name, spec in presets.items():
        script_file = root / "scripts" / spec["script"]
        assert script_file.is_file(), f"Preset '{name}' points to missing script {script_file}"

    for alias, cfg_rel in settings["llm_configs"].items():
        assert (root / cfg_rel).is_file(), f"LLM alias '{alias}' points to missing file {cfg_rel}"


def test_resolve_llm_and_eval_file() -> None:
    settings = load_cli_settings()
    assert resolve_llm_config("ollama", settings) == "configs/llm_ollama.yaml"
    assert resolve_llm_config("gemini", settings) == "configs/llm_gemini.yaml"
    assert resolve_llm_config("configs/custom.yaml", settings) == "configs/custom.yaml"
    assert resolve_eval_file("financebench", "dev") == "data/eval/financebench_dev.jsonl"
    assert resolve_eval_file("financebench", "test", "x.jsonl") == "x.jsonl"


def test_build_preset_command_includes_preset_and_cli_flags() -> None:
    root = find_repo_root()
    settings = load_cli_settings(root)
    cmd = build_preset_command(
        "vg_rag",
        settings=settings,
        repo_root=root,
        dataset="financebench",
        eval_file="data/eval/financebench_dev.jsonl",
        llm_config="configs/llm_ollama.yaml",
        run_name="dev_vg_rag",
        limit=5,
        extra_args=["--no-feedback"],
    )
    assert cmd[1].endswith("08_run_agent.py")
    assert "--mode" in cmd and "vg_rag" in cmd
    assert "--numeric-only" in cmd
    assert cmd[-3:] == ["--limit", "5", "--no-feedback"]


def test_unknown_preset_raises_key_error() -> None:
    root = find_repo_root()
    settings = load_cli_settings(root)
    with pytest.raises(KeyError):
        build_preset_command(
            "non_existent",
            settings=settings,
            repo_root=root,
            dataset="financebench",
            eval_file="data/eval/financebench_dev.jsonl",
            llm_config="configs/llm_ollama.yaml",
            run_name="dev_bad",
        )


def test_cli_run_list_prints_presets(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["run", "--list"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "vg_rag" in captured
    assert "react" in captured
