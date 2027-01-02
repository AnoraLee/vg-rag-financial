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
    assert resolve_llm_config("configs/custom.yaml", settings) == "configs/custom.yaml"
    assert resolve_eval_file("financebench", "numeric") == "data/eval/financebench_numeric.jsonl"
    assert resolve_eval_file("financebench", "eval", "x.jsonl") == "x.jsonl"


def test_build_preset_command_includes_preset_and_cli_flags() -> None:
    root = find_repo_root()
    settings = load_cli_settings(root)
    cmd = build_preset_command(
        "vg_rag",
        settings=settings,
        repo_root=root,
        dataset="financebench",
        eval_file="data/eval/financebench_numeric.jsonl",
        llm_config="configs/llm_ollama.yaml",
        run_name="numeric_vg_rag",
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
            eval_file="data/eval/financebench_numeric.jsonl",
            llm_config="configs/llm_ollama.yaml",
            run_name="numeric_bad",
        )


def test_cli_run_list_prints_presets(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["run", "--list"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "vg_rag" in captured
    assert "react" in captured


def test_run_forwards_only_flags_after_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []
    monkeypatch.setattr("vg_rag.cli._exec", lambda cmd, *a, **kw: commands.append(cmd) or 0)
    assert main(["run", "react", "--run-name", "pilot", "--limit", "1",
                 "--", "--base-config", "lofin.yaml"]) == 0
    cmd, = commands
    assert cmd[cmd.index("--run-name") + 1] == "pilot"
    assert cmd[-4:] == ["--limit", "1", "--base-config", "lofin.yaml"]


def test_dataset_index_defaults_and_explicit_override(tmp_path, monkeypatch):
    from vg_rag.config import load_config

    monkeypatch.delenv("EMBEDDER_DEVICE", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    names = {load_config(dataset=d).retrieval.collection_name
             for d in ("financebench", "lofin", "vietfintab", "ocr_annual_financials")}
    assert len(names) == 4
    path = tmp_path / "base.yaml"
    path.write_text("embedder: {device: cuda}\nretrieval: {collection_name: mine}")
    cfg = load_config(base_config_path=path, dataset="lofin", env_file=None)
    assert cfg.embedder.device == "cuda" and cfg.retrieval.collection_name == "mine"


def test_cli_run_uses_canonical_production_names(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr("vg_rag.cli._exec", lambda cmd, *a, **kw: commands.append(cmd) or 0)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    assert main(["run", "baseline", "--split", "numeric", "--model", "qwen3:14b", "--tag", "smoke"]) == 0
    (cmd,) = commands
    assert cmd[cmd.index("--run-name") + 1] == "financebench__numeric__baseline__qwen3-14b__smoke"
    assert cmd[cmd.index("--eval-file") + 1] == "data/eval/financebench_numeric.jsonl"

    commands.clear()
    assert main(["run", "baseline", "--prefix", "custom"]) == 0
    (cmd_prefix,) = commands
    assert cmd_prefix[cmd_prefix.index("--run-name") + 1] == "custom_baseline"


def test_cli_compare_and_trace_resolve_canonical_runs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_dir = tmp_path / "outputs" / "runs"
    runs_dir.mkdir(parents=True)
    run_file = runs_dir / "financebench__numeric__baseline__qwen3-14b.jsonl"
    run_file.write_text("", encoding="utf-8")
    variant = run_file.with_stem(run_file.stem + "__loose")
    variant.touch()
    other_model = runs_dir / "financebench__numeric__baseline__qwen3-4b.jsonl"
    other_model.touch()

    captured: list[list[str]] = []
    monkeypatch.setattr("vg_rag.cli.find_repo_root", lambda start=None: tmp_path)
    monkeypatch.setattr(
        "vg_rag.cli.load_cli_settings",
        lambda repo_root=None: {
            "default_dataset": "financebench",
            "default_split": "numeric",
            "default_llm": "ollama",
            "llm_configs": {"ollama": "configs/llm_ollama.yaml"},
        },
    )
    monkeypatch.setattr("vg_rag.cli._resolve_model_name", lambda *a, **kw: "qwen3:14b")
    monkeypatch.setattr("vg_rag.cli._exec", lambda cmd, *a, **kw: captured.append(cmd) or 0)

    assert main(["compare", "--split", "numeric"]) == 0
    cmp_cmd = captured[-1]
    assert str(run_file.relative_to(tmp_path)) in cmp_cmd
    assert str(variant.relative_to(tmp_path)) not in cmp_cmd
    assert str(other_model.relative_to(tmp_path)) not in cmp_cmd

    assert main(["trace", "baseline", "--split", "numeric", "--only", "W"]) == 0
    tr_cmd = captured[-1]
    assert tr_cmd[tr_cmd.index("--run") + 1] == str(run_file.relative_to(tmp_path))
    run_file.unlink()
    assert main(["compare", "--split", "numeric"]) == 1

