"""Unified CLI entry point (`vg-rag`) driven by `[tool.vg_rag]` in `pyproject.toml`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

from vg_rag.eval.naming import (
    build_comparison_report_name,
    build_run_name,
    infer_split_from_eval_path,
    sanitize_slug,
)


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing `pyproject.toml` and `scripts/`."""
    candidates = [start or Path.cwd(), Path(__file__).resolve().parents[2]]
    for base in candidates:
        for directory in (base, *base.parents):
            if (directory / "pyproject.toml").is_file() and (directory / "scripts").is_dir():
                return directory
    raise FileNotFoundError("Could not locate pyproject.toml and scripts/ directory.")


def load_cli_settings(repo_root: Path | None = None) -> dict[str, Any]:
    """Read `[tool.vg_rag]` settings and method presets from `pyproject.toml`."""
    root = repo_root or find_repo_root()
    with (root / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)
    return dict(data.get("tool", {}).get("vg_rag", {}))


def resolve_llm_config(llm: str, settings: dict[str, Any]) -> str:
    """Map a short alias (`ollama`) or explicit YAML path to a config path."""
    aliases: dict[str, str] = settings.get("llm_configs", {})
    return aliases.get(llm, llm)


def resolve_eval_file(dataset: str, split: str, eval_file: str | None = None) -> str:
    """Resolve explicit `--eval-file` or `<dataset>_<split>.jsonl` under `data/eval/`."""
    if eval_file:
        return eval_file
    return f"data/eval/{dataset}_{split}.jsonl"


def _resolve_model_name(llm_config: str, model_override: str | None, root: Path) -> str:
    """Resolve the model name without requiring network or Ollama access."""
    if model_override and model_override.strip():
        return model_override.strip()
    cfg_path = Path(llm_config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    env_model = os.environ.get("LLM_MODEL", "").strip()
    if env_model and cfg_path.name == "llm_ollama.yaml":
        return env_model
    if cfg_path.is_file():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("model"), str) and data["model"].strip():
            return data["model"].strip()
    return cfg_path.stem


def build_preset_command(
    preset_name: str,
    *,
    settings: dict[str, Any],
    repo_root: Path,
    dataset: str,
    eval_file: str,
    llm_config: str,
    run_name: str,
    limit: int | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct the Python subprocess command for one named preset in `[tool.vg_rag.presets]`."""
    presets: dict[str, dict[str, Any]] = settings.get("presets", {})
    if preset_name not in presets:
        known = ", ".join(sorted(presets))
        raise KeyError(f"Unknown preset '{preset_name}'. Available presets: {known}")

    spec = presets[preset_name]
    script_path = repo_root / "scripts" / spec["script"]
    cmd = [
        sys.executable,
        str(script_path),
        *spec.get("args", []),
        "--dataset",
        dataset,
        "--eval-file",
        eval_file,
        "--llm-config",
        llm_config,
        "--run-name",
        run_name,
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _exec(cmd: list[str], cwd: Path, model_override: str | None = None) -> int:
    env = None
    if model_override:
        env = {**os.environ, "LLM_MODEL": model_override}
        print(f"$ LLM_MODEL={model_override} {' '.join(cmd)}", flush=True)
    else:
        print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=False).returncode


def _cmd_prepare(args: argparse.Namespace, settings: dict[str, Any], root: Path) -> int:
    dataset = args.dataset or settings.get("default_dataset", "financebench")
    if not args.skip_crawl:
        crawl_cmd = [
            sys.executable,
            str(root / "scripts" / "00_crawl_raw_data.py"),
            "--dataset",
            dataset,
            "--max-tables",
            str(args.max_tables),
            "--max-files",
            str(args.max_files),
        ]
        if args.tickers:
            crawl_cmd.extend(["--tickers", *args.tickers])
        if args.years:
            crawl_cmd.extend(["--years", *(str(y) for y in args.years)])
        if args.force:
            crawl_cmd.append("--force")
        rc = _exec(crawl_cmd, root)
        if rc != 0:
            return rc

    clean_cmd = [
        sys.executable,
        str(root / "scripts" / "01_clean_and_prepare_data.py"),
        "--dataset",
        dataset,
    ]
    if args.limit is not None:
        clean_cmd.extend(["--limit", str(args.limit)])
    return _exec(clean_cmd, root)


def _cmd_index(args: argparse.Namespace, settings: dict[str, Any], root: Path) -> int:
    dataset = args.dataset or settings.get("default_dataset", "financebench")
    cmd = [
        sys.executable,
        str(root / "scripts" / "02_build_index.py"),
        "--dataset",
        dataset,
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    if args.chunks_file:
        cmd.extend(["--chunks-file", args.chunks_file])
    if args.collection:
        cmd.extend(["--collection", args.collection])
    if not args.append:
        cmd.append("--recreate")
    return _exec(cmd, root)


def _cmd_check_llm(args: argparse.Namespace, settings: dict[str, Any], root: Path) -> int:
    llm_key = args.llm or settings.get("default_llm", "ollama")
    llm_cfg = resolve_llm_config(llm_key, settings)
    cmd = [
        sys.executable,
        str(root / "scripts" / "09_check_llm.py"),
        "--llm-config",
        llm_cfg,
    ]
    return _exec(cmd, root, model_override=args.model)


def _cmd_run(args: argparse.Namespace, settings: dict[str, Any], root: Path) -> int:
    if args.list:
        presets = settings.get("presets", {})
        suite = set(settings.get("default_suite", []))
        for name, spec in presets.items():
            mark = "*" if name in suite else " "
            joined = " ".join(spec.get("args", []))
            print(f"{mark} {name:<28} -> scripts/{spec['script']} {joined}".rstrip())
        return 0

    dataset = args.dataset or settings.get("default_dataset", "financebench")
    split = args.split or settings.get("default_split", "dev")
    llm_key = args.llm or settings.get("default_llm", "ollama")
    llm_cfg = resolve_llm_config(llm_key, settings)
    eval_file = resolve_eval_file(dataset, split, args.eval_file)
    inferred_split = infer_split_from_eval_path(eval_file, dataset)
    model_name = _resolve_model_name(llm_cfg, args.model, root)

    targets = list(settings.get("default_suite", [])) if args.all else list(args.presets)
    if not targets:
        targets = ["vg_rag"]

    if args.run_name and len(targets) > 1:
        print("Error: --run-name can only be used when running a single preset.", file=sys.stderr)
        return 2

    extra = list(args.extra or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    exit_code = 0
    finished_runs: list[str] = []
    for preset in targets:
        if args.run_name:
            run_name = args.run_name
        elif args.prefix:
            run_name = f"{args.prefix}_{preset}"
        else:
            run_name = build_run_name(
                dataset=dataset,
                split=inferred_split,
                method=preset,
                model=model_name,
                tag=args.tag,
            )
        cmd = build_preset_command(
            preset,
            settings=settings,
            repo_root=root,
            dataset=dataset,
            eval_file=eval_file,
            llm_config=llm_cfg,
            run_name=run_name,
            limit=args.limit,
            extra_args=extra,
        )
        rc = _exec(cmd, root, model_override=args.model)
        if rc == 0:
            run_file = root / "outputs" / "runs" / f"{run_name}.jsonl"
            if run_file.is_file():
                finished_runs.append(str(run_file.relative_to(root)))
        else:
            exit_code = rc
            if not args.keep_going:
                return rc

    if len(finished_runs) > 1:
        if args.prefix:
            report_name = f"comparison__{sanitize_slug(args.prefix, allow_underscore=True)}.md"
            strip_args = ["--strip-prefix", f"{args.prefix}_"]
        else:
            report_name = build_comparison_report_name(
                dataset=dataset,
                split=inferred_split,
                model=model_name,
                tag=args.tag,
            )
            strip_args = []
        cmp_output = str(Path("outputs") / "reports" / report_name)
        cmp_cmd = [
            sys.executable,
            str(root / "scripts" / "10_compare_runs.py"),
            "--dataset",
            dataset,
            "--eval-file",
            eval_file,
            *strip_args,
            "--output",
            cmp_output,
            "--runs",
            *finished_runs,
        ]
        _exec(cmp_cmd, root)
    return exit_code


def _cmd_compare(args: argparse.Namespace, settings: dict[str, Any], root: Path) -> int:
    dataset = args.dataset or settings.get("default_dataset", "financebench")
    split = args.split or settings.get("default_split", "dev")
    eval_file = resolve_eval_file(dataset, split, args.eval_file)
    inferred_split = infer_split_from_eval_path(eval_file, dataset)
    ds_slug = sanitize_slug(dataset, allow_underscore=True)
    sp_slug = sanitize_slug(inferred_split, allow_underscore=True)

    runs = list(args.runs or [])
    if not runs:
        runs_dir = root / "outputs" / "runs"
        matched: list[Path] = []
        if args.prefix:
            matched = sorted(runs_dir.glob(f"{args.prefix}_*.jsonl"))
        else:
            llm_cfg = resolve_llm_config(settings.get("default_llm", "ollama"), settings)
            model_name = _resolve_model_name(llm_cfg, args.model, root)
            model_slug = sanitize_slug(model_name, allow_underscore=False)
            if args.tag:
                tag_slug = sanitize_slug(args.tag, allow_underscore=False)
                matched = sorted(runs_dir.glob(f"{ds_slug}__{sp_slug}__*__{model_slug}__{tag_slug}.jsonl"))
            else:
                matched = sorted(runs_dir.glob(f"{ds_slug}__{sp_slug}__*__{model_slug}*.jsonl"))
            if not matched and not args.model and not args.tag:
                matched = sorted(runs_dir.glob(f"{ds_slug}__{sp_slug}__*.jsonl"))
            if not matched and not args.model and not args.tag:
                matched = sorted(runs_dir.glob(f"{split}_*.jsonl"))
            if not matched and not args.model and not args.tag:
                matched = sorted(runs_dir.glob(f"*_{split}*.jsonl"))
        runs = [str(p.relative_to(root)) for p in matched]

    if not runs:
        label = args.prefix or f"{ds_slug}__{sp_slug}"
        print(f"No saved run JSONL files found for '{label}'.", file=sys.stderr)
        return 1

    script_name = "05_evaluate.py" if args.legacy else "10_compare_runs.py"
    cmd = [
        sys.executable,
        str(root / "scripts" / script_name),
        "--dataset",
        dataset,
        "--eval-file",
        eval_file,
        "--runs",
        *runs,
    ]
    if not args.legacy and args.prefix:
        cmd.extend(["--strip-prefix", f"{args.prefix}_"])
    if not args.legacy and args.compact:
        cmd.append("--compact")
    if args.output:
        cmd.extend(["--output", args.output])
    return _exec(cmd, root)


def _cmd_trace(args: argparse.Namespace, settings: dict[str, Any], root: Path) -> int:
    dataset = args.dataset or settings.get("default_dataset", "financebench")
    split = args.split or settings.get("default_split", "dev")
    eval_file = resolve_eval_file(dataset, split, args.eval_file)
    inferred_split = infer_split_from_eval_path(eval_file, dataset)
    llm_cfg = resolve_llm_config(settings.get("default_llm", "ollama"), settings)
    model_name = _resolve_model_name(llm_cfg, args.model, root)

    candidate = Path(args.run)
    if not candidate.is_file():
        canonical = build_run_name(
            dataset=dataset,
            split=inferred_split,
            method=args.run,
            model=model_name,
        )
        for probe in (
            root / "outputs" / "runs" / f"{args.run}.jsonl",
            root / "outputs" / "runs" / f"{canonical}.jsonl",
            root / "outputs" / "runs" / f"{split}_{args.run}.jsonl",
        ):
            if probe.is_file():
                candidate = probe.relative_to(root)
                break

    cmd = [
        sys.executable,
        str(root / "scripts" / "11_show_traces.py"),
        "--eval-file",
        eval_file,
        "--run",
        str(candidate),
    ]
    if args.only:
        cmd.extend(["--only", args.only])
    if args.question:
        cmd.extend(["--question", args.question])
    if args.raw:
        cmd.extend(["--raw", str(args.raw)])
    return _exec(cmd, root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vg-rag",
        description="Unified CLI for vg-rag-financial (configured via pyproject.toml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", aliases=["data"], help="Crawl and prepare datasets.")
    p_prep.add_argument("--dataset", choices=["financebench", "vietfintab", "ocr_annual_financials", "all"])
    p_prep.add_argument("--tickers", nargs="*")
    p_prep.add_argument("--years", nargs="*", type=int)
    p_prep.add_argument("--max-tables", type=int, default=200)
    p_prep.add_argument("--max-files", type=int, default=30)
    p_prep.add_argument("--limit", type=int, default=None)
    p_prep.add_argument("--skip-crawl", action="store_true", help="Only run clean & split on existing raw data.")
    p_prep.add_argument("--force", action="store_true")

    p_idx = sub.add_parser("index", help="Build Qdrant Local hybrid index.")
    p_idx.add_argument("--dataset", default=None)
    p_idx.add_argument("--device", default=None, help="cpu or cuda.")
    p_idx.add_argument("--chunks-file", default=None)
    p_idx.add_argument("--collection", default=None)
    p_idx.add_argument("--append", action="store_true", help="Do not drop existing collection.")

    p_chk = sub.add_parser("check-llm", help="Verify LLM endpoint, JSON mode, and loaded context length.")
    p_chk.add_argument("--llm", default=None, help="Alias in pyproject.toml (ollama) or YAML path.")
    p_chk.add_argument("--model", default=None, help="Override open-source Ollama model tag (e.g. qwen3:14b, gemma3:4b).")

    p_run = sub.add_parser("run", help="Run one or more benchmark presets from pyproject.toml.")
    p_run.add_argument("presets", nargs="*", help="Preset names (default: vg_rag). Use --list to inspect.")
    p_run.add_argument("--all", action="store_true", help="Run the full default_suite in pyproject.toml.")
    p_run.add_argument("--list", action="store_true", help="List available presets in pyproject.toml.")
    p_run.add_argument("--dataset", default=None)
    p_run.add_argument("--split", default=None, help="Split name (e.g. dev, test, numeric, numeric_50).")
    p_run.add_argument("--eval-file", default=None)
    p_run.add_argument("--llm", default=None, help="Alias (ollama) or YAML path.")
    p_run.add_argument("--model", default=None, help="Override open-source Ollama model tag (e.g. qwen3:14b, gemma3:4b, llama3.2:3b).")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--tag", default=None, help="Optional variant tag appended to canonical run name.")
    p_run.add_argument("--prefix", default=None, help="Legacy run name prefix override (<prefix>_<preset>).")
    p_run.add_argument("--run-name", default=None, help="Explicit run name (single preset only).")
    p_run.add_argument("--keep-going", action="store_true", help="Continue remaining presets if one fails.")
    p_run.set_defaults(extra=[])

    p_cmp = sub.add_parser("compare", help="Compare saved runs (Cov/Acc/SelAcc or --legacy R1-R5 table).")
    p_cmp.add_argument("--runs", nargs="*", help="Explicit JSONL paths (auto-detected by dataset/split/model if omitted).")
    p_cmp.add_argument("--dataset", default=None)
    p_cmp.add_argument("--split", default=None, help="Split name (e.g. dev, test, numeric, numeric_50).")
    p_cmp.add_argument("--model", default=None, help="Filter auto-detected canonical runs by model tag.")
    p_cmp.add_argument("--tag", default=None, help="Filter auto-detected canonical runs by variant tag.")
    p_cmp.add_argument("--prefix", default=None, help="Legacy prefix filter (<prefix>_*.jsonl).")
    p_cmp.add_argument("--eval-file", default=None)
    p_cmp.add_argument("--compact", action="store_true")
    p_cmp.add_argument("--legacy", action="store_true", help="Use 05_evaluate.py (Num Acc / Evid Recall / Pass Rate).")
    p_cmp.add_argument("--output", default=None)

    p_tr = sub.add_parser("trace", help="Inspect per-question or per-step traces of a saved run.")
    p_tr.add_argument("run", help="Preset name (e.g. vg_rag), canonical run name, or JSONL path.")
    p_tr.add_argument("--dataset", default=None)
    p_tr.add_argument("--split", default=None, help="Split name (e.g. dev, test, numeric, numeric_50).")
    p_tr.add_argument("--model", default=None, help="Model tag when resolving a preset name.")
    p_tr.add_argument("--eval-file", default=None)
    p_tr.add_argument("--only", default="", help="Filter outcomes, e.g. W,R.")
    p_tr.add_argument("--question", default=None, help="Show full step trace for one sample_id.")
    p_tr.add_argument("--raw", type=int, default=0, help="Print N chars of raw model output with --question.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"] and "--" in argv:
        boundary = argv.index("--")
        args = parser.parse_args(argv[:boundary])
        args.extra = argv[boundary + 1 :]
    else:
        args = parser.parse_args(argv)
    root = find_repo_root()
    settings = load_cli_settings(root)

    dispatch = {
        "prepare": _cmd_prepare,
        "data": _cmd_prepare,
        "index": _cmd_index,
        "check-llm": _cmd_check_llm,
        "run": _cmd_run,
        "compare": _cmd_compare,
        "trace": _cmd_trace,
    }
    return dispatch[args.command](args, settings, root)


if __name__ == "__main__":
    raise SystemExit(main())
