"""Colab setup, preflight checks, and evaluation helpers for VG-RAG notebooks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml

from vg_rag.cli import build_preset_command, find_repo_root, load_cli_settings
from vg_rag.naming import build_run_name, infer_split_from_eval_path

SPLITS = {
    "financebench": ("numeric",),
    "lofin": ("numeric_50",),
    "finqa": ("test_100",),
    "tatqa": ("test_100",),
}


def run(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def require_gpu() -> str:
    """Verify an NVIDIA GPU is attached and return the `nvidia-smi -L` output."""
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Không tìm thấy nvidia-smi. Chọn GPU trong Runtime → Change runtime type.")
    proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    output = (proc.stdout or "").strip()
    if proc.returncode != 0 or not output:
        detail = (proc.stderr or output or "không có thiết bị GPU").strip()
        raise RuntimeError(
            f"Không phát hiện GPU ({detail}). Chọn GPU trong Runtime → Change runtime type."
        )
    return output


def _probe_script_args(py: str | Path, script: Path, args: list[str], *, cwd: Path) -> tuple[bool, str]:
    """Import a runner script and run its `parse_args()` offline without side effects."""
    probe = (
        "import importlib.util, sys; "
        "path = sys.argv[1]; "
        "sys.argv = [path, *sys.argv[2:]]; "
        "spec = importlib.util.spec_from_file_location('_vg_rag_cli_probe', path); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "mod.parse_args()"
    )
    src_dir = str(cwd / "src")
    existing_py_path = os.environ.get("PYTHONPATH", "")
    py_path = f"{src_dir}{os.pathsep}{existing_py_path}" if existing_py_path else src_dir
    proc = subprocess.run(
        [str(py), "-c", probe, str(script), *args],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": py_path},
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return True, ""
    return False, (proc.stderr or proc.stdout).strip()


def verify_methods(
    methods,
    *,
    repo_root: str | Path | None = None,
    py: str | Path = sys.executable,
    llm_config: str = "configs/llm_ollama.yaml",
) -> dict[str, str]:
    """Verify registered CLI presets for every selected method before starting Ollama or GPU work.

    Returns a mapping `{method: "preset"}`.
    """
    method_list = list(methods)
    if not method_list:
        raise ValueError("METHODS không được để trống.")
    if len(set(method_list)) != len(method_list):
        raise ValueError(f"METHODS có tên trùng lặp: {method_list}")

    root = Path(repo_root) if repo_root is not None else find_repo_root()
    settings = load_cli_settings(root)
    presets: dict[str, dict] = settings.get("presets", {})
    dispatch: dict[str, str] = {}

    for name in method_list:
        if name not in presets:
            known = ", ".join(sorted(presets))
            raise ValueError(
                f"Phương pháp '{name}' chưa có trong [tool.vg_rag.presets]. "
                f"Preset hiện có: {known}. "
                f"Chọn GIT_REF chứa bản cài đặt '{name}' hoặc chỉnh lại METHODS."
            )
        extra = ["--base-config", "configs/base.yaml"]
        if name in {"closed_book", "oracle"}:
            extra.append("--numeric-only")
        cmd = build_preset_command(
            name,
            settings=settings,
            repo_root=root,
            dataset="financebench",
            eval_file="data/eval/financebench_numeric.jsonl",
            llm_config=llm_config,
            run_name="preflight_check",
            limit=1,
            extra_args=extra,
        )
        script_path = Path(cmd[1])
        if not script_path.is_file():
            raise FileNotFoundError(f"Preset '{name}' trỏ tới script không tồn tại: {script_path}")
        ok, detail = _probe_script_args(py, script_path, cmd[2:], cwd=root)
        if not ok:
            raise RuntimeError(
                f"Preset '{name}' không tương thích với {script_path.name}: {detail}"
            )
        dispatch[name] = "preset"
    return dispatch


def build_method_command(
    name: str,
    *,
    dataset: str,
    eval_file: str | Path,
    config: str | Path,
    llm_config: str | Path,
    run_id: str,
    py: str | Path,
    model: str,
    limit: int | None = None,
    repo_root: str | Path | None = None,
) -> list[str]:
    """Build the subprocess command to execute a registered evaluation preset."""
    root = Path(repo_root) if repo_root is not None else find_repo_root()
    presets = load_cli_settings(root).get("presets", {})
    if name not in presets:
        known = ", ".join(sorted(presets))
        raise ValueError(
            f"Phương pháp '{name}' chưa có trong [tool.vg_rag.presets]. Preset hiện có: {known}."
        )
    extra = ["--base-config", str(config)]
    if name in {"closed_book", "oracle"}:
        extra.append("--numeric-only")
    limit_args = ["--limit", str(limit)] if limit is not None else []
    return [
        str(py),
        "-m",
        "vg_rag.cli",
        "run",
        name,
        "--dataset",
        str(dataset),
        "--eval-file",
        str(eval_file),
        "--llm",
        str(llm_config),
        "--model",
        str(model),
        "--run-name",
        str(run_id),
        *limit_args,
        "--",
        *extra,
    ]


def check_or_repair_trace(trace: str | Path, expected_ids: set[str]) -> bool:
    """Repair torn trailing lines or ERROR rows in a trace; return True iff all expected IDs are done."""
    trace_path = Path(trace)
    if not trace_path.exists():
        return False
    kept: list[bytes] = []
    seen: set[str] = set()
    repair = False
    with trace_path.open("rb") as src:
        for line in src:
            if not line.strip():
                repair = True
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                repair = True
                break
            if not isinstance(row, dict) or "sample_id" not in row or "final_answer" not in row:
                if not line.endswith(b"\n"):
                    repair = True
                    break
                raise ValueError(f"Dòng trace không đúng định dạng: {trace_path}")
            key = row["sample_id"]
            if key in seen or key not in expected_ids:
                raise ValueError(f"ID trùng hoặc ngoài manifest: {trace_path}, {key}")
            seen.add(key)
            if str(row["final_answer"]).startswith("ERROR ("):
                repair = True
            else:
                if not line.endswith(b"\n"):
                    repair = True
                kept.append(line.rstrip(b"\r\n") + b"\n")
    if repair:
        tmp = trace_path.with_suffix(trace_path.suffix + ".repair")
        with tmp.open("wb") as dst:
            dst.writelines(kept)
            dst.flush()
        os.replace(tmp, trace_path)
    return len(kept) == len(expected_ids)


def _build_index(dataset, py, bundle, chunks, config):
    if dataset not in SPLITS:
        raise ValueError(f"Dataset không được hỗ trợ: {dataset}")
    if dataset == "financebench":
        run(py, "-m", "vg_rag.cli", "prepare", "--dataset", dataset)
        run(
            py,
            "scripts/12_make_fixed_set.py",
            "merge",
            "--name",
            "financebench_numeric",
            "--inputs",
            "data/eval/financebench_eval.jsonl",
        )
    elif dataset == "lofin":
        run("uv", "pip", "install", "--python", py, "pymupdf", "gdown")
        run("bash", "scripts/lofin_prepare.sh", env={**os.environ, "PY": str(py)})
        report = json.loads(
            Path("data/processed/lofin_corpus_report.json").read_text(encoding="utf-8")
        )
        if report["documents_missing"] or report["documents_unreadable"]:
            raise RuntimeError("Corpus LOFin thiếu PDF. Xem danh sách trong báo cáo.")
    else:
        run(py, "-m", "vg_rag.cli", "prepare", "--dataset", dataset)
    fixed = f"{dataset}_{SPLITS[dataset][0]}"
    run("git", "diff", "--exit-code", "HEAD", "--", f"data/eval/fixed_sets/{fixed}.json")
    for split in SPLITS[dataset]:
        shutil.copy2(f"data/eval/{dataset}_{split}.jsonl", bundle)
    shutil.copy2(Path("data/processed") / chunks.name, chunks)
    if not chunks.stat().st_size:
        raise RuntimeError("Corpus rỗng.")
    run(
        py,
        "scripts/02_build_index.py",
        "--dataset",
        dataset,
        "--base-config",
        config,
        "--device",
        "cuda",
        "--recreate",
    )


def prepare_corpus(dataset, split, py, workspace, out, commit, *, cache_root="/content/vg_rag_cache"):
    if dataset not in SPLITS:
        raise ValueError(f"Dataset không được hỗ trợ: {dataset}")
    workspace = Path(workspace)
    out = Path(out)
    base = "configs/base_lofin.yaml" if dataset == "lofin" else "configs/base.yaml"
    cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    if dataset in {"finqa", "tatqa"}:
        cfg["retrieval"]["collection_name"] = f"vg_rag_{dataset}"
    bundle = Path(cache_root) / commit / dataset
    bundle.mkdir(parents=True, exist_ok=True)
    cfg["paths"].update(
        outputs=str(out), qdrant_storage=str(bundle / "qdrant"), processed_data=str(bundle)
    )
    config = bundle / "run.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    chunks = bundle / f"{dataset}_chunks.jsonl"
    eval_file = bundle / f"{dataset}_{split}.jsonl"
    manifest = Path(f"data/eval/fixed_sets/{eval_file.stem}.json")
    cache = workspace / "corpus.zip"
    ready = bundle / "ready"

    if not ready.exists():
        if cache.exists():
            shutil.unpack_archive(cache, bundle)
        else:
            _build_index(dataset, py, bundle, chunks, config)
            workspace.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=workspace, suffix=".part", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                        for file in bundle.rglob("*"):
                            if file.is_file() and file != config and file.name != ".lock":
                                archive.write(file, file.relative_to(bundle))
                os.replace(tmp_path, cache)
            except BaseException:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
        if not chunks.is_file() or not eval_file.is_file() or not (bundle / "qdrant").is_dir():
            raise RuntimeError(
                f"Gói corpus không đầy đủ tại {bundle} (cần {chunks.name}, {eval_file.name}, qdrant/)."
            )
        # Đánh dấu sau khi khôi phục hoặc dựng xong toàn bộ chỉ mục.
        ready.touch()

    # Ghi lại run.yaml sau khi giải nén để bảo đảm đường dẫn outputs khớp lượt chạy hiện tại.
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    if not chunks.is_file() or not eval_file.is_file():
        raise RuntimeError(f"Thiếu tệp corpus tại {bundle}: {chunks.name} hoặc {eval_file.name}")
    if manifest.exists():
        run(
            py, "scripts/12_make_fixed_set.py", "check", "--manifest", manifest, "--file", eval_file
        )
    return config, eval_file, manifest


def start_ollama(model, llm_config, ollama_version, py, config, out, commit, eval_file):
    out = Path(out)
    eval_file = Path(eval_file)
    if not shutil.which("ollama"):
        if not shutil.which("zstd"):
            run("apt-get", "-qq", "install", "-y", "zstd")
        installer = "/content/install-ollama.sh"
        run("curl", "-fsSL", "https://ollama.com/install.sh", "-o", installer)
        env = {**os.environ}
        if ollama_version:
            env["OLLAMA_VERSION"] = str(ollama_version)
        run("sh", installer, env=env)

    llm_cfg = yaml.safe_load(Path(llm_config).read_text(encoding="utf-8"))
    ctx = int(llm_cfg["num_ctx"])
    base_url = str(llm_cfg.get("base_url") or "http://localhost:11434/v1").rstrip("/")
    api_base = base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url

    if subprocess.run(["ollama", "list"], capture_output=True).returncode:
        with open("/content/ollama.log", "w", encoding="utf-8") as log:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=log,
                stderr=log,
                env={**os.environ, "OLLAMA_CONTEXT_LENGTH": str(ctx)},
            )
        for _ in range(60):
            if subprocess.run(["ollama", "list"], capture_output=True).returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Ollama chưa sẵn sàng. Xem /content/ollama.log")
    if subprocess.run(["ollama", "show", model], capture_output=True).returncode:
        run("ollama", "pull", model)
    run(
        py,
        "scripts/09_check_llm.py",
        "--base-config",
        config,
        "--llm-config",
        llm_config,
        "--strict",
    )
    with urllib.request.urlopen(f"{api_base}/api/ps", timeout=5) as reply:
        loaded = json.load(reply).get("models", [])
    if not any(
        m.get("name") in {model, f"{model}:latest"} and m.get("context_length") == ctx
        for m in loaded
    ):
        raise RuntimeError(f"Khởi động lại ollama serve với OLLAMA_CONTEXT_LENGTH={ctx}.")
    run("ollama", "ps")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "environment.txt").open("w", encoding="utf-8") as log:
        print(
            f"commit={commit} dataset={eval_file.stem} model={model} num_ctx={ctx}",
            file=log,
            flush=True,
        )
        for cmd in (["ollama", "--version"], ["ollama", "list"], ["nvidia-smi", "-L"]):
            subprocess.run(cmd, stdout=log, check=True)


def evaluate_method(
    name,
    *,
    dataset,
    eval_file,
    config,
    manifest,
    llm_config,
    out,
    full_run,
    py,
    limit=None,
    expected_ids=None,
    repo_root=None,
    model=None,
):
    out = Path(out)
    eval_file = Path(eval_file)
    manifest = Path(manifest)
    model_name = (model or os.environ.get("LLM_MODEL", "")).strip()
    if not model_name:
        raise RuntimeError("Thiếu tên mô hình (truyền `model` hoặc đặt biến môi trường LLM_MODEL).")
    effective_limit = None if full_run else (1 if limit is None else int(limit))
    if effective_limit is not None and effective_limit < 1:
        raise ValueError(f"limit phải >= 1, nhận {effective_limit}.")

    run_id = build_run_name(
        dataset, infer_split_from_eval_path(eval_file, dataset), name, model_name
    )
    trace = out / "runs" / f"{run_id}.jsonl"
    summary = out / "reports" / f"{run_id}.json"

    already_complete = False
    if expected_ids is not None:
        already_complete = check_or_repair_trace(trace, set(expected_ids))
    elif not full_run and trace.is_file() and trace.stat().st_size > 0 and summary.is_file():
        with trace.open(encoding="utf-8") as rows:
            valid_rows = [json.loads(line) for line in rows if line.strip()]
        if (
            len(valid_rows) == effective_limit
            and not any(str(r.get("final_answer", "")).startswith("ERROR (") for r in valid_rows)
        ):
            already_complete = True

    if not already_complete:
        cmd = build_method_command(
            name,
            dataset=dataset,
            eval_file=eval_file,
            config=config,
            llm_config=llm_config,
            run_id=run_id,
            py=py,
            model=model_name,
            limit=effective_limit,
            repo_root=repo_root,
        )
        run(*cmd, env={**os.environ, "LLM_MODEL": model_name})

    if not trace.is_file():
        raise FileNotFoundError(f"{name}: không tạo được trace tại {trace}")

    count = 0
    latency = 0.0
    seen_ids: set[str] = set()
    with trace.open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["final_answer"]).startswith("ERROR ("):
                raise RuntimeError(f"{name}: lỗi ở {row['sample_id']}. Xem {trace}")
            seen_ids.add(row["sample_id"])
            count += 1
            latency += row["latency_seconds"]
    if not count:
        raise RuntimeError(f"{name}: tập đánh giá rỗng.")
    if len(seen_ids) != count:
        raise RuntimeError(f"{name}: trace chứa sample_id trùng lặp ({trace}).")
    if expected_ids is not None and seen_ids != set(expected_ids):
        raise RuntimeError(
            f"{name}: tập ID trong trace không khớp kỳ vọng ({len(seen_ids)}/{len(expected_ids)}). Xem {trace}"
        )
    if full_run and manifest.exists():
        run(py, "scripts/12_make_fixed_set.py", "check", "--manifest", manifest, "--file", trace)
    print(f"{name}: {count} câu, {latency / count:.1f} giây/câu")
    return trace
