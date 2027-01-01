"""Colab setup and reporting used by notebooks/compare_rag_methods.ipynb."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml

from vg_rag.naming import build_run_name, infer_split_from_eval_path

SPLITS = {"financebench": ("numeric", "dev", "test"), "lofin": ("numeric_50",), "finqa": ("test_100",), "tatqa": ("test_100",)}


def run(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def _build_index(dataset, py, bundle, chunks, config):
    if dataset == "financebench":
        run("vg-rag", "prepare", "--dataset", dataset)
        run(
            py,
            "scripts/12_make_fixed_set.py",
            "merge",
            "--name",
            "financebench_numeric",
            "--inputs",
            "data/eval/financebench_dev.jsonl",
            "data/eval/financebench_test.jsonl",
        )
    elif dataset == "lofin":
        run("uv", "pip", "install", "--python", py, "pymupdf", "gdown")
        run("bash", "scripts/lofin_prepare.sh", env={**os.environ, "PY": str(py)})
        report = json.loads(Path("data/processed/lofin_corpus_report.json").read_text())
        if report["documents_missing"] or report["documents_unreadable"]:
            raise RuntimeError("Corpus LOFin thiếu PDF. Xem danh sách trong báo cáo.")
    else:
        run("vg-rag", "prepare", "--dataset", dataset)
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


def prepare_corpus(dataset, split, py, workspace, out, commit):
    base = "configs/base_lofin.yaml" if dataset == "lofin" else "configs/base.yaml"
    cfg = yaml.safe_load(Path(base).read_text())
    if dataset in {"finqa", "tatqa"}:
        cfg["retrieval"]["collection_name"] = f"vg_rag_{dataset}"
    bundle = Path("/content/vg_rag_cache") / commit / dataset
    bundle.mkdir(parents=True, exist_ok=True)
    cfg["paths"].update(
        outputs=str(out), qdrant_storage=str(bundle / "qdrant"), processed_data=str(bundle)
    )
    config = bundle / "run.yaml"
    config.write_text(yaml.safe_dump(cfg))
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
            with tempfile.NamedTemporaryFile(dir=workspace, suffix=".part", delete=False) as tmp:
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                    for file in bundle.rglob("*"):
                        if file.is_file() and file != config and file.name != ".lock":
                            archive.write(file, file.relative_to(bundle))
            os.replace(tmp.name, cache)
        # Đánh dấu sau khi khôi phục hoặc dựng xong toàn bộ chỉ mục.
        ready.touch()
    if manifest.exists():
        run(
            py, "scripts/12_make_fixed_set.py", "check", "--manifest", manifest, "--file", eval_file
        )
    return config, eval_file, manifest


def start_ollama(model, llm_config, ollama_version, py, config, out, commit, eval_file):
    if not shutil.which("ollama"):
        run("apt-get", "-qq", "install", "-y", "zstd")
        installer = "/content/install-ollama.sh"
        run("curl", "-fsSL", "https://ollama.com/install.sh", "-o", installer)
        run(
            "sh",
            installer,
            env={**os.environ, **({"OLLAMA_VERSION": ollama_version} if ollama_version else {})},
        )
    ctx = yaml.safe_load(Path(llm_config).read_text())["num_ctx"]
    if subprocess.run(["ollama", "list"], capture_output=True).returncode:
        with open("/content/ollama.log", "w") as log:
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
    with urllib.request.urlopen("http://localhost:11434/api/ps", timeout=5) as reply:
        loaded = json.load(reply)["models"]
    if not any(
        m["name"] in {model, model + ":latest"} and m.get("context_length") == ctx for m in loaded
    ):
        raise RuntimeError(f"Khởi động lại ollama serve với OLLAMA_CONTEXT_LENGTH={ctx}.")
    run("ollama", "ps")
    with (out / "environment.txt").open("w") as log:
        print(
            f"commit={commit} dataset={eval_file.stem} model={model} num_ctx={ctx}",
            file=log,
            flush=True,
        )
        for cmd in (["ollama", "--version"], ["ollama", "list"], ["nvidia-smi", "-L"]):
            subprocess.run(cmd, stdout=log, check=True)


def evaluate_method(name, *, dataset, eval_file, config, manifest, llm_config, out, full_run, py):
    run_id = build_run_name(dataset, infer_split_from_eval_path(eval_file, dataset), name, os.environ["LLM_MODEL"])
    trace = out / "runs" / f"{run_id}.jsonl"
    summary = out / "reports" / f"{run_id}.json"
    if full_run or not (trace.exists() and summary.exists()):
        extra = ["--base-config", config]
        if name in {"closed_book", "oracle"}:
            extra.append("--numeric-only")
        limit = [] if full_run else ["--limit", "1"]
        run(
            "vg-rag",
            "run",
            name,
            "--dataset",
            dataset,
            "--eval-file",
            eval_file,
            "--llm",
            llm_config,
            "--run-name",
            run_id,
            *limit,
            "--",
            *extra,
        )

    count = 0
    latency = 0.0
    with trace.open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["final_answer"].startswith("ERROR ("):
                raise RuntimeError(f"{name}: lỗi ở {row['sample_id']}. Xem {trace}")
            count += 1
            latency += row["latency_seconds"]
    if not count:
        raise RuntimeError(f"{name}: tập đánh giá rỗng.")
    if full_run and manifest.exists():
        run(py, "scripts/12_make_fixed_set.py", "check", "--manifest", manifest, "--file", trace)
    print(f"{name}: {count} câu, {latency / count:.1f} giây/câu")
    return trace
