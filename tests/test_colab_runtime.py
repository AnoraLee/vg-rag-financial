"""Offline unit tests for `scripts/colab_runtime.py` and the Colab notebooks."""

from __future__ import annotations

import ast
import inspect
import io
import json
import re
import subprocess
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_runtime as cr  # noqa: E402


def _load_notebook(name: str) -> dict[str, Any]:
    path = REPO_ROOT / "notebooks" / name
    return json.loads(path.read_text(encoding="utf-8"))


def _code_cells(nb: dict[str, Any]) -> list[str]:
    return ["".join(cell.get("source", [])) for cell in nb["cells"] if cell["cell_type"] == "code"]


def _markdown_cells(nb: dict[str, Any]) -> list[str]:
    return ["".join(cell.get("source", [])) for cell in nb["cells"] if cell["cell_type"] == "markdown"]


def _strip_magic(src: str) -> str:
    lines = src.splitlines()
    if lines and lines[0].startswith("%%"):
        return "\n".join(lines[1:])
    return src


def _extract_functions(src: str, names: set[str], extra_globals: dict[str, Any] | None = None) -> dict[str, Any]:
    tree = ast.parse(_strip_magic(src))
    selected = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        )
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, Any] = dict(extra_globals or {})
    exec(compile(mod, "<notebook>", "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Actual notebook git helpers (no unused runtime duplicates or temp commits)
# ---------------------------------------------------------------------------


def test_unused_duplicate_git_helpers_removed_from_colab_runtime() -> None:
    for name in ("resolve_git_ref", "sync_repo", "refresh_imports"):
        assert not hasattr(cr, name)


def test_compare_notebook_resolve_git_ref() -> None:
    nb = _load_notebook("compare_rag_methods.ipynb")
    cells = _code_cells(nb)
    head_sha = "a" * 40
    branch_sha = "b" * 40
    tag_obj_sha = "c" * 40
    tag_peeled_sha = "d" * 40

    def fake_check_output(cmd, text=True):
        assert cmd[:2] == ["git", "ls-remote"]
        query = cmd[3:]
        if query == ["HEAD"]:
            return f"{head_sha}\tHEAD\n"
        if "refs/heads/feature" in query:
            return f"{branch_sha}\trefs/heads/feature\n"
        if "refs/tags/v1.0" in query:
            return f"{tag_obj_sha}\trefs/tags/v1.0\n{tag_peeled_sha}\trefs/tags/v1.0^{{}}\n"
        return ""

    fake_sub = types.SimpleNamespace(check_output=fake_check_output)
    ns = _extract_functions(cells[0], {"resolve_git_ref"}, {"re": re, "subprocess": fake_sub})
    resolve_git_ref = ns["resolve_git_ref"]

    assert resolve_git_ref("https://example.invalid/repo.git", head_sha.upper()) == head_sha
    assert resolve_git_ref("https://example.invalid/repo.git", "HEAD") == head_sha
    assert resolve_git_ref("https://example.invalid/repo.git", "feature") == branch_sha
    assert resolve_git_ref("https://example.invalid/repo.git", "v1.0") == tag_peeled_sha

    with pytest.raises(ValueError, match="Không tìm thấy git ref"):
        resolve_git_ref("https://example.invalid/repo.git", "missing-ref")
    with pytest.raises(ValueError, match="không được để trống"):
        resolve_git_ref("https://example.invalid/repo.git", "   ")


@pytest.mark.parametrize(
    "notebook_name",
    ["compare_rag_methods.ipynb", "baseline_all_datasets.ipynb"],
)
def test_notebook_checkout_repo_guards_and_no_destructive_ops(
    notebook_name: str, tmp_path: Path
) -> None:
    nb = _load_notebook(notebook_name)
    cells = _code_cells(nb)
    all_code = "\n".join(cells)
    assert "shutil.rmtree" not in all_code
    assert "--force" not in all_code

    checkout_cell = next(c for c in cells if "def checkout_repo" in c)
    commit = "a" * 40
    calls: list[list[str]] = []
    dirty_output = ""

    def fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    def fake_check_output(cmd, **_kwargs):
        calls.append(list(cmd))
        if "status" in cmd:
            return dirty_output
        if "rev-parse" in cmd:
            return f"{commit}\n"
        return ""

    fake_sub = types.SimpleNamespace(run=fake_run, check_output=fake_check_output)
    ns = _extract_functions(checkout_cell, {"checkout_repo"}, {"Path": Path, "subprocess": fake_sub})
    checkout_repo = ns["checkout_repo"]

    # 1. Existing non-git directory fails clearly and is NOT removed.
    non_git = tmp_path / "existing_dir"
    non_git.mkdir()
    marker = non_git / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="không phải repo git"):
        checkout_repo("https://example.invalid/repo.git", commit, non_git)
    assert marker.read_text(encoding="utf-8") == "keep"
    assert calls == []

    # 2. Existing git checkout with dirty tracked files fails clearly before fetch/checkout.
    git_dir = tmp_path / "dirty_repo"
    (git_dir / ".git").mkdir(parents=True)
    dirty_output = " M src/vg_rag/cli.py\n"
    with pytest.raises(RuntimeError, match="thay đổi chưa lưu"):
        checkout_repo("https://example.invalid/repo.git", commit, git_dir)
    assert not any("checkout" in cmd for cmd in calls)

    # 3. Clean existing git checkout detaches without --force.
    calls.clear()
    dirty_output = ""
    assert checkout_repo("https://example.invalid/repo.git", commit, git_dir) == git_dir
    checkout_cmds = [cmd for cmd in calls if "checkout" in cmd]
    assert checkout_cmds == [["git", "-C", str(git_dir), "checkout", "--detach", commit]]

    # 4. Non-existent target clones, fetches, and detaches without --force.
    calls.clear()
    fresh = tmp_path / "fresh_repo"
    assert checkout_repo("https://example.invalid/repo.git", commit, fresh) == fresh
    assert calls[0] == ["git", "clone", "https://example.invalid/repo.git", str(fresh)]
    assert not any("--force" in cmd for cmd in calls)


def test_require_gpu_reports_clear_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cr.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        cr.require_gpu()

    monkeypatch.setattr(cr.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        cr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="GPU 0: NVIDIA A100\n", stderr=""),
    )
    assert "NVIDIA A100" in cr.require_gpu()

    monkeypatch.setattr(
        cr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="no devices"),
    )
    with pytest.raises(RuntimeError, match="Không phát hiện GPU"):
        cr.require_gpu()


# ---------------------------------------------------------------------------
# 2. CLI dispatch verification (fixed methods + vg_rag_adaptive)
# ---------------------------------------------------------------------------


def test_verify_methods_all_compare_methods_and_unknown_failure() -> None:
    methods = ("hirec", "react", "single_pass_slots", "vg_rag_t9_n2", "vg_rag_adaptive")
    dispatch = cr.verify_methods(methods, repo_root=REPO_ROOT, py=sys.executable)
    assert dispatch == {m: "preset" for m in methods}

    with pytest.raises(ValueError, match="vg_rag_nonexistent"):
        cr.verify_methods(("vg_rag_t9_n2", "vg_rag_nonexistent"), repo_root=REPO_ROOT, py=sys.executable)


def _make_stub_repo(tmp_path: Path, *, with_preset: bool, preset_args: list[str] | None = None, modes: list[str]) -> Path:
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "src").mkdir(parents=True)
    presets = {
        "vg_rag_t9_n2": {"script": "08_run_agent.py", "args": ["--mode", "vg_rag", "--numeric-only"]},
    }
    if with_preset:
        presets["vg_rag_adaptive"] = {
            "script": "08_run_agent.py",
            "args": preset_args or ["--mode", "vg_rag_adaptive", "--numeric-only"],
        }
    lines = ["[tool.vg_rag]", "[tool.vg_rag.presets]"]
    for name, spec in presets.items():
        args_literal = json.dumps(spec["args"])
        lines.append(f'{name} = {{ script = "{spec["script"]}", args = {args_literal} }}')
    (tmp_path / "pyproject.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    choices_literal = json.dumps(modes)
    (tmp_path / "scripts" / "08_run_agent.py").write_text(
        "import argparse\n"
        "def parse_args():\n"
        "    p = argparse.ArgumentParser()\n"
        f"    p.add_argument('--mode', choices={choices_literal}, required=True)\n"
        "    p.add_argument('--dataset', default='financebench')\n"
        "    p.add_argument('--eval-file', default=None)\n"
        "    p.add_argument('--llm-config', default='configs/llm_ollama.yaml')\n"
        "    p.add_argument('--run-name', default=None)\n"
        "    p.add_argument('--limit', type=int, default=None)\n"
        "    p.add_argument('--base-config', default=None)\n"
        "    p.add_argument('--numeric-only', action='store_true')\n"
        "    p.add_argument('--adaptive', action='store_true')\n"
        "    return p.parse_args()\n",
        encoding="utf-8",
    )
    return tmp_path


def test_verify_and_build_method_require_registered_preset(tmp_path: Path) -> None:
    # Case 1: vg_rag_adaptive defined as a preset in pyproject.toml.
    repo1 = _make_stub_repo(
        tmp_path / "repo_preset",
        with_preset=True,
        preset_args=["--mode", "vg_rag_adaptive", "--numeric-only"],
        modes=["vg_rag", "vg_rag_adaptive"],
    )
    assert cr.verify_methods(("vg_rag_t9_n2", "vg_rag_adaptive"), repo_root=repo1, py=sys.executable) == {
        "vg_rag_t9_n2": "preset",
        "vg_rag_adaptive": "preset",
    }
    cmd1 = cr.build_method_command(
        "vg_rag_adaptive",
        dataset="financebench",
        eval_file="eval.jsonl",
        config="run.yaml",
        llm_config="configs/llm_ollama.yaml",
        run_id="r1",
        py=sys.executable,
        model="qwen3:14b",
        limit=1,
        repo_root=repo1,
    )
    assert cmd1[1:5] == ["-m", "vg_rag.cli", "run", "vg_rag_adaptive"]
    assert "--limit" in cmd1 and "1" in cmd1

    # Case 2: unregistered agent mode is rejected (no arbitrary fallback to 08_run_agent.py).
    repo2 = _make_stub_repo(
        tmp_path / "repo_unregistered_mode",
        with_preset=False,
        modes=["vg_rag", "vg_rag_adaptive"],
    )
    with pytest.raises(ValueError, match="chưa có trong \\[tool\\.vg_rag\\.presets\\]"):
        cr.verify_methods(("vg_rag_adaptive",), repo_root=repo2, py=sys.executable)
    with pytest.raises(ValueError, match="chưa có trong \\[tool\\.vg_rag\\.presets\\]"):
        cr.build_method_command(
            "vg_rag_adaptive",
            dataset="financebench",
            eval_file="eval.jsonl",
            config="run.yaml",
            llm_config="configs/llm_ollama.yaml",
            run_id="r1",
            py=sys.executable,
            model="qwen3:14b",
            limit=1,
            repo_root=repo2,
        )

    # Case 3: broken preset flag fails immediately before GPU usage.
    repo3 = _make_stub_repo(
        tmp_path / "repo_bad_flag",
        with_preset=True,
        preset_args=["--mode", "vg_rag", "--nonexistent-flag"],
        modes=["vg_rag"],
    )
    with pytest.raises(RuntimeError, match="không tương thích"):
        cr.verify_methods(("vg_rag_adaptive",), repo_root=repo3, py=sys.executable)


# ---------------------------------------------------------------------------
# 3. Drive resume / trace repair, prepare_corpus, evaluate_method, start_ollama
# ---------------------------------------------------------------------------


def test_check_or_repair_trace_handles_blank_error_torn_and_invalid_ids(tmp_path: Path) -> None:
    trace = tmp_path / "run.jsonl"
    ids = {"q1", "q2", "q3"}
    assert cr.check_or_repair_trace(trace, ids) is False

    # Blank line + ERROR row + torn trailing line -> repaired to only valid q1.
    trace.write_bytes(
        b'{"sample_id": "q1", "final_answer": "10"}\n'
        b"\n"
        b'{"sample_id": "q2", "final_answer": "ERROR (timeout)"}\n'
        b'{"sample_id": "q3", "final_an'
    )
    assert cr.check_or_repair_trace(trace, ids) is False
    lines = trace.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["sample_id"] == "q1"

    # Append remaining valid rows -> complete.
    with trace.open("a", encoding="utf-8") as fh:
        fh.write('{"sample_id": "q2", "final_answer": "20"}\n')
        fh.write('{"sample_id": "q3", "final_answer": "30"}\n')
    assert cr.check_or_repair_trace(trace, ids) is True

    # Valid final line without trailing newline is repaired so future appends stay valid JSONL.
    no_nl = tmp_path / "no_newline.jsonl"
    no_nl.write_bytes(b'{"sample_id": "q1", "final_answer": "10"}')
    assert cr.check_or_repair_trace(no_nl, ids) is False
    assert no_nl.read_bytes().endswith(b"\n")
    with no_nl.open("a", encoding="utf-8") as fh:
        fh.write('{"sample_id": "q2", "final_answer": "20"}\n')
        fh.write('{"sample_id": "q3", "final_answer": "30"}\n')
    assert cr.check_or_repair_trace(no_nl, ids) is True

    # Out-of-manifest ID fails clearly.
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text('{"sample_id": "extra", "final_answer": "1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="ngoài manifest"):
        cr.check_or_repair_trace(bad_trace, ids)


def test_prepare_corpus_unpacks_cache_and_rewrites_run_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    workspace = tmp_path / "drive_ws"
    workspace.mkdir()
    cache_zip = workspace / "corpus.zip"
    with zipfile.ZipFile(cache_zip, "w") as zf:
        zf.writestr("financebench_chunks.jsonl", '{"chunk_id":"c1"}\n')
        zf.writestr("financebench_numeric.jsonl", '{"sample_id":"q1"}\n')
        zf.writestr("qdrant/meta.json", "{}")
        # Simulate a stale run.yaml accidentally stored inside corpus.zip.
        zf.writestr("run.yaml", "paths:\n  outputs: /stale/path\n")

    checked: list[tuple[Any, ...]] = []
    monkeypatch.setattr(cr, "run", lambda *args, **kwargs: checked.append(args))

    out1 = tmp_path / "out_smoke"
    cfg1, eval1, _ = cr.prepare_corpus(
        "financebench", "numeric", sys.executable, workspace, out1, "a" * 40, cache_root=tmp_path / "cache"
    )
    assert eval1.is_file()
    assert yaml.safe_load(cfg1.read_text(encoding="utf-8"))["paths"]["outputs"] == str(out1)
    assert any("12_make_fixed_set.py" in str(a) for call in checked for a in call)

    # Switching output dir (e.g. smoke -> full) updates run.yaml even when cache is already ready.
    out2 = tmp_path / "out_full"
    cfg2, _, _ = cr.prepare_corpus(
        "financebench", "numeric", sys.executable, workspace, out2, "a" * 40, cache_root=tmp_path / "cache"
    )
    assert yaml.safe_load(cfg2.read_text(encoding="utf-8"))["paths"]["outputs"] == str(out2)


def test_evaluate_method_reruns_repaired_empty_smoke_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    eval_file = tmp_path / "financebench_numeric.jsonl"
    eval_file.write_text('{"sample_id": "q1"}\n', encoding="utf-8")
    run_id = cr.build_run_name("financebench", "numeric", "vg_rag_t9_n2", "qwen3:14b")
    trace = out / "runs" / f"{run_id}.jsonl"
    summary = out / "reports" / f"{run_id}.json"
    trace.parent.mkdir(parents=True)
    summary.parent.mkdir(parents=True)
    # Simulate stale summary JSON left after repairing an errored smoke trace to 0 bytes.
    trace.write_text("", encoding="utf-8")
    summary.write_text("{}", encoding="utf-8")

    invoked: list[tuple[Any, ...]] = []

    def fake_run(*args, **kwargs):
        invoked.append(args)
        trace.write_text(
            json.dumps({"sample_id": "q1", "final_answer": "42", "latency_seconds": 1.5}) + "\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(cr, "run", fake_run)
    returned = cr.evaluate_method(
        "vg_rag_t9_n2",
        dataset="financebench",
        eval_file=eval_file,
        config=tmp_path / "run.yaml",
        manifest=tmp_path / "missing_manifest.json",
        llm_config="configs/llm_ollama.yaml",
        out=out,
        full_run=False,
        py=sys.executable,
        limit=1,
        expected_ids={"q1"},
        repo_root=REPO_ROOT,
        model="qwen3:14b",
    )
    assert returned == trace
    assert len(invoked) == 1
    assert "--limit" in invoked[0] and "1" in invoked[0]


def test_start_ollama_uses_default_installer_and_checks_num_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_cfg = tmp_path / "llm.yaml"
    llm_cfg.write_text("base_url: http://localhost:11434/v1\nnum_ctx: 6144\n", encoding="utf-8")
    out = tmp_path / "out"
    eval_file = tmp_path / "financebench_numeric.jsonl"
    eval_file.write_text("", encoding="utf-8")

    install_envs: list[dict[str, str]] = []

    monkeypatch.setattr(cr.shutil, "which", lambda name: None if name == "ollama" else "/usr/bin/" + name)

    def fake_run(*args, **kwargs):
        if args and args[0] == "sh":
            install_envs.append(kwargs.get("env", {}))

    monkeypatch.setattr(cr, "run", fake_run)
    monkeypatch.setattr(
        cr.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="ok", stderr=""),
    )

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        cr.urllib.request,
        "urlopen",
        lambda url, timeout=5: _FakeResp(
            json.dumps({"models": [{"name": "qwen3:14b", "context_length": 6144}]}).encode("utf-8")
        ),
    )

    cr.start_ollama("qwen3:14b", llm_cfg, "", sys.executable, tmp_path / "run.yaml", out, "a" * 40, eval_file)
    assert len(install_envs) == 1
    assert "OLLAMA_VERSION" not in install_envs[0]
    assert "num_ctx=6144" in (out / "environment.txt").read_text(encoding="utf-8")

    # Wrong context length fails clearly.
    monkeypatch.setattr(
        cr.urllib.request,
        "urlopen",
        lambda url, timeout=5: _FakeResp(
            json.dumps({"models": [{"name": "qwen3:14b", "context_length": 2048}]}).encode("utf-8")
        ),
    )
    with pytest.raises(RuntimeError, match="OLLAMA_CONTEXT_LENGTH=6144"):
        cr.start_ollama("qwen3:14b", llm_cfg, "", sys.executable, tmp_path / "run.yaml", out, "a" * 40, eval_file)


# ---------------------------------------------------------------------------
# 4. Notebook syntax, invariants, and extracted helper behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "notebook_name",
    [
        "compare_rag_methods.ipynb",
        "baseline_all_datasets.ipynb",
        "finetune_qwen3_14b_qlora.ipynb",
    ],
)
def test_all_notebook_code_cells_parse_cleanly(notebook_name: str) -> None:
    nb = _load_notebook(notebook_name)
    cells = _code_cells(nb)
    assert cells
    for idx, src in enumerate(cells):
        ast.parse(_strip_magic(src), filename=f"{notebook_name}:cell_{idx}")


def test_compare_notebook_config_invariants_and_scorer(tmp_path: Path) -> None:
    nb = _load_notebook("compare_rag_methods.ipynb")
    cells = _code_cells(nb)
    all_code = "\n".join(cells)
    all_text = "\n".join([*_markdown_cells(nb), *cells])

    # No old hardcoded revision or arbitrary Ollama version pin.
    assert "42131aaceb3c810684586bdacfa87d899df39258" not in all_code
    assert "0.40.26" not in all_code
    assert 'GIT_REF = "HEAD"' in cells[0]
    assert 'OLLAMA_VERSION = ""' in cells[0]
    assert 'BASELINE_COMMIT = "721b1fa97a981638a4168c717f3ac58244ebf521"' in cells[0]
    assert '"vg_rag_adaptive"' in cells[0]
    # Full benchmark only: no smoke settings, subset scoring, limit, or 15-question runs.
    for forbidden in ("SMOKE_RUN", "SMOKE_LIMIT", "SMOKE_DATASETS", "smoke", "allow_subset", "limit=", "active_datasets", "run_root"):
        assert forbidden.lower() not in all_text.lower()
    assert "full_run=True" in all_code
    assert "15+37" not in all_text
    assert 'DATASETS = {"financebench": ("numeric", 52), "finqa": ("test_100", 100), "lofin": ("numeric_50", 50)}' in cells[0]
    assert 'METHODS = ("hirec", "react", "single_pass_slots", "vg_rag_t9_n2", "vg_rag_adaptive")' in cells[0]
    # COMMIT resolved before constructing home / suite paths.
    assert cells[0].index("COMMIT = resolve_git_ref") < cells[0].index("home = drive_root / COMMIT[:12]")
    # Comparison only uses frozen baseline_home/<dataset>/corpus.zip and validates all full DATASETS.
    assert "home_zip" not in all_code
    assert 'baseline_home / dataset / "corpus.zip"' in all_code
    assert all_code.count("for dataset, (split, size) in DATASETS.items():") == 2
    # Final output prints Drive-relative path and local results command.
    report_cell = cells[-2]
    assert "MyDrive/vg_rag_outputs/" in report_cell
    assert "uv run python scripts/18_results.py" in report_cell
    assert "files.download(" in cells[-1]

    # Verify the embedded score_comparison_202.py is full-only (no limit/subset args) and strict.
    score_cell = next(c for c in cells if "score_comparison_202.py" in c)
    ns: dict[str, Any] = {}
    exec(compile(_strip_magic(score_cell), "score_comparison_202.py", "exec"), ns)
    score_fn = ns["score"]
    assert list(inspect.signature(score_fn).parameters) == ["eval_file", "trace"]

    eval_file = tmp_path / "financebench_numeric.jsonl"
    eval_file.write_text(
        json.dumps({"sample_id": "s1", "dataset": "financebench", "question": "Q1", "gold_answer": "10", "gold_numeric": 10.0, "gold_evidence_ids": ["c1"]}) + "\n"
        + json.dumps({"sample_id": "s2", "dataset": "financebench", "question": "Q2", "gold_answer": "20", "gold_numeric": 20.0, "gold_evidence_ids": ["c2"]}) + "\n",
        encoding="utf-8",
    )
    full_trace = tmp_path / "full.jsonl"
    full_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "retrieved_chunk_ids": ["c1"], "latency_seconds": 2.0}) + "\n"
        + json.dumps({"sample_id": "s2", "mode": "baseline", "question": "Q2", "final_answer": "99", "final_numeric": 99.0, "retrieved_chunk_ids": [], "latency_seconds": 4.0}) + "\n",
        encoding="utf-8",
    )
    full_stats = score_fn(eval_file, full_trace)
    assert full_stats["questions"] == 2 and full_stats["correct"] == 1 and full_stats["answered"] == 2

    # Incomplete IDs fail clearly.
    incomplete_trace = tmp_path / "incomplete.jsonl"
    incomplete_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "vg_rag_adaptive", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "verified": True, "retrieved_chunk_ids": ["c1"], "latency_seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Trace thiếu, thừa hoặc trùng ID"):
        score_fn(eval_file, incomplete_trace)

    # Extra / wrong IDs fail clearly.
    extra_trace = tmp_path / "extra.jsonl"
    extra_trace.write_text(
        full_trace.read_text(encoding="utf-8")
        + json.dumps({"sample_id": "s3", "mode": "baseline", "question": "Q3", "final_answer": "30", "final_numeric": 30.0, "retrieved_chunk_ids": [], "latency_seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Trace thiếu, thừa hoặc trùng ID"):
        score_fn(eval_file, extra_trace)

    # Duplicate IDs fail clearly.
    dup_trace = tmp_path / "dup.jsonl"
    dup_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "retrieved_chunk_ids": ["c1"], "latency_seconds": 1.0}) + "\n"
        + json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "retrieved_chunk_ids": ["c1"], "latency_seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Trace thiếu, thừa hoặc trùng ID"):
        score_fn(eval_file, dup_trace)

    # Execution ERROR row fails clearly.
    err_trace = tmp_path / "err.jsonl"
    err_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "retrieved_chunk_ids": ["c1"], "latency_seconds": 1.0}) + "\n"
        + json.dumps({"sample_id": "s2", "mode": "baseline", "question": "Q2", "final_answer": "ERROR (timeout)", "final_numeric": None, "retrieved_chunk_ids": [], "latency_seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lỗi thực thi"):
        score_fn(eval_file, err_trace)

    # Final report guard requires all 6 methods across all 202 questions (52 + 100 + 50).
    cfg_ns = _extract_functions(cells[0], {"DATASETS", "METHODS"})
    val_ns = _extract_functions(
        report_cell,
        {"validate_full_counts"},
        {"DATASETS": cfg_ns["DATASETS"], "METHODS": cfg_ns["METHODS"]},
    )
    validate_full_counts = val_ns["validate_full_counts"]

    class _FakeFrame:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def itertuples(self):
            return [types.SimpleNamespace(**item) for item in self._items]

    all_methods = ("baseline", *cfg_ns["METHODS"])
    full_rows = [
        {"dataset": d, "method": m, "questions": size}
        for d, (_, size) in cfg_ns["DATASETS"].items()
        for m in all_methods
    ]
    validate_full_counts(_FakeFrame(full_rows))

    # Partial FinanceBench (e.g. 15 instead of 52) or missing method is rejected before final report.
    partial_rows = [
        {**row, "questions": 15} if row["dataset"] == "financebench" and row["method"] == "vg_rag_adaptive" else row
        for row in full_rows
    ]
    with pytest.raises(ValueError, match="Chưa đủ"):
        validate_full_counts(_FakeFrame(partial_rows))
    with pytest.raises(ValueError, match="Chưa đủ"):
        validate_full_counts(_FakeFrame(full_rows[:-1]))


def test_baseline_notebook_invariants_and_helpers(tmp_path: Path) -> None:
    nb = _load_notebook("baseline_all_datasets.ipynb")
    cells = _code_cells(nb)
    all_code = "\n".join(cells)
    all_text = "\n".join([*_markdown_cells(nb), *cells])

    assert 'COMMIT = "721b1fa97a981638a4168c717f3ac58244ebf521"' in all_code
    # Only imports symbols that exist at commit 721b1fa.
    assert "from colab_runtime import evaluate_method, prepare_corpus, run, start_ollama" in all_code
    # Full benchmark only: 4 corpora (52 + 100 + 100 + 50 = 302), no smoke/limit or 15+37 split.
    for forbidden in ("smoke", "limit=", "15+37", "numeric_15", "numeric_37"):
        assert forbidden.lower() not in all_text.lower()
    assert "full_run=True" in all_code
    cfg_ns = _extract_functions(cells[0], {"DATASETS", "DATASET_SIZES"})
    assert cfg_ns["DATASETS"] == {
        "financebench": "numeric",
        "finqa": "test_100",
        "tatqa": "test_100",
        "lofin": "numeric_50",
    }
    assert cfg_ns["DATASET_SIZES"] == {
        "financebench": 52,
        "finqa": 100,
        "tatqa": 100,
        "lofin": 50,
    }
    assert sum(cfg_ns["DATASET_SIZES"].values()) == 302
    # Final output prints Drive-relative path and local results command.
    report_cell = cells[-2]
    assert "MyDrive/vg_rag_outputs/" in report_cell
    assert "uv run python scripts/18_results.py" in report_cell
    assert "files.download(" in cells[-1]

    # GPU check runs before mounting Drive or cloning.
    setup_cell = cells[1]
    assert setup_cell.index("nvidia-smi") < setup_cell.index('drive.mount("/content/drive")')

    # Extracted repair_trace repairs ERROR rows and missing trailing newline.
    run_cell = next(c for c in cells if "def repair_trace" in c)
    ns = _extract_functions(run_cell, {"repair_trace"}, {"json": json})
    trace = tmp_path / "baseline.jsonl"
    trace.write_text(
        '{"sample_id": "s1", "final_answer": "10"}\n{"sample_id": "s2", "final_answer": "ERROR (fail)"}\n',
        encoding="utf-8",
    )
    assert ns["repair_trace"](trace, {"s1", "s2"}) is False
    assert len(trace.read_text(encoding="utf-8").splitlines()) == 1

    no_nl = tmp_path / "baseline_no_nl.jsonl"
    no_nl.write_bytes(b'{"sample_id": "s1", "final_answer": "10"}')
    assert ns["repair_trace"](no_nl, {"s1", "s2"}) is False
    assert no_nl.read_bytes().endswith(b"\n")

    # Embedded score_baseline_split.py requires complete exact unique IDs and rejects incomplete/wrong/dup/errors.
    score_cell = next(c for c in cells if "score_baseline_split.py" in c)
    score_ns: dict[str, Any] = {}
    exec(compile(_strip_magic(score_cell), "score_baseline_split.py", "exec"), score_ns)
    score_fn = score_ns["score"]

    eval_file = tmp_path / "financebench_numeric.jsonl"
    eval_file.write_text(
        json.dumps({"sample_id": "s1", "dataset": "financebench", "question": "Q1", "gold_answer": "10", "gold_numeric": 10.0}) + "\n"
        + json.dumps({"sample_id": "s2", "dataset": "financebench", "question": "Q2", "gold_answer": "20", "gold_numeric": 20.0}) + "\n",
        encoding="utf-8",
    )
    full_trace = tmp_path / "baseline_full.jsonl"
    full_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "latency_seconds": 2.0}) + "\n"
        + json.dumps({"sample_id": "s2", "mode": "baseline", "question": "Q2", "final_answer": "99", "final_numeric": 99.0, "latency_seconds": 4.0}) + "\n",
        encoding="utf-8",
    )
    stats = score_fn(eval_file, full_trace)
    assert stats["questions"] == 2 and stats["correct"] == 1 and stats["wrong"] == 1 and stats["refused"] == 0

    incomplete_trace = tmp_path / "baseline_incomplete.jsonl"
    incomplete_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "latency_seconds": 2.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="thiếu hoặc lệch"):
        score_fn(eval_file, incomplete_trace)

    extra_trace = tmp_path / "baseline_extra.jsonl"
    extra_trace.write_text(
        full_trace.read_text(encoding="utf-8")
        + json.dumps({"sample_id": "s3", "mode": "baseline", "question": "Q3", "final_answer": "30", "final_numeric": 30.0, "latency_seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="thiếu hoặc lệch"):
        score_fn(eval_file, extra_trace)

    dup_trace = tmp_path / "baseline_dup.jsonl"
    dup_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "latency_seconds": 2.0}) + "\n"
        + json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "latency_seconds": 2.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="trùng lặp"):
        score_fn(eval_file, dup_trace)

    err_trace = tmp_path / "baseline_err.jsonl"
    err_trace.write_text(
        json.dumps({"sample_id": "s1", "mode": "baseline", "question": "Q1", "final_answer": "10", "final_numeric": 10.0, "latency_seconds": 2.0}) + "\n"
        + json.dumps({"sample_id": "s2", "mode": "baseline", "question": "Q2", "final_answer": "ERROR (timeout)", "final_numeric": None, "latency_seconds": 2.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lỗi thực thi"):
        score_fn(eval_file, err_trace)

    # Full baseline report validator requires all 4 corpora (302 questions, 52 FinanceBench once).
    report_cell = next(c for c in cells if "def validate_full_baseline_rows" in c)
    rep_ns = _extract_functions(
        report_cell,
        {"validate_full_baseline_rows"},
        {"DATASETS": cfg_ns["DATASETS"], "DATASET_SIZES": cfg_ns["DATASET_SIZES"]},
    )
    validate_full_baseline_rows = rep_ns["validate_full_baseline_rows"]

    full_baseline_rows = [
        {"dataset": d, "split": split, "questions": cfg_ns["DATASET_SIZES"][d]}
        for d, split in cfg_ns["DATASETS"].items()
    ]
    validate_full_baseline_rows(full_baseline_rows)

    # Missing corpus or partial/split FinanceBench (15 or 15+37) is rejected before publishing final CSV.
    with pytest.raises(ValueError, match="Chưa đủ"):
        validate_full_baseline_rows(full_baseline_rows[:-1])
    with pytest.raises(ValueError, match="Chưa đủ"):
        validate_full_baseline_rows(
            [{"dataset": "financebench", "split": "numeric", "questions": 15}, *full_baseline_rows[1:]]
        )
    with pytest.raises(ValueError, match="Chưa đủ"):
        validate_full_baseline_rows(
            [
                {"dataset": "financebench", "split": "numeric_15", "questions": 15},
                {"dataset": "financebench", "split": "numeric_37", "questions": 37},
                *full_baseline_rows[1:],
            ]
        )


def test_qlora_notebook_leakage_checkpoint_and_encode(tmp_path: Path) -> None:
    nb = _load_notebook("finetune_qwen3_14b_qlora.ipynb")
    cells = _code_cells(nb)
    all_code = "\n".join(cells)

    # Preserve existing experimental settings and package pins.
    assert 'MODEL = "Qwen/Qwen3-14B"' in all_code
    assert 'REVISION = "d17b97ca036704c156b50686b3f4551e224bbe03"' in all_code
    assert "transformers==4.57.6" in all_code
    assert "MIN_VRAM_GB = 20.0" in all_code

    # Extract read_examples & check_eval_leakage from Cell 1.
    prep_cell = next(c for c in cells if "def check_eval_leakage" in c)
    ns = _extract_functions(
        prep_cell,
        {"FINQA_SUFFIX", "normalize_text", "read_examples", "_iter_eval_rows", "check_eval_leakage"},
        {"hashlib": __import__("hashlib"), "json": json, "Path": Path, "zipfile": zipfile},
    )
    read_examples = ns["read_examples"]
    check_eval_leakage = ns["check_eval_leakage"]

    # Build a synthetic Drive archive containing corpus.zip (with chunks + eval) and verify leakage checks.
    archive_dir = tmp_path / "archive"
    (archive_dir / "finqa").mkdir(parents=True)
    with zipfile.ZipFile(archive_dir / "finqa" / "corpus.zip", "w") as zf:
        zf.writestr(
            "finqa_test_100.jsonl",
            json.dumps(
                {
                    "sample_id": "finqa_001",
                    "question": "ACME 2022 annual report. What was the percentage growth in net revenue from 2021 to 2022? Express percentage answers on a zero-to-one-hundred scale.",
                }
            )
            + "\n",
        )
        zf.writestr("finqa_chunks.jsonl", json.dumps({"chunk_id": "c1", "text": "ignored chunk"}) + "\n")

    # Clean disjoint train file passes.
    train_ok = tmp_path / "train_ok.jsonl"
    train_ok.write_text(
        json.dumps({"prompt": "Contoso 2020 revenue was 100M. What is 2020 revenue?", "completion": "100M"}) + "\n",
        encoding="utf-8",
    )
    records, _ = read_examples(train_ok)
    checked_count, sources = check_eval_leakage(records, archive_dir=archive_dir, require_check=True)
    assert checked_count == 1 and len(sources) == 1

    # Missing eval files fail when require_check=True.
    with pytest.raises(FileNotFoundError, match="Không tìm thấy câu hỏi đánh giá"):
        check_eval_leakage(records, archive_dir=tmp_path / "empty", require_check=True)

    # Embedded FinQA question (without synthetic suffix) inside a RAG prompt is caught.
    leaked_sub = [
        {
            "prompt": "Context: Revenue was 120. ACME 2022 annual report. What was the percentage growth in net revenue from 2021 to 2022?",
            "completion": "20%",
        }
    ]
    with pytest.raises(ValueError, match="rò rỉ"):
        check_eval_leakage(leaked_sub, archive_dir=archive_dir, require_check=True)

    # sample_id overlap is caught.
    leaked_id = [{"sample_id": "finqa_001", "prompt": "Totally different text.", "completion": "1"}]
    with pytest.raises(ValueError, match="sample_id"):
        check_eval_leakage(leaked_id, archive_dir=archive_dir, require_check=True)

    # latest_checkpoint skips non-numeric checkpoint-* dirs and accepts rng_state_0.pth.
    ckpt_cell = next(c for c in cells if "def latest_checkpoint" in c)
    ckpt_ns = _extract_functions(ckpt_cell, {"latest_checkpoint"})
    latest_checkpoint = ckpt_ns["latest_checkpoint"]
    (tmp_path / "checkpoint-tmp").mkdir()
    c10 = tmp_path / "checkpoint-10"
    c10.mkdir()
    for fname in ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state_0.pth"):
        (c10 / fname).write_text("ok", encoding="utf-8")
    assert latest_checkpoint(tmp_path) == str(c10)

    # encode includes attention_mask and masks prompt labels with -100.
    encode_cell = next(c for c in cells if "def encode" in c)
    enc_ns = _extract_functions(encode_cell, {"encode"}, {"MAX_LENGTH": 16})

    class _DummyTokenizer:
        eos_token_id = 99

        def apply_chat_template(self, messages, **_kw):
            return [1, 2, 3, 4]

        def encode(self, text, add_special_tokens=False):
            return [5, 6]

    encoded = enc_ns["encode"]({"prompt": "hi", "completion": "ok"}, _DummyTokenizer())
    assert encoded == {
        "input_ids": [1, 2, 3, 4, 5, 6, 99],
        "attention_mask": [1, 1, 1, 1, 1, 1, 1],
        "labels": [-100, -100, -100, -100, 5, 6, 99],
    }
