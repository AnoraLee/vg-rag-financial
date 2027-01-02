"""Offline unit tests for scripts/18_results.py using tiny temporary fixtures."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from vg_rag.naming import build_run_name

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "18_results.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_vg_rag_results_18", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOD = _load_script_module()

DatasetSpec = MOD.DatasetSpec
Counts = MOD.Counts
ResultsValidationError = MOD.ResultsValidationError
resolve_outputs_root = MOD.resolve_outputs_root
validate_results = MOD.validate_results
render_latex_fragment = MOD.render_latex_fragment
write_text_atomic = MOD.write_text_atomic
latex_escape = MOD.latex_escape
format_console_summary = MOD.format_console_summary
main = MOD.main

BASELINE_COMMIT = MOD.BASELINE_COMMIT
MODEL = MOD.MODEL
MODEL_DIR = MOD.MODEL_DIR
COMPARISON_DATASETS = MOD.COMPARISON_DATASETS
COMPARISON_METHODS = MOD.COMPARISON_METHODS
EXPECTED_TRACE_MODES = MOD.EXPECTED_TRACE_MODES

TINY_SPECS = (
    DatasetSpec("financebench", "numeric", 2, "FinanceBench"),
    DatasetSpec("finqa", "test_100", 2, "FinQA"),
    DatasetSpec("lofin", "numeric_50", 2, "LOFin"),
    DatasetSpec("tatqa", "test_100", 2, "TAT-QA"),
)


def _jsonl(rows: list[Any]) -> str:
    return "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n"


def _sample_dict(
    sample_id: str,
    dataset: str,
    *,
    question: str | None = None,
    gold_answer: str = "100",
    gold_numeric: Any = 100.0,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "question": question if question is not None else f"Question for {sample_id}?",
        "gold_answer": gold_answer,
        "gold_numeric": gold_numeric,
        "gold_unit": None,
        "gold_evidence_ids": [f"{sample_id}:c1"],
        "metadata": {},
    }


def _result_dict(
    sample_id: str,
    *,
    mode: str = "baseline",
    question: str | None = None,
    final_answer: str = "100",
    final_numeric: Any = 100.0,
    verified: bool = False,
    steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "mode": mode,
        "question": question if question is not None else f"Question for {sample_id}?",
        "final_answer": final_answer,
        "final_numeric": final_numeric,
        "verified": verified,
        "steps": steps or [],
    }


def _build_fixture(
    tmp_path: Path,
    *,
    comparison_commit: str | None = None,
) -> tuple[Path, Path]:
    """Create tiny manifests and read-only archived outputs under tmp_path."""
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)
    outputs_root = tmp_path / "vg_rag_outputs"
    base_dir = outputs_root / BASELINE_COMMIT

    # Historical CSV that must be ignored.
    base_dir.mkdir(parents=True)
    (base_dir / "baseline__qwen3-14b__benchmarks.csv").write_text(
        "dataset,acc\nfinancebench,99.9\n", encoding="utf-8"
    )

    # Distinct baseline correctness per dataset so 302-equivalent vs 202-equivalent differ:
    # financebench: 2/2, finqa: 1/2, lofin: 0/2 -> 3/6 on comparison subset; tatqa: 2/2 -> 5/8 total.
    baseline_correct = {
        "financebench": [True, True],
        "finqa": [True, False],
        "lofin": [False, False],
        "tatqa": [True, True],
    }

    samples_by_ds: dict[str, list[dict[str, Any]]] = {}
    for spec in TINY_SPECS:
        ids = [f"{spec.dataset}_q1", f"{spec.dataset}_q2"]
        (manifests_dir / f"{spec.dataset}_{spec.split}.json").write_text(
            json.dumps(
                {
                    "name": f"{spec.dataset}_{spec.split}",
                    "dataset": spec.dataset,
                    "size": len(ids),
                    "question_ids": ids,
                }
            ),
            encoding="utf-8",
        )
        samples = [_sample_dict(qid, spec.dataset) for qid in ids]
        samples_by_ds[spec.dataset] = samples

        zip_path = base_dir / spec.dataset / "corpus.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(f"{spec.dataset}_{spec.split}.jsonl", _jsonl(samples))
            zf.writestr(f"{spec.dataset}_chunks.jsonl", '{"chunk_id":"c1","text":"t"}\n')
            if spec.dataset == "financebench":
                # Extra dev/test splits must be ignored.
                zf.writestr("financebench_dev.jsonl", '{"bad": true}\n')
                zf.writestr("financebench_test.jsonl", '{"bad": true}\n')

        runs_dir = (
            base_dir / spec.dataset / spec.split / MODEL_DIR / "baseline_suite" / "runs"
        )
        runs_dir.mkdir(parents=True, exist_ok=True)
        stem = build_run_name(spec.dataset, spec.split, "baseline", MODEL)
        trace_rows = [
            _result_dict(
                s["sample_id"],
                mode="baseline",
                question=s["question"],
                final_answer="100" if ok else "0",
                final_numeric=100.0 if ok else 0.0,
            )
            for s, ok in zip(samples, baseline_correct[spec.dataset], strict=True)
        ]
        (runs_dir / f"{stem}.jsonl").write_text(_jsonl(trace_rows), encoding="utf-8")
        # Historical smoke trace must be ignored.
        (runs_dir / f"{stem}__smoke.jsonl").write_text("not json\n", encoding="utf-8")

    if comparison_commit is not None:
        comp_suite = outputs_root / comparison_commit / "comparison_202" / MODEL_DIR
        (comp_suite / "comparison_202.csv").parent.mkdir(parents=True, exist_ok=True)
        (comp_suite / "comparison_202.csv").write_text("method,acc\nhirec,99.9\n", encoding="utf-8")
        (comp_suite / "smoke_1").mkdir(parents=True, exist_ok=True)

        # Outcomes per method over each 2-question dataset:
        # (q1_outcome, q2_outcome) in {"correct", "wrong", "refused"}
        method_patterns = {
            "hirec": ("correct", "refused"),
            "react": ("correct", "wrong"),
            "single_pass_slots": ("wrong", "refused"),
            "vg_rag_t9_n2": ("correct", "correct"),
            "vg_rag_adaptive": ("refused", "refused"),
        }
        specs_map = {spec.dataset: spec for spec in TINY_SPECS}
        for ds in COMPARISON_DATASETS:
            spec = specs_map[ds]
            runs_dir = comp_suite / ds / "runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            for method in COMPARISON_METHODS:
                p1, p2 = method_patterns[method]
                trace_mode = EXPECTED_TRACE_MODES[method]
                rows = []
                for sample, status in zip(samples_by_ds[ds], (p1, p2), strict=True):
                    if status == "correct":
                        row = _result_dict(
                            sample["sample_id"],
                            mode=trace_mode,
                            question=sample["question"],
                            final_answer="100",
                            final_numeric=100.0,
                            verified=True,
                        )
                    elif status == "wrong":
                        row = _result_dict(
                            sample["sample_id"],
                            mode=trace_mode,
                            question=sample["question"],
                            final_answer="5",
                            final_numeric=5.0,
                            verified=True,
                        )
                    else:
                        row = _result_dict(
                            sample["sample_id"],
                            mode=trace_mode,
                            question=sample["question"],
                            final_answer="Insufficient verified evidence.",
                            final_numeric=None,
                            verified=False,
                        )
                    rows.append(row)
                stem = build_run_name(spec.dataset, spec.split, method, MODEL)
                (runs_dir / f"{stem}.jsonl").write_text(_jsonl(rows), encoding="utf-8")

    return outputs_root, manifests_dir


def test_default_constants_cover_302_baseline_and_202_comparison() -> None:
    specs = MOD.BASELINE_SPECS
    assert sum(s.expected_size for s in specs) == 302
    by_name = {s.dataset: s.expected_size for s in specs}
    assert sum(by_name[ds] for ds in COMPARISON_DATASETS) == 202
    assert COMPARISON_METHODS == (
        "hirec",
        "react",
        "single_pass_slots",
        "vg_rag_t9_n2",
        "vg_rag_adaptive",
    )
    assert EXPECTED_TRACE_MODES == {
        "baseline": "baseline",
        "hirec": "hirec",
        "react": "react",
        "single_pass_slots": "single_pass_checked",
        "vg_rag_t9_n2": "verifier_guided",
        "vg_rag_adaptive": "vg_rag_adaptive",
    }


def test_resolve_outputs_root_precedence(tmp_path: Path) -> None:
    cli_dir = tmp_path / "cli_out"
    env_dir = tmp_path / "env_out"
    drive_en = tmp_path / "drive_g"
    drive_vi = tmp_path / "drive_h"
    fake_repo = tmp_path / "workspace" / "vg-rag-financial"
    sibling_dir = tmp_path / "workspace" / "vg_rag_outputs"

    for p in (
        cli_dir,
        env_dir,
        drive_en / "My Drive" / "vg_rag_outputs",
        drive_vi / "Drive của tôi" / "vg_rag_outputs",
        fake_repo,
        sibling_dir,
    ):
        p.mkdir(parents=True)

    # 1. --root takes highest precedence
    assert (
        resolve_outputs_root(
            cli_dir,
            env={"VG_RAG_OUTPUTS": str(env_dir)},
            repo_root=fake_repo,
            drive_roots=[drive_en, drive_vi],
        )
        == cli_dir.resolve()
    )

    # 2. VG_RAG_OUTPUTS takes precedence over Drive and sibling
    assert (
        resolve_outputs_root(
            None,
            env={"VG_RAG_OUTPUTS": str(env_dir)},
            repo_root=fake_repo,
            drive_roots=[drive_en, drive_vi],
        )
        == env_dir.resolve()
    )

    # 3. Auto-discover English Drive, then Vietnamese Drive, then sibling fallback
    assert (
        resolve_outputs_root(None, env={}, repo_root=fake_repo, drive_roots=[drive_en, drive_vi])
        == (drive_en / "My Drive" / "vg_rag_outputs").resolve()
    )
    assert (
        resolve_outputs_root(None, env={}, repo_root=fake_repo, drive_roots=[drive_vi])
        == (drive_vi / "Drive của tôi" / "vg_rag_outputs").resolve()
    )
    assert (
        resolve_outputs_root(None, env={}, repo_root=fake_repo, drive_roots=[])
        == sibling_dir.resolve()
    )

    # 4. Invalid explicit --root or VG_RAG_OUTPUTS fails clearly without falling back
    with pytest.raises(ResultsValidationError, match="--root"):
        resolve_outputs_root(tmp_path / "missing", env={}, repo_root=fake_repo, drive_roots=[])
    with pytest.raises(ResultsValidationError, match="VG_RAG_OUTPUTS"):
        resolve_outputs_root(
            None, env={"VG_RAG_OUTPUTS": str(tmp_path / "missing")}, repo_root=fake_repo, drive_roots=[]
        )
    with pytest.raises(ResultsValidationError, match="Could not locate"):
        resolve_outputs_root(None, env={}, repo_root=tmp_path / "empty" / "repo", drive_roots=[])


def test_validate_baseline_read_only_and_latex_fragment(tmp_path: Path) -> None:
    outputs_root, manifests_dir = _build_fixture(tmp_path)
    before = sorted(p.relative_to(outputs_root) for p in outputs_root.rglob("*"))

    summary = validate_results(
        outputs_root,
        manifests_dir=manifests_dir,
        baseline_specs=TINY_SPECS,
    )
    after = sorted(p.relative_to(outputs_root) for p in outputs_root.rglob("*"))
    assert before == after  # strictly read-only

    assert summary["baseline_total"] == Counts(correct=5, wrong=3, refused=0)
    assert summary["comparison_totals"] is None
    assert summary["available_comparisons"] == []

    console = format_console_summary(summary)
    assert str(outputs_root) in console
    assert "TOTAL" in console
    assert "62.50" in console
    assert "(none)" in console

    tex = render_latex_fragment(summary)
    assert r"\begin{tabular}" in tex
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"\begin{table}" not in tex
    assert r"\caption" not in tex
    assert BASELINE_COMMIT in tex
    assert "Bộ dữ liệu & Đúng & Sai & Từ chối & Tổng & Acc (\\%)" in tex
    assert "Tổng cộng" in tex
    assert r"\textbf{62,50}" in tex
    assert "62.50" not in tex
    assert "So sánh các phương pháp" not in tex


def test_validate_comparison_and_separate_latex_tables(tmp_path: Path) -> None:
    comp_commit = "a1b2c3d4e5f6"
    outputs_root, manifests_dir = _build_fixture(tmp_path, comparison_commit=comp_commit)

    summary = validate_results(
        outputs_root,
        comparison_commit=comp_commit,
        manifests_dir=manifests_dir,
        baseline_specs=TINY_SPECS,
    )
    assert summary["available_comparisons"] == [comp_commit]
    assert summary["baseline_total"] == Counts(correct=5, wrong=3, refused=0)

    comp = summary["comparison_totals"]
    assert comp is not None
    # Matching baseline over only financebench+finqa+lofin (3/6), NOT all 4 datasets (5/8)
    assert comp["baseline"] == Counts(correct=3, wrong=3, refused=0)
    assert comp["hirec"] == Counts(correct=3, wrong=0, refused=3)
    assert comp["react"] == Counts(correct=3, wrong=3, refused=0)
    assert comp["single_pass_slots"] == Counts(correct=0, wrong=3, refused=3)
    assert comp["vg_rag_t9_n2"] == Counts(correct=6, wrong=0, refused=0)
    assert comp["vg_rag_adaptive"] == Counts(correct=0, wrong=0, refused=6)

    tex = render_latex_fragment(summary)
    assert tex.count(r"\begin{tabular}") == 2
    assert r"\begin{table}" not in tex
    assert BASELINE_COMMIT in tex and comp_commit in tex
    assert r"single\_pass\_slots" in tex
    assert r"vg\_rag\_t9\_n2" in tex
    assert r"vg\_rag\_adaptive" in tex
    assert "50,00" in tex and "100,00" in tex and "0,00" in tex
    assert "50.00" not in tex and "100.00" not in tex

    tex_path = tmp_path / "out" / "tables.tex"
    write_text_atomic(tex_path, tex)
    assert tex_path.read_text(encoding="utf-8") == tex
    assert list(tex_path.parent.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("defect", "expected_msg"),
    [
        ("missing_trace", "Missing trace file"),
        ("incomplete_id", "missing 1 ID"),
        ("duplicate_id", "duplicate 1 ID"),
        ("error_answer", "error trace"),
        ("error_step", "error trace"),
        ("question_mismatch", "question mismatch"),
        ("wrong_baseline_mode", "unexpected mode"),
        ("baseline_masquerading_as_comparison", "unexpected mode"),
        ("non_numeric_gold", "non-numeric gold"),
        ("nan_gold", "non-finite gold_numeric"),
        ("bad_comparison_hex", "12-character hex"),
        ("missing_comparison_method", "Missing trace file"),
    ],
)
def test_validation_rejects_defects_and_never_writes_tex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    defect: str,
    expected_msg: str,
) -> None:
    comp_commit = "deadbeef1234"
    outputs_root, manifests_dir = _build_fixture(tmp_path, comparison_commit=comp_commit)

    fb_stem = build_run_name("financebench", "numeric", "baseline", MODEL)
    fb_trace = (
        outputs_root
        / BASELINE_COMMIT
        / "financebench"
        / "numeric"
        / MODEL_DIR
        / "baseline_suite"
        / "runs"
        / f"{fb_stem}.jsonl"
    )
    comp_arg = comp_commit

    if defect == "missing_trace":
        fb_trace.unlink()
    elif defect == "incomplete_id":
        rows = fb_trace.read_text(encoding="utf-8").splitlines()
        fb_trace.write_text(rows[0] + "\n", encoding="utf-8")
    elif defect == "duplicate_id":
        rows = fb_trace.read_text(encoding="utf-8").splitlines()
        fb_trace.write_text("\n".join([rows[0], rows[0]]) + "\n", encoding="utf-8")
    elif defect == "error_answer":
        rows = [json.loads(line) for line in fb_trace.read_text(encoding="utf-8").splitlines()]
        rows[0]["final_answer"] = "ERROR (timeout)"
        fb_trace.write_text(_jsonl(rows), encoding="utf-8")
    elif defect == "error_step":
        rows = [json.loads(line) for line in fb_trace.read_text(encoding="utf-8").splitlines()]
        rows[0]["steps"] = [{"step": 1, "query": "q", "action_taken": "error: boom"}]
        fb_trace.write_text(_jsonl(rows), encoding="utf-8")
    elif defect == "question_mismatch":
        rows = [json.loads(line) for line in fb_trace.read_text(encoding="utf-8").splitlines()]
        rows[0]["question"] = "Different question?"
        fb_trace.write_text(_jsonl(rows), encoding="utf-8")
    elif defect == "wrong_baseline_mode":
        rows = [json.loads(line) for line in fb_trace.read_text(encoding="utf-8").splitlines()]
        rows[0]["mode"] = "react"
        fb_trace.write_text(_jsonl(rows), encoding="utf-8")
    elif defect == "baseline_masquerading_as_comparison":
        vg_stem = build_run_name("financebench", "numeric", "vg_rag_t9_n2", MODEL)
        vg_trace = (
            outputs_root
            / comp_commit
            / "comparison_202"
            / MODEL_DIR
            / "financebench"
            / "runs"
            / f"{vg_stem}.jsonl"
        )
        vg_trace.write_text(fb_trace.read_text(encoding="utf-8"), encoding="utf-8")
    elif defect in ("non_numeric_gold", "nan_gold"):
        zip_path = outputs_root / BASELINE_COMMIT / "financebench" / "corpus.zip"
        s1 = _sample_dict(
            "financebench_q1",
            "financebench",
            gold_answer="Yes" if defect == "non_numeric_gold" else "100",
            gold_numeric=None if defect == "non_numeric_gold" else float("nan"),
        )
        s2 = _sample_dict("financebench_q2", "financebench")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("financebench_numeric.jsonl", _jsonl([s1, s2]))
    elif defect == "bad_comparison_hex":
        comp_arg = "not-12-hex!!"
    elif defect == "missing_comparison_method":
        hirec_stem = build_run_name("lofin", "numeric_50", "hirec", MODEL)
        (
            outputs_root
            / comp_commit
            / "comparison_202"
            / MODEL_DIR
            / "lofin"
            / "runs"
            / f"{hirec_stem}.jsonl"
        ).unlink()

    tex_out = tmp_path / "should_not_exist.tex"
    monkeypatch.setattr(MOD, "MANIFESTS_DIR", manifests_dir)
    monkeypatch.setattr(MOD, "BASELINE_SPECS", TINY_SPECS)

    rc = main(["--root", str(outputs_root), "--comparison", comp_arg, "--tex", str(tex_out)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "ERROR:" in captured.err
    assert expected_msg in captured.err
    assert not tex_out.exists()


def test_cli_main_happy_path_default_no_write_and_optional_tex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    comp_commit = "0123456789ab"
    outputs_root, manifests_dir = _build_fixture(tmp_path, comparison_commit=comp_commit)
    monkeypatch.setattr(MOD, "MANIFESTS_DIR", manifests_dir)
    monkeypatch.setattr(MOD, "BASELINE_SPECS", TINY_SPECS)

    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    rc = main(["--root", str(outputs_root)])
    captured = capsys.readouterr()
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert rc == 0
    assert before == after  # no default writes anywhere
    assert comp_commit in captured.out

    tex_path = tmp_path / "fragment" / "results.tex"
    rc2 = main(["--root", str(outputs_root), "--comparison", comp_commit, "--tex", str(tex_path)])
    captured2 = capsys.readouterr()
    assert rc2 == 0
    assert "Wrote LaTeX fragment" in captured2.out
    tex = tex_path.read_text(encoding="utf-8")
    assert tex.count(r"\begin{tabular}") == 2
    assert comp_commit in tex


def test_cli_main_rejects_unsafe_tex_paths_without_modifying_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    outputs_root, manifests_dir = _build_fixture(tmp_path)
    monkeypatch.setattr(MOD, "MANIFESTS_DIR", manifests_dir)
    monkeypatch.setattr(MOD, "BASELINE_SPECS", TINY_SPECS)

    # 1. Non-.tex file outside source root (e.g. .jsonl / .csv / no extension)
    other_file = tmp_path / "important.jsonl"
    other_file.write_text("keep-me\n", encoding="utf-8")
    rc1 = main(["--root", str(outputs_root), "--tex", str(other_file)])
    err1 = capsys.readouterr().err
    assert rc1 == 1
    assert ".tex file" in err1
    assert other_file.read_text(encoding="utf-8") == "keep-me\n"

    # 2. Source archive inside source root
    corpus_zip = outputs_root / BASELINE_COMMIT / "financebench" / "corpus.zip"
    zip_bytes_before = corpus_zip.read_bytes()
    rc2 = main(["--root", str(outputs_root), "--tex", str(corpus_zip)])
    err2 = capsys.readouterr().err
    assert rc2 == 1
    assert ".tex file" in err2
    assert corpus_zip.read_bytes() == zip_bytes_before

    # 3. A .tex file inside the resolved source root
    inside_tex = outputs_root / BASELINE_COMMIT / "results.tex"
    rc3 = main(["--root", str(outputs_root), "--tex", str(inside_tex)])
    err3 = capsys.readouterr().err
    assert rc3 == 1
    assert "outside the source root" in err3
    assert not inside_tex.exists()

    # 4. Existing directory named *.tex
    dir_tex = tmp_path / "folder.tex"
    dir_tex.mkdir()
    rc4 = main(["--root", str(outputs_root), "--tex", str(dir_tex)])
    err4 = capsys.readouterr().err
    assert rc4 == 1
    assert "directory" in err4


def test_cli_main_exits_nonzero_on_invalid_root_and_does_not_write_tex(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tex_path = tmp_path / "never.tex"
    rc = main(["--root", str(tmp_path / "nope"), "--tex", str(tex_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "ERROR:" in captured.err
    assert not tex_path.exists()


def test_latex_escape_handles_special_chars() -> None:
    escaped = latex_escape(r"a_b & c% $1 #2 {x} ~ ^ \z")
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\$" in escaped
    assert r"\#" in escaped
    assert r"\{" in escaped and r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textbackslash{}" in escaped
