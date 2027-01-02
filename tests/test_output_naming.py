"""Unit tests for canonical production output naming and report metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vg_rag.eval import (
    build_comparison_report_name,
    build_run_name,
    format_display_labels,
    infer_split_from_eval_path,
    parse_run_name,
    run_evaluation,
    sanitize_slug,
)
from vg_rag.schemas import EvalSample, RAGResult


def test_sanitize_slug_rules() -> None:
    assert sanitize_slug("FinanceBench", allow_underscore=True) == "financebench"
    assert sanitize_slug("single__pass__slots", allow_underscore=True) == "single_pass_slots"
    assert sanitize_slug("qwen3:14b", allow_underscore=False) == "qwen3-14b"
    assert sanitize_slug("gemini/3.5_flash lite", allow_underscore=False) == "gemini-3.5-flash-lite"
    assert sanitize_slug("numeric_50", allow_underscore=True) == "numeric_50"
    with pytest.raises(ValueError):
        sanitize_slug(":::")


def test_infer_split_from_eval_path() -> None:
    assert infer_split_from_eval_path("data/eval/financebench_numeric.jsonl", "financebench") == "numeric"
    assert infer_split_from_eval_path("data/eval/lofin_numeric_50.jsonl", "lofin") == "numeric_50"
    assert infer_split_from_eval_path("data/eval/custom_set.jsonl", "financebench") == "custom_set"


def test_build_and_parse_run_name() -> None:
    name = build_run_name("FinanceBench", "numeric", "single_pass_slots", "qwen3:14b")
    assert name == "financebench__numeric__single_pass_slots__qwen3-14b"
    assert parse_run_name(name) == {
        "dataset": "financebench",
        "split": "numeric",
        "method": "single_pass_slots",
        "model": "qwen3-14b",
        "tag": None,
    }

    tagged = build_run_name("lofin", "numeric_50", "react", "qwen3:14b", tag="smoke_1")
    assert tagged == "lofin__numeric_50__react__qwen3-14b__smoke-1"
    assert parse_run_name(tagged) == {
        "dataset": "lofin",
        "split": "numeric_50",
        "method": "react",
        "model": "qwen3-14b",
        "tag": "smoke-1",
    }

    assert parse_run_name("baseline_dev10") is None


def test_build_comparison_report_name() -> None:
    assert (
        build_comparison_report_name("financebench", "eval", "qwen3:14b")
        == "comparison__financebench__eval__qwen3-14b.md"
    )
    assert (
        build_comparison_report_name("financebench", "numeric", "qwen3:14b", tag="pilot")
        == "comparison__financebench__numeric__qwen3-14b__pilot.md"
    )


def test_format_display_labels() -> None:
    same_ctx = [
        "financebench__numeric__baseline__qwen3-14b",
        "financebench__numeric__vg_rag__qwen3-14b",
        "financebench__numeric__vg_rag__qwen3-14b__loose",
    ]
    assert format_display_labels(same_ctx) == ["baseline", "vg_rag", "vg_rag__loose"]

    diff_ctx = [
        "financebench__numeric__baseline__qwen3-14b",
        "financebench__numeric__baseline__qwen3-4b",
    ]
    assert format_display_labels(diff_ctx) == diff_ctx

    legacy = ["numeric_baseline", "numeric_vg_rag"]
    assert format_display_labels(legacy, strip_prefix="numeric_") == ["baseline", "vg_rag"]


class _StaticPipe:
    def __init__(self, mode: str, verified: bool = False) -> None:
        self._mode = mode
        self._verified = verified

    def run(self, question: str, sample_id: str = "", **kwargs: Any) -> RAGResult:
        return RAGResult(
            sample_id=sample_id,
            mode=self._mode,
            question=question,
            final_answer="10",
            final_numeric=10.0,
            verified=self._verified,
        )


def test_run_evaluation_writes_metadata_selective_and_clean_markdown(tmp_path: Path) -> None:
    samples = [
        EvalSample(
            sample_id="s1",
            dataset="financebench",
            question="Q1?",
            gold_answer="10",
            gold_numeric=10.0,
        )
    ]

    base_name = build_run_name("financebench", "numeric", "baseline", "qwen3:14b")
    run_evaluation(
        pipeline=_StaticPipe("baseline", verified=False),
        samples=samples,
        run_name=base_name,
        outputs_dir=tmp_path,
        show_progress=False,
        resume=False,
        run_metadata={
            "dataset": "financebench",
            "split": "numeric",
            "method": "baseline",
            "model": "qwen3:14b",
            "tag": None,
        },
    )

    base_json = json.loads((tmp_path / "reports" / f"{base_name}.json").read_text(encoding="utf-8"))
    assert base_json["numeric_accuracy"] == pytest.approx(1.0)
    assert base_json["selective"]["coverage"] == pytest.approx(1.0)
    assert base_json["selective"]["selective_accuracy"] == pytest.approx(1.0)
    assert base_json["run_metadata"]["run_name"] == base_name
    assert base_json["run_metadata"]["model"] == "qwen3:14b"
    assert "generated_at_utc" in base_json["run_metadata"]
    assert "tag" not in base_json["run_metadata"]

    base_md = (tmp_path / "reports" / f"{base_name}.md").read_text(encoding="utf-8")
    assert "| Dataset | `financebench` |" in base_md
    assert "| Model | `qwen3:14b` |" in base_md
    assert "| Coverage (Cov) | 100.0% |" in base_md
    assert "Initial Rule Violation Counts" not in base_md

    vg_name = build_run_name("financebench", "numeric", "vg_rag", "qwen3:14b")
    run_evaluation(
        pipeline=_StaticPipe("vg_rag", verified=True),
        samples=samples,
        run_name=vg_name,
        outputs_dir=tmp_path,
        show_progress=False,
        resume=False,
    )
    vg_md = (tmp_path / "reports" / f"{vg_name}.md").read_text(encoding="utf-8")
    assert "## Initial Rule Violation Counts (Step 1)" in vg_md
