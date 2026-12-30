"""Evaluation runner saving JSONL traces, summary JSON, and Markdown comparison tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from tqdm import tqdm

from vg_rag.schemas import EvalSample, RAGResult

from .metrics import summarize_results


class PipelineProtocol(Protocol):
    def run(self, question: str, sample_id: str = "", **kwargs: Any) -> RAGResult: ...


def save_results_jsonl(results: list[RAGResult], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for res in results:
            fh.write(res.model_dump_json() + "\n")


def load_results_jsonl(path: str | Path) -> list[RAGResult]:
    in_path = Path(path)
    results: list[RAGResult] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                results.append(RAGResult.model_validate_json(line))
    return results


def format_summary_markdown(summary: dict[str, Any], title: str = "Evaluation Summary") -> str:
    acc = summary.get("numeric_accuracy")
    rec = summary.get("mean_evidence_recall")
    acc_str = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "N/A"
    rec_str = f"{rec * 100:.2f}%" if isinstance(rec, (int, float)) else "N/A"
    pass_str = f"{summary.get('verified_pass_rate', 0.0) * 100:.2f}%"
    corr_str = f"{summary.get('self_correction_rate', 0.0) * 100:.2f}%"
    viol = summary.get("initial_violation_counts", {})

    lines = [
        f"# {title}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Mode | `{summary.get('mode', 'unknown')}` |",
        f"| Total samples | {summary.get('total_samples', 0)} |",
        f"| Numerical Accuracy | {acc_str} |",
        f"| Mean Evidence Recall | {rec_str} |",
        f"| Verified Pass Rate | {pass_str} |",
        f"| Self-Correction Rate | {corr_str} |",
        f"| Avg Steps | {summary.get('avg_steps', 0.0):.2f} |",
        f"| Avg Latency (s) | {summary.get('avg_latency_seconds', 0.0):.2f} |",
        "",
        "## Initial Rule Violation Counts (Step 1)",
        "",
        "| Rule | Count |",
        "|---|---|",
    ]
    for rule_id in ("R1", "R2", "R3", "R4", "R5"):
        lines.append(f"| {rule_id} | {viol.get(rule_id, 0)} |")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    pipeline: PipelineProtocol,
    samples: list[EvalSample],
    run_name: str,
    outputs_dir: str | Path = "outputs",
    show_progress: bool = True,
    resume: bool = True,
) -> tuple[list[RAGResult], dict[str, Any]]:
    """Run a pipeline across evaluation samples with incremental JSONL checkpointing & resume."""
    out_root = Path(outputs_dir)
    trace_path = out_root / "runs" / f"{run_name}.jsonl"
    report_json_path = out_root / "reports" / f"{run_name}.json"
    report_md_path = out_root / "reports" / f"{run_name}.md"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    completed_by_id: dict[str, RAGResult] = {}
    if resume and trace_path.exists():
        for prev in load_results_jsonl(trace_path):
            if prev.sample_id:
                completed_by_id[prev.sample_id] = prev

    iterator = tqdm(samples, desc=f"Evaluating {run_name}") if show_progress else samples
    results: list[RAGResult] = []
    mode = "a" if (resume and trace_path.exists() and completed_by_id) else "w"
    with trace_path.open(mode, encoding="utf-8") as fh:
        for sample in iterator:
            if sample.sample_id in completed_by_id:
                results.append(completed_by_id[sample.sample_id])
                continue
            kwargs: dict[str, Any] = {}
            if hasattr(pipeline, "verifier"):
                kwargs["known_company"] = sample.company
            res = pipeline.run(question=sample.question, sample_id=sample.sample_id, **kwargs)
            fh.write(res.model_dump_json() + "\n")
            fh.flush()
            results.append(res)

    summary = summarize_results(samples, results)

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    report_md_path.write_text(format_summary_markdown(summary, title=f"Run: {run_name}"), encoding="utf-8")
    return results, summary


def compare_runs(
    run_paths: list[str | Path],
    samples: list[EvalSample],
) -> str:
    """Build a Markdown comparison table across multiple JSONL run traces."""
    header = (
        "| Run | Mode | Samples | Num Acc | Evid Recall | Pass Rate | Self-Corr | Avg Steps | Avg Lat (s) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for path in run_paths:
        p = Path(path)
        results = load_results_jsonl(p)
        s = summarize_results(samples, results)
        acc = f"{s['numeric_accuracy'] * 100:.2f}%" if isinstance(s.get("numeric_accuracy"), float) else "N/A"
        rec = (
            f"{s['mean_evidence_recall'] * 100:.2f}%"
            if isinstance(s.get("mean_evidence_recall"), float)
            else "N/A"
        )
        rows.append(
            f"| `{p.stem}` | `{s.get('mode', '-')}` | {s.get('total_samples', 0)} | "
            f"{acc} | {rec} | {s.get('verified_pass_rate', 0.0) * 100:.2f}% | "
            f"{s.get('self_correction_rate', 0.0) * 100:.2f}% | "
            f"{s.get('avg_steps', 0.0):.2f} | {s.get('avg_latency_seconds', 0.0):.2f} |"
        )
    return "\n".join(rows) + "\n"
