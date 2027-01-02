"""Offline read-only validator and LaTeX fragment exporter for VG-RAG benchmark results."""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import os
import re
import string
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from vg_rag.eval.selective import outcome
from vg_rag.naming import build_run_name
from vg_rag.schemas import EvalSample, RAGResult

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS_DIR = REPO_ROOT / "data" / "eval" / "fixed_sets"
BASELINE_COMMIT = "721b1fa97a98"
MODEL = "qwen3:14b"
MODEL_DIR = MODEL.replace(":", "_").replace("/", "_")
DRIVE_SUBDIRS: tuple[str, ...] = (
    "My Drive/vg_rag_outputs",
    "Drive của tôi/vg_rag_outputs",
)
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{12}$")

_LATEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)


class ResultsValidationError(RuntimeError):
    """Raised when archived manifests, eval samples, or trace files fail strict validation."""


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    split: str
    expected_size: int
    label: str


@dataclass(frozen=True)
class Counts:
    correct: int
    wrong: int
    refused: int

    @property
    def total(self) -> int:
        return self.correct + self.wrong + self.refused

    @property
    def acc_pct(self) -> float:
        return (100.0 * self.correct / self.total) if self.total else 0.0

    def __add__(self, other: Counts) -> Counts:
        return Counts(
            correct=self.correct + other.correct,
            wrong=self.wrong + other.wrong,
            refused=self.refused + other.refused,
        )


BASELINE_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec("financebench", "numeric", 52, "FinanceBench"),
    DatasetSpec("finqa", "test_100", 100, "FinQA"),
    DatasetSpec("lofin", "numeric_50", 50, "LOFin"),
    DatasetSpec("tatqa", "test_100", 100, "TAT-QA"),
)
COMPARISON_DATASETS: tuple[str, ...] = ("financebench", "finqa", "lofin")
COMPARISON_METHODS: tuple[str, ...] = (
    "hirec",
    "react",
    "single_pass_slots",
    "vg_rag_t9_n2",
    "vg_rag_adaptive",
)
EXPECTED_TRACE_MODES: dict[str, str] = {
    "baseline": "baseline",
    "hirec": "hirec",
    "react": "react",
    "single_pass_slots": "single_pass_checked",
    "vg_rag_t9_n2": "verifier_guided",
    "vg_rag_adaptive": "vg_rag_adaptive",
}


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text."""
    return text.translate(_LATEX_ESCAPES)


def _windows_drive_roots() -> list[Path]:
    if os.name != "nt":
        return []
    try:
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
    except Exception:
        return [Path(f"{letter}:/") for letter in string.ascii_uppercase]
    return [
        Path(f"{letter}:/")
        for idx, letter in enumerate(string.ascii_uppercase)
        if bitmask & (1 << idx)
    ]


def resolve_outputs_root(
    cli_root: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
    drive_roots: Sequence[Path] | None = None,
) -> Path:
    """Locate the read-only outputs root via --root, VG_RAG_OUTPUTS, Google Drive, or sibling."""
    if cli_root is not None and str(cli_root).strip():
        path = Path(cli_root)
        if not path.is_dir():
            raise ResultsValidationError(f"--root directory does not exist: {path}")
        return path.resolve()

    env_map = os.environ if env is None else env
    env_root = env_map.get("VG_RAG_OUTPUTS", "").strip()
    if env_root:
        path = Path(env_root)
        if not path.is_dir():
            raise ResultsValidationError(f"VG_RAG_OUTPUTS directory does not exist: {path}")
        return path.resolve()

    roots = list(drive_roots) if drive_roots is not None else _windows_drive_roots()
    for drive in roots:
        for rel in DRIVE_SUBDIRS:
            candidate = drive / rel
            try:
                if candidate.is_dir():
                    return candidate.resolve()
            except OSError:
                continue

    sibling = repo_root.parent / "vg_rag_outputs"
    try:
        if sibling.is_dir():
            return sibling.resolve()
    except OSError:
        pass

    raise ResultsValidationError(
        "Could not locate vg_rag_outputs via --root, VG_RAG_OUTPUTS, mounted Google Drive "
        f"({', '.join(DRIVE_SUBDIRS)}), or sibling fallback ({sibling})."
    )


def list_comparison_commits(outputs_root: Path) -> list[str]:
    """Return sorted 12-hex commit directories that contain a comparison_202 folder."""
    commits: list[str] = []
    for entry in sorted(outputs_root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir() and COMMIT_RE.fullmatch(entry.name):
            if (entry / "comparison_202").is_dir():
                commits.append(entry.name)
    return commits


def _check_id_match(label: str, expected_ids: list[str], seen_counts: Counter[str]) -> None:
    expected_set = set(expected_ids)
    missing = [qid for qid in expected_ids if qid not in seen_counts]
    extra = sorted(qid for qid in seen_counts if qid not in expected_set)
    repeated = sorted(qid for qid, count in seen_counts.items() if count > 1)
    problems: list[str] = []
    if missing:
        problems.append(f"missing {len(missing)} ID(s) (e.g. {missing[:5]})")
    if extra:
        problems.append(f"extra {len(extra)} ID(s) (e.g. {extra[:5]})")
    if repeated:
        problems.append(f"duplicate {len(repeated)} ID(s) (e.g. {repeated[:5]})")
    if problems:
        raise ResultsValidationError(f"{label}: ID mismatch — {'; '.join(problems)}.")


def load_manifest_ids(spec: DatasetSpec, manifests_dir: Path = MANIFESTS_DIR) -> list[str]:
    """Load and validate exact question IDs from a tracked fixed-set manifest."""
    path = manifests_dir / f"{spec.dataset}_{spec.split}.json"
    if not path.is_file():
        raise ResultsValidationError(f"Missing manifest: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultsValidationError(f"Failed to read manifest {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ResultsValidationError(f"Manifest {path} must be a JSON object.")

    qids = raw.get("question_ids")
    if not isinstance(qids, list) or not qids:
        raise ResultsValidationError(f"Manifest {path} has empty or invalid question_ids.")
    if any(not isinstance(q, str) or not q.strip() for q in qids):
        raise ResultsValidationError(f"Manifest {path} contains invalid or empty question_id.")

    counts = Counter(qids)
    dups = sorted(q for q, n in counts.items() if n > 1)
    if dups:
        raise ResultsValidationError(f"Manifest {path} contains duplicate IDs: {dups[:5]}")

    declared = raw.get("size")
    if declared is not None:
        if isinstance(declared, bool) or not isinstance(declared, int) or declared != len(qids):
            raise ResultsValidationError(
                f"Manifest {path} size ({declared!r}) != len(question_ids) ({len(qids)})."
            )
    if len(qids) != spec.expected_size:
        raise ResultsValidationError(
            f"Manifest {path} has {len(qids)} IDs, expected {spec.expected_size}."
        )
    return qids


def load_eval_samples_from_zip(
    archive_path: Path,
    spec: DatasetSpec,
    manifest_ids: list[str],
) -> dict[str, EvalSample]:
    """Read and validate EvalSample rows directly from corpus.zip in memory."""
    if not archive_path.is_file():
        raise ResultsValidationError(f"Missing corpus archive: {archive_path}")

    target_name = f"{spec.dataset}_{spec.split}.jsonl"
    try:
        zf_ctx = zipfile.ZipFile(archive_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ResultsValidationError(f"Invalid zip archive {archive_path}: {exc}") from exc

    samples: dict[str, EvalSample] = {}
    seen_counts: Counter[str] = Counter()
    with zf_ctx as zf:
        matches = [
            info.filename
            for info in zf.infolist()
            if not info.is_dir()
            and "__MACOSX" not in PurePosixPath(info.filename.replace("\\", "/")).parts
            and "qdrant" not in PurePosixPath(info.filename.replace("\\", "/")).parts
            and PurePosixPath(info.filename.replace("\\", "/")).parts[-1] == target_name
        ]
        if len(matches) != 1:
            raise ResultsValidationError(
                f"{archive_path}: expected 1 '{target_name}' member, found {matches}."
            )
        member = matches[0]
        with zf.open(member, "r") as raw_stream:
            with io.TextIOWrapper(raw_stream, encoding="utf-8") as text_stream:
                for line_no, raw_line in enumerate(text_stream, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        sample = EvalSample.model_validate_json(line)
                    except (PydanticValidationError, ValueError) as exc:
                        raise ResultsValidationError(
                            f"{archive_path}:{member} line {line_no}: invalid EvalSample ({exc})."
                        ) from exc
                    if not sample.sample_id.strip():
                        raise ResultsValidationError(
                            f"{archive_path}:{member} line {line_no}: empty sample_id."
                        )
                    if not sample.question.strip():
                        raise ResultsValidationError(
                            f"{archive_path}:{member} line {line_no}: empty question for {sample.sample_id}."
                        )
                    if sample.gold_numeric is not None and not math.isfinite(sample.gold_numeric):
                        raise ResultsValidationError(
                            f"{archive_path}:{member} line {line_no}: non-finite gold_numeric for {sample.sample_id}."
                        )
                    seen_counts[sample.sample_id] += 1
                    samples[sample.sample_id] = sample

    _check_id_match(f"{archive_path}:{target_name}", manifest_ids, seen_counts)
    return samples


def _is_error_result(result: RAGResult) -> bool:
    if result.final_answer.startswith("ERROR ("):
        return True
    return any(step.action_taken.startswith("error:") for step in result.steps)


def validate_and_score_trace(
    trace_path: Path,
    manifest_ids: list[str],
    samples: Mapping[str, EvalSample],
    *,
    expected_mode: str,
) -> Counts:
    """Strictly validate a trace JSONL against manifest IDs, expected mode, and EvalSamples."""
    if not trace_path.is_file():
        raise ResultsValidationError(f"Missing trace file: {trace_path}")

    results: dict[str, RAGResult] = {}
    seen_counts: Counter[str] = Counter()
    error_ids: list[str] = []

    try:
        with trace_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    result = RAGResult.model_validate_json(line)
                except (PydanticValidationError, ValueError) as exc:
                    raise ResultsValidationError(
                        f"{trace_path} line {line_no}: invalid RAGResult ({exc})."
                    ) from exc
                if not result.sample_id.strip():
                    raise ResultsValidationError(f"{trace_path} line {line_no}: empty sample_id.")
                if result.mode != expected_mode:
                    raise ResultsValidationError(
                        f"{trace_path} line {line_no}: unexpected mode {result.mode!r} for "
                        f"{result.sample_id} (expected {expected_mode!r})."
                    )
                if result.final_numeric is not None and not math.isfinite(result.final_numeric):
                    raise ResultsValidationError(
                        f"{trace_path} line {line_no}: non-finite final_numeric for {result.sample_id}."
                    )
                if _is_error_result(result):
                    error_ids.append(result.sample_id)
                seen_counts[result.sample_id] += 1
                results[result.sample_id] = result
    except (OSError, UnicodeDecodeError) as exc:
        raise ResultsValidationError(f"Failed to read trace {trace_path}: {exc}") from exc

    _check_id_match(str(trace_path), manifest_ids, seen_counts)
    if error_ids:
        raise ResultsValidationError(
            f"{trace_path}: contains {len(error_ids)} error trace(s) (e.g. {error_ids[:5]})."
        )

    correct = wrong = refused = 0
    for qid in manifest_ids:
        sample = samples[qid]
        result = results[qid]
        if result.question != sample.question:
            raise ResultsValidationError(
                f"{trace_path}: question mismatch for {qid}."
            )
        ended = outcome(sample, result)
        if ended == "correct":
            correct += 1
        elif ended == "wrong":
            wrong += 1
        elif ended == "refused":
            refused += 1
        else:
            raise ResultsValidationError(
                f"{trace_path}: non-numeric gold answer for {qid} ({sample.gold_answer!r})."
            )
    return Counts(correct=correct, wrong=wrong, refused=refused)


def validate_results(
    outputs_root: Path,
    *,
    comparison_commit: str | None = None,
    manifests_dir: Path | None = None,
    baseline_specs: Sequence[DatasetSpec] | None = None,
    comparison_datasets: Sequence[str] = COMPARISON_DATASETS,
    comparison_methods: Sequence[str] = COMPARISON_METHODS,
    baseline_commit: str = BASELINE_COMMIT,
    model: str = MODEL,
) -> dict[str, Any]:
    """Validate full baseline and optional comparison suite; return computed counts."""
    resolved_manifests = MANIFESTS_DIR if manifests_dir is None else manifests_dir
    resolved_specs = BASELINE_SPECS if baseline_specs is None else baseline_specs
    model_dir = model.replace(":", "_").replace("/", "_")
    norm_comparison: str | None = None
    if comparison_commit is not None:
        cleaned = comparison_commit.strip().lower()
        if not COMMIT_RE.fullmatch(cleaned):
            raise ResultsValidationError(
                f"--comparison must be a 12-character hex commit prefix, got {comparison_commit!r}."
            )
        norm_comparison = cleaned

    specs_by_name = {spec.dataset: spec for spec in resolved_specs}
    manifest_ids_by_ds: dict[str, list[str]] = {}
    samples_by_ds: dict[str, dict[str, EvalSample]] = {}
    baseline_by_ds: dict[str, Counts] = {}

    for spec in resolved_specs:
        mids = load_manifest_ids(spec, manifests_dir=resolved_manifests)
        archive = outputs_root / baseline_commit / spec.dataset / "corpus.zip"
        samples = load_eval_samples_from_zip(archive, spec, mids)
        stem = build_run_name(spec.dataset, spec.split, "baseline", model)
        trace = (
            outputs_root
            / baseline_commit
            / spec.dataset
            / spec.split
            / model_dir
            / "baseline_suite"
            / "runs"
            / f"{stem}.jsonl"
        )
        counts = validate_and_score_trace(
            trace, mids, samples, expected_mode=EXPECTED_TRACE_MODES["baseline"]
        )
        manifest_ids_by_ds[spec.dataset] = mids
        samples_by_ds[spec.dataset] = samples
        baseline_by_ds[spec.dataset] = counts

    baseline_total = sum(baseline_by_ds.values(), Counts(0, 0, 0))

    comparison_totals: dict[str, Counts] | None = None
    if norm_comparison is not None:
        comp_dir = outputs_root / norm_comparison / "comparison_202" / model_dir
        if not comp_dir.is_dir():
            raise ResultsValidationError(f"Comparison suite directory not found: {comp_dir}")

        comp_baseline = sum((baseline_by_ds[ds] for ds in comparison_datasets), Counts(0, 0, 0))
        comparison_totals = {"baseline": comp_baseline}
        for method in comparison_methods:
            expected_mode = EXPECTED_TRACE_MODES.get(method)
            if expected_mode is None:
                raise ResultsValidationError(f"Unknown comparison method: {method!r}.")
            method_total = Counts(0, 0, 0)
            for ds in comparison_datasets:
                spec = specs_by_name[ds]
                stem = build_run_name(spec.dataset, spec.split, method, model)
                trace = comp_dir / ds / "runs" / f"{stem}.jsonl"
                method_total = method_total + validate_and_score_trace(
                    trace,
                    manifest_ids_by_ds[ds],
                    samples_by_ds[ds],
                    expected_mode=expected_mode,
                )
            comparison_totals[method] = method_total

    return {
        "outputs_root": outputs_root,
        "model": model,
        "baseline_commit": baseline_commit,
        "comparison_commit": norm_comparison,
        "baseline_specs": list(resolved_specs),
        "baseline_by_dataset": baseline_by_ds,
        "baseline_total": baseline_total,
        "comparison_datasets": list(comparison_datasets),
        "comparison_totals": comparison_totals,
        "available_comparisons": list_comparison_commits(outputs_root),
    }


def _fmt_counts_row(label: str, c: Counts, *, bold: bool = False) -> str:
    acc_vi = f"{c.acc_pct:.2f}".replace(".", ",")
    cells = [label, str(c.correct), str(c.wrong), str(c.refused), str(c.total), acc_vi]
    if bold:
        cells = [f"\\textbf{{{cell}}}" for cell in cells]
    return " & ".join(cells) + r" \\"


def render_latex_fragment(summary: Mapping[str, Any]) -> str:
    """Render self-contained booktabs tabular fragment(s) (no floats, <= 14cm wide)."""
    specs: list[DatasetSpec] = summary["baseline_specs"]
    baseline_by_ds: Mapping[str, Counts] = summary["baseline_by_dataset"]
    baseline_total: Counts = summary["baseline_total"]
    baseline_commit: str = summary["baseline_commit"]
    comparison_commit: str | None = summary["comparison_commit"]
    comparison_totals: Mapping[str, Counts] | None = summary["comparison_totals"]
    model_esc = latex_escape(str(summary["model"]))
    base_rev_esc = latex_escape(baseline_commit)

    lines = [
        f"% Tự động sinh bởi scripts/18_results.py (baseline={baseline_commit}"
        + (f", comparison={comparison_commit}" if comparison_commit else "")
        + ")",
        f"\\noindent\\textbf{{Kết quả baseline trên {baseline_total.total} câu hỏi định lượng}}",
        r"\par\smallskip",
        r"{\small\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Bộ dữ liệu & Đúng & Sai & Từ chối & Tổng & Acc (\%) \\",
        r"\midrule",
    ]
    for spec in specs:
        row_label = f"{latex_escape(spec.label)} ({latex_escape(spec.split)})"
        lines.append(_fmt_counts_row(row_label, baseline_by_ds[spec.dataset]))
    lines.extend(
        [
            r"\midrule",
            _fmt_counts_row("Tổng cộng", baseline_total, bold=True),
            r"\bottomrule",
            r"\end{tabular}}",
            f"\\par\\smallskip\\noindent{{\\footnotesize Nguồn: mô hình \\texttt{{{model_esc}}}, phiên bản baseline \\texttt{{{base_rev_esc}}}.}}",
        ]
    )

    if comparison_commit is not None and comparison_totals is not None:
        comp_rev_esc = latex_escape(comparison_commit)
        comp_ds_labels = ", ".join(
            latex_escape(spec.label)
            for spec in specs
            if spec.dataset in summary["comparison_datasets"]
        )
        comp_total_n = comparison_totals["baseline"].total
        lines.extend(
            [
                "",
                r"\par\medskip",
                f"\\noindent\\textbf{{So sánh các phương pháp trên {comp_total_n} câu hỏi ({comp_ds_labels})}}",
                r"\par\smallskip",
                r"{\small\setlength{\tabcolsep}{5pt}",
                r"\begin{tabular}{@{}lrrrrr@{}}",
                r"\toprule",
                r"Phương pháp & Đúng & Sai & Từ chối & Tổng & Acc (\%) \\",
                r"\midrule",
            ]
        )
        for method, counts in comparison_totals.items():
            lines.append(_fmt_counts_row(f"\\texttt{{{latex_escape(method)}}}", counts))
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}}",
                (
                    f"\\par\\smallskip\\noindent{{\\footnotesize Nguồn: mô hình \\texttt{{{model_esc}}}; "
                    f"baseline \\texttt{{{base_rev_esc}}}; đối sánh \\texttt{{{comp_rev_esc}}}.}}"
                ),
            ]
        )

    return "\n".join(lines) + "\n"


def validate_tex_output_path(tex_path: str | Path, outputs_root: Path) -> Path:
    """Require a .tex output file strictly outside the resolved read-only source root."""
    raw = str(tex_path).strip()
    if not raw:
        raise ResultsValidationError("--tex path must not be empty.")
    resolved_tex = Path(raw).resolve()
    resolved_root = outputs_root.resolve()
    if resolved_tex.suffix.lower() != ".tex":
        raise ResultsValidationError(
            f"--tex must point to a .tex file, got {resolved_tex}."
        )
    if resolved_tex.is_dir():
        raise ResultsValidationError(
            f"--tex path is a directory, not a file: {resolved_tex}."
        )
    if resolved_tex == resolved_root or resolved_tex.is_relative_to(resolved_root):
        raise ResultsValidationError(
            f"--tex path must be outside the source root ({resolved_root}): {resolved_tex}."
        )
    return resolved_tex


def write_text_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def format_console_summary(summary: Mapping[str, Any]) -> str:
    """Format human-readable validation summary for stdout."""
    specs: list[DatasetSpec] = summary["baseline_specs"]
    baseline_by_ds: Mapping[str, Counts] = summary["baseline_by_dataset"]
    baseline_total: Counts = summary["baseline_total"]
    avail: list[str] = summary["available_comparisons"]

    lines = [
        f"Source: {summary['outputs_root']}",
        f"Baseline ({summary['baseline_commit']} | {summary['model']}):",
        f"  {'Dataset':<22} {'Correct':>7} {'Wrong':>7} {'Refused':>7} {'Total':>7} {'Acc%':>7}",
    ]
    for spec in specs:
        c = baseline_by_ds[spec.dataset]
        name = f"{spec.dataset}/{spec.split}"
        lines.append(
            f"  {name:<22} {c.correct:>7} {c.wrong:>7} {c.refused:>7} {c.total:>7} {c.acc_pct:>7.2f}"
        )
    lines.append(
        f"  {'TOTAL':<22} {baseline_total.correct:>7} {baseline_total.wrong:>7} "
        f"{baseline_total.refused:>7} {baseline_total.total:>7} {baseline_total.acc_pct:>7.2f}"
    )
    lines.append(
        "Available comparison commits: " + (", ".join(avail) if avail else "(none)")
    )

    comparison_totals: Mapping[str, Counts] | None = summary["comparison_totals"]
    if summary["comparison_commit"] and comparison_totals is not None:
        comp_n = comparison_totals["baseline"].total
        lines.append(
            f"Comparison ({summary['comparison_commit']} vs baseline {summary['baseline_commit']} | {comp_n} questions):"
        )
        lines.append(
            f"  {'Method':<22} {'Correct':>7} {'Wrong':>7} {'Refused':>7} {'Total':>7} {'Acc%':>7}"
        )
        for method, c in comparison_totals.items():
            lines.append(
                f"  {method:<22} {c.correct:>7} {c.wrong:>7} {c.refused:>7} {c.total:>7} {c.acc_pct:>7.2f}"
            )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate archived VG-RAG baseline/comparison traces and optionally emit LaTeX tabulars."
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Path to vg_rag_outputs (overrides VG_RAG_OUTPUTS and auto-discovery).",
    )
    parser.add_argument(
        "--comparison",
        default=None,
        help="Optional 12-hex commit prefix to validate the 5 comparison methods on 202 IDs.",
    )
    parser.add_argument(
        "--tex",
        default=None,
        help="Optional output path to atomically write a UTF-8 LaTeX booktabs fragment after validation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    try:
        outputs_root = resolve_outputs_root(args.root)
        tex_path = (
            validate_tex_output_path(args.tex, outputs_root) if args.tex is not None else None
        )
        summary = validate_results(outputs_root, comparison_commit=args.comparison)
    except ResultsValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_console_summary(summary))
    if tex_path is not None:
        try:
            write_text_atomic(tex_path, render_latex_fragment(summary))
        except OSError as exc:
            print(f"ERROR: Failed to write LaTeX fragment {tex_path}: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote LaTeX fragment: {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
