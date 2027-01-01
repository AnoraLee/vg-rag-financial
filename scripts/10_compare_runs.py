"""Compare saved runs question by question. No model is called.

For every question with a numeric gold answer it prints how each run ended:
C (answered and correct), W (answered and wrong), R (refused), - (not in that run).
Below it comes the Cov, Acc and SelAcc table of the same runs.
With --compact it prints only one line of those marks per run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vg_rag.config import load_config
from vg_rag.eval import format_display_labels, load_results_jsonl
from vg_rag.eval.selective import (
    format_outcome_line,
    format_outcome_matrix,
    format_selective_table,
    selective_summary,
)
from vg_rag.ingestion import load_eval_samples_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-question outcome of saved runs.")
    parser.add_argument("--dataset", default="financebench")
    parser.add_argument("--eval-file", default=None)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Paths to JSONL trace files under outputs/runs/.",
    )
    parser.add_argument("--strip-prefix", default="", help="Text to drop from the run names.")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print one line of marks per run (numeric questions in file order) and stop.",
    )
    parser.add_argument("--output", default=None, help="Optional Markdown output path.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(base_config_path=args.base_config)
    eval_path = (
        Path(args.eval_file)
        if args.eval_file
        else Path(cfg.paths.eval_data) / f"{args.dataset}_eval.jsonl"
    )
    samples = load_eval_samples_jsonl(eval_path)

    stems = [Path(run_path).stem for run_path in args.runs]
    labels = format_display_labels(stems, strip_prefix=args.strip_prefix)
    runs = [
        (label, load_results_jsonl(Path(run_path)))
        for label, run_path in zip(labels, args.runs, strict=True)
    ]

    if args.compact:
        for name, results in runs:
            print(f"{name}: {format_outcome_line(samples, results)}")
        return

    matrix = format_outcome_matrix(samples, runs)
    table = format_selective_table([(n, selective_summary(samples, r)) for n, r in runs])
    text = (
        "C = answered and correct, W = answered and wrong, R = refused, - = not run\n\n"
        + matrix
        + "\n"
        + table
    )
    print(text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# Runs compared question by question\n\n" + text, encoding="utf-8")
        print(f"[10] Wrote comparison -> {out_path}")


if __name__ == "__main__":
    main()
