"""Compare saved JSONL run traces and output a Markdown benchmark table."""

from __future__ import annotations

import argparse
from pathlib import Path

from vg_rag.config import load_config
from vg_rag.eval import compare_runs
from vg_rag.ingestion import load_eval_samples_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare one or more evaluation run traces.")
    parser.add_argument("--dataset", default="financebench")
    parser.add_argument("--eval-file", default=None)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Paths to JSONL trace files under outputs/runs/.",
    )
    parser.add_argument("--output", default=None, help="Optional Markdown report output path.")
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
    table = compare_runs(args.runs, samples)
    print(table)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# Run Comparison\n\n" + table, encoding="utf-8")
        print(f"[05] Wrote comparison table -> {out_path}")


if __name__ == "__main__":
    main()
