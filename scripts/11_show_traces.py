"""Show what a saved run did on each question. No model is called.

One line per numeric question: its outcome (C correct, W wrong, R refused), the gold answer,
the answer given, the number of LLM calls, the last score, one mark per step and, for a
refusal, its reasons. The marks: S search, O open, P+ claim that passed the six checks when
proposed, P- claim that failed one, P claim only recorded (not checked at that step), C calc,
A answer, X the agent's own refusal, T one turn of a pass-based baseline, ? a step that was
not a valid action.

  uv run python scripts/11_show_traces.py --eval-file data/eval/financebench_numeric.jsonl \
      --run outputs/runs/financebench__numeric__vg_rag__qwen3-14b.jsonl
  ... --only W,R            only the questions that ended wrong or refused
  ... --question <id>       every step of one question instead
  ... --question <id> --raw 500   also the first 500 characters the model wrote at each step
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from vg_rag.eval import load_results_jsonl
from vg_rag.eval.selective import OUTCOME_MARKS, outcome
from vg_rag.eval.trace_view import question_line, step_lines
from vg_rag.ingestion import load_eval_samples_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-question view of one saved run.")
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--run", required=True, help="A JSONL file under outputs/runs/.")
    parser.add_argument("--only", default="", help="Outcomes to keep, e.g. W,R. Default: all.")
    parser.add_argument("--question", default=None, help="Show every step of this question.")
    parser.add_argument(
        "--raw",
        type=int,
        default=0,
        help="With --question: also print this many characters of what the model wrote.",
    )
    parser.add_argument("--width", type=int, default=110, help="Wrap the output at this width.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_eval_samples_jsonl(Path(args.eval_file))
    results = {res.sample_id: res for res in load_results_jsonl(Path(args.run))}
    keep = {mark.strip().upper() for mark in args.only.split(",") if mark.strip()}

    def show(text: str) -> None:
        print(textwrap.fill(text, width=args.width, subsequent_indent="    "))

    if args.question:
        result = results.get(args.question)
        if result is None:
            raise SystemExit(f"{args.question} is not in {args.run}")
        show(f"Q: {result.question}")
        for step, line in zip(result.steps, step_lines(result), strict=True):
            show(line)
            if args.raw and step.query:
                show("    wrote: " + " ".join(step.query[: args.raw].split()))
        return

    for sample in samples:
        result = results.get(sample.sample_id)
        if result is None:
            continue
        ended = outcome(sample, result)
        if ended is None or (keep and OUTCOME_MARKS[ended] not in keep):
            continue
        show(question_line(sample, result))


if __name__ == "__main__":
    main()
