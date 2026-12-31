"""Sort the wrong and refused answers of saved runs by their kind of miss. No model is called.

    python scripts/15_check_answer_scale.py --eval-file data/eval/lofin_numeric_50.jsonl \
        --runs outputs/runs/lofin50_*.jsonl

The scorer compares bare numbers, so 0.526 for a gold answer of 52.6% counts as wrong, and a
refused answer counts as refused even when its number was right. For each run this prints the
scorer's counts and, inside wrong and refused, how many answers were the right figure at
another scale, the right number that was refused, another number, or no number. Scores stay
as they are: the two extra counts on the last line are diagnostics only. With --ids the ids
of the questions of every kind are listed (ids only, no question text).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vg_rag.eval.answer_scale import describe_run, summarise  # noqa: E402
from vg_rag.eval.runner import load_results_jsonl  # noqa: E402
from vg_rag.ingestion.loaders import load_eval_samples_jsonl  # noqa: E402


def kinds_text(counts: dict[str, int]) -> str:
    return ", ".join(f"{kind} {n}" for kind, n in counts.items()) or "none"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="JSONL files of saved runs.")
    parser.add_argument("--ids", action="store_true", help="List the question ids of each kind.")
    args = parser.parse_args()

    samples = load_eval_samples_jsonl(args.eval_file)
    for run_path in args.runs:
        path = Path(run_path)
        rows = describe_run(samples, load_results_jsonl(path))
        s = summarise(rows)
        print(
            f"[15] {path.stem}: {s['questions']} numeric questions | "
            f"correct {s['correct']}, wrong {s['wrong']}, refused {s['refused']}"
        )
        print(f"     wrong:   {kinds_text(s['wrong_by_kind'])}")
        print(f"     refused: {kinds_text(s['refused_by_kind'])}")
        print(
            f"     diagnostics, not scores: right number also when refused "
            f"{s['right_number_also_when_refused']}; wrong only by percent or fraction "
            f"{s['wrong_only_by_percent_or_fraction']}"
        )
        if args.ids:
            for outcome in ("wrong", "refused"):
                for kind in s[f"{outcome}_by_kind"]:
                    ids = [r["sample_id"] for r in rows
                           if r["outcome"] == outcome and r["number"] == kind]
                    print(f"     {outcome}, {kind}: {' '.join(ids)}")


if __name__ == "__main__":
    main()
