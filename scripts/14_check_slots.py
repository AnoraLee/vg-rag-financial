"""Run only the slot step on a question set and check the company each slot names.

    python scripts/14_check_slots.py --dataset lofin --numeric-only \
        --eval-file data/eval/lofin_numeric_50.jsonl

Every slot-based method (single pass, retry, ReAct, voting, self-eval, VG-RAG) begins with the
same model call that splits the question into slots. A slot names its company with a label
from the corpus, and the search only looks at pages of that company. This script makes that one
call per question (two when the program rejects the first reply, as in the methods) and reports

  right company   every lookup slot names a company of the question's gold evidence
  wrong company   a slot names another company: the search cannot reach the right document
  no slots        the program rejected both replies: every slot-based method refuses at once

It needs the model server but no index and no GPU-built data, so it is a cheap check before a
full run. One line per question goes to outputs/runs/<dataset>_slot_check.jsonl as it is made.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vg_rag.agent.slots import decompose  # noqa: E402
from vg_rag.config import load_config  # noqa: E402
from vg_rag.eval.naming import build_run_name, infer_split_from_eval_path  # noqa: E402
from vg_rag.eval.slot_check import gold_companies, judge, summarise  # noqa: E402
from vg_rag.ingestion.loaders import (  # noqa: E402
    _try_parse_numeric,
    load_chunks_jsonl,
    load_eval_samples_jsonl,
)
from vg_rag.llm import OpenAICompatibleLLMClient  # noqa: E402

SHORT = {"right_company": "right company", "wrong_company": "WRONG company",
         "no_slots": "NO SLOTS", "unknown": "no gold evidence"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="lofin")
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--chunks-file", default=None)
    parser.add_argument("--numeric-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--llm-config", default="configs/llm_ollama.yaml")
    args = parser.parse_args()

    cfg = load_config(base_config_path=args.base_config, llm_config_path=args.llm_config)
    samples = load_eval_samples_jsonl(args.eval_file)
    if args.numeric_only:
        samples = [
            sample
            for sample in samples
            if sample.gold_numeric is not None or _try_parse_numeric(sample.gold_answer) is not None
        ]
    if args.limit is not None:
        samples = samples[: args.limit]

    chunks_path = (
        Path(args.chunks_file)
        if args.chunks_file
        else Path(cfg.paths.processed_data) / f"{args.dataset}_chunks.jsonl"
    )
    chunks = load_chunks_jsonl(chunks_path)
    # The same list of company labels the run script gives the slot step.
    catalogue = sorted({chunk.metadata.company for chunk in chunks if chunk.metadata.company})
    chunk_company = {chunk.chunk_id: chunk.metadata.company or "" for chunk in chunks}
    print(
        f"[14] {len(samples)} questions, {len(catalogue)} company labels, model {cfg.llm.model}; "
        f"labels start: {', '.join(catalogue[:4])}"
    )

    llm = OpenAICompatibleLLMClient(cfg.llm)
    if args.out:
        out = Path(args.out)
        summary_path = out.with_suffix(".summary.json")
    else:
        split = infer_split_from_eval_path(args.eval_file, args.dataset)
        run_name = build_run_name(
            dataset=args.dataset,
            split=split,
            method="slot_check",
            model=cfg.llm.model,
        )
        out = Path(cfg.paths.outputs) / "runs" / f"{run_name}.jsonl"
        summary_path = Path(cfg.paths.outputs) / "reports" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w", encoding="utf-8") as handle:
        for number, sample in enumerate(samples, 1):
            gold = gold_companies(sample.gold_evidence_ids, chunk_company)
            record: list[dict] = []
            started = time.time()
            decomposition, calls = decompose(llm, sample.question, catalogue, record=record)
            row = {
                "sample_id": sample.sample_id,
                **judge(decomposition, gold),
                "gold_companies": sorted(gold),
                "calls": calls,
                "seconds": round(time.time() - started, 1),
                "problems": [problem for attempt in record for problem in attempt["problems"]],
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            detail = ", ".join(row["companies"]) or "; ".join(row["problems"][-2:])
            print(
                f"[14] {number:>3}/{len(samples)} {SHORT[row['status']]:<16} slots={row['slots']} "
                f"calls={calls} {row['seconds']:>6.1f}s  gold: {', '.join(sorted(gold)) or '?'} | "
                f"slots name: {detail[:90]}",
                flush=True,
            )

    summary = summarise(rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total = summary["questions"]
    print(
        f"[14] right company {summary['right_company']}/{total}, wrong company "
        f"{summary['wrong_company']}/{total}, no slots {summary['no_slots']}/{total}"
        + (f", no gold evidence {summary['unknown']}/{total}" if summary["unknown"] else "")
    )
    print(
        f"[14] needed the second call: {summary['needed_second_call']}; mean slots per question "
        f"{summary['mean_slots']}; questions with a derived slot: {summary['with_derived_slot']}"
    )
    if summary["rejection_reasons"]:
        reasons = ", ".join(f"{kind} {count}" for kind, count in summary["rejection_reasons"].items())
        print(f"[14] why replies were rejected: {reasons}")
    print(f"[14] wrote {out} and {summary_path}")


if __name__ == "__main__":
    main()
