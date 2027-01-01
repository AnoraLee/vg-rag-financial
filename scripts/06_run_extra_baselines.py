"""Run the Closed-book LLM or the Oracle Retrieval baseline on a standardized evaluation set.

Neither mode loads the embedder or the Qdrant index: closed-book uses no evidence, and
oracle reads the gold evidence chunks straight from the processed chunks file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vg_rag.config import load_config
from vg_rag.eval import (
    build_run_name,
    format_summary_markdown,
    infer_split_from_eval_path,
    run_evaluation,
)
from vg_rag.eval.selective import format_selective_table, selective_summary
from vg_rag.ingestion import load_chunks_jsonl, load_eval_samples_jsonl
from vg_rag.ingestion.loaders import _try_parse_numeric
from vg_rag.llm import OpenAICompatibleLLMClient
from vg_rag.pipeline.extra_baselines import (
    ClosedBookPipeline,
    OracleRetrievalPipeline,
    gold_chunks_by_sample,
)
from vg_rag.verifier import RuleBasedVerifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the closed-book or oracle baseline.")
    parser.add_argument("--mode", choices=["closed_book", "oracle"], required=True)
    parser.add_argument("--dataset", default="financebench")
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--chunks-file", default=None, help="Processed chunks JSONL (oracle only).")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--tag", default=None, help="Optional variant tag appended to canonical run name.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--numeric-only",
        action="store_true",
        help="Keep only questions whose gold answer is a number.",
    )
    parser.add_argument("--base-config", help="Override the base config selected for this dataset.")
    parser.add_argument("--llm-config", default="configs/llm_ollama.yaml")
    parser.add_argument("--verifier-config", default="configs/verifier_rules.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(
        dataset=args.dataset,
        base_config_path=args.base_config,
        llm_config_path=args.llm_config,
        verifier_config_path=args.verifier_config,
    )
    eval_path = (
        Path(args.eval_file)
        if args.eval_file
        else Path(cfg.paths.eval_data) / f"{args.dataset}_eval.jsonl"
    )
    samples = load_eval_samples_jsonl(eval_path)
    if args.numeric_only:
        samples = [
            s
            for s in samples
            if s.gold_numeric is not None or _try_parse_numeric(s.gold_answer) is not None
        ]
    if args.limit is not None:
        samples = samples[: args.limit]

    split = infer_split_from_eval_path(eval_path, args.dataset)
    run_name = args.run_name or build_run_name(
        dataset=args.dataset,
        split=split,
        method=args.mode,
        model=cfg.llm.model,
        tag=args.tag,
    )
    run_metadata = {
        "dataset": args.dataset,
        "split": split,
        "method": args.mode,
        "model": cfg.llm.model,
        "provider": cfg.llm.provider,
        "eval_file": str(eval_path),
        "limit": args.limit,
        "tag": args.tag,
    }
    llm = OpenAICompatibleLLMClient(cfg.llm)

    pipeline: ClosedBookPipeline | OracleRetrievalPipeline
    if args.mode == "closed_book":
        pipeline = ClosedBookPipeline(llm=llm)
    else:
        chunks_path = (
            Path(args.chunks_file)
            if args.chunks_file
            else Path(cfg.paths.processed_data) / f"{args.dataset}_chunks.jsonl"
        )
        gold_chunks = gold_chunks_by_sample(samples, load_chunks_jsonl(chunks_path))
        missing = sum(1 for s in samples if not gold_chunks.get(s.sample_id))
        if missing:
            print(f"[06] {missing} of {len(samples)} questions have no gold evidence chunk.")
        pipeline = OracleRetrievalPipeline(
            llm=llm,
            verifier=RuleBasedVerifier(cfg.verifier),
            gold_chunks=gold_chunks,
        )

    results, summary = run_evaluation(
        pipeline=pipeline,
        samples=samples,
        run_name=run_name,
        outputs_dir=cfg.paths.outputs,
        run_metadata=run_metadata,
    )

    print(format_summary_markdown(summary, title=f"{args.mode} run: {run_name}"))
    print(format_selective_table([(run_name, selective_summary(samples, results))]))
    out_root = Path(cfg.paths.outputs)
    print(
        f"[06] Saved outputs -> {out_root / 'runs' / f'{run_name}.jsonl'}, "
        f"{out_root / 'reports' / f'{run_name}.json'}, "
        f"{out_root / 'reports' / f'{run_name}.md'}"
    )


if __name__ == "__main__":
    main()
