"""Run Single-Step Hybrid RAG Baseline on a standardized evaluation set."""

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
from vg_rag.indexing import BGEM3Embedder, QdrantHybridStore
from vg_rag.ingestion import load_eval_samples_jsonl
from vg_rag.llm import OpenAICompatibleLLMClient
from vg_rag.pipeline import BaselineRAGPipeline
from vg_rag.retrieval import HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-step Hybrid RAG baseline.")
    parser.add_argument("--dataset", default="financebench")
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--tag", default=None, help="Optional variant tag appended to canonical run name.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--base-config", help="Override the base config selected for this dataset.")
    parser.add_argument("--llm-config", default="configs/llm_ollama.yaml")
    parser.add_argument("--experiment-config", default="configs/experiments/baseline.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(
        dataset=args.dataset,
        base_config_path=args.base_config,
        llm_config_path=args.llm_config,
        experiment_config_path=args.experiment_config,
    )
    eval_path = (
        Path(args.eval_file)
        if args.eval_file
        else Path(cfg.paths.eval_data) / f"{args.dataset}_eval.jsonl"
    )
    samples = load_eval_samples_jsonl(eval_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    split = infer_split_from_eval_path(eval_path, args.dataset)
    run_name = args.run_name or build_run_name(
        dataset=args.dataset,
        split=split,
        method="baseline",
        model=cfg.llm.model,
        tag=args.tag,
    )
    run_metadata = {
        "dataset": args.dataset,
        "split": split,
        "method": "baseline",
        "model": cfg.llm.model,
        "provider": cfg.llm.provider,
        "eval_file": str(eval_path),
        "limit": args.limit,
        "tag": args.tag,
    }
    embedder = BGEM3Embedder(
        model_name=cfg.embedder.model_name,
        device=cfg.embedder.device,
        batch_size=cfg.embedder.batch_size,
        max_length=cfg.embedder.max_length,
        use_fp16=cfg.embedder.use_fp16,
    )
    llm = OpenAICompatibleLLMClient(cfg.llm)

    with QdrantHybridStore(path=cfg.paths.qdrant_storage) as store:
        retriever = HybridRetriever(
            embedder=embedder,
            store=store,
            collection_name=cfg.retrieval.collection_name,
            top_k=cfg.retrieval.top_k,
            prefetch_limit=cfg.retrieval.prefetch_limit,
            use_dense=cfg.retrieval.use_dense,
            use_sparse=cfg.retrieval.use_sparse,
            fallback_unfiltered=cfg.retrieval.fallback_unfiltered,
        )
        pipeline = BaselineRAGPipeline(retriever=retriever, llm=llm, top_k=cfg.retrieval.top_k)
        results, summary = run_evaluation(
            pipeline=pipeline,
            samples=samples,
            run_name=run_name,
            outputs_dir=cfg.paths.outputs,
            run_metadata=run_metadata,
        )
    embedder.close()

    print(format_summary_markdown(summary, title=f"Baseline Run: {run_name}"))
    if summary.get("numeric_evaluable"):
        print(format_selective_table([(run_name, selective_summary(samples, results))]))
    out_root = Path(cfg.paths.outputs)
    print(
        f"[03] Saved outputs -> {out_root / 'runs' / f'{run_name}.jsonl'}, "
        f"{out_root / 'reports' / f'{run_name}.json'}, "
        f"{out_root / 'reports' / f'{run_name}.md'}"
    )


if __name__ == "__main__":
    main()
