"""Download and normalize HuggingFace financial datasets into JSONL chunks & eval splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from vg_rag.config import load_config
from vg_rag.ingestion import (
    load_financebench,
    load_ocr_annual_financials,
    load_vietfintab,
    save_chunks_jsonl,
    save_eval_samples_jsonl,
)

LOADERS = {
    "financebench": load_financebench,
    "vietfintab": load_vietfintab,
    "ocr_annual_financials": load_ocr_annual_financials,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and preprocess financial datasets.")
    parser.add_argument(
        "--dataset",
        choices=[*LOADERS.keys(), "all"],
        default="financebench",
        help="Which dataset to download and normalize.",
    )
    parser.add_argument("--split", default="train", help="HuggingFace dataset split.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of rows.")
    parser.add_argument("--max-chars", type=int, default=3600, help="Max chunk size in characters.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(base_config_path=args.base_config)
    processed_dir = Path(cfg.paths.processed_data)
    eval_dir = Path(cfg.paths.eval_data)

    targets = list(LOADERS.keys()) if args.dataset == "all" else [args.dataset]
    for name in targets:
        print(f"[01] Loading dataset '{name}' (split={args.split}, limit={args.limit})...")
        chunks, samples = LOADERS[name](
            limit=args.limit,
            split=args.split,
            max_chars=args.max_chars,
        )
        chunks_path = processed_dir / f"{name}_chunks.jsonl"
        eval_path = eval_dir / f"{name}_eval.jsonl"
        save_chunks_jsonl(chunks, chunks_path)
        print(f"     Saved {len(chunks)} chunks -> {chunks_path}")
        if samples:
            save_eval_samples_jsonl(samples, eval_path)
            print(f"     Saved {len(samples)} eval samples -> {eval_path}")


if __name__ == "__main__":
    main()
