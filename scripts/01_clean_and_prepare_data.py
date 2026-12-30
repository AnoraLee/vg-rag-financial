"""Silver + Gold Layer: clean, validate, deduplicate, chunk, split, and profile local raw data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vg_rag.config import load_config
from vg_rag.ingestion import (
    chunk_financial_text,
    format_profile_markdown,
    profile_dataset,
    save_chunks_jsonl,
    save_eval_samples_jsonl,
    save_quarantine_jsonl,
    save_staged_docs_jsonl,
    split_eval_samples,
    stage_financebench_from_raw,
    stage_ocr_annual_financials_from_raw,
    stage_vietfintab_from_raw,
)
from vg_rag.schemas import ChunkMetadata, DocumentChunk

STAGERS = {
    "financebench": stage_financebench_from_raw,
    "vietfintab": stage_vietfintab_from_raw,
    "ocr_annual_financials": stage_ocr_annual_financials_from_raw,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, validate, deduplicate, chunk, split, and profile Bronze raw datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=[*STAGERS.keys(), "all"],
        default="financebench",
        help="Dataset(s) to process from data/raw/.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max raw records per dataset.")
    parser.add_argument("--max-chars", type=int, default=3600, help="Max chunk size in characters.")
    parser.add_argument("--dev-ratio", type=float, default=0.3, help="Stratified dev split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    return parser.parse_args()


def _process_one(
    name: str,
    raw_dir: Path,
    staged_dir: Path,
    processed_dir: Path,
    eval_dir: Path,
    limit: int | None,
    max_chars: int,
    dev_ratio: float,
    seed: int,
) -> None:
    print(f"[01] Bronze -> Silver for '{name}' (reading {raw_dir / name})...")
    staged_docs, samples, quarantined, dup_count = STAGERS[name](raw_dir=raw_dir, limit=limit)
    raw_count = len(staged_docs) + len(quarantined) + dup_count

    staged_path = staged_dir / f"{name}_docs.jsonl"
    quarantine_path = staged_dir / "quarantine" / f"{name}_rejected.jsonl"
    save_staged_docs_jsonl(staged_docs, staged_path)
    save_quarantine_jsonl(quarantined, quarantine_path)
    print(
        f"     Silver: {len(staged_docs)} valid unique docs, "
        f"{len(quarantined)} quarantined, {dup_count} duplicates removed -> {staged_path}"
    )

    # Silver -> Gold chunking: pass only document-level identity fields so section,
    # note_ref, unit, page, and is_table are inferred accurately per chunk.
    chunks: list[DocumentChunk] = []
    chunk_ids_by_doc: dict[str, list[str]] = {}
    for doc in staged_docs:
        base_meta = ChunkMetadata(
            dataset=doc.dataset,
            doc_id=doc.doc_id,
            company=doc.company,
            year=doc.year,
            period=doc.period,
            scope=doc.scope,
            currency=doc.currency,
            is_table=(doc.dataset == "vietfintab"),
        )
        doc_chunks = chunk_financial_text(
            text=doc.text,
            doc_id=doc.doc_id,
            base_metadata=base_meta,
            max_chars=max_chars,
        )
        chunks.extend(doc_chunks)
        chunk_ids_by_doc[doc.doc_id] = [c.chunk_id for c in doc_chunks]

    chunks_path = processed_dir / f"{name}_chunks.jsonl"
    save_chunks_jsonl(chunks, chunks_path)
    print(f"     Gold chunks: {len(chunks)} -> {chunks_path}")

    # Link gold evidence IDs and produce deterministic stratified dev/test splits
    for sample in samples:
        doc_id = str(sample.metadata.get("doc_id") or "")
        if doc_id in chunk_ids_by_doc:
            sample.gold_evidence_ids = chunk_ids_by_doc[doc_id]

    if samples:
        eval_path = eval_dir / f"{name}_eval.jsonl"
        dev_path = eval_dir / f"{name}_dev.jsonl"
        test_path = eval_dir / f"{name}_test.jsonl"
        dev_samples, test_samples = split_eval_samples(samples, dev_ratio=dev_ratio, seed=seed)
        save_eval_samples_jsonl(samples, eval_path)
        save_eval_samples_jsonl(dev_samples, dev_path)
        save_eval_samples_jsonl(test_samples, test_path)
        print(
            f"     Eval splits: total={len(samples)}, dev={len(dev_samples)}, test={len(test_samples)}"
        )

    # Data quality & profiling report
    profile = profile_dataset(
        dataset=name,
        raw_count=raw_count,
        staged_docs=staged_docs,
        chunks=chunks,
        samples=samples,
        quarantined=quarantined,
        duplicate_count=dup_count,
    )
    reports_dir = eval_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json = reports_dir / f"{name}_data_profile.json"
    report_md = reports_dir / f"{name}_data_profile.md"
    report_json.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_profile_markdown(profile)
    report_md.write_text(md_text, encoding="utf-8")
    print(f"     Profile report: {report_md}\n")
    print(md_text)


def main() -> None:
    args = parse_args()
    cfg = load_config(base_config_path=args.base_config)
    targets = list(STAGERS.keys()) if args.dataset == "all" else [args.dataset]
    for name in targets:
        _process_one(
            name=name,
            raw_dir=Path(cfg.paths.raw_data),
            staged_dir=Path(cfg.paths.staged_data),
            processed_dir=Path(cfg.paths.processed_data),
            eval_dir=Path(cfg.paths.eval_data),
            limit=args.limit,
            max_chars=args.max_chars,
            dev_ratio=args.dev_ratio,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
