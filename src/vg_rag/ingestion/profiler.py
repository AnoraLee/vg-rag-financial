"""Gold-layer data quality profiler and deterministic stratified eval splitter."""

from __future__ import annotations

import random
import statistics
from typing import Any

from vg_rag.schemas import DocumentChunk, EvalSample, QuarantinedRecord, StagedDocument


def _percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round((len(sorted_values) - 1) * pct))))
    return float(sorted_values[idx])


def profile_dataset(
    dataset: str,
    raw_count: int,
    staged_docs: list[StagedDocument],
    chunks: list[DocumentChunk],
    samples: list[EvalSample],
    quarantined: list[QuarantinedRecord],
    duplicate_count: int,
) -> dict[str, Any]:
    """Compute EDA and data quality metrics across Bronze, Silver, and Gold stages."""
    chunk_lens = sorted(len(c.text) for c in chunks)
    total_chunks = len(chunks)
    table_chunks = sum(1 for c in chunks if c.metadata.is_table)

    meta_fields = ("company", "year", "period", "scope", "section", "unit", "currency", "note_ref")
    fill_rates: dict[str, float] = {}
    for field in meta_fields:
        if total_chunks == 0:
            fill_rates[field] = 0.0
        else:
            filled = sum(1 for c in chunks if getattr(c.metadata, field) not in (None, ""))
            fill_rates[field] = filled / total_chunks

    numeric_samples = sum(1 for s in samples if s.gold_numeric is not None)
    return {
        "dataset": dataset,
        "raw_records": raw_count,
        "staged_docs": len(staged_docs),
        "quarantined_records": len(quarantined),
        "duplicates_removed": duplicate_count,
        "total_chunks": total_chunks,
        "table_chunks": table_chunks,
        "table_chunk_ratio": (table_chunks / total_chunks) if total_chunks else 0.0,
        "chunk_chars_min": chunk_lens[0] if chunk_lens else 0,
        "chunk_chars_median": float(statistics.median(chunk_lens)) if chunk_lens else 0.0,
        "chunk_chars_p95": _percentile(chunk_lens, 0.95),
        "chunk_chars_max": chunk_lens[-1] if chunk_lens else 0,
        "metadata_fill_rates": fill_rates,
        "eval_samples_total": len(samples),
        "eval_numeric_samples": numeric_samples,
    }


def format_profile_markdown(profile: dict[str, Any]) -> str:
    """Format a dataset quality profile as a thesis-ready Markdown report."""
    lines = [
        f"# Data Quality & Profiling Report — `{profile['dataset']}`",
        "",
        "## Pipeline Counts",
        "",
        "| Stage / Metric | Count |",
        "|---|---:|",
        f"| Raw records (Bronze) | {profile['raw_records']} |",
        f"| Valid unique docs (Silver) | {profile['staged_docs']} |",
        f"| Quarantined records | {profile['quarantined_records']} |",
        f"| Duplicates removed | {profile['duplicates_removed']} |",
        f"| Final chunks (Gold) | {profile['total_chunks']} |",
        f"| Table chunks | {profile['table_chunks']} ({profile['table_chunk_ratio'] * 100:.1f}%) |",
        f"| Eval samples (total) | {profile['eval_samples_total']} |",
        f"| Eval samples (numeric) | {profile['eval_numeric_samples']} |",
        "",
        "## Chunk Length Distribution (characters)",
        "",
        "| Min | Median | P95 | Max |",
        "|---:|---:|---:|---:|",
        (
            f"| {profile['chunk_chars_min']} | {profile['chunk_chars_median']:.0f} | "
            f"{profile['chunk_chars_p95']:.0f} | {profile['chunk_chars_max']} |"
        ),
        "",
        "## Metadata Fill Rates (Gold Chunks)",
        "",
        "| Field | Fill Rate |",
        "|---|---:|",
    ]
    for field, rate in profile.get("metadata_fill_rates", {}).items():
        lines.append(f"| `{field}` | {rate * 100:.1f}% |")
    lines.append("")
    return "\n".join(lines)


def split_eval_samples(
    samples: list[EvalSample],
    dev_ratio: float = 0.3,
    seed: int = 42,
) -> tuple[list[EvalSample], list[EvalSample]]:
    """Deterministic stratified dev/test split grouped by question_type or company."""
    if not samples:
        return [], []
    ratio = max(0.0, min(1.0, dev_ratio))
    rng = random.Random(seed)

    strata: dict[str, list[EvalSample]] = {}
    for s in samples:
        qtype = s.metadata.get("question_type") if isinstance(s.metadata, dict) else None
        key = str(qtype or s.company or "default")
        strata.setdefault(key, []).append(s)

    dev: list[EvalSample] = []
    test: list[EvalSample] = []
    for key in sorted(strata.keys()):
        group = list(strata[key])
        rng.shuffle(group)
        if len(group) == 1:
            target = dev if ratio == 1 else test
            target.extend(group)
            continue
        n_dev = int(round(len(group) * ratio))
        if ratio > 0 and n_dev == 0:
            n_dev = 1
        if ratio < 1 and n_dev >= len(group):
            n_dev = len(group) - 1
        dev.extend(group[:n_dev])
        test.extend(group[n_dev:])

    return dev, test
