"""Read-only benchmark corpus and optional run-trace auditor.

Inspects a packaged `corpus.zip` directly via `zipfile` (no extraction) against a fixed-set
manifest and an optional JSONL run trace in linear time, printing a JSON summary.

    python scripts/17_audit_benchmark.py \
        --archive path/to/corpus.zip \
        --manifest path/to/manifest.json \
        [--trace path/to/run.jsonl]

Exits 0 when all structural validations pass (even if benign duplicate-content warnings or
diagnostic counts are present) and exits 1 on invalid inputs.
"""

from __future__ import annotations

import argparse
import heapq
import io
import json
import math
import sys
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

_PREVIEW_LIMIT = 20
_DUP_GROUP_PREVIEW_LIMIT = 10
_DUP_CHUNK_ID_PREVIEW_LIMIT = 5
_TEXT_PREVIEW_CHARS = 120


@dataclass
class _PreviewCounter:
    """Count occurrences while retaining at most `_PREVIEW_LIMIT` examples."""

    count: int = 0
    preview: list[Any] = field(default_factory=list)

    def add(self, item: Any) -> None:
        self.count += 1
        if len(self.preview) < _PREVIEW_LIMIT:
            self.preview.append(item)


def is_punctuation_only(text: str) -> bool:
    """Return True if text has no alphanumeric characters."""
    return not any(ch.isalnum() for ch in text)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finqa_punctuation_only_body(chunk: dict[str, Any], manifest_dataset: str | None) -> bool:
    meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
    chunk_dataset = meta.get("dataset")
    if isinstance(chunk_dataset, str) and chunk_dataset:
        if chunk_dataset != "finqa":
            return False
    elif manifest_dataset != "finqa":
        return False

    if bool(meta.get("is_table", False)):
        return False

    text = chunk.get("text")
    if not isinstance(text, str):
        return False
    body = text.split("\n", 1)[1] if "\n" in text else text
    return is_punctuation_only(body)


def _iter_jsonl(
    stream: io.TextIOBase, label: str, errors: list[str]
) -> Iterator[tuple[int, dict[str, Any]]]:
    for line_no, raw_line in enumerate(stream, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{label} line {line_no}: invalid JSON ({exc.msg}).")
            continue
        if not isinstance(row, dict):
            errors.append(
                f"{label} line {line_no}: expected JSON object, got {type(row).__name__}."
            )
            continue
        yield line_no, row


def _iter_zip_jsonl(
    zf: zipfile.ZipFile, member: str, kind: str, errors: list[str]
) -> Iterator[tuple[int, dict[str, Any]]]:
    try:
        with zf.open(member, "r") as raw_stream:
            with io.TextIOWrapper(raw_stream, encoding="utf-8") as text_stream:
                yield from _iter_jsonl(text_stream, member, errors)
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        errors.append(f"Failed to read {kind} member '{member}': {exc}.")


def _select_member(
    jsonl_members: list[tuple[str, str]],
    preferred_name: str | None,
    fallback_predicate: Callable[[str, str], bool],
    kind: str,
    errors: list[str],
) -> str | None:
    candidates = (
        [name for name, base in jsonl_members if base == preferred_name] if preferred_name else []
    )
    if not candidates:
        candidates = [name for name, base in jsonl_members if fallback_predicate(name, base)]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        article = "an" if kind[0] in "aeiou" else "a"
        errors.append(f"Archive does not contain {article} {kind} JSONL file.")
    else:
        errors.append(f"Archive contains ambiguous {kind} JSONL files: {sorted(candidates)}.")
    return None


def _locate_archive_members(
    zf: zipfile.ZipFile,
    manifest_name: str | None,
    manifest_dataset: str | None,
    errors: list[str],
) -> tuple[str | None, str | None]:
    jsonl_members: list[tuple[str, str]] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        parts = PurePosixPath(info.filename.replace("\\", "/")).parts
        if not parts or "__MACOSX" in parts or "qdrant" in parts:
            continue
        if parts[-1].endswith(".jsonl"):
            jsonl_members.append((info.filename, parts[-1]))

    chunks_member = _select_member(
        jsonl_members,
        f"{manifest_dataset}_chunks.jsonl" if manifest_dataset else None,
        lambda _name, base: base == "chunks.jsonl" or base.endswith("_chunks.jsonl"),
        "chunks",
        errors,
    )
    eval_member = _select_member(
        jsonl_members,
        f"{manifest_name}.jsonl" if manifest_name else None,
        lambda name, base: (
            name != chunks_member and base != "chunks.jsonl" and not base.endswith("_chunks.jsonl")
        ),
        "eval",
        errors,
    )
    return eval_member, chunks_member


def _is_trace_error(row: dict[str, Any]) -> bool:
    final_answer = row.get("final_answer")
    if isinstance(final_answer, str) and final_answer.startswith("ERROR ("):
        return True
    steps = row.get("steps")
    if isinstance(steps, list):
        return any(
            isinstance(step, dict)
            and isinstance(step.get("action_taken"), str)
            and step["action_taken"].startswith("error:")
            for step in steps
        )
    return False


def _extract_retrieved_chunk_ids(row: dict[str, Any]) -> list[str]:
    top_level = row.get("retrieved_chunk_ids")
    if isinstance(top_level, list) and top_level:
        return [cid for cid in top_level if isinstance(cid, str)]
    steps = row.get("steps")
    if not isinstance(steps, list):
        return []
    return [
        cid
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("retrieved_chunk_ids"), list)
        for cid in step["retrieved_chunk_ids"]
        if isinstance(cid, str)
    ]


def _audit_id_coverage(
    label: str,
    unit: str,
    manifest_ids: dict[str, None],
    seen_counts: Counter[str],
    invalid_count: int,
    errors: list[str],
) -> dict[str, Any]:
    missing = [qid for qid in manifest_ids if qid not in seen_counts]
    extra = sorted(qid for qid in seen_counts if qid not in manifest_ids)
    repeated = sorted(qid for qid, count in seen_counts.items() if count > 1)

    if invalid_count:
        errors.append(f"{label} contains {invalid_count} {unit}(s) with missing or empty sample_id.")
    if missing:
        errors.append(
            f"{label} is missing {len(missing)} manifest question_id(s): {missing[:_PREVIEW_LIMIT]}."
        )
    if extra:
        errors.append(
            f"{label} has {len(extra)} extra sample_id(s) not in manifest: {extra[:_PREVIEW_LIMIT]}."
        )
    if repeated:
        errors.append(
            f"{label} has {len(repeated)} repeated sample_id(s): {repeated[:_PREVIEW_LIMIT]}."
        )

    return {
        "unique_sample_count": len(seen_counts),
        "missing_id_count": len(missing),
        "missing_ids": missing[:_PREVIEW_LIMIT],
        "extra_id_count": len(extra),
        "extra_ids": extra[:_PREVIEW_LIMIT],
        "repeated_id_count": len(repeated),
        "repeated_ids": repeated[:_PREVIEW_LIMIT],
        "invalid_sample_id_count": invalid_count,
    }


def _audit_manifest(
    manifest_file: Path, errors: list[str]
) -> tuple[dict[str, Any] | None, str | None, Any, dict[str, None]]:
    try:
        manifest_raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    except OSError as exc:
        errors.append(f"Failed to read manifest {manifest_file}: {exc}.")
        return None, None, None, {}
    except json.JSONDecodeError as exc:
        errors.append(f"Manifest {manifest_file} is not valid JSON: {exc.msg}.")
        return None, None, None, {}

    if not isinstance(manifest_raw, dict):
        errors.append("Manifest root must be a JSON object.")
        return None, None, None, {}

    manifest_name = manifest_raw.get("name") if isinstance(manifest_raw.get("name"), str) else None
    dataset_field = manifest_raw.get("dataset")
    raw_qids = manifest_raw.get("question_ids")

    manifest_ids: dict[str, None] = {}
    dup_ids_set: set[str] = set()
    invalid_qids = 0
    if not isinstance(raw_qids, list) or not raw_qids:
        errors.append("Manifest must contain a non-empty 'question_ids' list.")
    else:
        for qid in raw_qids:
            if not _is_nonempty_str(qid):
                invalid_qids += 1
            elif qid in manifest_ids:
                dup_ids_set.add(qid)
            else:
                manifest_ids[qid] = None
        if invalid_qids:
            errors.append(f"Manifest contains {invalid_qids} invalid or empty question_ids.")

    manifest_dup_ids = sorted(dup_ids_set)
    if manifest_dup_ids:
        errors.append(
            f"Manifest contains {len(manifest_dup_ids)} duplicate question_ids: "
            f"{manifest_dup_ids[:_PREVIEW_LIMIT]}."
        )

    declared_size = manifest_raw.get("size")
    valid_declared_size: int | None = None
    if declared_size is not None:
        if isinstance(declared_size, bool) or not isinstance(declared_size, int):
            errors.append(f"Manifest 'size' must be an integer, got {declared_size!r}.")
        else:
            valid_declared_size = declared_size
            if isinstance(raw_qids, list) and declared_size != len(raw_qids):
                errors.append(
                    f"Manifest 'size' ({declared_size}) does not match len(question_ids) ({len(raw_qids)})."
                )

    manifest_summary = {
        "declared_size": valid_declared_size,
        "question_count": len(raw_qids) if isinstance(raw_qids, list) else 0,
        "unique_question_count": len(manifest_ids),
        "duplicate_question_id_count": len(manifest_dup_ids),
        "duplicate_question_ids": manifest_dup_ids[:_PREVIEW_LIMIT],
    }
    return manifest_summary, manifest_name, dataset_field, manifest_ids


def _audit_chunks(
    zf: zipfile.ZipFile,
    member: str,
    manifest_dataset: str | None,
    errors: list[str],
    warnings: list[str],
) -> tuple[dict[str, Any], set[str], set[str]]:
    chunk_count = 0
    invalid_chunk_id_count = 0
    chunk_ids: set[str] = set()
    duplicate_chunk_ids: dict[str, None] = {}
    empty_chunks = _PreviewCounter()
    text_counts: Counter[str] = Counter()
    text_sample_ids: dict[str, list[str]] = {}
    punct_chunks = _PreviewCounter()
    punctuation_only_finqa_ids: set[str] = set()

    for line_no, chunk in _iter_zip_jsonl(zf, member, "chunks", errors):
        chunk_count += 1
        cid = chunk.get("chunk_id")
        if not _is_nonempty_str(cid):
            invalid_chunk_id_count += 1
            cid_label = f"<line:{line_no}>"
        else:
            cid_label = cid
            if cid in chunk_ids:
                duplicate_chunk_ids[cid] = None
            else:
                chunk_ids.add(cid)

        text = chunk.get("text")
        if not _is_nonempty_str(text):
            empty_chunks.add(cid_label)
            continue

        text_counts[text] += 1
        ids_for_text = text_sample_ids.get(text)
        if ids_for_text is None:
            text_sample_ids[text] = [cid_label]
        elif len(ids_for_text) < _DUP_CHUNK_ID_PREVIEW_LIMIT:
            ids_for_text.append(cid_label)

        if _is_finqa_punctuation_only_body(chunk, manifest_dataset):
            punct_chunks.add(cid_label)
            if _is_nonempty_str(cid):
                punctuation_only_finqa_ids.add(cid)

    dup_id_preview = list(duplicate_chunk_ids)[:_PREVIEW_LIMIT]
    if chunk_count == 0:
        errors.append(f"Chunks file '{member}' is empty.")
    if invalid_chunk_id_count:
        errors.append(f"Found {invalid_chunk_id_count} chunk(s) with missing or empty chunk_id.")
    if duplicate_chunk_ids:
        errors.append(f"Found {len(duplicate_chunk_ids)} duplicate chunk_id(s): {dup_id_preview}.")
    if empty_chunks.count:
        errors.append(f"Found {empty_chunks.count} chunk(s) with empty text: {empty_chunks.preview}.")

    dup_items = [(count, text) for text, count in text_counts.items() if count > 1]
    dup_extra_count = sum(count - 1 for count, _ in dup_items)
    top_dups = heapq.nlargest(_DUP_GROUP_PREVIEW_LIMIT, dup_items, key=lambda item: item[0])
    dup_samples = [
        {
            "count": count,
            "chunk_ids": text_sample_ids[text],
            "text_preview": text[:_TEXT_PREVIEW_CHARS],
        }
        for count, text in top_dups
    ]
    if dup_items:
        warnings.append(
            f"Duplicate chunk content detected: {len(dup_items)} group(s), "
            f"{dup_extra_count} extra chunk(s) sharing identical text."
        )
    if punct_chunks.count:
        warnings.append(f"Found {punct_chunks.count} FinQA chunk(s) with punctuation-only body.")

    chunks_summary = {
        "chunk_count": chunk_count,
        "unique_chunk_count": len(chunk_ids),
        "invalid_chunk_id_count": invalid_chunk_id_count,
        "duplicate_chunk_id_count": len(duplicate_chunk_ids),
        "duplicate_chunk_ids": dup_id_preview,
        "empty_chunk_count": empty_chunks.count,
        "empty_chunk_ids": empty_chunks.preview,
        "duplicate_content_group_count": len(dup_items),
        "duplicate_content_extra_chunk_count": dup_extra_count,
        "duplicate_content_samples": dup_samples,
        "punctuation_only_finqa_body_count": punct_chunks.count,
        "punctuation_only_finqa_gold_referenced_count": 0,
        "punctuation_only_finqa_chunk_ids_preview": punct_chunks.preview,
    }
    return chunks_summary, chunk_ids, punctuation_only_finqa_ids


def _audit_eval(
    zf: zipfile.ZipFile,
    member: str,
    manifest_ids: dict[str, None],
    chunk_ids: set[str] | None,
    punctuation_only_finqa_ids: set[str],
    errors: list[str],
) -> tuple[dict[str, Any], int]:
    sample_count = 0
    eval_id_counts: Counter[str] = Counter()
    invalid_sample_id_count = 0
    empty_questions = _PreviewCounter()
    non_finite_gold = _PreviewCounter()
    empty_evidence = _PreviewCounter()
    invalid_evidence_id_count = 0
    dangling_evidence = _PreviewCounter()
    punct_gold_ref_count = 0

    for line_no, sample in _iter_zip_jsonl(zf, member, "eval", errors):
        sample_count += 1
        sid = sample.get("sample_id")
        if not _is_nonempty_str(sid):
            invalid_sample_id_count += 1
            sid_label = f"<line:{line_no}>"
        else:
            sid_label = sid
            eval_id_counts[sid] += 1

        if not _is_nonempty_str(sample.get("question")):
            empty_questions.add(sid_label)
        if not _is_finite_number(sample.get("gold_numeric")):
            non_finite_gold.add(sid_label)

        ev_ids = sample.get("gold_evidence_ids")
        if not isinstance(ev_ids, list) or not ev_ids:
            empty_evidence.add(sid_label)
            continue

        for eid in ev_ids:
            if not _is_nonempty_str(eid):
                invalid_evidence_id_count += 1
                continue
            if chunk_ids is not None and eid not in chunk_ids:
                dangling_evidence.add({"sample_id": sid_label, "evidence_id": eid})
            if eid in punctuation_only_finqa_ids:
                punct_gold_ref_count += 1

    id_coverage = _audit_id_coverage(
        "Eval file", "sample", manifest_ids, eval_id_counts, invalid_sample_id_count, errors
    )
    if empty_questions.count:
        errors.append(
            f"Eval file has {empty_questions.count} sample(s) with empty question: {empty_questions.preview}."
        )
    if non_finite_gold.count:
        errors.append(
            f"Eval file has {non_finite_gold.count} sample(s) with missing or non-finite gold_numeric: "
            f"{non_finite_gold.preview}."
        )
    if empty_evidence.count:
        errors.append(
            f"Eval file has {empty_evidence.count} sample(s) with missing or empty gold_evidence_ids: "
            f"{empty_evidence.preview}."
        )
    if invalid_evidence_id_count:
        errors.append(f"Eval file has {invalid_evidence_id_count} invalid or empty evidence ID(s).")
    if dangling_evidence.count:
        errors.append(
            f"Eval file has {dangling_evidence.count} dangling gold_evidence_id reference(s) "
            f"missing from chunks: {dangling_evidence.preview}."
        )

    eval_summary = {
        "sample_count": sample_count,
        **id_coverage,
        "empty_question_count": empty_questions.count,
        "empty_question_sample_ids": empty_questions.preview,
        "non_finite_gold_numeric_count": non_finite_gold.count,
        "non_finite_gold_numeric_sample_ids": non_finite_gold.preview,
        "empty_evidence_count": empty_evidence.count,
        "empty_evidence_sample_ids": empty_evidence.preview,
        "invalid_evidence_id_count": invalid_evidence_id_count,
        "dangling_evidence_count": dangling_evidence.count,
        "dangling_evidence": dangling_evidence.preview,
    }
    return eval_summary, punct_gold_ref_count


def _audit_trace(
    trace_file: Path,
    manifest_ids: dict[str, None],
    punctuation_only_finqa_ids: set[str],
    errors: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    row_count = 0
    trace_id_counts: Counter[str] = Counter()
    invalid_trace_sid_count = 0
    error_samples = _PreviewCounter()
    missing_final_numeric_count = 0
    invalid_final_numeric = _PreviewCounter()
    total_retrieved_count = 0
    punct_retrieved_hit_count = 0
    punct_retrieved_samples = _PreviewCounter()
    punct_retrieved_unique_chunks: set[str] = set()

    try:
        with trace_file.open("r", encoding="utf-8") as fh:
            for line_no, row in _iter_jsonl(fh, str(trace_file), errors):
                row_count += 1
                sid = row.get("sample_id")
                if not _is_nonempty_str(sid):
                    invalid_trace_sid_count += 1
                    sid_label = f"<line:{line_no}>"
                else:
                    sid_label = sid
                    trace_id_counts[sid] += 1

                if _is_trace_error(row):
                    error_samples.add(sid_label)

                final_numeric = row.get("final_numeric")
                if final_numeric is None:
                    missing_final_numeric_count += 1
                elif not _is_finite_number(final_numeric):
                    invalid_final_numeric.add(sid_label)

                retrieved_ids = _extract_retrieved_chunk_ids(row)
                total_retrieved_count += len(retrieved_ids)
                row_punct_hits = 0
                for cid in retrieved_ids:
                    if cid in punctuation_only_finqa_ids:
                        row_punct_hits += 1
                        punct_retrieved_unique_chunks.add(cid)
                if row_punct_hits:
                    punct_retrieved_hit_count += row_punct_hits
                    punct_retrieved_samples.add(sid_label)
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"Failed to read trace file {trace_file}: {exc}.")

    id_coverage = _audit_id_coverage(
        "Trace file", "row", manifest_ids, trace_id_counts, invalid_trace_sid_count, errors
    )
    if error_samples.count:
        errors.append(
            f"Trace file contains {error_samples.count} runtime error row(s): {error_samples.preview}."
        )
    if invalid_final_numeric.count:
        errors.append(
            f"Trace file contains {invalid_final_numeric.count} row(s) with invalid/non-finite final_numeric: "
            f"{invalid_final_numeric.preview}."
        )
    if punct_retrieved_hit_count > 0:
        warnings.append(
            f"Trace retrieved punctuation-only FinQA chunks {punct_retrieved_hit_count} time(s) "
            f"across {punct_retrieved_samples.count} sample(s)."
        )

    return {
        "row_count": row_count,
        **id_coverage,
        "error_count": error_samples.count,
        "error_sample_ids": error_samples.preview,
        "missing_final_numeric_count": missing_final_numeric_count,
        "invalid_final_numeric_count": invalid_final_numeric.count,
        "invalid_final_numeric_sample_ids": invalid_final_numeric.preview,
        "total_retrieved_count": total_retrieved_count,
        "punctuation_only_finqa_retrieved_hit_count": punct_retrieved_hit_count,
        "punctuation_only_finqa_retrieved_sample_count": punct_retrieved_samples.count,
        "punctuation_only_finqa_retrieved_unique_chunk_count": len(punct_retrieved_unique_chunks),
        "punctuation_only_finqa_retrieved_sample_ids_preview": punct_retrieved_samples.preview,
    }


def audit_benchmark(
    archive_path: str | Path,
    manifest_path: str | Path,
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit a benchmark corpus zip against its fixed-set manifest and optional run trace."""
    archive = Path(archive_path)
    manifest_file = Path(manifest_path)
    trace_file = Path(trace_path) if trace_path is not None else None
    errors: list[str] = []
    warnings: list[str] = []

    summary: dict[str, Any] = {
        "ok": False,
        "archive": str(archive),
        "manifest": str(manifest_file),
        "trace": str(trace_file) if trace_file is not None else None,
        "dataset": None,
        "manifest_name": None,
        "members": {"eval": None, "chunks": None},
        "manifest_summary": None,
        "eval_summary": None,
        "chunks_summary": None,
        "trace_summary": None,
        "warnings": warnings,
        "errors": errors,
    }

    manifest_summary, manifest_name, dataset_field, manifest_ids = _audit_manifest(
        manifest_file, errors
    )
    if manifest_summary is None:
        return summary
    manifest_dataset = dataset_field if isinstance(dataset_field, str) else None
    summary["manifest_name"] = manifest_name
    summary["dataset"] = dataset_field
    summary["manifest_summary"] = manifest_summary

    try:
        zf_ctx = zipfile.ZipFile(archive, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        errors.append(f"Failed to open zip archive {archive}: {exc}.")
        return summary

    chunk_ids: set[str] | None = None
    punctuation_only_finqa_ids: set[str] = set()
    with zf_ctx as zf:
        eval_member, chunks_member = _locate_archive_members(
            zf, manifest_name, manifest_dataset, errors
        )
        summary["members"] = {"eval": eval_member, "chunks": chunks_member}

        if chunks_member is not None:
            chunks_summary, chunk_ids, punctuation_only_finqa_ids = _audit_chunks(
                zf, chunks_member, manifest_dataset, errors, warnings
            )
            summary["chunks_summary"] = chunks_summary

        if eval_member is not None:
            eval_summary, punct_gold_ref_count = _audit_eval(
                zf, eval_member, manifest_ids, chunk_ids, punctuation_only_finqa_ids, errors
            )
            summary["eval_summary"] = eval_summary
            if summary["chunks_summary"] is not None:
                summary["chunks_summary"]["punctuation_only_finqa_gold_referenced_count"] = (
                    punct_gold_ref_count
                )

    if trace_file is not None:
        summary["trace_summary"] = _audit_trace(
            trace_file, manifest_ids, punctuation_only_finqa_ids, errors, warnings
        )

    summary["ok"] = len(errors) == 0
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only audit of a benchmark corpus zip against its fixed-set manifest and optional trace."
    )
    parser.add_argument(
        "--archive", required=True, help="Path to corpus.zip (read directly, never extracted)."
    )
    parser.add_argument("--manifest", required=True, help="Path to fixed-set manifest JSON.")
    parser.add_argument("--trace", default=None, help="Optional path to a run trace JSONL file.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = audit_benchmark(args.archive, args.manifest, trace_path=args.trace)
    payload = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(payload)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
