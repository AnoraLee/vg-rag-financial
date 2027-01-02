"""Offline tests for scripts/17_audit_benchmark.py."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "17_audit_benchmark.py"
AUDIT = runpy.run_path(str(SCRIPT))


def _finqa_chunk(
    chunk_id: str,
    body: str,
    *,
    is_table: bool = False,
    dataset: str = "finqa",
    prefix: str = "EX 2020 annual report",
) -> dict[str, Any]:
    text = f"{prefix}\n{body}" if prefix else body
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {"dataset": dataset, "doc_id": "EX/2020/page_1.pdf", "is_table": is_table},
    }


def _eval_sample(
    sample_id: str,
    *,
    dataset: str = "finqa",
    question: str = "EX 2020 annual report. What were sales?",
    gold_answer: str = "42",
    gold_numeric: Any = 42.0,
    gold_evidence_ids: Any = None,
) -> dict[str, Any]:
    if gold_evidence_ids is None:
        gold_evidence_ids = ["EX/2020/page_1.pdf:table_1"]
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "question": question,
        "gold_answer": gold_answer,
        "gold_numeric": gold_numeric,
        "gold_unit": None,
        "gold_evidence_ids": gold_evidence_ids,
        "metadata": {},
    }


def _trace_row(
    sample_id: str,
    *,
    final_answer: str = "42",
    final_numeric: Any = 42.0,
    retrieved_chunk_ids: list[str] | None = None,
    steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "mode": "vg_rag",
        "question": "What were sales?",
        "final_answer": final_answer,
        "final_numeric": final_numeric,
        "retrieved_chunk_ids": retrieved_chunk_ids if retrieved_chunk_ids is not None else [],
        "steps": steps if steps is not None else [],
    }


def _jsonl_bytes(rows: list[Any]) -> bytes:
    return ("\n".join(json.dumps(r) if not isinstance(r, str) else r for r in rows) + "\n").encode(
        "utf-8"
    )


def _write_bundle(
    tmp_path: Path,
    *,
    manifest: dict[str, Any] | None = None,
    eval_rows: list[Any] | None = None,
    chunk_rows: list[Any] | None = None,
    eval_member: str = "finqa_test_100.jsonl",
    chunks_member: str = "finqa_chunks.jsonl",
    extra_members: dict[str, bytes] | None = None,
    trace_rows: list[Any] | None = None,
) -> tuple[Path, Path, Path | None]:
    if manifest is None:
        manifest = {
            "name": "finqa_test_100",
            "dataset": "finqa",
            "size": 2,
            "question_ids": ["EX/2020/page_1.pdf-1", "EX/2020/page_1.pdf-2"],
        }
    if eval_rows is None:
        eval_rows = [
            _eval_sample("EX/2020/page_1.pdf-1", gold_evidence_ids=["EX/2020/page_1.pdf:table_1"]),
            _eval_sample("EX/2020/page_1.pdf-2", gold_evidence_ids=["EX/2020/page_1.pdf:text_1"]),
        ]
    if chunk_rows is None:
        chunk_rows = [
            _finqa_chunk("EX/2020/page_1.pdf:table_0", "Metric | 2020", is_table=True),
            _finqa_chunk("EX/2020/page_1.pdf:table_1", "Metric | 2020\nSales | 42", is_table=True),
            _finqa_chunk("EX/2020/page_1.pdf:text_1", "Sales were 42 million."),
        ]

    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    archive_path = tmp_path / "corpus.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        if eval_member:
            zf.writestr(eval_member, _jsonl_bytes(eval_rows))
        if chunks_member:
            zf.writestr(chunks_member, _jsonl_bytes(chunk_rows))
        for name, data in (extra_members or {}).items():
            zf.writestr(name, data)

    trace_path: Path | None = None
    if trace_rows is not None:
        trace_path = tmp_path / "trace.jsonl"
        trace_path.write_bytes(_jsonl_bytes(trace_rows))

    return archive_path, manifest_path, trace_path


def _run_cli(
    archive_path: Path, manifest_path: Path, trace_path: Path | None = None
) -> tuple[int, dict[str, Any]]:
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--archive",
        str(archive_path),
        "--manifest",
        str(manifest_path),
    ]
    if trace_path is not None:
        cmd.extend(["--trace", str(trace_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.stdout.strip(), f"Expected JSON stdout, got stderr={proc.stderr!r}"
    return proc.returncode, json.loads(proc.stdout)


def test_cli_valid_archive_read_only_and_no_extraction(tmp_path: Path) -> None:
    archive, manifest, _ = _write_bundle(
        tmp_path,
        extra_members={
            "qdrant/meta.json": b'{"collections": {}}',
            "qdrant/ignored.jsonl": b'{"not": "eval"}\n',
            "ready": b"",
        },
    )
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    code, summary = _run_cli(archive, manifest)
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))

    assert code == 0
    assert before == after  # strictly read-only, no extraction
    assert summary["ok"] is True
    assert summary["errors"] == []
    assert summary["warnings"] == []
    assert summary["eval_summary"]["sample_count"] == 2
    assert summary["chunks_summary"]["chunk_count"] == 3
    assert summary["chunks_summary"]["punctuation_only_finqa_body_count"] == 0
    assert summary["trace_summary"] is None


def test_nested_archive_members_are_discovered(tmp_path: Path) -> None:
    archive, manifest, _ = _write_bundle(
        tmp_path,
        eval_member="bundle/finqa_test_100.jsonl",
        chunks_member="bundle/finqa_chunks.jsonl",
    )
    code, summary = _run_cli(archive, manifest)
    assert code == 0
    assert summary["ok"] is True
    assert summary["members"] == {
        "eval": "bundle/finqa_test_100.jsonl",
        "chunks": "bundle/finqa_chunks.jsonl",
    }


def test_benign_duplicate_chunk_content_warns_but_exits_zero(tmp_path: Path) -> None:
    chunks = [
        _finqa_chunk("EX/2020/page_1.pdf:table_1", "Metric | 2020\nSales | 42", is_table=True),
        _finqa_chunk("EX/2020/page_1.pdf:text_1", "See note 5."),
        _finqa_chunk("EX/2020/page_1.pdf:text_2", "See note 5."),
        _finqa_chunk("EX/2020/page_1.pdf:text_3", "See note 5."),
    ]
    archive, manifest, _ = _write_bundle(tmp_path, chunk_rows=chunks)
    code, summary = _run_cli(archive, manifest)

    assert code == 0
    assert summary["ok"] is True
    assert summary["errors"] == []
    assert summary["chunks_summary"]["duplicate_content_group_count"] == 1
    assert summary["chunks_summary"]["duplicate_content_extra_chunk_count"] == 2
    assert any("Duplicate chunk content" in w for w in summary["warnings"])


def test_duplicate_chunk_id_exits_nonzero(tmp_path: Path) -> None:
    chunks = [
        _finqa_chunk("EX/2020/page_1.pdf:table_1", "Metric | 2020\nSales | 42", is_table=True),
        _finqa_chunk("EX/2020/page_1.pdf:text_1", "First version."),
        _finqa_chunk("EX/2020/page_1.pdf:text_1", "Duplicate ID."),
    ]
    archive, manifest, _ = _write_bundle(tmp_path, chunk_rows=chunks)
    code, summary = _run_cli(archive, manifest)

    assert code == 1
    assert summary["ok"] is False
    assert summary["chunks_summary"]["duplicate_chunk_id_count"] == 1
    assert summary["chunks_summary"]["duplicate_chunk_ids"] == ["EX/2020/page_1.pdf:text_1"]


def test_fixed_set_id_mismatches_and_manifest_errors_exit_nonzero(tmp_path: Path) -> None:
    eval_rows = [
        _eval_sample("EX/2020/page_1.pdf-1", gold_evidence_ids=["EX/2020/page_1.pdf:table_1"]),
        _eval_sample("EX/2020/page_1.pdf-1", gold_evidence_ids=["EX/2020/page_1.pdf:table_1"]),
        _eval_sample("EX/2020/page_1.pdf-EXTRA", gold_evidence_ids=["EX/2020/page_1.pdf:text_1"]),
    ]
    archive, manifest, _ = _write_bundle(tmp_path, eval_rows=eval_rows)
    code, summary = _run_cli(archive, manifest)

    assert code == 1
    assert summary["ok"] is False
    ev = summary["eval_summary"]
    assert ev["missing_ids"] == ["EX/2020/page_1.pdf-2"]
    assert ev["extra_ids"] == ["EX/2020/page_1.pdf-EXTRA"]
    assert ev["repeated_ids"] == ["EX/2020/page_1.pdf-1"]

    # Duplicate question IDs and mismatched size in manifest
    bad_manifest = {
        "name": "finqa_test_100",
        "dataset": "finqa",
        "size": 5,
        "question_ids": ["EX/2020/page_1.pdf-1", "EX/2020/page_1.pdf-1"],
    }
    archive2, manifest2, _ = _write_bundle(tmp_path / "m2", manifest=bad_manifest)
    summary2 = AUDIT["audit_benchmark"](archive2, manifest2)
    assert summary2["ok"] is False
    assert summary2["manifest_summary"]["duplicate_question_id_count"] == 1


def test_empty_question_and_empty_chunk_exit_nonzero(tmp_path: Path) -> None:
    eval_rows = [
        _eval_sample("EX/2020/page_1.pdf-1", question="   "),
        _eval_sample("EX/2020/page_1.pdf-2", gold_evidence_ids=["EX/2020/page_1.pdf:text_1"]),
    ]
    chunks = [
        _finqa_chunk("EX/2020/page_1.pdf:table_1", "Metric | 2020\nSales | 42", is_table=True),
        _finqa_chunk("EX/2020/page_1.pdf:text_1", "Sales were 42."),
        {"chunk_id": "EX/2020/page_1.pdf:text_2", "text": "   \n  ", "metadata": {"dataset": "finqa"}},
    ]
    archive, manifest, _ = _write_bundle(tmp_path, eval_rows=eval_rows, chunk_rows=chunks)
    code, summary = _run_cli(archive, manifest)

    assert code == 1
    assert summary["ok"] is False
    assert summary["eval_summary"]["empty_question_count"] == 1
    assert summary["chunks_summary"]["empty_chunk_count"] == 1


@pytest.mark.parametrize(
    "raw_numeric_json",
    ["null", "NaN", "Infinity", "-Infinity", "true", '"42"'],
)
def test_non_finite_or_invalid_gold_numeric_exits_nonzero(
    tmp_path: Path, raw_numeric_json: str
) -> None:
    bad_sample_line = (
        '{"sample_id": "EX/2020/page_1.pdf-1", "dataset": "finqa", '
        '"question": "What were sales?", "gold_answer": "42", '
        f'"gold_numeric": {raw_numeric_json}, '
        '"gold_evidence_ids": ["EX/2020/page_1.pdf:table_1"]}'
    )
    eval_rows = [
        bad_sample_line,
        _eval_sample("EX/2020/page_1.pdf-2", gold_evidence_ids=["EX/2020/page_1.pdf:text_1"]),
    ]
    archive, manifest, _ = _write_bundle(tmp_path, eval_rows=eval_rows)
    code, summary = _run_cli(archive, manifest)

    assert code == 1
    assert summary["ok"] is False
    assert summary["eval_summary"]["non_finite_gold_numeric_count"] == 1
    assert summary["eval_summary"]["non_finite_gold_numeric_sample_ids"] == [
        "EX/2020/page_1.pdf-1"
    ]


def test_empty_and_dangling_gold_evidence_exits_nonzero(tmp_path: Path) -> None:
    eval_rows = [
        _eval_sample("EX/2020/page_1.pdf-1", gold_evidence_ids=[]),
        _eval_sample(
            "EX/2020/page_1.pdf-2",
            gold_evidence_ids=["EX/2020/page_1.pdf:text_1", "EX/2020/page_1.pdf:missing"],
        ),
    ]
    archive, manifest, _ = _write_bundle(tmp_path, eval_rows=eval_rows)
    code, summary = _run_cli(archive, manifest)

    assert code == 1
    assert summary["ok"] is False
    ev = summary["eval_summary"]
    assert ev["empty_evidence_count"] == 1
    assert ev["dangling_evidence_count"] == 1
    assert ev["dangling_evidence"] == [
        {"sample_id": "EX/2020/page_1.pdf-2", "evidence_id": "EX/2020/page_1.pdf:missing"}
    ]


def test_punctuation_only_finqa_body_count_and_trace_retrieved_impact(tmp_path: Path) -> None:
    chunks = [
        _finqa_chunk("EX/2020/page_1.pdf:table_1", "Metric | 2020\nSales | 42", is_table=True),
        _finqa_chunk("EX/2020/page_1.pdf:text_0", "."),
        _finqa_chunk("EX/2020/page_1.pdf:text_1", "Sales were 42 million."),
        _finqa_chunk("EX/2020/page_1.pdf:text_2", "..."),
        _finqa_chunk("EX/2020/page_1.pdf:text_3", "12 ."),  # numeric line, NOT punctuation-only
        _finqa_chunk("EX/2020/page_1.pdf:text_4", "0"),  # numeric line, NOT punctuation-only
    ]
    trace_rows = [
        _trace_row(
            "EX/2020/page_1.pdf-1",
            final_answer="42",
            final_numeric=42.0,
            retrieved_chunk_ids=[
                "EX/2020/page_1.pdf:table_1",
                "EX/2020/page_1.pdf:text_0",
                "EX/2020/page_1.pdf:text_2",
            ],
        ),
        _trace_row(
            "EX/2020/page_1.pdf-2",
            final_answer="Insufficient verified evidence to answer.",
            final_numeric=None,  # refusal -> missing_final_numeric_count, NOT an error
            retrieved_chunk_ids=[],
            steps=[
                {"step": 1, "action_taken": "SEARCH", "retrieved_chunk_ids": ["EX/2020/page_1.pdf:text_0"]},
            ],
        ),
    ]
    archive, manifest, trace = _write_bundle(tmp_path, chunk_rows=chunks, trace_rows=trace_rows)
    code, summary = _run_cli(archive, manifest, trace)

    assert code == 0
    assert summary["ok"] is True
    assert summary["errors"] == []

    cs = summary["chunks_summary"]
    assert cs["punctuation_only_finqa_body_count"] == 2
    assert cs["punctuation_only_finqa_gold_referenced_count"] == 0

    ts = summary["trace_summary"]
    assert ts["row_count"] == 2
    assert ts["error_count"] == 0
    assert ts["missing_final_numeric_count"] == 1
    assert ts["total_retrieved_count"] == 4
    assert ts["punctuation_only_finqa_retrieved_hit_count"] == 3
    assert ts["punctuation_only_finqa_retrieved_sample_count"] == 2
    assert ts["punctuation_only_finqa_retrieved_unique_chunk_count"] == 2
    assert any("punctuation-only FinQA" in w for w in summary["warnings"])


def test_non_finqa_chunks_not_counted_as_finqa_punctuation_only(tmp_path: Path) -> None:
    manifest = {
        "name": "tatqa_test_100",
        "dataset": "tatqa",
        "size": 1,
        "question_ids": ["q1"],
    }
    eval_rows = [_eval_sample("q1", dataset="tatqa", gold_evidence_ids=["u1:table"])]
    chunks = [
        _finqa_chunk("u1:table", "Year | Sales\n2020 | 42", is_table=True, dataset="tatqa", prefix="Report excerpt u1"),
        _finqa_chunk("u1:paragraph_1", ".", is_table=False, dataset="tatqa", prefix="Report excerpt u1"),
    ]
    archive, manifest_path, _ = _write_bundle(
        tmp_path,
        manifest=manifest,
        eval_rows=eval_rows,
        chunk_rows=chunks,
        eval_member="tatqa_test_100.jsonl",
        chunks_member="tatqa_chunks.jsonl",
    )
    code, summary = _run_cli(archive, manifest_path)
    assert code == 0
    assert summary["chunks_summary"]["punctuation_only_finqa_body_count"] == 0


def test_trace_errors_and_id_mismatches_exit_nonzero(tmp_path: Path) -> None:
    trace_rows = [
        _trace_row(
            "EX/2020/page_1.pdf-1",
            final_answer="ERROR (this question crashed; see the trace)",
            final_numeric=None,
            steps=[{"step": 0, "action_taken": "error: TimeoutError('boom')"}],
        ),
        _trace_row("EX/2020/page_1.pdf-EXTRA", final_answer="10", final_numeric=10.0),
    ]
    archive, manifest, trace = _write_bundle(tmp_path, trace_rows=trace_rows)
    code, summary = _run_cli(archive, manifest, trace)

    assert code == 1
    assert summary["ok"] is False
    ts = summary["trace_summary"]
    assert ts["error_count"] == 1
    assert ts["error_sample_ids"] == ["EX/2020/page_1.pdf-1"]
    assert ts["missing_ids"] == ["EX/2020/page_1.pdf-2"]
    assert ts["extra_ids"] == ["EX/2020/page_1.pdf-EXTRA"]
    assert ts["missing_final_numeric_count"] == 1


def test_trace_non_finite_final_numeric_exits_nonzero(tmp_path: Path) -> None:
    trace_rows = [
        '{"sample_id": "EX/2020/page_1.pdf-1", "final_answer": "NaN", "final_numeric": NaN}',
        _trace_row("EX/2020/page_1.pdf-2", final_answer="42", final_numeric=42.0),
    ]
    archive, manifest, trace = _write_bundle(tmp_path, trace_rows=trace_rows)
    code, summary = _run_cli(archive, manifest, trace)

    assert code == 1
    assert summary["ok"] is False
    assert summary["trace_summary"]["invalid_final_numeric_count"] == 1


def test_corrupt_archive_or_missing_members_return_json_and_exit_nonzero(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"name": "finqa_test_100", "dataset": "finqa", "size": 1, "question_ids": ["q1"]}),
        encoding="utf-8",
    )

    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_text("not a zip", encoding="utf-8")
    code, summary = _run_cli(bad_zip, manifest_path)
    assert code == 1
    assert summary["ok"] is False
    assert summary["errors"]

    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w"):
        pass
    code2, summary2 = _run_cli(empty_zip, manifest_path)
    assert code2 == 1
    assert summary2["ok"] is False
    assert len(summary2["errors"]) >= 2

    # Missing archive and missing manifest
    code3, summary3 = _run_cli(tmp_path / "missing.zip", tmp_path / "missing.json")
    assert code3 == 1
    assert summary3["ok"] is False
    assert summary3["errors"]


def test_empty_chunks_and_malformed_jsonl_exit_nonzero(tmp_path: Path) -> None:
    archive, manifest, trace = _write_bundle(
        tmp_path,
        eval_rows=["{not-json"],
        chunk_rows=[],
        trace_rows=["not-json-either"],
    )
    code, summary = _run_cli(archive, manifest, trace)
    assert code == 1
    assert summary["ok"] is False
    assert summary["chunks_summary"]["chunk_count"] == 0
    assert any("empty" in err.lower() for err in summary["errors"])
    assert any("invalid JSON" in err for err in summary["errors"])


def test_punctuation_only_finqa_gold_referenced_count(tmp_path: Path) -> None:
    chunks = [
        _finqa_chunk("EX/2020/page_1.pdf:table_1", "Metric | 2020\nSales | 42", is_table=True),
        _finqa_chunk("EX/2020/page_1.pdf:text_0", "."),
    ]
    eval_rows = [
        _eval_sample("EX/2020/page_1.pdf-1", gold_evidence_ids=["EX/2020/page_1.pdf:table_1"]),
        _eval_sample("EX/2020/page_1.pdf-2", gold_evidence_ids=["EX/2020/page_1.pdf:text_0"]),
    ]
    archive, manifest, _ = _write_bundle(tmp_path, eval_rows=eval_rows, chunk_rows=chunks)
    code, summary = _run_cli(archive, manifest)
    assert code == 0
    assert summary["chunks_summary"]["punctuation_only_finqa_body_count"] == 1
    assert summary["chunks_summary"]["punctuation_only_finqa_gold_referenced_count"] == 1
