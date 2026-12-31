"""Offline tests for the fixed question sets used in every progress report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vg_rag.eval.fixed_set import (
    LOFIN_SEED,
    compare_with_manifest,
    fixed_order,
    lofin_eval_sample,
    lofin_groups,
    lofin_origin,
    merge_eval_files,
    parse_gold_number,
    select_lofin,
    split_doc_name,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "eval" / "fixed_sets" / "lofin_numeric_50.json"
FB_MANIFEST = ROOT / "data" / "eval" / "fixed_sets" / "financebench_numeric.json"
EVAL_DIR = ROOT / "data" / "eval"
RAW_DIR = ROOT / "data" / "raw" / "lofin" / "hf"

GROUPS = {
    "big": [f"big-{i}" for i in range(800)],
    "mid": [f"mid-{i}" for i in range(270)],
    "small": [f"small-{i}" for i in range(60)],
}


def test_order_does_not_depend_on_input_order() -> None:
    shuffled = {name: list(reversed(ids)) for name, ids in reversed(list(GROUPS.items()))}
    assert fixed_order(GROUPS, "seed") == fixed_order(shuffled, "seed")


def test_order_changes_with_the_seed_and_keeps_every_question_once() -> None:
    first, second = fixed_order(GROUPS, "seed-a"), fixed_order(GROUPS, "seed-b")
    assert first != second
    assert sorted(first) == sorted(qid for ids in GROUPS.values() for qid in ids)


def test_a_larger_set_contains_the_smaller_one() -> None:
    order = fixed_order(GROUPS, "seed")
    assert set(order[:50]) < set(order[:100]) < set(order[:400])


@pytest.mark.parametrize("size", [50, 100, 113, 400])
def test_every_prefix_mirrors_the_group_sizes(size: int) -> None:
    order = fixed_order(GROUPS, "seed")
    total = sum(len(ids) for ids in GROUPS.values())
    for name, ids in GROUPS.items():
        taken = sum(1 for qid in order[:size] if qid.startswith(name))
        assert abs(taken - size * len(ids) / total) <= 1


def test_a_question_in_two_groups_is_rejected() -> None:
    with pytest.raises(ValueError):
        fixed_order({"a": ["q1", "q2"], "b": ["q2"]}, "seed")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("-14.0%", -14.0),
        ("$ 240.41", 240.41),
        ("25012", 25012.0),
        (".385", 0.385),
        ("10 .", 10.0),
        ("44,804", 44804.0),
        (0.043, 0.043),
        ("8.2 billion", None),
        ("Yes", None),
        (None, None),
        (True, None),
    ],
)
def test_parse_gold_number(raw: object, expected: float | None) -> None:
    assert parse_gold_number(raw) == expected


def test_lofin_origin_and_doc_name() -> None:
    assert lofin_origin("AAL/2010/page_72.pdf-1") == "finqa"
    assert lofin_origin("openqa_324") == "secqa"
    assert lofin_origin("financebench_03029") == "financebench"
    assert split_doc_name("PFE_2023Q2_10Q") == ("PFE", 2023)
    assert split_doc_name("AAPL_2024-02-28_8K") == ("AAPL", 2024)
    assert split_doc_name("no-year") == (None, None)


def _row(qid: str, answer: object, answer_type: str = "table") -> dict:
    return {
        "qid": qid,
        "question": f"question of {qid}",
        "answer": answer,
        "answer2": None,
        "evidences": [{"doc_name": "AAL_2010_10K", "page_num": 81}],
        "answer_type": answer_type,
        "origin": lofin_origin(qid),
    }


def test_lofin_groups_leave_out_financebench_and_prose_answers() -> None:
    rows = [
        _row("AAL/2010/page_72.pdf-1", "5.01"),
        _row("AAL/2010/page_72.pdf-2", "-14.0%", "text"),
        _row("openqa_1", 27234),
        _row("openqa_2", "about twice as large"),
        _row("financebench_03029", "1577.00"),
    ]
    assert lofin_groups(rows) == {
        "finqa_table": ["AAL/2010/page_72.pdf-1"],
        "finqa_text": ["AAL/2010/page_72.pdf-2"],
        "secqa_table": ["openqa_1"],
    }


def test_lofin_eval_sample_does_not_give_the_document_away() -> None:
    sample = lofin_eval_sample(_row("AAL/2010/page_72.pdf-2", "-14.0%", "text"), "lofin_numeric_50")
    assert sample["sample_id"] == "AAL/2010/page_72.pdf-2"
    assert (sample["gold_numeric"], sample["gold_unit"]) == (-14.0, "%")
    assert sample["company"] is None and sample["year"] is None
    assert sample["metadata"]["evidences"] == [{"doc_name": "AAL_2010_10K", "page_num": 81}]


def _eval_row(sample_id: str, gold_answer: str, gold_numeric: float | None) -> dict:
    return {
        "sample_id": sample_id,
        "dataset": "financebench",
        "question": "q",
        "gold_answer": gold_answer,
        "gold_numeric": gold_numeric,
    }


def test_merge_keeps_every_numeric_question_once(tmp_path: Path) -> None:
    dev, test = tmp_path / "dev.jsonl", tmp_path / "test.jsonl"
    write_jsonl(dev, [_eval_row("fb_2", "12.5", 12.5), _eval_row("fb_9", "The margin fell.", None)])
    write_jsonl(test, [_eval_row("fb_1", "$1,577.00", None), _eval_row("fb_3", "No.", None)])
    manifest, kept = merge_eval_files([dev, test], "financebench_numeric")
    assert manifest["question_ids"] == ["fb_1", "fb_2"]
    assert manifest["size"] == len(kept) == 2
    everything, _ = merge_eval_files([dev, test], "financebench_all", numeric_only=False)
    assert everything["size"] == 4


def test_merge_rejects_a_question_that_is_in_two_files(tmp_path: Path) -> None:
    dev, test = tmp_path / "dev.jsonl", tmp_path / "test.jsonl"
    write_jsonl(dev, [_eval_row("fb_1", "1", 1.0)])
    write_jsonl(test, [_eval_row("fb_1", "1", 1.0)])
    with pytest.raises(ValueError):
        merge_eval_files([dev, test], "financebench_numeric")


def test_compare_with_manifest_reports_missing_extra_and_repeated() -> None:
    manifest = {"question_ids": ["a", "b", "c"]}
    assert compare_with_manifest(manifest, ["a", "b", "c"]) == {"missing": [], "extra": [], "repeated": []}
    assert compare_with_manifest(manifest, ["a", "a", "d"]) == {"missing": ["b", "c"], "extra": ["d"], "repeated": ["a"]}


def test_committed_lofin_set_is_well_formed() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ids = manifest["question_ids"]
    assert manifest["size"] == len(ids) == len(set(ids)) == 50
    assert sum(manifest["chosen_per_group"].values()) == 50
    assert not [qid for qid in ids if lofin_origin(qid) == "financebench"]
    assert manifest["rule"]["seed"] == LOFIN_SEED
    assert manifest["documents"] == sorted(set(manifest["documents"]))


def test_committed_lofin_set_can_be_rebuilt_from_the_question_files() -> None:
    if not (RAW_DIR / "numeric_table_test.jsonl").exists():
        pytest.skip("LOFin question files are not on this machine (data/raw is git-ignored)")
    committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rebuilt, samples = select_lofin(RAW_DIR, 50, revision=committed["source"]["revision"])
    assert rebuilt == committed
    assert [sample["sample_id"] for sample in samples] == committed["question_ids"]
    larger, _ = select_lofin(RAW_DIR, 100)
    assert larger["question_ids"][:50] == committed["question_ids"]


def test_committed_financebench_set_is_well_formed() -> None:
    manifest = json.loads(FB_MANIFEST.read_text(encoding="utf-8"))
    ids = manifest["question_ids"]
    assert manifest["size"] == len(ids) == len(set(ids)) == 52
    assert ids == sorted(ids)
    assert manifest["dataset"] == "financebench"


def test_committed_financebench_set_can_be_rebuilt_from_the_prepared_files() -> None:
    inputs = [EVAL_DIR / "financebench_dev.jsonl", EVAL_DIR / "financebench_test.jsonl"]
    if not all(path.exists() for path in inputs):
        pytest.skip("the prepared FinanceBench files are not on this machine (data/eval/*.jsonl is git-ignored)")
    committed = json.loads(FB_MANIFEST.read_text(encoding="utf-8"))
    rebuilt, samples = merge_eval_files(inputs, "financebench_numeric")
    assert rebuilt == committed
    assert [sample["sample_id"] for sample in samples] == committed["question_ids"]
