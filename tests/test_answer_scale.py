"""Offline tests for the kinds of miss of wrong and refused answers."""

from __future__ import annotations

from vg_rag.eval.answer_scale import RIGHT, describe, describe_run, miss_kind, summarise
from vg_rag.schemas import EvalSample, RAGResult


def _sample(sample_id: str, gold: float | None, answer: str = "") -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        dataset="lofin",
        question="q",
        gold_answer=answer or str(gold),
        gold_numeric=gold,
    )


def _result(sample_id: str, number: float | None, mode: str = "closed_book",
            verified: bool = False, text: str = "") -> RAGResult:
    return RAGResult(sample_id=sample_id, mode=mode, question="q", final_answer=text,
                     final_numeric=number, verified=verified)


def test_miss_kind_names_scale_and_sign() -> None:
    assert miss_kind(0.526, 52.6) == "fraction for a percent"
    assert miss_kind(13.1, 0.131) == "percent for a fraction"
    assert miss_kind(22.0, -22.0) == "opposite sign"
    assert miss_kind(1234.0, 1.234) == "thousand times too large"
    assert miss_kind(1.234, 1234.0) == "thousand times too small"
    assert miss_kind(5.0, 52.6) == "other number"
    assert miss_kind(None, 52.6) == "no number"


def test_miss_kind_does_not_use_the_absolute_tolerance() -> None:
    # 10 / 100 = 0.10 is within 0.05 of 0.131, but it is not the same figure.
    assert miss_kind(10.0, 0.131) == "other number"
    # A gold answer of zero has no scale or sign.
    assert miss_kind(3.0, 0.0) == "other number"


def test_describe_follows_the_scorer_for_the_outcome() -> None:
    sample = _sample("a", 52.6)
    assert describe(sample, _result("a", 52.6)) == {
        "sample_id": "a", "outcome": "correct", "number": RIGHT}
    assert describe(sample, _result("a", 0.526))["outcome"] == "wrong"
    assert describe(sample, _result("a", 0.526))["number"] == "fraction for a percent"
    # A method with a final check that did not pass counts as refused, whatever its number.
    refused = describe(sample, _result("a", 52.6, mode="oracle", verified=False))
    assert refused == {"sample_id": "a", "outcome": "refused", "number": RIGHT}


def test_describe_reads_the_number_from_the_text_when_none_is_given() -> None:
    sample = _sample("a", 52.6)
    assert describe(sample, _result("a", None, text="52.6"))["outcome"] == "correct"
    assert describe(sample, _result("a", None, text="no answer"))["number"] == "no number"


def test_describe_skips_questions_without_a_numeric_gold_answer() -> None:
    assert describe(_sample("a", None, answer="a paragraph"), _result("a", 1.0)) is None


def test_summarise_counts_kinds_inside_wrong_and_refused() -> None:
    samples = [_sample(str(i), 52.6) for i in range(6)]
    results = [
        _result("0", 52.6),                                   # correct
        _result("1", 0.526),                                  # wrong, fraction for a percent
        _result("2", 7.0),                                    # wrong, other number
        _result("3", 52.6, mode="oracle", verified=False),    # refused, right number
        _result("4", None, mode="oracle", verified=False),    # refused, no number
        _result("5", 52.6, mode="oracle", verified=True),     # correct
        _result("not in the question file", 1.0),
    ]
    rows = describe_run(samples, results)
    assert len(rows) == 6
    s = summarise(rows)
    assert (s["questions"], s["correct"], s["wrong"], s["refused"]) == (6, 2, 2, 2)
    assert s["wrong_by_kind"] == {"fraction for a percent": 1, "other number": 1}
    assert s["refused_by_kind"] == {"no number": 1, RIGHT: 1}
    assert s["right_number_also_when_refused"] == 3
    assert s["wrong_only_by_percent_or_fraction"] == 1
