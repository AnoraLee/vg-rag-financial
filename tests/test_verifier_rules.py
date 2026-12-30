"""Unit tests for bilingual (EN/VI) R1-R5 financial verification rules and ablation toggles."""

from __future__ import annotations

import pytest

from vg_rag.config import VerifierRulesConfig
from vg_rag.schemas import (
    ChunkMetadata,
    DocumentChunk,
    DraftAnswer,
    ExtractedFact,
    RetrievedChunk,
)
from vg_rag.verifier import RuleBasedVerifier, extract_query_requirements


def _make_chunk(
    chunk_id: str,
    text: str,
    company: str = "Acme Corp",
    year: int = 2023,
    period: str = "FY2023",
    scope: str = "consolidated",
    section: str = "income_statement",
    note_ref: str | None = None,
    unit: str = "millions",
    currency: str = "USD",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            text=text,
            metadata=ChunkMetadata(
                company=company,
                year=year,
                period=period,
                scope=scope,
                section=section,
                note_ref=note_ref,
                unit=unit,
                currency=currency,
            ),
        ),
        score=0.9,
    )


def test_extract_query_requirements_bilingual() -> None:
    req_en = extract_query_requirements(
        "What was the consolidated revenue growth (in millions USD) for FY2023 vs FY2022? See Note 14.",
        known_company="Apple",
    )
    assert req_en.company == "Apple"
    assert req_en.years == [2022, 2023]
    assert req_en.scope == "consolidated"
    assert req_en.expected_unit == "millions"
    assert req_en.expected_currency == "USD"
    assert "note_14" in req_en.requested_note_refs
    assert req_en.requires_calculation is True

    req_vi = extract_query_requirements(
        "Doanh thu hợp nhất Quý 3 năm 2023 (tỷ đồng) theo Thuyết minh 14 là bao nhiêu?"
    )
    assert req_vi.periods == ["Q3 2023"]
    assert req_vi.scope == "consolidated"
    assert req_vi.expected_unit == "billions"
    assert req_vi.expected_currency == "VND"
    assert "note_14" in req_vi.requested_note_refs

    req_vi_pct = extract_query_requirements(
        "Tỷ lệ tăng trưởng doanh thu năm 2023 là bao nhiêu?"
    )
    assert req_vi_pct.expected_unit == "percent"


def test_verifier_passes_valid_grounded_answer() -> None:
    chunks = [
        _make_chunk("c1", "FY2023 Consolidated Revenue: 1,250 million USD. FY2022 Revenue: 1,000 million USD."),
    ]
    draft = DraftAnswer(
        answer_text="Revenue growth was 25%.",
        numeric_answer=25.0,
        unit="percent",
        currency="USD",
        formula="(1250 - 1000) / 1000 * 100",
        facts=[
            ExtractedFact(label="Rev2023", value=1250.0, unit="millions", currency="USD", chunk_id="c1"),
            ExtractedFact(label="Rev2022", value=1000.0, unit="millions", currency="USD", chunk_id="c1"),
        ],
        cited_chunk_ids=["c1"],
    )
    req = extract_query_requirements("What was consolidated revenue growth % in FY2023 vs FY2022?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    assert result.passed is True
    assert result.violations == []
    assert result.computed_value == pytest.approx(25.0)


def test_r1_detects_missing_year_and_scope_conflict() -> None:
    chunks = [_make_chunk("c1", "FY2022 Revenue: 1,000", year=2022, period="FY2022", scope="separate")]
    draft = DraftAnswer(answer_text="1000", numeric_answer=1000.0, cited_chunk_ids=["c1"])
    req = extract_query_requirements("What was consolidated revenue in FY2023?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    r1_errors = [v for v in result.violations if v.rule_id == "R1"]
    assert len(r1_errors) >= 2
    assert all(v.action == "re_retrieve" for v in r1_errors)


def test_r2_detects_unit_scale_mismatch() -> None:
    chunks = [_make_chunk("c1", "Revenue: 2 billion. Cost: 500 million.")]
    draft = DraftAnswer(
        answer_text="1500",
        numeric_answer=1500.0,
        unit="millions",
        facts=[
            ExtractedFact(label="Revenue", value=2.0, unit="billions", currency="USD", chunk_id="c1"),
            ExtractedFact(label="Cost", value=500.0, unit="millions", currency="USD", chunk_id="c1"),
        ],
        cited_chunk_ids=["c1"],
    )
    req = extract_query_requirements("What is profit in millions USD?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    assert any(v.rule_id == "R2" for v in result.violations)


def test_r3_detects_ungrounded_fact() -> None:
    chunks = [_make_chunk("c1", "FY2023 Revenue was 1,250 million USD.")]
    draft = DraftAnswer(
        answer_text="9999",
        numeric_answer=9999.0,
        facts=[ExtractedFact(label="Revenue", value=9999.0, unit="millions", chunk_id="c1")],
        cited_chunk_ids=["c1"],
    )
    req = extract_query_requirements("What was FY2023 revenue?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    assert any(v.rule_id == "R3" for v in result.violations)


def test_r4_detects_arithmetic_error_and_can_be_disabled() -> None:
    chunks = [_make_chunk("c1", "FY2023 Revenue: 1,250. FY2022 Revenue: 1,000.")]
    draft = DraftAnswer(
        answer_text="30%",
        numeric_answer=30.0,
        unit="percent",
        formula="(1250 - 1000) / 1000 * 100",
        facts=[
            ExtractedFact(label="Rev2023", value=1250.0, unit="millions", chunk_id="c1"),
            ExtractedFact(label="Rev2022", value=1000.0, unit="millions", chunk_id="c1"),
        ],
        cited_chunk_ids=["c1"],
    )
    req = extract_query_requirements("Revenue growth % in FY2023 vs FY2022?")

    res_on = RuleBasedVerifier().verify(req, draft, chunks)
    assert not res_on.passed
    assert any(v.rule_id == "R4" for v in res_on.violations)
    assert res_on.computed_value == pytest.approx(25.0)

    # Ablation: disable R4
    res_off = RuleBasedVerifier(VerifierRulesConfig(r4_symbolic_arithmetic=False)).verify(req, draft, chunks)
    assert res_off.passed is True


def test_r5_detects_missing_footnote_reference() -> None:
    chunks = [_make_chunk("c1", "Total debt was 500 million. See Note 14 for debt maturity schedule.")]
    draft = DraftAnswer(answer_text="500 million", numeric_answer=500.0, cited_chunk_ids=["c1"])
    req = extract_query_requirements("Break down debt maturity per Note 14.")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    r5 = [v for v in result.violations if v.rule_id == "R5"]
    assert len(r5) >= 1
    assert r5[0].action == "re_retrieve"
    assert r5[0].suggested_filter is not None
    assert r5[0].suggested_filter.note_ref == "note_14"


def test_r3_grounds_uncommad_four_digit_number() -> None:
    chunks = [_make_chunk("c1", "3M FY2018 capital expenditure was $1577.00 million.")]
    draft = DraftAnswer(
        answer_text="$1577.00 million",
        numeric_answer=1577.0,
        unit="millions",
        currency="USD",
        facts=[ExtractedFact(label="CapEx", value=1577.0, unit="millions", currency="USD", chunk_id="c1")],
        cited_chunk_ids=["c1"],
    )
    req = extract_query_requirements("What is FY2018 capital expenditure in millions USD?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    assert result.passed is True
    assert result.violations == []


def test_chunker_metadata_section_and_note_ref_regressions() -> None:
    from vg_rag.ingestion.chunker import extract_metadata_from_text

    balance_sheet_text = (
        "3M Company and Subsidiaries\n"
        "Consolidated Balance Shee t\n"
        "At December 31, 2018\n"
        "(Dollars in millions)\n"
        "Total assets $36,500\n"
        "Total liabilities $26,652\n"
        "Commitments and contingencies (Note 16)\n"
        "The accompanying Notes to Consolidated Financial Statements are an integral part of this statement."
    )
    bs_meta = extract_metadata_from_text(balance_sheet_text)
    assert bs_meta.section == "balance_sheet"
    assert bs_meta.note_ref is None

    note_text = "Note 14: Debt maturity schedule for 2024 is 120 million USD."
    note_meta = extract_metadata_from_text(note_text)
    assert note_meta.section == "notes"
    assert note_meta.note_ref == "note_14"


def test_r5_rejects_empty_answer_and_missing_citations() -> None:
    chunks = [_make_chunk("c1", "FY2018 capital expenditure was $1,577 million.")]
    draft = DraftAnswer(answer_text="", numeric_answer=None, cited_chunk_ids=[])
    req = extract_query_requirements("What is FY2018 capital expenditure?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    assert result.passed is False
    r5_msgs = [v.message for v in result.violations if v.rule_id == "R5"]
    assert any("empty" in msg.lower() for msg in r5_msgs)
    assert any("cite" in msg.lower() for msg in r5_msgs)


def test_r5_ignores_bystander_chunk_footnote_references() -> None:
    chunks = [
        _make_chunk("c1", "FY2022 Revenue was 34,229 million USD."),
        _make_chunk("c_bystander", "Impairment charges related to PFAS (see Note 15)."),
    ]
    draft = DraftAnswer(
        answer_text="34,229 million USD",
        numeric_answer=34229.0,
        unit="millions",
        currency="USD",
        facts=[ExtractedFact(label="Revenue", value=34229.0, unit="millions", currency="USD", chunk_id="c1")],
        cited_chunk_ids=["c1"],
    )
    req = extract_query_requirements("What was FY2022 revenue in millions USD?")
    result = RuleBasedVerifier().verify(req, draft, chunks)
    assert result.passed is True
    assert result.violations == []


