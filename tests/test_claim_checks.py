"""Tests for the six claim checks, on the proposal's running example (made-up company ABC).

d1: consolidated report for 2023, published 10/03/2024, page 12 prints 680 (2023) and 500 (2022).
d2: parent-company report for 2023, published 10/03/2024, prints 420 and 310.
d3: a correction published 20/04/2024 that changes the 2023 figure to 650.
The question is asked on 15/03/2024, so d3 does not exist yet.
"""

from __future__ import annotations

import unicodedata
from datetime import date

import pytest

from vg_rag.verifier.claim_checks import (
    Claim,
    ClaimVerdict,
    Slot,
    SourcePage,
    check_num,
    check_per,
    check_quote,
    check_time,
    declared_unit,
    feedback_lines,
    normalize_text,
    number_readings,
    open_failures,
    parse_numbers,
    phi,
    quote_on_page,
    unit_scale,
    verify_claim,
)

TAU = date(2024, 3, 15)

D1_P12 = SourcePage(
    doc_id="d1",
    page=12,
    text=(
        "Đơn vị tính: tỷ đồng\n"
        "Chỉ tiêu Năm 2023 Năm 2022\n"
        "Doanh thu thuần 4.250 3.900\n"
        "Lợi nhuận sau thuế 680 500\n"
    ),
    ticker="ABC",
    period="2023",
    scope="hợp nhất",
    published_on=date(2024, 3, 10),
    unit="tỷ đồng",
)
D2_P9 = D1_P12.model_copy(
    update={
        "doc_id": "d2",
        "page": 9,
        "scope": "công ty mẹ",
        "text": "Đơn vị tính: tỷ đồng\nChỉ tiêu Năm 2023 Năm 2022\nLợi nhuận sau thuế 420 310\n",
    }
)
D3_P1 = SourcePage(
    doc_id="d3",
    page=1,
    text="Đính chính: lợi nhuận sau thuế hợp nhất năm 2023 là 650 tỷ đồng.",
    ticker="ABC",
    period="2023",
    scope="hợp nhất",
    published_on=date(2024, 4, 20),
)

S1 = Slot(slot_id="s1", metric="lợi nhuận sau thuế", ticker="ABC", period="2023", scope="hợp nhất")
S2 = Slot(slot_id="s2", metric="lợi nhuận sau thuế", ticker="ABC", period="2022", scope="hợp nhất")
S3 = Slot(slot_id="s3", metric="tăng trưởng", operands=["s1", "s2"], formula="(s1 - s2) / abs(s2)")

C1 = Claim(slot_id="s1", value=680, unit="tỷ", quote="Lợi nhuận sau thuế 680 500", doc_id="d1", page=12)


def _verdict(**failed: bool) -> ClaimVerdict:
    checks = {name: True for name in ("time", "quote", "num", "ent", "per", "scope")}
    checks.update(failed)
    return ClaimVerdict(checks=checks)


def test_running_example_claim_passes_all_six_checks() -> None:
    verdict = verify_claim(C1, S1, D1_P12, TAU)

    assert verdict.checks == {name: True for name in ("time", "quote", "num", "ent", "per", "scope")}
    assert verdict.g == pytest.approx(1.0)
    assert verdict.failed == []
    assert verdict.passed is True


def test_time_check_at_the_day_before_and_the_day_of_publication() -> None:
    assert check_time(D1_P12, date(2024, 3, 9)) is False
    assert check_time(D1_P12, date(2024, 3, 10)) is True

    day_before = verify_claim(C1, S1, D1_P12, date(2024, 3, 9))
    assert day_before.failed == ["time"]
    assert day_before.g == pytest.approx(5 / 6)


def test_document_published_after_the_question_date_fails_time_only() -> None:
    claim = Claim(
        slot_id="s1",
        value=650,
        unit="tỷ",
        quote="lợi nhuận sau thuế hợp nhất năm 2023 là 650 tỷ đồng",
        doc_id="d3",
        page=1,
    )
    assert verify_claim(claim, S1, D3_P1, TAU).failed == ["time"]


def test_document_without_publication_date_fails_time() -> None:
    undated = D1_P12.model_copy(update={"published_on": None})
    assert check_time(undated, TAU) is False


def test_without_a_question_date_there_is_no_cutoff() -> None:
    undated = D1_P12.model_copy(update={"published_on": None})
    assert check_time(undated, None) is True
    assert check_time(None, None) is False


def test_quote_stitched_from_two_places_is_not_verbatim() -> None:
    stitched = C1.model_copy(update={"quote": "Lợi nhuận sau thuế 500"})
    assert check_quote(stitched, D1_P12) is False
    assert check_quote(C1, D1_P12) is True


def test_quote_survives_line_breaks_hyphenation_case_and_unicode_form() -> None:
    page = D1_P12.model_copy(
        update={"text": unicodedata.normalize("NFD", "LỢI NHUẬN SAU THUẾ của Tập đoàn tăng trư-\nởng  mạnh\ntrong năm")}
    )
    claim = C1.model_copy(update={"quote": "lợi nhuận sau thuế của tập đoàn tăng trưởng mạnh trong năm"})

    assert check_quote(claim, page) is True
    assert normalize_text("Tăng  trư-\n ởng") == "tăng trưởng"


def test_empty_quote_fails() -> None:
    assert check_quote(C1.model_copy(update={"quote": "  \n"}), D1_P12) is False


@pytest.mark.parametrize(
    ("value", "unit", "quote", "page_unit", "expected"),
    [
        (62849, "tỷ", "Doanh thu 62.849", "tỷ đồng", True),  # dot groups thousands
        (17.5, "%", "tăng 17,5% so với cùng kỳ", None, True),  # comma is the decimal mark
        (11025, "tỷ", "Lợi nhuận trước thuế đạt 11.025.", "tỷ đồng", True),  # sentence-final dot
        (1234, "triệu", "Lỗ thuần (1.234)", "triệu đồng", True),  # negative in parentheses
        (-1234, "triệu", "Lỗ thuần (1.234)", "triệu đồng", True),
        (0.68, "nghìn tỷ", "đạt 680 tỷ đồng", "triệu đồng", True),  # unit after the number wins
        (33, "triệu", "Lợi nhuận 33", "tỷ đồng", False),  # claim says triệu, table is tỷ
        (680, None, "Lợi nhuận sau thuế 680 500", "tỷ đồng", False),  # claim gives no unit
        (2023, "tỷ", "Lợi nhuận sau thuế 680 500", "tỷ đồng", False),  # number not in the quote
        (19.4, "%", "tăng trưởng 21,0%", None, False),
        (2024, "tỷ", "Năm 2024 tỷ lệ nợ xấu dưới 1,5%", "triệu đồng", False),  # "tỷ lệ" is no unit
        (11793, "tỷ", "đạt 11,793 tỷ đồng", None, True),  # English-style separator on a vi page
        (1179.3, "tỷ", "đạt 11,793 tỷ đồng", None, False),
    ],
)
def test_num_check_on_vietnamese_number_formats(
    value: float, unit: str | None, quote: str, page_unit: str | None, expected: bool
) -> None:
    claim = Claim(slot_id="s1", value=value, unit=unit, quote=quote, doc_id="d1", page=12)
    page = D1_P12.model_copy(update={"unit": page_unit})
    assert check_num(claim, page) is expected


def test_unit_is_read_from_the_page_text_when_metadata_has_none() -> None:
    no_metadata = D1_P12.model_copy(update={"unit": None})
    in_trieu = C1.model_copy(update={"value": 680000, "unit": "triệu"})

    assert declared_unit(no_metadata) == "tỷ đồng"
    assert declared_unit(SourcePage(doc_id="e", page=1, text="(in millions, except per share)")) == "millions"
    assert check_num(C1, no_metadata) is True
    assert check_num(in_trieu, no_metadata) is True  # 680 000 triệu is 680 tỷ
    assert check_num(C1.model_copy(update={"unit": "triệu"}), no_metadata) is False


def test_without_any_stated_unit_only_the_digits_are_compared() -> None:
    bare = SourcePage(doc_id="x", page=1, text="Capital expenditures 1,577", number_locale="en")
    claim = Claim(slot_id="s1", value=1577, unit="million", quote=bare.text, doc_id="x", page=1)

    assert declared_unit(bare) is None
    assert check_num(claim, bare) is True
    assert check_num(claim.model_copy(update={"value": 1578}), bare) is False


def test_num_check_on_english_number_format() -> None:
    page = SourcePage(
        doc_id="e1",
        page=40,
        text="Purchases of property, plant and equipment (1,577)",
        ticker="XYZ",
        unit="millions",
        number_locale="en",
    )
    in_millions = Claim(slot_id="s1", value=1577, unit="millions", quote=page.text, doc_id="e1", page=40)
    in_billions = in_millions.model_copy(update={"value": 1.577, "unit": "billions"})
    misread = in_millions.model_copy(update={"value": 1.577, "unit": "millions"})

    assert check_num(in_millions, page) is True
    assert check_num(in_billions, page) is True
    assert check_num(misread, page) is False


def test_number_readings_per_locale() -> None:
    assert number_readings("1.234.567,8", "vi") == [1234567.8]
    assert number_readings("1.234", "vi") == [1234.0]
    assert number_readings("17,5", "vi") == [17.5]
    assert number_readings("1,234,567", "vi") == [1234567.0]
    assert number_readings("11,793", "vi") == [11.793, 11793.0]  # ambiguous: both readings
    assert number_readings("1,577", "en") == [1577.0]
    assert number_readings("1.577", "en") == [1.577, 1577.0]
    assert number_readings("1.23.4", "vi") == []  # fits neither style: skipped, not guessed


def test_parse_numbers_reads_sign_and_unit() -> None:
    mentions = parse_numbers("Lỗ (1.234) triệu đồng, tăng 17,5% và đạt 62.849 tỷ.", "vi")

    assert [(m.value, m.negative, m.unit) for m in mentions] == [
        (1234.0, True, "triệu"),
        (17.5, False, "%"),
        (62849.0, False, "tỷ"),
    ]
    assert unit_scale("nghìn tỷ đồng") == (False, 1e12)
    assert unit_scale("Phần trăm") == (True, 1.0)


def test_wrong_ticker_fails_ent_only() -> None:
    other = S1.model_copy(update={"ticker": "XYZ"})
    assert verify_claim(C1, other, D1_P12, TAU).failed == ["ent"]


def test_period_check_accepts_the_comparative_column_but_not_an_unrelated_year() -> None:
    assert check_per(S2, D1_P12) is True  # the 2023 report prints the 2022 column
    assert check_per(S1.model_copy(update={"period": "2021"}), D1_P12) is False
    assert check_per(S1.model_copy(update={"period": None}), D1_P12) is False


def test_period_check_with_quarters() -> None:
    q2 = S1.model_copy(update={"period": "Q2 2024"})
    annual = D1_P12.model_copy(update={"period": "2024", "text": "Chỉ tiêu Năm 2024 Năm 2023"})
    quarterly = D1_P12.model_copy(update={"period": "quý 2 năm 2024", "text": "Chỉ tiêu Quý này Quý trước"})

    assert check_per(q2, annual) is False
    assert check_per(q2, quarterly) is True
    assert check_per(q2, annual.model_copy(update={"text": "Quý II/2024 so với Quý II/2023"})) is True


def test_parent_company_page_fails_scope_and_gets_the_scope_feedback() -> None:
    claim = Claim(slot_id="s1", value=420, unit="tỷ", quote="Lợi nhuận sau thuế 420 310", doc_id="d2", page=9)
    verdict = verify_claim(claim, S1, D2_P9, TAU)

    assert verdict.failed == ["scope"]
    assert verdict.g == pytest.approx(5 / 6)
    lines = feedback_lines(S1, verdict.failed)
    assert len(lines) == 1
    assert lines[0].startswith("[s1] ")
    assert "scope" in lines[0]


def test_claim_citing_a_page_that_is_not_in_the_corpus() -> None:
    # num only compares the claim with its own quote, so it is the one check that still passes.
    verdict = verify_claim(C1, S1, None, TAU)

    assert verdict.failed == ["time", "quote", "ent", "per", "scope"]
    assert verdict.g == pytest.approx(1 / 6)


def test_feedback_lines_follow_the_fixed_order() -> None:
    lines = feedback_lines(S1, ["scope", "quote", "num"])
    assert [line.split("Next: ")[1].split(" ")[0] for line in lines] == ["Copy", "Choose", "SEARCH"]


def test_phi_and_open_failures_on_the_running_example() -> None:
    slots = [S1, S2, S3]

    assert phi(slots, {}) == pytest.approx(0.0)
    assert open_failures(slots, {}) == [("s1", ["missing"]), ("s2", ["missing"])]

    # s1 has a passing claim; s2 only has a claim read from the parent-company report.
    verdicts = {"s1": [_verdict()], "s2": [_verdict(scope=False)]}
    assert phi(slots, verdicts) == pytest.approx((1 + 5 / 6 + 5 / 6) / 3)
    assert open_failures(slots, verdicts) == [("s2", ["scope"])]

    # A second, correct claim for s2 completes s2 and, through it, the derived slot s3.
    verdicts["s2"].append(_verdict())
    assert phi(slots, verdicts) == pytest.approx(1.0)
    assert open_failures(slots, verdicts) == []


def test_best_claim_of_a_slot_is_the_first_one_on_a_tie() -> None:
    verdicts = {"s1": [_verdict(quote=False), _verdict(num=False)]}
    assert open_failures([S1], verdicts) == [("s1", ["quote"])]


# Two passages as the FinanceBench text has them: the label and its figures on separate lines,
# no dollar sign; and a label whose spaces were lost when the PDF was read.
BALANCE_SHEET = (
    "Prepaid expenses and other current assets\n1,968\n1,130\n"
    "Total current assets\n16,525\n15,134\nProperty, plant and equipment, net\n4,744\n"
)
CASH_FLOW = "(47,478)\n(27,624)\nNetcashprovidedbyoperatingactivities\n381,603\n465,699\n"
INCOME = "net of tax\n(4)\n9\n(14)\nNet income\n$3,033 $10,073 $11,588\nBasic earnings per share\n"


def test_exact_quote_check_rejects_a_quote_with_an_added_dollar_sign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VG_QUOTE_MATCH", raising=False)

    assert quote_on_page("Total current assets 16,525", BALANCE_SHEET) is True
    assert quote_on_page("Total current assets $16,525", BALANCE_SHEET) is False
    assert quote_on_page("Net cash provided by operating activities 381,603", CASH_FLOW) is False
    assert quote_on_page("Net income $11,588", INCOME) is False
    assert quote_on_page("Net income $3,033 $10,073 $11,588", INCOME) is True


def test_loose_quote_check_ignores_spaces_and_symbols_but_no_letter_or_digit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VG_QUOTE_MATCH", "loose")

    assert quote_on_page("Total current assets $16,525", BALANCE_SHEET) is True
    assert quote_on_page("Net cash provided by operating activities $381,603", CASH_FLOW) is True
    assert quote_on_page("current assets 16,525 15,134", BALANCE_SHEET) is True  # starts mid-label

    assert quote_on_page("Total current assets $16,526", BALANCE_SHEET) is False  # other number
    assert quote_on_page("Total current assets 6,525", BALANCE_SHEET) is False  # part of a number
    # A row prints one figure per year: the quote may leave out the years it does not need.
    assert quote_on_page("Net income $11,588", INCOME) is True
    assert quote_on_page("Net income 3,033 11,588", INCOME) is True
    assert quote_on_page("Total current assets 15,134", BALANCE_SHEET) is True

    assert quote_on_page("Total assets 16,525", BALANCE_SHEET) is False  # a word left out
    assert quote_on_page("Total current assets 4,744", BALANCE_SHEET) is False  # the next row's figure
    assert quote_on_page("Total current assets 1,130", BALANCE_SHEET) is False  # the row before
    assert quote_on_page("Net income 11,588 3,033", INCOME) is False  # figures out of order
    assert quote_on_page("net of tax 11,588", INCOME) is False  # a label stands in between
    assert quote_on_page("Total current liabilities 16,525", BALANCE_SHEET) is False
    assert quote_on_page(" $ ", BALANCE_SHEET) is False  # nothing left to compare

    page = D1_P12.model_copy(update={"text": BALANCE_SHEET})
    claim = C1.model_copy(update={"quote": "Total current assets $16,525"})
    assert check_quote(claim, page) is True
    assert check_quote(claim, None) is False
