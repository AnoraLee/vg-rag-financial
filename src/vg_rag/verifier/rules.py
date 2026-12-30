"""Rule-based verification checks R1-R5 for bilingual (EN/VI) financial QA."""

from __future__ import annotations

import math
import re

from vg_rag.schemas import (
    DraftAnswer,
    ExtractedFact,
    QueryRequirements,
    RetrievalFilter,
    RetrievedChunk,
    RuleViolation,
)

from .calculator import UnsafeExpressionError, parse_financial_number, safe_eval_expression

UNIT_SCALES: dict[str, float] = {
    "ones": 1.0,
    "one": 1.0,
    "unit": 1.0,
    "units": 1.0,
    "thousands": 1e3,
    "thousand": 1e3,
    "k": 1e3,
    "nghìn": 1e3,
    "ngàn": 1e3,
    "millions": 1e6,
    "million": 1e6,
    "m": 1e6,
    "mm": 1e6,
    "mn": 1e6,
    "triệu": 1e6,
    "billions": 1e9,
    "billion": 1e9,
    "b": 1e9,
    "bn": 1e9,
    "tỷ": 1e9,
}

_UNIT_CANONICAL: dict[str, str] = {
    "ones": "ones",
    "one": "ones",
    "unit": "ones",
    "units": "ones",
    "thousands": "thousands",
    "thousand": "thousands",
    "k": "thousands",
    "nghìn": "thousands",
    "ngàn": "thousands",
    "millions": "millions",
    "million": "millions",
    "m": "millions",
    "mm": "millions",
    "mn": "millions",
    "triệu": "millions",
    "billions": "billions",
    "billion": "billions",
    "b": "billions",
    "bn": "billions",
    "tỷ": "billions",
    "percent": "percent",
    "percentage": "percent",
    "%": "percent",
    "ratio": "ratio",
}

_YEAR_RE = re.compile(r"\b(?:FY\s*)?(20[0-3]\d|199\d)\b", re.IGNORECASE)
_PERIOD_EN_RE = re.compile(r"\b(Q[1-4])\s*[-/]?\s*(20[0-3]\d)\b", re.IGNORECASE)
_PERIOD_VI_RE = re.compile(r"\b(?:quý|quy)\s*([1-4])\s*(?:năm\s*|[-/])?\s*(20[0-3]\d)\b", re.IGNORECASE)
_NOTE_RE = re.compile(r"\b(?:note|thuyết\s+minh)\s*(?:no\.?\s*)?(\d{1,3}[a-z]?)\b", re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])\(?\s*[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*\)?(?![A-Za-z0-9_])"
)

_CALC_KEYWORDS = re.compile(
    r"growth|change|margin|ratio|increase|decrease|difference|percent|%|average|sum|total|yoy|"
    r"tăng\s+trưởng|thay\s+đổi|biên|tỷ\s+lệ|tỷ\s+suất|chênh\s+lệch|phần\s+trăm|trung\s+bình|tổng",
    re.IGNORECASE,
)

_SECTION_KEYWORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"balance\s+sheet|bảng\s+cân\s+đối", re.IGNORECASE), "balance_sheet"),
    (re.compile(r"income\s+statement|kết\s+quả\s+kinh\s+doanh", re.IGNORECASE), "income_statement"),
    (re.compile(r"cash\s+flow|lưu\s+chuyển\s+tiền\s+tệ", re.IGNORECASE), "cash_flow"),
]


def normalize_unit(unit: str | None) -> str | None:
    if not unit:
        return None
    cleaned = unit.strip().lower()
    for key, canonical in _UNIT_CANONICAL.items():
        if cleaned == key or key in cleaned.split():
            return canonical
    if "tỷ" in cleaned:
        return "billions"
    if "triệu" in cleaned:
        return "millions"
    if "nghìn" in cleaned or "ngàn" in cleaned:
        return "thousands"
    if "%" in cleaned or "percent" in cleaned or "phần trăm" in cleaned:
        return "percent"
    return cleaned


def extract_query_requirements(
    question: str,
    known_company: str | None = None,
) -> QueryRequirements:
    """Extract period, year, scope, unit, currency, section, and note requirements from a query."""
    years = sorted({int(m.group(1)) for m in _YEAR_RE.finditer(question)})
    periods: list[str] = []
    for m in _PERIOD_EN_RE.finditer(question):
        periods.append(f"{m.group(1).upper()} {m.group(2)}")
    for m in _PERIOD_VI_RE.finditer(question):
        periods.append(f"Q{m.group(1)} {m.group(2)}")
    periods = sorted(set(periods))

    scope: str | None = None
    if re.search(r"\bconsolidated\b|hợp\s+nhất", question, re.IGNORECASE):
        scope = "consolidated"
    elif re.search(r"\bseparate\b|\bstandalone\b|công\s+ty\s+mẹ|bctc\s+riêng", question, re.IGNORECASE):
        scope = "separate"

    expected_unit: str | None = None
    if re.search(
        r"\bin\s+billions?\b|\btỷ\s+(?:đồng|vnd|vnđ|usd)\b|\d+\s*tỷ\b",
        question,
        re.IGNORECASE,
    ):
        expected_unit = "billions"
    elif re.search(r"\bin\s+millions?\b|\btriệu\s*(?:đồng|vnd|usd)?\b", question, re.IGNORECASE):
        expected_unit = "millions"
    elif re.search(r"\bin\s+thousands?\b|\bnghìn\s*(?:đồng|vnd|usd)?\b|\bngàn\s*(?:đồng|vnd|usd)?\b", question, re.IGNORECASE):
        expected_unit = "thousands"
    elif re.search(r"%|percent(?:age)?|margin|growth|biên|tỷ\s+lệ|tỷ\s+suất|phần\s+trăm", question, re.IGNORECASE):
        expected_unit = "percent"

    expected_currency: str | None = None
    if re.search(r"\bVND\b|VNĐ|\bđồng\b", question, re.IGNORECASE):
        expected_currency = "VND"
    elif re.search(r"\bUSD\b|\$", question):
        expected_currency = "USD"
    elif re.search(r"\bEUR\b|€", question):
        expected_currency = "EUR"

    sections = [name for pattern, name in _SECTION_KEYWORDS if pattern.search(question)]
    note_refs = sorted({f"note_{m.group(1).lower()}" for m in _NOTE_RE.finditer(question)})

    return QueryRequirements(
        company=known_company,
        years=years,
        periods=periods,
        scope=scope,
        expected_unit=expected_unit,
        expected_currency=expected_currency,
        requested_sections=sections,
        requested_note_refs=note_refs,
        requires_calculation=bool(_CALC_KEYWORDS.search(question)),
    )


def _close_enough(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _chunk_map(chunks: list[RetrievedChunk]) -> dict[str, RetrievedChunk]:
    return {item.chunk.chunk_id: item for item in chunks}


def _extract_numbers_from_text(text: str) -> list[float]:
    values: list[float] = []
    for match in _NUMBER_TOKEN_RE.finditer(text):
        parsed = parse_financial_number(match.group(0))
        if parsed is not None:
            values.append(parsed)
    return values


def _value_appears_in_text(value: float, text: str, rel_tol: float = 0.01, abs_tol: float = 0.05) -> bool:
    candidates = _extract_numbers_from_text(text)
    for cand in candidates:
        if _close_enough(value, cand, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
        # Handle accounting sign displayed via parentheses or prose ("loss of 120")
        if _close_enough(abs(value), abs(cand), rel_tol=rel_tol, abs_tol=abs_tol) and (
            cand < 0 or value < 0
        ):
            return True
    return False


def check_r1_period_entity_scope(
    requirements: QueryRequirements,
    draft: DraftAnswer,
    chunks: list[RetrievedChunk],
) -> list[RuleViolation]:
    """R1: Verify entity, reporting period/year, and consolidation scope consistency."""
    violations: list[RuleViolation] = []
    cmap = _chunk_map(chunks)
    cited = [cmap[cid] for cid in draft.cited_chunk_ids if cid in cmap]
    active_chunks = cited or chunks

    # Company mismatch check
    if requirements.company:
        req_comp = requirements.company.lower()
        mismatched = [
            c.chunk.chunk_id
            for c in active_chunks
            if c.chunk.metadata.company and req_comp not in c.chunk.metadata.company.lower()
            and c.chunk.metadata.company.lower() not in req_comp
        ]
        if mismatched and len(mismatched) == len(active_chunks):
            violations.append(
                RuleViolation(
                    rule_id="R1",
                    message=f"Cited chunks do not match requested company '{requirements.company}'.",
                    action="re_retrieve",
                    suggested_query=f"{requirements.company} financial statements",
                    suggested_filter=RetrievalFilter(company=requirements.company),
                    details={"mismatched_chunk_ids": mismatched},
                )
            )

    # Year coverage check
    if requirements.years:
        available_years: set[int] = set()
        for c in active_chunks:
            if c.chunk.metadata.year is not None:
                available_years.add(c.chunk.metadata.year)
            for m in _YEAR_RE.finditer(c.chunk.text):
                available_years.add(int(m.group(1)))
        missing_years = [yr for yr in requirements.years if yr not in available_years]
        if missing_years:
            yr = missing_years[0]
            violations.append(
                RuleViolation(
                    rule_id="R1",
                    message=f"Missing evidence for requested fiscal year(s): {missing_years}.",
                    action="re_retrieve",
                    suggested_query=f"{requirements.company or ''} FY{yr}".strip(),
                    suggested_filter=RetrievalFilter(
                        company=requirements.company,
                        year=yr,
                        scope=requirements.scope,
                    ),
                    details={"missing_years": missing_years},
                )
            )

    # Period (quarter) mismatch check
    if requirements.periods:
        available_periods = {
            c.chunk.metadata.period.upper()
            for c in active_chunks
            if c.chunk.metadata.period
        }
        # Also detect inline quarter text
        for c in active_chunks:
            for m in _PERIOD_EN_RE.finditer(c.chunk.text):
                available_periods.add(f"{m.group(1).upper()} {m.group(2)}")
            for m in _PERIOD_VI_RE.finditer(c.chunk.text):
                available_periods.add(f"Q{m.group(1)} {m.group(2)}")
        missing_periods = [p for p in requirements.periods if p.upper() not in available_periods]
        if missing_periods:
            period = missing_periods[0]
            violations.append(
                RuleViolation(
                    rule_id="R1",
                    message=f"Missing evidence for requested period(s): {missing_periods}.",
                    action="re_retrieve",
                    suggested_query=f"{requirements.company or ''} {period}".strip(),
                    suggested_filter=RetrievalFilter(
                        company=requirements.company,
                        period=period,
                        scope=requirements.scope,
                    ),
                    details={"missing_periods": missing_periods},
                )
            )

    # Scope consistency check (consolidated vs separate)
    if requirements.scope:
        scopes_found = {c.chunk.metadata.scope for c in active_chunks if c.chunk.metadata.scope}
        if scopes_found and requirements.scope not in scopes_found:
            violations.append(
                RuleViolation(
                    rule_id="R1",
                    message=(
                        f"Requested scope '{requirements.scope}' conflicts with retrieved "
                        f"scope(s) {sorted(scopes_found)}."
                    ),
                    action="re_retrieve",
                    suggested_query=f"{requirements.company or ''} {requirements.scope} financial statements".strip(),
                    suggested_filter=RetrievalFilter(
                        company=requirements.company,
                        year=requirements.years[0] if requirements.years else None,
                        scope=requirements.scope,
                    ),
                    details={"found_scopes": sorted(scopes_found)},
                )
            )

    return violations


def check_r2_unit_scale(
    requirements: QueryRequirements,
    draft: DraftAnswer,
    chunks: list[RetrievedChunk],
) -> list[RuleViolation]:
    """R2: Detect unit/scale/currency mismatches across extracted facts and final answer."""
    violations: list[RuleViolation] = []
    cmap = _chunk_map(chunks)

    # Check scale consistency across operands in facts
    fact_scales: dict[str, list[str]] = {}
    fact_currencies: set[str] = set()
    for fact in draft.facts:
        raw_unit = fact.unit or (cmap[fact.chunk_id].chunk.metadata.unit if fact.chunk_id in cmap else None)
        norm_unit = normalize_unit(raw_unit)
        if norm_unit in UNIT_SCALES:
            fact_scales.setdefault(norm_unit, []).append(fact.label)
        raw_curr = fact.currency or (
            cmap[fact.chunk_id].chunk.metadata.currency if fact.chunk_id in cmap else None
        )
        if raw_curr:
            fact_currencies.add(raw_curr.upper())

    if len(fact_scales) > 1:
        violations.append(
            RuleViolation(
                rule_id="R2",
                message=(
                    f"Inconsistent monetary scales across extracted facts: {dict(fact_scales)}. "
                    "Convert all operands to the same scale before calculating."
                ),
                action="re_reason",
                details={"fact_scales": fact_scales},
            )
        )

    if len(fact_currencies) > 1:
        violations.append(
            RuleViolation(
                rule_id="R2",
                message=f"Mixed currencies across extracted facts: {sorted(fact_currencies)}.",
                action="re_reason",
                details={"currencies": sorted(fact_currencies)},
            )
        )

    # Check answer unit against expected unit in question (skip ratio/percent vs scale conflicts
    # only if answer itself contradicts requested scale)
    draft_unit = normalize_unit(draft.unit)
    req_unit = normalize_unit(requirements.expected_unit)
    if req_unit and draft_unit and req_unit != draft_unit:
        violations.append(
            RuleViolation(
                rule_id="R2",
                message=(
                    f"Answer unit '{draft_unit}' does not match requested unit '{req_unit}'."
                ),
                action="re_reason",
                details={"expected_unit": req_unit, "actual_unit": draft_unit},
            )
        )

    if requirements.expected_currency and draft.currency:
        if requirements.expected_currency.upper() != draft.currency.upper():
            violations.append(
                RuleViolation(
                    rule_id="R2",
                    message=(
                        f"Answer currency '{draft.currency}' does not match requested currency "
                        f"'{requirements.expected_currency}'."
                    ),
                    action="re_reason",
                    details={
                        "expected_currency": requirements.expected_currency,
                        "actual_currency": draft.currency,
                    },
                )
            )

    return violations


def check_r3_numerical_grounding(
    draft: DraftAnswer,
    chunks: list[RetrievedChunk],
    relative_tolerance: float = 0.01,
    absolute_tolerance: float = 0.05,
) -> list[RuleViolation]:
    """R3: Verify every extracted numeric fact appears in its cited evidence chunk."""
    violations: list[RuleViolation] = []
    cmap = _chunk_map(chunks)

    for fact in draft.facts:
        if not fact.chunk_id or fact.chunk_id not in cmap:
            violations.append(
                RuleViolation(
                    rule_id="R3",
                    message=(
                        f"Fact '{fact.label}' ({fact.value}) cites missing/unknown chunk_id "
                        f"'{fact.chunk_id}'."
                    ),
                    action="re_retrieve",
                    suggested_query=fact.label,
                    details={"fact": fact.model_dump()},
                )
            )
            continue

        chunk_text = cmap[fact.chunk_id].chunk.text
        if not _value_appears_in_text(
            fact.value,
            chunk_text,
            rel_tol=relative_tolerance,
            abs_tol=absolute_tolerance,
        ):
            violations.append(
                RuleViolation(
                    rule_id="R3",
                    message=(
                        f"Fact '{fact.label}' with value {fact.value} could not be grounded "
                        f"in chunk '{fact.chunk_id}'."
                    ),
                    action="re_reason",
                    details={"fact": fact.model_dump(), "chunk_id": fact.chunk_id},
                )
            )

    return violations


def _substitute_fact_labels(formula: str, facts: list[ExtractedFact]) -> str:
    expr = formula
    # Replace longest labels first to prevent partial prefix collisions.
    for fact in sorted(facts, key=lambda f: len(f.label), reverse=True):
        if fact.label and fact.label in expr:
            expr = expr.replace(fact.label, f"({fact.value})")
    return expr


def check_r4_symbolic_arithmetic(
    draft: DraftAnswer,
    relative_tolerance: float = 0.01,
    absolute_tolerance: float = 1e-4,
) -> tuple[list[RuleViolation], float | None]:
    """R4: Evaluate `draft.formula` symbolically and compare against `draft.numeric_answer`."""
    if not draft.formula:
        return [], None

    candidate_expr = _substitute_fact_labels(draft.formula, draft.facts)
    try:
        computed = safe_eval_expression(candidate_expr)
    except (UnsafeExpressionError, ZeroDivisionError) as exc:
        return (
            [
                RuleViolation(
                    rule_id="R4",
                    message=f"Could not evaluate formula '{draft.formula}': {exc}",
                    action="re_calculate",
                    details={"formula": draft.formula, "error": str(exc)},
                )
            ],
            None,
        )

    if draft.numeric_answer is None:
        return (
            [
                RuleViolation(
                    rule_id="R4",
                    message=(
                        f"Formula '{draft.formula}' evaluates to {computed:.6g}, "
                        "but `numeric_answer` is missing."
                    ),
                    action="re_calculate",
                    details={"formula": draft.formula, "computed_value": computed},
                )
            ],
            computed,
        )

    if not _close_enough(draft.numeric_answer, computed, rel_tol=relative_tolerance, abs_tol=absolute_tolerance):
        return (
            [
                RuleViolation(
                    rule_id="R4",
                    message=(
                        f"Arithmetic mismatch: formula '{draft.formula}' evaluates to "
                        f"{computed:.6g}, but draft numeric_answer is {draft.numeric_answer:.6g}."
                    ),
                    action="re_calculate",
                    details={
                        "formula": draft.formula,
                        "computed_value": computed,
                        "draft_numeric": draft.numeric_answer,
                    },
                )
            ],
            computed,
        )

    return [], computed


def check_r5_section_note_completeness(
    requirements: QueryRequirements,
    draft: DraftAnswer,
    chunks: list[RetrievedChunk],
) -> list[RuleViolation]:
    """R5: Verify non-empty answer, valid citations, requested sections/notes, and cited footnotes."""
    violations: list[RuleViolation] = []
    cmap = _chunk_map(chunks)

    if not draft.answer_text.strip():
        violations.append(
            RuleViolation(
                rule_id="R5",
                message="Draft answer is empty.",
                action="re_reason",
            )
        )

    if chunks and not draft.cited_chunk_ids:
        violations.append(
            RuleViolation(
                rule_id="R5",
                message="Draft answer does not cite any evidence chunk_id.",
                action="re_reason",
            )
        )

    # Check that cited chunk IDs exist in retrieved pool
    invalid_citations = [cid for cid in draft.cited_chunk_ids if cid not in cmap]
    if invalid_citations:
        violations.append(
            RuleViolation(
                rule_id="R5",
                message=f"Draft cites unknown chunk_id(s): {invalid_citations}.",
                action="re_reason",
                details={"invalid_citations": invalid_citations},
            )
        )

    # Check requested sections
    if requirements.requested_sections:
        available_sections = {c.chunk.metadata.section for c in chunks if c.chunk.metadata.section}
        missing_sections = [s for s in requirements.requested_sections if s not in available_sections]
        if missing_sections:
            sec = missing_sections[0]
            violations.append(
                RuleViolation(
                    rule_id="R5",
                    message=f"Missing requested statement section(s): {missing_sections}.",
                    action="re_retrieve",
                    suggested_query=f"{requirements.company or ''} {sec.replace('_', ' ')}".strip(),
                    suggested_filter=RetrievalFilter(
                        company=requirements.company,
                        year=requirements.years[0] if requirements.years else None,
                        section=sec,
                    ),
                    details={"missing_sections": missing_sections},
                )
            )

    # Always enforce notes explicitly requested by the question; only scan CITED chunks
    # for cross-referenced footnotes to avoid false positives from un-cited bystanders.
    available_notes = {c.chunk.metadata.note_ref.lower() for c in chunks if c.chunk.metadata.note_ref}
    required_notes = {n.lower() for n in requirements.requested_note_refs}
    cited_chunks = [cmap[cid] for cid in draft.cited_chunk_ids if cid in cmap]
    for c in cited_chunks:
        if re.search(r"see\s+note|refer\s+to\s+note|xem\s+thuyết\s+minh", c.chunk.text, re.IGNORECASE):
            for match in _NOTE_RE.finditer(c.chunk.text):
                required_notes.add(f"note_{match.group(1).lower()}")

    missing_notes = sorted(required_notes - available_notes)
    for note_ref in missing_notes:
        note_num = note_ref.replace("note_", "")
        violations.append(
            RuleViolation(
                rule_id="R5",
                message=f"Referenced footnote '{note_ref}' is missing from retrieved evidence.",
                action="re_retrieve",
                suggested_query=f"{requirements.company or ''} Note {note_num} Thuyết minh {note_num}".strip(),
                suggested_filter=RetrievalFilter(
                    company=requirements.company,
                    year=requirements.years[0] if requirements.years else None,
                    note_ref=note_ref,
                ),
                details={"missing_note_ref": note_ref},
            )
        )

    return violations
