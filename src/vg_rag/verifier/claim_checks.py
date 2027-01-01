"""The proposal's six rule checks on one claim, and the step signal built from them.

Notation follows the proposal:
- a page d[k] carries its document's ticker m(d), period p(d), scope s(d) and publication
  date pub(d);
- a lookup slot is (metric, ticker, period, scope); a derived slot is a formula over other
  slots;
- a claim is c = (slot, value v, unit u, quote e, document d, page k).

Each check answers one yes/no question and is a deterministic function of the claim, the
slot, the page and the question date, so the same input always gives the same verdict and
no model is called. Missing metadata fails its check: an unknown publication date, ticker
or scope is not evidence.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

CHECK_ORDER: tuple[str, ...] = ("time", "quote", "num", "ent", "per", "scope")


class SourcePage(BaseModel):
    """One page of one document, with that document's metadata."""

    doc_id: str
    page: int
    text: str
    ticker: str = ""
    period: str | None = None
    scope: str | None = None
    published_on: date | None = None
    unit: str | None = None  # unit declared for the page's figures, e.g. "triệu đồng"
    number_locale: Literal["vi", "en"] = "vi"  # "vi": 1.234,5   "en": 1,234.5
    source_id: str = ""  # id of this page in the underlying index, if it has one


class Slot(BaseModel):
    """One figure the question needs. A slot with `operands` is derived, otherwise lookup."""

    slot_id: str
    metric: str = ""
    ticker: str = ""
    period: str | None = None
    scope: str = "consolidated"
    unit: str | None = None  # unit the question wants the figure in, e.g. "USD millions"
    operands: list[str] = Field(default_factory=list)
    formula: str | None = None

    @property
    def is_derived(self) -> bool:
        return bool(self.operands)


class Claim(BaseModel):
    """A proposed value for a lookup slot, with the quote and the page it was read from."""

    slot_id: str
    value: float
    unit: str | None = None
    quote: str
    doc_id: str
    page: int


class NumberMention(BaseModel):
    """A number as written in a text."""

    readings: list[float]  # what the written digits can mean; usually one value
    negative: bool  # written in parentheses or with a leading minus sign
    unit: str | None  # unit written right after the number, if any

    @property
    def value(self) -> float:
        """The first, most likely reading."""
        return self.readings[0]


class ClaimVerdict(BaseModel):
    """The six yes/no answers for one claim."""

    checks: dict[str, bool]

    @property
    def g(self) -> float:
        """Share of checks passed, between 0 and 1."""
        return sum(self.checks.values()) / len(self.checks)

    @property
    def failed(self) -> list[str]:
        """Names of the failed checks, in the fixed order."""
        return [name for name in CHECK_ORDER if not self.checks[name]]

    @property
    def passed(self) -> bool:
        return not self.failed


# --- text and number normalisation -------------------------------------------------------

_EOL_HYPHEN_RE = re.compile(r"-[ \t]*\r?\n[ \t]*")
_SPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(r"(?<![\w.,])\d[\d.,]*\d|(?<![\w.,])\d")
_SEGMENT_RE = re.compile(r"\d[\d.,]*\d|\d|[^\W\d_]+")  # a number as written, or a run of letters
_NOT_A_UNIT = r"(?!\s*(?:lệ|suất|giá|trọng))"  # "tỷ lệ", "tỷ suất", ... are not money units
_INLINE_UNIT_RE = re.compile(
    rf"\s*(nghìn tỷ|ngàn tỷ|tỷ{_NOT_A_UNIT}|tỉ{_NOT_A_UNIT}|triệu|nghìn|ngàn|"
    r"trillion|billion|million|thousand|%)",
    re.IGNORECASE,
)
_SCALES: tuple[tuple[str, float], ...] = (
    (r"nghìn tỷ|ngàn tỷ|trillion", 1e12),
    (r"tỷ|tỉ|billion|\bbn\b", 1e9),
    (r"triệu|million|\bmn\b", 1e6),
    (r"nghìn|ngàn|thousand", 1e3),
)
_PAGE_UNIT_RE = re.compile(
    r"đơn vị(?:\s+tính)?\s*[:：]\s*([^\n]{1,40})"
    r"|\b(?:in|amounts in|dollars in)\s+(thousands|millions|billions)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
_QUARTER_RE = re.compile(r"(?:\bq|quý\s*|quy\s*)([1-4]|iv|iii|ii|i)\b", re.IGNORECASE)
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_SCOPE_KEYS: tuple[tuple[str, str], ...] = (
    ("consolidated", "consolidated"),
    ("hợp nhất", "consolidated"),
    ("separate", "separate"),
    ("standalone", "separate"),
    ("parent", "separate"),
    ("công ty mẹ", "separate"),
    ("riêng", "separate"),
)


def normalize_text(text: str) -> str:
    """Unicode NFC, rejoin words hyphenated across a line break, single spaces, lowercase."""
    text = unicodedata.normalize("NFC", text)
    text = _EOL_HYPHEN_RE.sub("", text)
    return _SPACE_RE.sub(" ", text).strip().lower()


def _quarter(found: str) -> int:
    return _ROMAN.get(found.lower()) or int(found)


def number_readings(token: str, locale: str = "vi") -> list[float]:
    """What a written number can mean. One value, or two when the format is ambiguous.

    "vi" writes 1.234.567,8 and "en" writes 1,234,567.8. Reports mix the two styles, so a
    number in the other style with a single separator and exactly three digits after it
    ("11,793" on a Vietnamese page) may be 11.793 or 11793: both readings are returned.
    A token that fits neither style returns no reading and is skipped, not guessed.
    """
    group, decimal = (re.escape(mark) for mark in ((".", ",") if locale == "vi" else (",", ".")))
    if re.fullmatch(r"\d+", token):
        return [float(token)]
    if re.fullmatch(rf"\d{{1,3}}(?:{group}\d{{3}})+(?:{decimal}\d+)?", token):
        return [float(re.sub(group, "", token).replace(",", "."))]  # the locale's own style
    if re.fullmatch(rf"\d{{1,3}}(?:{decimal}\d{{3}}){{2,}}(?:{group}\d+)?", token):
        return [float(re.sub(decimal, "", token).replace(",", "."))]  # other style, 2+ groups
    single = re.fullmatch(r"(\d+)[.,](\d+)", token)
    if not single:
        return []
    whole, fraction = single.groups()
    readings = [float(f"{whole}.{fraction}")]
    if len(fraction) == 3 and len(whole) <= 3:
        readings.append(float(whole + fraction))
    return readings


def parse_numbers(text: str, locale: str = "vi") -> list[NumberMention]:
    """Read every number in `text` the way the document's locale writes numbers."""
    mentions: list[NumberMention] = []
    for match in _NUMBER_RE.finditer(text):
        readings = number_readings(match.group(0), locale)
        if not readings:
            continue
        before = text[: match.start()]
        after = text[match.end() :]
        in_parentheses = before.rstrip().endswith("(") and after.lstrip().startswith(")")
        leading_minus = before.endswith(("-", "\u2212"))
        unit_match = _INLINE_UNIT_RE.match(after.lstrip().removeprefix(")"))
        mentions.append(
            NumberMention(
                readings=readings,
                negative=in_parentheses or leading_minus,
                unit=unit_match.group(1).lower() if unit_match else None,
            )
        )
    return mentions


def unit_scale(unit: str | None) -> tuple[bool, float]:
    """Return (is a percentage, multiplier to the base unit) for a unit label."""
    if not unit:
        return False, 1.0
    label = unicodedata.normalize("NFC", unit).lower()
    if "%" in label or "percent" in label or "phần trăm" in label:
        return True, 1.0
    for pattern, scale in _SCALES:
        if re.search(pattern, label):
            return False, scale
    return False, 1.0


def declared_unit(page: SourcePage | None) -> str | None:
    """The unit a page states for its figures: its metadata, else a line in its text
    such as "Đơn vị tính: triệu đồng" or "(in millions)"."""
    if page is None:
        return None
    if page.unit:
        return page.unit
    match = _PAGE_UNIT_RE.search(unicodedata.normalize("NFC", page.text))
    return (match.group(1) or match.group(2)).strip() if match else None


def parse_period(label: str | None) -> tuple[int | None, int | None]:
    """Read (year, quarter) from labels such as "2023", "FY2023", "Q2 2024", "quý 2 năm 2024"."""
    if not label:
        return None, None
    year = _YEAR_RE.search(label)
    quarter = _QUARTER_RE.search(label)
    return (int(year.group(1)) if year else None, _quarter(quarter.group(1)) if quarter else None)


def same_label(a: str | None, b: str | None) -> bool:
    return bool(a and b) and a.strip().casefold() == b.strip().casefold()


def scope_key(scope: str | None) -> str | None:
    if not scope:
        return None
    label = unicodedata.normalize("NFC", scope).lower()
    for needle, key in _SCOPE_KEYS:
        if needle in label:
            return key
    return label.strip()


# --- the six checks ----------------------------------------------------------------------


def check_time(page: SourcePage | None, tau: date | None) -> bool:
    """time: the source document was already published on the question date.

    With no question date (tau is None) there is no cutoff, so any page in the corpus passes.
    """
    if page is None:
        return False
    if tau is None:
        return True
    return page.published_on is not None and page.published_on <= tau


def _segments(text: str) -> list[str]:
    """The letters and numbers of a text, in order: neighbouring words joined, numbers whole.

    "Property, plant and equipment net $8,738" -> ["propertyplantandequipmentnet", "8,738"].
    Spaces, line breaks and symbols such as "$" or "(" are dropped; no letter or digit is.
    """
    segments: list[str] = []
    for token in _SEGMENT_RE.findall(normalize_text(text)):
        if not token[0].isdigit() and segments and not segments[-1][0].isdigit():
            segments[-1] += token
        else:
            segments.append(token)
    return segments


_ROW_SKIP = 8  # how many other figures of a row a quote may leave out before its own figure


def _match_from(wanted: list[str], found: list[str], start: int) -> bool:
    """True when the quote's segments can be read off the page beginning at `found[start]`."""
    last = len(wanted) - 1
    at = start
    for offset, want in enumerate(wanted):
        if want[0].isdigit():
            # A figure must equal a whole figure of the page. After the quote's first segment
            # it may come later in the same row: other figures may stand before it, words not.
            skipped = 0
            while at < len(found) and found[at] != want:
                if offset == 0 or not found[at][0].isdigit() or skipped == _ROW_SKIP:
                    return False
                at, skipped = at + 1, skipped + 1
            if at == len(found):
                return False
        else:
            if at == len(found):
                return False
            have = found[at]
            if last == 0:
                same = want in have
            elif offset == 0:
                same = have.endswith(want)
            elif offset == last:
                same = have.startswith(want)
            else:
                same = have == want
            if not same:
                return False
        at += 1
    return True


def _loose_match(quote: str, page_text: str) -> bool:
    """True when the quote's letters and numbers stand on the page in the same order.

    A number must equal a whole number of the page, so "6,525" does not match "16,525". Words
    are compared with the spaces taken out, because some PDF text has lost them
    ("Netcashprovidedbyoperatingactivities"). The quote may begin and end inside a run of
    words, and it cannot skip a word. It may skip figures of the same row: a table row prints
    one label and then one figure per year, so "Net income $11,588" matches the row
    "Net income $3,033 $10,073 $11,588". The figures of the next row cannot be reached,
    because that row's label stands in between.
    """
    wanted, found = _segments(quote), _segments(page_text)
    if not wanted:
        return False
    return any(_match_from(wanted, found, start) for start in range(len(found)))


def quote_on_page(quote: str, page_text: str) -> bool:
    """True when the page holds the quote.

    Default ("exact"): word for word after `normalize_text`, as the proposal defines the
    quote check. With the environment variable VG_QUOTE_MATCH=loose the comparison ignores
    spaces and symbols and keeps every letter and digit (`_loose_match`). The loose mode is
    an experiment: a quote such as "Total current assets $16,525" fails the exact check on a
    page that prints the label and "16,525" on two lines without the dollar sign.
    """
    if os.environ.get("VG_QUOTE_MATCH", "exact") == "loose":
        return _loose_match(quote, page_text)
    normalised = normalize_text(quote)
    return bool(normalised) and normalised in normalize_text(page_text)


def check_quote(claim: Claim, page: SourcePage | None) -> bool:
    """quote: the quote is on the cited page word for word, after normalisation."""
    return page is not None and quote_on_page(claim.quote, page.text)


def check_num(claim: Claim, page: SourcePage | None) -> bool:
    """num: the claim's value, in its unit, is one of the numbers written in the quote.

    Both sides are converted to the base unit before comparing. A number in the quote takes
    the unit written right after it, otherwise the unit declared for the page. A number the
    source writes as negative matches a claim of either sign. A number whose format is
    ambiguous passes when either reading matches. When neither the quote nor the page
    states a unit, only the digits can be compared.
    """
    locale = page.number_locale if page else "vi"
    page_unit = declared_unit(page)
    claim_percent, claim_scale = unit_scale(claim.unit)

    for mention in parse_numbers(claim.quote, locale):
        unit = mention.unit or page_unit
        percent, scale = unit_scale(unit)
        if claim_percent:
            if not percent and mention.unit is not None:
                continue
            claimed, scale = claim.value, 1.0
        elif unit is None:
            claimed = claim.value
        else:
            if percent:
                continue
            claimed = claim.value * claim_scale
        if mention.negative:
            claimed = abs(claimed)
        for reading in mention.readings:
            if math.isclose(claimed, reading * scale, rel_tol=1e-9, abs_tol=1e-9):
                return True
    return False


def check_ent(slot: Slot, page: SourcePage | None) -> bool:
    """ent: the document's ticker is the slot's ticker."""
    return page is not None and same_label(page.ticker, slot.ticker)


def check_per(slot: Slot, page: SourcePage | None) -> bool:
    """per: the page is of the slot's period, or shows figures for that period.

    A report of 2023 also prints the 2022 column, so a page passes when its document is of
    the slot's period or when the page text names that period. This rules out a figure from
    an unrelated period; it cannot tell which column of the page the figure was read from.
    """
    if page is None:
        return False
    year, quarter = parse_period(slot.period)
    if year is None:
        return False
    if parse_period(page.period) == (year, quarter):
        return True
    if year not in {int(found) for found in _YEAR_RE.findall(page.text)}:
        return False
    if quarter is None:
        return True
    return any(_quarter(found) == quarter for found in _QUARTER_RE.findall(page.text))


def check_scope(slot: Slot, page: SourcePage | None) -> bool:
    """scope: the document's scope (consolidated or separate) is the slot's scope."""
    if page is None:
        return False
    page_scope = scope_key(page.scope)
    return page_scope is not None and page_scope == scope_key(slot.scope)


def verify_claim(
    claim: Claim, slot: Slot, page: SourcePage | None, tau: date | None
) -> ClaimVerdict:
    """Run the six checks. `page` is the cited page, or None when it is not in the corpus."""
    return ClaimVerdict(
        checks={
            "time": check_time(page, tau),
            "quote": check_quote(claim, page),
            "num": check_num(claim, page),
            "ent": check_ent(slot, page),
            "per": check_per(slot, page),
            "scope": check_scope(slot, page),
        }
    )


# --- feedback from fixed templates -------------------------------------------------------

FEEDBACK: dict[str, tuple[str, str]] = {
    "time": (
        "The source document is outside the corpus available at the question date.",
        "This cannot happen when the tools work; record a system error.",
    ),
    "quote": (
        "The quote is not on the cited page word for word.",
        "Copy the line containing the figure from the cited page. Keep its printed punctuation "
        "and currency symbols. Add $ only if the page shows it. OPEN the page if the line is hidden.",
    ),
    "num": (
        "The number does not appear in the quote.",
        "Choose a quote that contains the number, or correct the number to match the quote.",
    ),
    "ent": (
        "The document belongs to a different ticker.",
        "SEARCH with the ticker filter.",
    ),
    "per": (
        "The figure belongs to a different period than the slot's.",
        "SEARCH with the period filter, or read the other period's column on the same page.",
    ),
    "scope": (
        "The page belongs to a report of a different scope than the slot needs.",
        "SEARCH with the scope filter.",
    ),
}


def feedback_lines(slot: Slot, failed: list[str]) -> list[str]:
    """One templated sentence per failed check, in the fixed order. No model writes these.

    For the three metadata checks the sentence also names what the slot needs, so that the
    agent knows which filter value to search with.
    """
    needed = {"ent": slot.ticker, "per": slot.period, "scope": slot.scope}
    lines: list[str] = []
    for name in CHECK_ORDER:
        if name not in failed:
            continue
        problem, hint = FEEDBACK[name]
        detail = f" The slot needs: {needed[name]}." if needed.get(name) else ""
        lines.append(f"[{slot.slot_id}] {problem}{detail} Next: {hint}")
    return lines


# --- the step signal: slot progress, Phi and the open failures ---------------------------


def best_verdict(verdicts: list[ClaimVerdict]) -> ClaimVerdict | None:
    """The claim with the highest g; on a tie, the one proposed first."""
    best: ClaimVerdict | None = None
    for verdict in verdicts:
        if best is None or verdict.g > best.g:
            best = verdict
    return best


def slot_progress(
    slot: Slot,
    slots: dict[str, Slot],
    verdicts: dict[str, list[ClaimVerdict]],
    _seen: frozenset[str] = frozenset(),
) -> float:
    """rho: best g among a lookup slot's claims (0 with none); weakest operand if derived."""
    if slot.slot_id in _seen:
        return 0.0
    if not slot.is_derived:
        best = best_verdict(verdicts.get(slot.slot_id, []))
        return best.g if best else 0.0
    seen = _seen | {slot.slot_id}
    return min(
        (slot_progress(slots[op], slots, verdicts, seen) if op in slots else 0.0)
        for op in slot.operands
    )


def phi(slots: list[Slot], verdicts: dict[str, list[ClaimVerdict]]) -> float:
    """Phi: mean progress over all slots. It is 1 only when every slot has a passing claim."""
    if not slots:
        return 0.0
    by_id = {slot.slot_id: slot for slot in slots}
    return sum(slot_progress(slot, by_id, verdicts) for slot in slots) / len(slots)


def open_failures(
    slots: list[Slot],
    verdicts: dict[str, list[ClaimVerdict]],
) -> list[tuple[str, list[str]]]:
    """F_t: each unfinished lookup slot with the failed checks of its best claim.

    A slot with no claim yet is listed with ["missing"]. Derived slots are not listed:
    they finish when their operands do.
    """
    result: list[tuple[str, list[str]]] = []
    for slot in slots:
        if slot.is_derived:
            continue
        best = best_verdict(verdicts.get(slot.slot_id, []))
        if best is None:
            result.append((slot.slot_id, ["missing"]))
        elif not best.passed:
            result.append((slot.slot_id, best.failed))
    return result
