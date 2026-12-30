"""Table-aware chunker and bilingual (EN/VI) financial metadata extractor."""

from __future__ import annotations

import re

from vg_rag.schemas import ChunkMetadata, DocumentChunk

_YEAR_RE = re.compile(r"\b(?:FY\s*)?(20[0-3]\d|199\d)\b", re.IGNORECASE)
_PERIOD_EN_RE = re.compile(r"\b(Q[1-4])\s*[-/]?\s*(20[0-3]\d)\b", re.IGNORECASE)
_PERIOD_VI_RE = re.compile(r"\b(?:quý|quy)\s*([1-4])\s*(?:năm\s*|[-/])?\s*(20[0-3]\d)\b", re.IGNORECASE)
_FY_RE = re.compile(r"\bFY\s*[-/]?\s*(20[0-3]\d|\d{2})\b", re.IGNORECASE)
_PAGE_MARKER_RE = re.compile(r"={3,}\s*PAGE\s+(\d+)\s*={3,}", re.IGNORECASE)
_NOTE_RE = re.compile(r"\b(?:note|thuyết\s+minh)\s*(?:no\.?\s*)?(\d{1,3}[a-z]?)\b", re.IGNORECASE)
_NOTE_HEADING_RE = re.compile(
    r"^\s*(?:note|thuyết\s+minh)\s*(?:no\.?\s*)?(\d{1,3}[a-z]?)\b",
    re.IGNORECASE | re.MULTILINE,
)
_NOTE_CROSSREF_PREFIX_RE = re.compile(
    r"(?:\(|see\s+|refer\s+to\s+|discussed\s+in\s+|per\s+|xem\s+|theo\s+)$",
    re.IGNORECASE,
)
_BOILERPLATE_FOOTER_RE = re.compile(
    r"the\s+accompanying\s+notes?\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements"
    r"\s+are\s+an\s+integral\s+part\s+of\s+(?:this|these)\s+statements?\.?",
    re.IGNORECASE,
)

_UNIT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:in\s+)?billions?\b|\btỷ\s+(?:đồng|vnd|vnđ|usd)\b|\d+\s*tỷ\b",
            re.IGNORECASE,
        ),
        "billions",
    ),
    (re.compile(r"\b(?:in\s+)?millions?\b|\btriệu\s*(?:đồng|vnd|usd)?\b", re.IGNORECASE), "millions"),
    (re.compile(r"\b(?:in\s+)?thousands?\b|\bnghìn\s*(?:đồng|vnd|usd)?\b|\bngàn\s*(?:đồng|vnd|usd)?\b", re.IGNORECASE), "thousands"),
    (re.compile(r"%|percent(?:age)?|phần\s*trăm", re.IGNORECASE), "percent"),
]

_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bVND\b|VNĐ|\bđồng\b", re.IGNORECASE), "VND"),
    (re.compile(r"\bUSD\b|\$"), "USD"),
    (re.compile(r"\bEUR\b|€"), "EUR"),
]

_SECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"mẫu\s+số\s+b\s*0?9\b|^\s*thuy[ếê]t\s+minh\s+báo\s+cáo\s+tài\s+chính",
            re.IGNORECASE | re.MULTILINE,
        ),
        "notes",
    ),
    (re.compile(r"mẫu\s+số\s+b\s*0?1\b", re.IGNORECASE), "balance_sheet"),
    (re.compile(r"mẫu\s+số\s+b\s*0?2\b", re.IGNORECASE), "income_statement"),
    (re.compile(r"mẫu\s+số\s+b\s*0?3\b", re.IGNORECASE), "cash_flow"),
    (re.compile(r"balance\s+shee\s*t|bảng\s+cân\s+đối\s+kế\s+toán", re.IGNORECASE), "balance_sheet"),
    (
        re.compile(
            r"cash\s+flow\s*s?\s+from\s+operating\s+activities|cash\s+flow\s*s?|lưu\s+chuyển\s+tiền\s+tệ",
            re.IGNORECASE,
        ),
        "cash_flow",
    ),
    (
        re.compile(
            r"income\s+statement|statement\s+of\s+(?:income|operations|earnings)|"
            r"báo\s+cáo\s+kết\s+quả\s+(?:hoạt\s+động\s+)?kinh\s+doanh",
            re.IGNORECASE,
        ),
        "income_statement",
    ),
    (
        re.compile(
            r"\bnotes?\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements|"
            r"thuyết\s+minh\s+báo\s+cáo\s+tài\s+chính",
            re.IGNORECASE,
        ),
        "notes",
    ),
    (re.compile(r"md&a|management'?s?\s+discussion", re.IGNORECASE), "mdna"),
]

_SCOPE_CONSOLIDATED_RE = re.compile(r"\bconsolidated\b|hợp\s+nhất", re.IGNORECASE)
_SCOPE_SEPARATE_RE = re.compile(r"\bseparate\b|\bstandalone\b|công\s+ty\s+mẹ|bctc\s+riêng|báo\s+cáo\s+riêng", re.IGNORECASE)


def extract_metadata_from_text(
    text: str,
    base: ChunkMetadata | None = None,
) -> ChunkMetadata:
    """Infer financial metadata (year, period, scope, section, note_ref, unit, currency)."""
    meta = base.model_copy(deep=True) if base is not None else ChunkMetadata()
    if not text:
        return meta

    if meta.period is None:
        m_en = _PERIOD_EN_RE.search(text)
        m_vi = _PERIOD_VI_RE.search(text)
        m_fy = _FY_RE.search(text)
        if m_en:
            meta.period = f"{m_en.group(1).upper()} {m_en.group(2)}"
            meta.year = meta.year or int(m_en.group(2))
        elif m_vi:
            meta.period = f"Q{m_vi.group(1)} {m_vi.group(2)}"
            meta.year = meta.year or int(m_vi.group(2))
        elif m_fy:
            raw_yr = m_fy.group(1)
            yr = int(raw_yr) if len(raw_yr) == 4 else 2000 + int(raw_yr)
            meta.period = f"FY{yr}"
            meta.year = meta.year or yr

    if meta.year is None:
        m_yr = _YEAR_RE.search(text)
        if m_yr:
            meta.year = int(m_yr.group(1))
            if meta.period is None:
                meta.period = f"FY{meta.year}"

    if meta.scope is None:
        if _SCOPE_CONSOLIDATED_RE.search(text):
            meta.scope = "consolidated"
        elif _SCOPE_SEPARATE_RE.search(text):
            meta.scope = "separate"

    cleaned_for_section = _BOILERPLATE_FOOTER_RE.sub("", text)
    if meta.section is None:
        for pattern, section in _SECTION_PATTERNS:
            if pattern.search(cleaned_for_section):
                meta.section = section
                break
        if meta.section is None:
            if re.search(r"total\s+assets", cleaned_for_section, re.IGNORECASE) and re.search(
                r"total\s+liabilities", cleaned_for_section, re.IGNORECASE
            ):
                meta.section = "balance_sheet"

    if meta.note_ref is None:
        m_heading = _NOTE_HEADING_RE.search(cleaned_for_section)
        if m_heading:
            meta.note_ref = f"note_{m_heading.group(1).lower()}"
            if meta.section is None:
                meta.section = "notes"
        elif meta.section in (None, "notes"):
            for m_note in _NOTE_RE.finditer(cleaned_for_section):
                prefix = cleaned_for_section[max(0, m_note.start() - 20) : m_note.start()]
                if not _NOTE_CROSSREF_PREFIX_RE.search(prefix):
                    meta.note_ref = f"note_{m_note.group(1).lower()}"
                    if meta.section is None:
                        meta.section = "notes"
                    break

    if meta.unit is None:
        for pattern, unit in _UNIT_PATTERNS:
            if pattern.search(text):
                meta.unit = unit
                break

    if meta.currency is None:
        for pattern, currency in _CURRENCY_PATTERNS:
            if pattern.search(text):
                meta.currency = currency
                break

    if meta.page is None:
        m_page = _PAGE_MARKER_RE.search(text)
        if m_page:
            meta.page = int(m_page.group(1))

    if not meta.is_table and _looks_like_table(text):
        meta.is_table = True

    return meta


def _looks_like_table(text: str) -> bool:
    pipe_lines = sum(1 for line in text.splitlines() if line.count("|") >= 2)
    return pipe_lines >= 2


def _split_table_block(lines: list[str], max_chars: int) -> list[str]:
    """Split an oversized Markdown/pipe table while repeating its header row(s)."""
    if not lines:
        return []
    header_lines = lines[:2] if len(lines) >= 2 and "---" in lines[1] else lines[:1]
    header = "\n".join(header_lines)
    body = lines[len(header_lines) :]
    if not body:
        return [header]

    chunks: list[str] = []
    current_lines = list(header_lines)
    current_len = len(header)

    for line in body:
        addition = len(line) + 1
        if current_len + addition > max_chars and len(current_lines) > len(header_lines):
            chunks.append("\n".join(current_lines))
            current_lines = list(header_lines) + [line]
            current_len = len(header) + addition
        else:
            current_lines.append(line)
            current_len += addition

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def _group_blocks(text: str) -> list[tuple[bool, list[str]]]:
    """Partition text into contiguous table and non-table line blocks."""
    blocks: list[tuple[bool, list[str]]] = []
    current_lines: list[str] = []
    current_is_table: bool | None = None

    for raw_line in text.splitlines():
        is_table_line = raw_line.count("|") >= 2
        if current_is_table is None:
            current_is_table = is_table_line
            current_lines = [raw_line]
        elif is_table_line == current_is_table:
            current_lines.append(raw_line)
        else:
            blocks.append((current_is_table, current_lines))
            current_is_table = is_table_line
            current_lines = [raw_line]

    if current_lines:
        blocks.append((bool(current_is_table), current_lines))
    return blocks


def chunk_financial_text(
    text: str,
    doc_id: str,
    base_metadata: ChunkMetadata | None = None,
    max_chars: int = 3600,
    overlap_chars: int = 200,
) -> list[DocumentChunk]:
    """Split financial text into table-preserving DocumentChunks with extracted metadata."""
    cleaned = text.strip()
    if not cleaned:
        return []

    base = base_metadata.model_copy(deep=True) if base_metadata is not None else ChunkMetadata(doc_id=doc_id)
    if not base.doc_id:
        base.doc_id = doc_id

    raw_segments: list[tuple[str, bool]] = []
    for is_table, lines in _group_blocks(cleaned):
        block_text = "\n".join(lines).strip()
        if not block_text:
            continue
        if is_table:
            if len(block_text) <= max_chars:
                raw_segments.append((block_text, True))
            else:
                for sub in _split_table_block(lines, max_chars=max_chars):
                    raw_segments.append((sub, True))
        else:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", block_text) if p.strip()]
            for para in paragraphs:
                if len(para) <= max_chars:
                    raw_segments.append((para, False))
                else:
                    step = max(1, max_chars - overlap_chars)
                    for start in range(0, len(para), step):
                        slice_text = para[start : start + max_chars].strip()
                        if slice_text:
                            raw_segments.append((slice_text, False))
                        if start + max_chars >= len(para):
                            break

    # Pack adjacent small segments together without breaking table integrity.
    packed: list[tuple[str, bool]] = []
    buf_text = ""
    buf_table = False
    for seg_text, seg_table in raw_segments:
        if not buf_text:
            buf_text = seg_text
            buf_table = seg_table
        elif len(buf_text) + 2 + len(seg_text) <= max_chars:
            buf_text = f"{buf_text}\n\n{seg_text}"
            buf_table = buf_table or seg_table
        else:
            packed.append((buf_text, buf_table))
            buf_text = seg_text
            buf_table = seg_table
    if buf_text:
        packed.append((buf_text, buf_table))

    chunks: list[DocumentChunk] = []
    for idx, (seg_text, seg_table) in enumerate(packed):
        chunk_base = base.model_copy(deep=True)
        chunk_base.is_table = chunk_base.is_table or seg_table
        meta = extract_metadata_from_text(seg_text, base=chunk_base)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}__c{idx:04d}",
                text=seg_text,
                metadata=meta,
            )
        )
    return chunks
