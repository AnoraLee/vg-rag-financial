"""Silver-layer financial text cleaner, table reconstructors, quality gate, and deduplicator."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from vg_rag.schemas import EvalSample, QuarantinedRecord, StagedDocument

from .chunker import extract_metadata_from_text
from .loaders import _extract_year_int, _first_non_empty, _stringify_evidence, _try_parse_numeric

_ZERO_WIDTH_RE = re.compile(r"[\ufeff\x00\u200b\u200c\u200d\u2060]")
_SPLIT_WORD_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bBalance\s+Shee\s+t\b", re.IGNORECASE), "Balance Sheet"),
    (re.compile(r"\bCash\s+Flow\s+s\b", re.IGNORECASE), "Cash Flows"),
    (re.compile(r"\bStatemen\s+t\b", re.IGNORECASE), "Statement"),
    (re.compile(r"\bPropert\s+y\b", re.IGNORECASE), "Property"),
    (re.compile(r"\bLiabilitie\s+s\b", re.IGNORECASE), "Liabilities"),
    (re.compile(r"\bAsset\s+s\b", re.IGNORECASE), "Assets"),
    (re.compile(r"\bIncom\s+e\b", re.IGNORECASE), "Income"),
]
_BROKEN_CURRENCY_RE = re.compile(r"([$€₫])\s*\n\s*(\(?-?\d)")
_BROKEN_OPEN_PAREN_RE = re.compile(r"\(\s*\n\s*(\d)")
_BROKEN_CLOSE_PAREN_RE = re.compile(r"(\d)\s*\n\s*\)")
_TOC_LINE_RE = re.compile(r"^\s*table\s+of\s+contents\s*$", re.IGNORECASE | re.MULTILINE)
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*the\s+accompanying\s+notes?\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements"
    r"\s+are\s+an\s+integral\s+part\s+of\s+(?:this|these)\s+statements?\.?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_STANDALONE_PAGE_RE = re.compile(
    r"^\s*(?:(?:page|trang)\s*\d{1,4}(?:\s*(?:/|of|trên)\s*\d{1,4})?|[-–—]\s*\d{1,4}\s*[-–—])\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_LATEX_SUPERSCRIPT_RE = re.compile(r"\\\(\s*\^\{[^}]+\}\s*\\\)")
_PAGE_SPLIT_RE = re.compile(r"(?=^={3,}\s*PAGE\s+\d+\s*={3,})", re.IGNORECASE | re.MULTILINE)
_VI_ADMIN_BOILERPLATE_RE = re.compile(
    r"công\s+b[ốó]\s+thông\s+tin\s+định\s+k[ỳý]|"
    r"chúng\s+tôi\s+xin\s+cam\s+kết\s+các\s+thông\s+tin\s+công\s+bố|"
    r"phê\s+chuẩn\s+báo\s+cáo\s+tài\s+chính|"
    r"nội\s+dung\s+trang|"
    r"thông\s+tin\s+về\s+doanh\s+nghiệp[\s\S]{0,600}hội\s+đồng\s+quản\s+trị|"
    r"ban\s+kiểm\s+soát[\s\S]{0,400}(?:trưởng|trường)\s+ban|"
    r"báo\s+cáo\s+của\s+ban\s+tổng\s+giám\s+đốc|"
    r"báo\s+cáo\s+ki[êể]m\s+toán\s+độc\s+lập|"
    r"ý\s+kiến\s+của\s+kiểm\s+toán\s+viên|"
    r"trách\s+nhiệm\s+của\s+kiểm\s+toán\s+viên",
    re.IGNORECASE,
)
_VI_FINANCIAL_STRUCT_RE = re.compile(
    r"mẫu\s+số\s+b\s*0?[1239]\b|\|\s*---\s*\|",
    re.IGNORECASE,
)
_VI_FINANCIAL_HEADING_RE = re.compile(
    r"^\s*(?:BẢNG\s+CÂN\s+ĐỐI\s+KẾ\s+TOÁN|"
    r"BÁO\s+CÁO\s+KẾT\s+QUẢ\s+(?:HOẠT\s+ĐỘNG\s+)?KINH\s+DOANH|"
    r"BÁO\s+CÁO\s+LƯU\s+CHUYỂN\s+TIỀN\s+TỆ|"
    r"THUY[ẾÊ]T\s+MINH\s+BÁO\s+CÁO\s+TÀI\s+CHÍNH)",
    re.MULTILINE,
)
_DOC_QUARTER_RE = re.compile(r"(20[0-3]\d)\s*(Q[1-4])", re.IGNORECASE)
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_VI_DIACRITICS_RE = re.compile(
    r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]",
    re.IGNORECASE,
)
_VI_NUMBER_RE = re.compile(r"\b\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?\b")
_COLLAPSE_BLANKS_RE = re.compile(r"\n{3,}")


class _HTMLTableParser(HTMLParser):
    """Parse a single HTML `<table>...</table>` into rows of cell strings (handling colspan)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None
        self._current_colspan: int = 1
        self._table_depth: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low == "table":
            self._table_depth += 1
        elif low == "tr" and self._table_depth == 1:
            self._current_row = []
        elif low in ("td", "th") and self._current_row is not None:
            self._current_cell = []
            colspan = 1
            for k, v in attrs:
                if k.lower() == "colspan" and v and v.strip().isdigit():
                    colspan = max(1, min(20, int(v.strip())))
            self._current_colspan = colspan
        elif low == "br" and self._current_cell is not None:
            self._current_cell.append(" ")

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("td", "th") and self._current_cell is not None and self._current_row is not None:
            cell_text = html.unescape("".join(self._current_cell))
            cell_text = re.sub(r"\s+", " ", cell_text).strip().replace("|", "\\|")
            self._current_row.append(cell_text)
            for _ in range(self._current_colspan - 1):
                self._current_row.append("")
            self._current_cell = None
            self._current_colspan = 1
        elif low == "tr" and self._current_row is not None:
            if any(cell.strip() for cell in self._current_row):
                self.rows.append(self._current_row)
            self._current_row = None
        elif low == "table":
            self._table_depth = max(0, self._table_depth - 1)


def _rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    if width == 0:
        return ""
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def html_tables_to_markdown(text: str) -> str:
    """Convert embedded HTML `<table>...</table>` blocks into clean Markdown pipe tables."""
    if "<table" not in text.lower():
        return text

    def _replace(match: re.Match[str]) -> str:
        parser = _HTMLTableParser()
        parser.feed(match.group(0))
        parser.close()
        md = _rows_to_markdown(parser.rows)
        return f"\n\n{md}\n\n" if md else ""

    return _HTML_TABLE_RE.sub(_replace, text)


def clean_financial_text(text: str) -> str:
    """Normalize Unicode, fix PDF/OCR breaks, convert HTML tables, and strip boilerplate."""
    if not text:
        return ""

    out = html_tables_to_markdown(text)
    out = unicodedata.normalize("NFC", out)
    out = _ZERO_WIDTH_RE.sub("", out)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = (
        out.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )

    for pattern, replacement in _SPLIT_WORD_REPLACEMENTS:
        out = pattern.sub(replacement, out)

    out = _BROKEN_CURRENCY_RE.sub(r"\1\2", out)
    out = _BROKEN_OPEN_PAREN_RE.sub(r"(\1", out)
    out = _BROKEN_CLOSE_PAREN_RE.sub(r"\1)", out)
    out = _TOC_LINE_RE.sub("", out)
    out = _BOILERPLATE_LINE_RE.sub("", out)
    out = _STANDALONE_PAGE_RE.sub("", out)
    out = _LATEX_SUPERSCRIPT_RE.sub("", out)

    lines = [line.rstrip() for line in out.splitlines()]
    out = "\n".join(lines)
    out = _COLLAPSE_BLANKS_RE.sub("\n\n", out)
    return out.strip()


def _parse_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in raw_bbox)
            return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        except (TypeError, ValueError):
            return None
    if isinstance(raw_bbox, dict):
        try:
            x1 = float(raw_bbox.get("xmin", raw_bbox.get("x1", raw_bbox.get("left"))))
            y1 = float(raw_bbox.get("ymin", raw_bbox.get("y1", raw_bbox.get("top"))))
            x2 = float(raw_bbox.get("xmax", raw_bbox.get("x2", raw_bbox.get("right"))))
            y2 = float(raw_bbox.get("ymax", raw_bbox.get("y2", raw_bbox.get("bottom"))))
            return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        except (TypeError, ValueError):
            return None
    return None


def _extract_tokens_from_vietfintab_json(data: Any) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Defensively extract `(text, (x1, y1, x2, y2))` tokens from VietFinTab JSON annotations."""
    items: list[Any] = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("ocr", "words", "cells", "ocr_results", "annotations", "items", "tokens", "texts"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        if not items and "text" in data and ("bbox" in data or "box" in data):
            items = [data]

    tokens: list[tuple[str, tuple[float, float, float, float]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text") or item.get("value") or item.get("content") or "").strip()
        if not txt:
            continue
        bbox = _parse_bbox(item.get("bbox") or item.get("box") or item.get("coordinates"))
        if bbox is None:
            continue
        tokens.append((txt, bbox))
    return tokens


def _parse_pubtables_xml_boxes(
    xml_path: Path,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Parse PubTables-1M XML into sorted row boxes and column boxes."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    row_boxes: list[tuple[float, float, float, float]] = []
    col_boxes: list[tuple[float, float, float, float]] = []

    for obj in root.findall(".//object"):
        name = (obj.findtext("name") or "").strip().lower()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            box = (
                float(bnd.findtext("xmin") or 0.0),
                float(bnd.findtext("ymin") or 0.0),
                float(bnd.findtext("xmax") or 0.0),
                float(bnd.findtext("ymax") or 0.0),
            )
        except ValueError:
            continue
        if name == "table row":
            row_boxes.append(box)
        elif name == "table column":
            col_boxes.append(box)

    row_boxes.sort(key=lambda b: (b[1] + b[3]) / 2.0)
    col_boxes.sort(key=lambda b: (b[0] + b[2]) / 2.0)
    return row_boxes, col_boxes


def _overlap_length(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _sort_cell_tokens_reading_order(cell_tokens: list[tuple[float, float, float, str]]) -> str:
    """Order multi-line tokens inside a cell top-to-bottom by line, then left-to-right."""
    if not cell_tokens:
        return ""
    if len(cell_tokens) == 1:
        return cell_tokens[0][3].strip()

    heights = [max(1.0, y2 - y1) for y1, _, y2, _ in cell_tokens]
    y_tol = max(6.0, sorted(heights)[len(heights) // 2] * 0.6)
    ordered = sorted(cell_tokens, key=lambda t: ((t[0] + t[2]) / 2.0, t[1]))

    lines: list[list[tuple[float, str]]] = []
    current_y: float | None = None
    for y1, x1, y2, tok in ordered:
        cy = (y1 + y2) / 2.0
        if current_y is None or abs(cy - current_y) > y_tol:
            lines.append([(x1, tok)])
            current_y = cy
        else:
            lines[-1].append((x1, tok))

    parts: list[str] = []
    for line in lines:
        line_text = " ".join(tok for _, tok in sorted(line, key=lambda pair: pair[0])).strip()
        if line_text:
            parts.append(line_text)
    return " ".join(parts).strip()


def reconstruct_vietfintab_table(json_path: Path, xml_path: Path | None = None) -> str:
    """Reconstruct a Markdown pipe table from VietFinTab JSON text boxes and optional PubTables XML."""
    data = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
    tokens = _extract_tokens_from_vietfintab_json(data)
    if not tokens:
        return ""

    if xml_path is not None and xml_path.is_file():
        row_boxes, col_boxes = _parse_pubtables_xml_boxes(xml_path)
        if row_boxes and col_boxes:
            grid: list[list[list[tuple[float, float, float, str]]]] = [
                [[] for _ in col_boxes] for _ in row_boxes
            ]
            for txt, (x1, y1, x2, y2) in tokens:
                r_idx = max(
                    range(len(row_boxes)),
                    key=lambda i: _overlap_length(y1, y2, row_boxes[i][1], row_boxes[i][3]),
                )
                c_idx = max(
                    range(len(col_boxes)),
                    key=lambda j: _overlap_length(x1, x2, col_boxes[j][0], col_boxes[j][2]),
                )
                if (
                    _overlap_length(y1, y2, row_boxes[r_idx][1], row_boxes[r_idx][3]) > 0
                    and _overlap_length(x1, x2, col_boxes[c_idx][0], col_boxes[c_idx][2]) > 0
                ):
                    grid[r_idx][c_idx].append((y1, x1, y2, txt))

            rows: list[list[str]] = []
            for r in grid:
                row_vals = [_sort_cell_tokens_reading_order(cell).replace("|", "\\|") for cell in r]
                if any(row_vals):
                    rows.append(row_vals)
            if rows:
                return _rows_to_markdown(rows)

    # Fallback: cluster tokens into rows by vertical center proximity.
    sorted_tokens = sorted(tokens, key=lambda t: ((t[1][1] + t[1][3]) / 2.0, t[1][0]))
    heights = [max(1.0, t[1][3] - t[1][1]) for t in sorted_tokens]
    y_tol = max(6.0, sorted(heights)[len(heights) // 2] * 0.6)

    clustered_rows: list[list[tuple[float, str]]] = []
    current_y: float | None = None
    for txt, bbox in sorted_tokens:
        cy = (bbox[1] + bbox[3]) / 2.0
        if current_y is None or abs(cy - current_y) > y_tol:
            clustered_rows.append([(bbox[0], txt)])
            current_y = cy
        else:
            clustered_rows[-1].append((bbox[0], txt))

    md_rows = [
        [tok.replace("|", "\\|") for _, tok in sorted(row, key=lambda pair: pair[0])]
        for row in clustered_rows
    ]
    return _rows_to_markdown(md_rows)


def detect_number_locale(text: str, dataset: str = "") -> str:
    """Detect whether numeric formatting follows Vietnamese (`vi_VN`) or US (`en_US`) locale."""
    if dataset in ("vietfintab", "ocr_annual_financials"):
        return "vi_VN"
    if _VI_NUMBER_RE.search(text) or _VI_DIACRITICS_RE.search(text):
        return "vi_VN"
    return "en_US"


def content_hash(text: str) -> str:
    """Compute a whitespace-normalized lowercase SHA-256 hash for exact deduplication."""
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def validate_document(
    doc: StagedDocument,
    min_chars: int = 30,
    max_garbage_ratio: float = 0.15,
) -> list[str]:
    """Validate Silver-layer document quality; return list of failure reasons (empty = valid)."""
    reasons: list[str] = []
    if not doc.doc_id.strip():
        reasons.append("empty_doc_id")

    stripped = re.sub(r"\s+", "", doc.text)
    if len(stripped) < min_chars:
        reasons.append(f"too_short({len(stripped)}<{min_chars})")

    if stripped:
        bad_chars = sum(1 for ch in stripped if ch == "\ufffd" or (not ch.isprintable()))
        ratio = bad_chars / len(stripped)
        if ratio > max_garbage_ratio:
            reasons.append(f"high_garbage_ratio({ratio:.2f}>{max_garbage_ratio:.2f})")

    return reasons


def deduplicate_documents_with_map(
    docs: list[StagedDocument],
) -> tuple[list[StagedDocument], int, dict[str, str]]:
    """Remove duplicate documents and return `(unique_docs, dup_count, doc_id_to_canonical)`."""
    seen: dict[tuple[str, str, int | None, str], str] = {}
    unique: list[StagedDocument] = []
    id_map: dict[str, str] = {}
    duplicates = 0
    for doc in docs:
        digest = doc.content_sha256 or content_hash(doc.text)
        key = (doc.dataset, doc.company.strip().lower(), doc.year, digest)
        if key in seen:
            duplicates += 1
            id_map[doc.doc_id] = seen[key]
            continue
        seen[key] = doc.doc_id
        id_map[doc.doc_id] = doc.doc_id
        unique.append(doc if doc.content_sha256 else doc.model_copy(update={"content_sha256": digest}))
    return unique, duplicates, id_map


def deduplicate_documents(docs: list[StagedDocument]) -> tuple[list[StagedDocument], int]:
    """Remove duplicate documents by `(dataset, company, year, content_sha256)`."""
    unique, duplicates, _ = deduplicate_documents_with_map(docs)
    return unique, duplicates


def _filter_vietnamese_boilerplate_pages(text: str) -> str:
    """Drop non-financial Vietnamese administrative/cover/audit-boilerplate pages."""
    if not re.search(r"={3,}\s*PAGE\s+\d+\s*={3,}", text, re.IGNORECASE):
        return text

    kept: list[str] = []
    for block in _PAGE_SPLIT_RE.split(text):
        stripped = block.strip()
        if not stripped:
            continue
        is_admin = bool(_VI_ADMIN_BOILERPLATE_RE.search(stripped))
        has_financial = bool(
            _VI_FINANCIAL_STRUCT_RE.search(stripped)
            or _VI_FINANCIAL_HEADING_RE.search(stripped)
        )
        if is_admin and not has_financial:
            continue
        kept.append(block)
    return "\n\n".join(kept) if kept else text


def _build_staged_doc(
    doc_id: str,
    dataset: str,
    text: str,
    company: str = "",
    year: int | None = None,
    period: str | None = None,
    scope: str | None = None,
    currency: str | None = None,
    source_path: str = "",
    is_table: bool = False,
    metadata: dict[str, Any] | None = None,
) -> StagedDocument:
    cleaned = clean_financial_text(text)
    inferred = extract_metadata_from_text(cleaned)
    return StagedDocument(
        doc_id=doc_id,
        dataset=dataset,
        company=company or inferred.company,
        year=year if year is not None else inferred.year,
        period=period if period is not None else inferred.period,
        scope=scope if scope is not None else inferred.scope,
        section=inferred.section,
        note_ref=inferred.note_ref,
        unit=inferred.unit,
        currency=currency or inferred.currency,
        number_locale=detect_number_locale(cleaned, dataset=dataset),
        source_path=source_path,
        content_sha256=content_hash(cleaned),
        text=cleaned,
        is_table=is_table or inferred.is_table,
        metadata=metadata or {},
    )


def _raw_files(directory: Path, suffixes: set[str]) -> list[Path]:
    """Use the last crawl selection; older local copies may predate manifests."""
    manifest = directory / "manifest.json"
    if manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        files = []
        for entry in entries:
            rel = Path(entry["relative_path"])
            if rel.anchor or ".." in rel.parts:
                raise ValueError(f"Invalid relative path in {manifest}: {rel}")
            if rel.suffix.lower() in suffixes:
                path = directory / rel
                if not path.is_file():
                    raise FileNotFoundError(f"File listed in {manifest} is missing: {rel}")
                files.append(path)
        return sorted(files)
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in suffixes
                  and ".cache" not in p.parts and p.is_file())


def stage_financebench_from_raw(
    raw_dir: str | Path = "data/raw",
    limit: int | None = None,
) -> tuple[list[StagedDocument], list[EvalSample], list[QuarantinedRecord], int]:
    """Read raw FinanceBench JSONL from `data/raw/financebench/` into Silver documents."""
    fb_dir = Path(raw_dir) / "financebench"
    files = _raw_files(fb_dir, {".jsonl"})
    jsonl_files = [p for p in files if p.name == "financebench_merged.jsonl"] or files
    if not jsonl_files:
        raise FileNotFoundError(
            f"No FinanceBench JSONL found in {fb_dir}. Run scripts/00_crawl_raw_data.py first."
        )

    if len(jsonl_files) != 1:
        raise ValueError(f"Ambiguous FinanceBench question files: {jsonl_files}")
    src_file = jsonl_files[0]
    raw_docs: list[StagedDocument] = []
    quarantined: list[QuarantinedRecord] = []
    samples: list[EvalSample] = []

    with src_file.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(_first_non_empty(row, ["financebench_id", "id"], f"fb_{idx:04d}"))
            company = str(_first_non_empty(row, ["company", "entity"], ""))
            doc_name = str(_first_non_empty(row, ["doc_name", "document_name"], sample_id))
            question = str(_first_non_empty(row, ["question", "query"], ""))
            answer = str(_first_non_empty(row, ["answer", "gold_answer"], ""))
            year = _extract_year_int(_first_non_empty(row, ["doc_period", "year", "doc_name"], None))
            evidence_text = _stringify_evidence(_first_non_empty(row, ["evidence", "evidence_text", "context"], ""))

            doc_id = f"financebench_{doc_name}_{sample_id}".replace(" ", "_").replace("/", "_")
            m_qtr = _DOC_QUARTER_RE.search(doc_name)
            doc_period = f"{m_qtr.group(2).upper()} {m_qtr.group(1)}" if m_qtr else None
            doc = _build_staged_doc(
                doc_id=doc_id,
                dataset="financebench",
                text=evidence_text,
                company=company,
                year=year,
                period=doc_period,
                source_path=src_file.as_posix(),
                metadata={"doc_name": doc_name, "sample_id": sample_id},
            )
            reasons = validate_document(doc)
            if reasons:
                quarantined.append(
                    QuarantinedRecord(
                        doc_id=doc_id,
                        dataset="financebench",
                        source_path=src_file.as_posix(),
                        reasons=reasons,
                        raw_preview=evidence_text[:200],
                    )
                )
                continue

            raw_docs.append(doc)
            samples.append(
                EvalSample(
                    sample_id=sample_id,
                    dataset="financebench",
                    question=question,
                    gold_answer=answer,
                    gold_numeric=_try_parse_numeric(answer),
                    company=company or None,
                    year=year,
                    gold_evidence_ids=[],
                    metadata={"doc_id": doc_id, "doc_name": doc_name, "question_type": row.get("question_type")},
                )
            )

    unique_docs, dup_count, id_map = deduplicate_documents_with_map(raw_docs)
    for sample in samples:
        orig_doc_id = str(sample.metadata.get("doc_id") or "")
        if orig_doc_id in id_map:
            sample.metadata["doc_id"] = id_map[orig_doc_id]
    return unique_docs, samples, quarantined, dup_count


def _quarter_to_period(quarter: Any, year: int | None) -> str | None:
    if year is None:
        return None
    q_str = str(quarter or "").strip().upper()
    if q_str in ("CN", "FY", "ANNUAL", "YEAR", ""):
        return f"FY{year}"
    if q_str in ("Q1", "Q2", "Q3", "Q4"):
        return f"{q_str} {year}"
    if q_str in ("1", "2", "3", "4"):
        return f"Q{q_str} {year}"
    return f"FY{year}"


def stage_vietfintab_from_raw(
    raw_dir: str | Path = "data/raw",
    limit: int | None = None,
) -> tuple[list[StagedDocument], list[EvalSample], list[QuarantinedRecord], int]:
    """Read raw VietFinTab JSON+XML files from `data/raw/vietfintab/` into Silver Markdown tables."""
    vft_dir = Path(raw_dir) / "vietfintab"
    files = _raw_files(vft_dir, {".json", ".jsonl", ".xml"})
    json_files = [p for p in files if p.suffix.lower() == ".json" and p.name.lower() != "manifest.json"]
    if not json_files:
        raise FileNotFoundError(
            f"No VietFinTab JSON annotations found in {vft_dir}. Run scripts/00_crawl_raw_data.py first."
        )

    # Load optional metadata.jsonl keyed by both `id` and `file_name` stem.
    meta_by_stem: dict[str, dict[str, Any]] = {}
    for meta_file in (p for p in files if p.name == "metadata.jsonl"):
        with meta_file.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                entry_id = str(entry.get("id") or "").strip().lower()
                if entry_id:
                    meta_by_stem[entry_id] = entry
                fn = str(entry.get("file_name") or entry.get("image") or entry.get("path") or "")
                if fn:
                    meta_by_stem[Path(fn).stem.lower()] = entry

    xml_by_stem = {
        p.stem.lower(): p for p in files if p.suffix.lower() == ".xml"
    }

    raw_docs: list[StagedDocument] = []
    quarantined: list[QuarantinedRecord] = []
    if limit is not None:
        json_files = json_files[:limit]

    for jf in json_files:
        stem_key = jf.stem.lower()
        xml_path = xml_by_stem.get(stem_key)
        meta_entry = meta_by_stem.get(stem_key, {})
        company = str(
            _first_non_empty(meta_entry, ["company", "ticker", "stock_code"], jf.parent.name)
        ).upper()
        year = _extract_year_int(_first_non_empty(meta_entry, ["year", "fiscal_year"], jf.stem))
        period = _quarter_to_period(meta_entry.get("quarter"), year)
        doc_id = f"vietfintab_{company}_{jf.stem}".replace(" ", "_").replace("/", "_")

        try:
            md_table = reconstruct_vietfintab_table(jf, xml_path=xml_path)
        except Exception as exc:
            quarantined.append(
                QuarantinedRecord(
                    doc_id=doc_id,
                    dataset="vietfintab",
                    source_path=jf.as_posix(),
                    reasons=[f"parse_error({type(exc).__name__}: {exc})"],
                    raw_preview="",
                )
            )
            continue

        doc = _build_staged_doc(
            doc_id=doc_id,
            dataset="vietfintab",
            text=md_table,
            company=company,
            year=year,
            period=period,
            currency="VND",
            source_path=jf.as_posix(),
            is_table=True,
            metadata={"has_xml": xml_path is not None, "quarter": meta_entry.get("quarter")},
        )
        reasons = validate_document(doc, min_chars=15)
        if reasons:
            quarantined.append(
                QuarantinedRecord(
                    doc_id=doc_id,
                    dataset="vietfintab",
                    source_path=jf.as_posix(),
                    reasons=reasons,
                    raw_preview=md_table[:200],
                )
            )
            continue
        raw_docs.append(doc)

    unique_docs, dup_count = deduplicate_documents(raw_docs)
    return unique_docs, [], quarantined, dup_count


def _infer_ocr_scope(report_name: str) -> str | None:
    low = report_name.lower()
    if any(tok in low for tok in ("hopnhat", "consolidated", "_hn")):
        return "consolidated"
    if any(tok in low for tok in ("congtyme", "ctyme", "rieng", "separate", "sepa", "standalone")):
        return "separate"
    return None


def stage_ocr_annual_financials_from_raw(
    raw_dir: str | Path = "data/raw",
    limit: int | None = None,
) -> tuple[list[StagedDocument], list[EvalSample], list[QuarantinedRecord], int]:
    """Read raw OCR `.txt` reports from `data/raw/ocr_annual_financials/` into Silver documents."""
    ocr_dir = Path(raw_dir) / "ocr_annual_financials"
    txt_files = _raw_files(ocr_dir, {".txt"})
    if not txt_files:
        raise FileNotFoundError(
            f"No OCR .txt reports found in {ocr_dir}. Run scripts/00_crawl_raw_data.py first."
        )
    if limit is not None:
        txt_files = txt_files[:limit]

    raw_docs: list[StagedDocument] = []
    quarantined: list[QuarantinedRecord] = []

    for tf in txt_files:
        rel_parts = tf.relative_to(ocr_dir).parts
        company = rel_parts[0].upper() if len(rel_parts) >= 2 else ""
        year = int(rel_parts[1]) if len(rel_parts) >= 3 and rel_parts[1].isdigit() else _extract_year_int(tf.stem)
        report_name = rel_parts[2] if len(rel_parts) >= 4 else tf.stem
        scope = _infer_ocr_scope(report_name)
        period = f"FY{year}" if year is not None else None
        doc_id = f"ocr_{company or 'unknown'}_{year or 'na'}_{report_name}".replace(" ", "_")

        raw_text = tf.read_text(encoding="utf-8", errors="ignore")
        filtered_text = _filter_vietnamese_boilerplate_pages(raw_text)
        doc = _build_staged_doc(
            doc_id=doc_id,
            dataset="ocr_annual_financials",
            text=filtered_text,
            company=company,
            year=year,
            period=period,
            scope=scope,
            currency="VND",
            source_path=tf.as_posix(),
            metadata={"report_name": report_name},
        )
        reasons = validate_document(doc)
        if reasons:
            quarantined.append(
                QuarantinedRecord(
                    doc_id=doc_id,
                    dataset="ocr_annual_financials",
                    source_path=tf.as_posix(),
                    reasons=reasons,
                    raw_preview=raw_text[:200],
                )
            )
            continue
        raw_docs.append(doc)

    unique_docs, dup_count = deduplicate_documents(raw_docs)
    return unique_docs, [], quarantined, dup_count


def save_staged_docs_jsonl(docs: list[StagedDocument], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(doc.model_dump_json() + "\n")


def load_staged_docs_jsonl(path: str | Path) -> list[StagedDocument]:
    in_path = Path(path)
    docs: list[StagedDocument] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(StagedDocument.model_validate_json(line))
    return docs


def save_quarantine_jsonl(records: list[QuarantinedRecord], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
