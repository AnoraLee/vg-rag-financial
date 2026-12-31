"""Turn the PDF filings of the LOFin benchmark into the page index the agent reads.

One PDF page becomes exactly one chunk. The agent names a page by (document, page number) and
checks a quote against the text of that page, so a page split over two chunks would leave its
second half unquotable.

Page numbers start at 0, as in LOFin's gold evidence: its authors read the PDFs with PyMuPDF,
whose first page is page 0, and their evaluator compares ids of the form "<doc_name>_<page>".
`evidence_report` checks this on the real files instead of taking it on trust.

Nothing here downloads anything. `extract_wanted` copies the wanted PDFs out of an archive that
is already on disk or arrives on standard input.
"""

from __future__ import annotations

import json
import re
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import IO, Any, Iterable, Mapping, Sequence

from vg_rag.eval.fixed_set import lofin_page_id
from vg_rag.schemas import ChunkMetadata, DocumentChunk

from .chunker import extract_metadata_from_text

LOFIN_DATASET = "lofin"
# US filings report the group as a whole, which is what the scope check calls "consolidated".
LOFIN_SCOPE = "consolidated"
# The folder each form sits in, in the layout of the authors' code: <root>/<ticker>/<folder>/<doc>.pdf
FORM_FOLDERS = {"10K": "10-K", "10Q": "10-Q", "8K": "8-K"}

_FISCAL_RE = re.compile(r"^(?P<year>(?:19|20)\d{2})(?:Q(?P<quarter>[1-4]))?$")
_DATE_RE = re.compile(r"^(?P<y>(?:19|20)\d{2})-(?P<m>\d{2})-(?P<d>\d{2})$")
_BLANK_RUN_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[a-z]{4,}|(?:19|20)\d{2}")
_COMMON_WORDS = frozenset(
    "what which were with from that this have does there their year years total company "
    "between percentage percent change ended fiscal during much many would been than amount "
    "value based into over under about each when where also december".split()
)


@dataclass(frozen=True)
class LofinDocument:
    """What a LOFin document name says: `AAL_2014_10K`, `PFE_2023Q2_10Q`, `AAPL_2024-02-28_8K`."""

    name: str
    ticker: str
    form: str
    year: int | None = None  # fiscal year, for a document named by its period
    quarter: int | None = None
    filed_on: date | None = None  # for a document named by the day it was filed

    @property
    def period(self) -> str | None:
        """The period label the per check reads: "FY2014", "Q2 2023", or None when unknown."""
        if self.year is None:
            return None
        return f"Q{self.quarter} {self.year}" if self.quarter else f"FY{self.year}"

    @property
    def layout_path(self) -> Path:
        return Path(self.ticker) / FORM_FOLDERS.get(self.form, self.form) / f"{self.name}.pdf"


def parse_doc_name(doc_name: str) -> LofinDocument:
    """Read ticker, period and form from a document name. The name has exactly three parts."""
    parts = doc_name.split("_")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"not a LOFin document name: {doc_name!r}")
    ticker, period, form = parts
    fiscal = _FISCAL_RE.match(period)
    if fiscal:
        quarter = int(fiscal.group("quarter")) if fiscal.group("quarter") else None
        return LofinDocument(doc_name, ticker, form, year=int(fiscal.group("year")), quarter=quarter)
    day = _DATE_RE.match(period)
    if day:
        # A filing named by its date (an 8-K) reports some earlier period, so no period is claimed.
        filed = date(int(day.group("y")), int(day.group("m")), int(day.group("d")))
        return LofinDocument(doc_name, ticker, form, filed_on=filed)
    raise ValueError(f"cannot read the period of {doc_name!r}")


def locate_pdfs(root: str | Path, doc_names: Iterable[str]) -> tuple[dict[str, Path], list[str]]:
    """Find each document's PDF under `root`. Returns (found, missing).

    The authors' layout is tried first; a file with the right name anywhere under `root` also
    counts, because an archive may unpack into a different folder structure.
    """
    root = Path(root)
    names = list(dict.fromkeys(doc_names))
    found: dict[str, Path] = {}
    for name in names:
        try:
            path = root / parse_doc_name(name).layout_path
        except ValueError:
            continue
        if path.is_file():
            found[name] = path
    if len(found) < len(names) and root.is_dir():
        by_stem = {path.stem: path for path in sorted(root.rglob("*.pdf"))}
        for name in names:
            if name not in found and name in by_stem:
                found[name] = by_stem[name]
    return found, [name for name in names if name not in found]


def read_pdf_pages(path: str | Path) -> tuple[list[str], str]:
    """The text of every page of a PDF, in page order, and the library that read it.

    PyMuPDF is used when installed: it is the library the benchmark's authors used, so the page
    text is the text their gold evidence was written against. pypdf is the fallback.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        with fitz.open(str(path)) as document:
            return [page.get_text() for page in document], "pymupdf"
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError("reading PDFs needs PyMuPDF: pip install pymupdf") from error
    return [page.extract_text() or "" for page in PdfReader(str(path)).pages], "pypdf"


def clean_page_text(text: str) -> str:
    """Tidy white space only. Words, digits and line order stay as the PDF has them."""
    text = text.replace("\x00", "").replace("\u00a0", " ")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _BLANK_RUN_RE.sub("\n\n", text).strip()


def load_company_names(path: str | Path) -> dict[str, str]:
    """Ticker -> the label the corpus gives that company, from a JSON file with a "names" object.

    LOFin names a document by its ticker (`CMCSA_2015_10K`), while its questions write the
    company's name ("Comcast"). The slot step must pick the company from the list of labels in
    the corpus, so the label has to be something the question's wording can be matched to.
    Two tickers may not share a label: their documents would count as one company.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("names", data)
    names = {str(ticker): " ".join(str(name).split()) for ticker, name in raw.items()}
    names = {ticker: name for ticker, name in names.items() if name}
    seen: dict[str, str] = {}
    for ticker, name in names.items():
        key = re.sub(r"[^0-9a-z]", "", name.casefold())
        if key in seen:
            raise ValueError(f"{seen[key]} and {ticker} share the label {name!r}")
        seen[key] = ticker
    return names


def page_chunks(
    document: LofinDocument,
    page_texts: Sequence[str],
    scope: str = LOFIN_SCOPE,
    company: str | None = None,
) -> list[DocumentChunk]:
    """One chunk per page that has text. Page i of the PDF keeps the number i (from 0).

    `company` is the label the page carries for its company; without one it is the ticker.
    """
    chunks: list[DocumentChunk] = []
    for page, raw in enumerate(page_texts):
        text = clean_page_text(raw)
        if not text:
            continue
        base = ChunkMetadata(
            dataset=LOFIN_DATASET,
            doc_id=document.name,
            company=company or document.ticker,
            year=document.year,
            period=document.period,
            scope=scope,
            page=page,
        )
        # The team's own rules read currency, section and table-ness off the page text.
        meta = extract_metadata_from_text(text, base)
        meta.page = page
        # Those rules call a page "billions" when the word appears anywhere on it. That suits a
        # short passage, but a whole page can say "$2 billion" in a sentence above a table in
        # millions. No unit is stored, so the verifier reads the page's own unit line instead
        # ("in millions"), as `declared_unit` does for a page without a stored unit.
        meta.unit = None
        chunks.append(
            DocumentChunk(chunk_id=lofin_page_id(document.name, page), text=text, metadata=meta)
        )
    return chunks


def build_corpus(
    pdf_root: str | Path,
    doc_names: Iterable[str],
    company_names: Mapping[str, str] | None = None,
) -> tuple[list[DocumentChunk], dict[str, Any]]:
    """Read the PDFs of `doc_names` under `pdf_root` into page chunks, with a report.

    `company_names` maps a ticker to the label its pages carry (see `load_company_names`).
    """
    found, missing = locate_pdfs(pdf_root, doc_names)
    company_names = company_names or {}
    chunks: list[DocumentChunk] = []
    documents: list[dict[str, Any]] = []
    unreadable: dict[str, str] = {}
    readers: set[str] = set()
    tickers: set[str] = set()
    for name in sorted(found):
        try:
            texts, reader = read_pdf_pages(found[name])
        except Exception as error:  # a damaged PDF must not stop the other documents
            unreadable[name] = f"{type(error).__name__}: {error}"
            continue
        readers.add(reader)
        document = parse_doc_name(name)
        tickers.add(document.ticker)
        doc_chunks = page_chunks(document, texts, company=company_names.get(document.ticker))
        chunks.extend(doc_chunks)
        documents.append(
            {
                "doc_name": name,
                "pages": len(texts),
                "pages_with_text": len(doc_chunks),
                "characters": sum(len(chunk.text) for chunk in doc_chunks),
            }
        )
    report = {
        "dataset": LOFIN_DATASET,
        "pdf_reader": sorted(readers),
        "documents_wanted": len(found) + len(missing),
        "documents_read": len(documents),
        "documents_missing": missing,
        "documents_unreadable": unreadable,
        "pages": sum(item["pages"] for item in documents),
        "pages_with_text": len(chunks),
        "tickers": len(tickers),
        "tickers_without_company_name": sorted(tickers - set(company_names)),
        "documents": documents,
    }
    return chunks, report


def page_lengths(chunks: Sequence[DocumentChunk], limit: int) -> dict[str, Any]:
    """How long the pages are, and how many are longer than what OPEN shows (`limit` characters)."""
    lengths = sorted(len(chunk.text) for chunk in chunks)
    if not lengths:
        return {"pages": 0, "limit": limit, "longer_than_limit": 0}
    return {
        "pages": len(lengths),
        "median": lengths[len(lengths) // 2],
        "p90": lengths[min(len(lengths) - 1, (len(lengths) * 9) // 10)],
        "longest": lengths[-1],
        "limit": limit,
        "longer_than_limit": sum(1 for length in lengths if length > limit),
    }


def _question_words(question: str) -> set[str]:
    return {word for word in _WORD_RE.findall(question.lower()) if word not in _COMMON_WORDS}


def evidence_report(
    samples: Iterable[Mapping[str, Any]], chunks: Sequence[DocumentChunk], open_chars: int = 6000
) -> dict[str, Any]:
    """Are the gold evidence pages of `samples` in the corpus, under the page number LOFin gives?

    `page_offset_votes` tests the numbering. For each evidence page the words of the question are
    looked up on that page and on the pages before and after it; the page that holds the most of
    them gets the vote. If LOFin counted pages from 1, the votes would pile up on "-1".
    """
    texts = {
        (chunk.metadata.doc_id, chunk.metadata.page): chunk.text for chunk in chunks
    }
    documents = {doc_id for doc_id, _ in texts}
    counts = {"evidence_pages": 0, "found": 0, "document_missing": 0, "page_missing": 0}
    votes = {"-1": 0, "0": 0, "+1": 0, "tie": 0}
    too_long: list[str] = []
    problems: list[dict[str, Any]] = []
    answerable = 0
    total = 0
    for sample in samples:
        total += 1
        words = _question_words(str(sample.get("question", "")))
        evidences = (sample.get("metadata") or {}).get("evidences") or []
        complete = bool(evidences)
        for evidence in evidences:
            name, page = str(evidence.get("doc_name")), evidence.get("page_num")
            counts["evidence_pages"] += 1
            if name not in documents:
                status = "document_missing"
            elif not isinstance(page, int) or (name, page) not in texts:
                status = "page_missing"
            else:
                status = "found"
            counts[status] += 1
            if status != "found":
                complete = False
                problems.append(
                    {"sample_id": sample.get("sample_id"), "doc_name": name, "page_num": page, "problem": status}
                )
                continue
            if len(texts[(name, page)]) > open_chars:
                too_long.append(lofin_page_id(name, page))
            scores = {
                label: sum(1 for word in words if word in texts.get((name, page + shift), "").lower())
                for label, shift in (("-1", -1), ("0", 0), ("+1", 1))
            }
            best = max(scores.values())
            winners = [label for label, score in scores.items() if score == best]
            votes[winners[0] if len(winners) == 1 else "tie"] += 1
        answerable += complete
    return {
        "questions": total,
        "questions_with_all_evidence_pages": answerable,
        **counts,
        "page_offset_votes": votes,
        "evidence_pages_longer_than_open": sorted(set(too_long)),
        "open_chars": open_chars,
        "problems": problems,
    }


def _copy_member(source: IO[bytes], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with partial.open("wb") as handle:
        shutil.copyfileobj(source, handle, length=1024 * 1024)
    partial.replace(target)


def _wanted_stem(member_name: str, wanted: set[str]) -> str | None:
    path = Path(member_name.replace("\\", "/"))
    return path.stem if path.suffix.lower() == ".pdf" and path.stem in wanted else None


def extract_wanted(
    archive: str | Path | IO[bytes], doc_names: Iterable[str], out_dir: str | Path
) -> tuple[list[str], list[str]]:
    """Copy the PDFs of `doc_names` out of a .zip or .tar(.gz) archive. Returns (copied, missing).

    `archive` is a path, or a readable binary stream holding a tar archive (a download piped
    in), so a 20 GB archive never has to be stored. Every file is written straight into
    `out_dir` under its own name: the folder names inside the archive are not used, so nothing
    can be written outside `out_dir`. Reading stops once every wanted file has been copied.
    """
    wanted = set(doc_names)
    out_dir = Path(out_dir)
    copied: list[str] = []

    def take(stem: str, source: IO[bytes] | None) -> None:
        if source is not None and stem not in copied:
            _copy_member(source, out_dir / f"{stem}.pdf")
            copied.append(stem)

    is_path = isinstance(archive, (str, Path))
    if is_path and zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                stem = None if info.is_dir() else _wanted_stem(info.filename, wanted)
                if stem:
                    with bundle.open(info) as source:
                        take(stem, source)
                if len(copied) == len(wanted):
                    break
    else:
        options = {"name": str(archive)} if is_path else {"fileobj": archive}
        with tarfile.open(mode="r|*", **options) as bundle:
            for member in bundle:
                stem = _wanted_stem(member.name, wanted) if member.isfile() else None
                if stem:
                    take(stem, bundle.extractfile(member))
                if len(copied) == len(wanted):
                    break
    return sorted(copied), sorted(wanted - set(copied))
