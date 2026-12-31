"""Offline tests for the LOFin page corpus: document names, PDF pages, evidence pages, archives.

The PDFs used here are written by `make_pdf` below, a few pages of plain text each. No file of
the benchmark is needed.
"""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
import zipfile
from datetime import date
from pathlib import Path

import pytest

from vg_rag.agent.environment import fits_slot, page_from_chunk
from vg_rag.eval.fixed_set import lofin_eval_sample, lofin_page_id
from vg_rag.ingestion.lofin_corpus import (
    build_corpus,
    clean_page_text,
    evidence_report,
    extract_wanted,
    load_company_names,
    locate_pdfs,
    page_chunks,
    page_lengths,
    parse_doc_name,
    read_pdf_pages,
)
from vg_rag.verifier.claim_checks import Claim, Slot, declared_unit, parse_period, verify_claim

ROOT = Path(__file__).resolve().parents[1]
HAS_PDF_READER = any(importlib.util.find_spec(name) for name in ("fitz", "pypdf"))
needs_pdf_reader = pytest.mark.skipif(not HAS_PDF_READER, reason="needs PyMuPDF or pypdf")

COVER = "ABC CORP\nAnnual report for fiscal year 2014"
INCOME = (
    "Consolidated statements of operations\n(in millions)\n2014\n2013\n"
    "Net income\n680\n420\nThe board approved a $2 billion buyback."
)
NOTES = "Notes to the financial statements\nLease commitments for 2015 are 55."


def make_pdf(pages: list[str]) -> bytes:
    """A small valid PDF with one text line per line of each page. An empty string is a blank page."""

    def escape(line: str) -> str:
        return line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")

    page_numbers = [4 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{number} 0 R" for number in page_numbers)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for number, text in zip(page_numbers, pages):
        operators = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"]
        for line in text.split("\n") if text else []:
            operators += [f"({escape(line)}) Tj", "T*"]
        stream = "\n".join([*operators, "ET"]).encode("latin-1")
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {number + 1} 0 R >>"
            ).encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def write_pdf(root: Path, relative: str, pages: list[str]) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_pdf(pages))
    return path


# --- document names ----------------------------------------------------------------------


def test_document_name_of_an_annual_report() -> None:
    document = parse_doc_name("AAL_2014_10K")
    assert (document.ticker, document.form, document.year, document.quarter) == ("AAL", "10K", 2014, None)
    assert document.period == "FY2014"
    assert document.layout_path == Path("AAL") / "10-K" / "AAL_2014_10K.pdf"


def test_document_name_of_a_quarterly_report() -> None:
    document = parse_doc_name("PFE_2023Q2_10Q")
    assert (document.year, document.quarter, document.period) == (2023, 2, "Q2 2023")
    assert document.layout_path == Path("PFE") / "10-Q" / "PFE_2023Q2_10Q.pdf"


def test_document_named_by_its_filing_date_claims_no_period() -> None:
    document = parse_doc_name("AAPL_2024-02-28_8K")
    assert document.filed_on == date(2024, 2, 28)
    assert document.year is None and document.period is None
    assert document.layout_path == Path("AAPL") / "8-K" / "AAPL_2024-02-28_8K.pdf"


@pytest.mark.parametrize("name", ["AAL_2014", "AAL_2014_10K_extra", "AAL_14_10K", "_2014_10K", ""])
def test_a_name_that_is_not_a_document_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError):
        parse_doc_name(name)


@pytest.mark.parametrize("name", ["AAL_2014_10K", "PFE_2023Q2_10Q"])
def test_the_period_label_is_one_the_period_check_reads(name: str) -> None:
    document = parse_doc_name(name)
    assert parse_period(document.period) == (document.year, document.quarter)


# --- pages -------------------------------------------------------------------------------


def test_clean_page_text_changes_white_space_only() -> None:
    raw = "Net income\u00a0  \n680   \n\n\n\n420\x00\n"
    assert clean_page_text(raw) == "Net income\n680\n\n420"


def test_one_chunk_per_page_numbered_from_zero() -> None:
    chunks = page_chunks(parse_doc_name("ABC_2014_10K"), [COVER, "   ", INCOME, NOTES])
    # The blank page 1 gets no chunk, and the pages after it keep their numbers.
    assert [chunk.metadata.page for chunk in chunks] == [0, 2, 3]
    assert [chunk.chunk_id for chunk in chunks] == ["ABC_2014_10K_0", "ABC_2014_10K_2", "ABC_2014_10K_3"]
    meta = chunks[1].metadata
    assert (meta.dataset, meta.doc_id, meta.company) == ("lofin", "ABC_2014_10K", "ABC")
    assert (meta.year, meta.period, meta.scope) == (2014, "FY2014", "consolidated")


def test_the_page_unit_comes_from_the_unit_line_not_from_a_word_in_a_sentence() -> None:
    chunk = page_chunks(parse_doc_name("ABC_2014_10K"), [COVER, INCOME])[1]
    assert chunk.metadata.unit is None
    assert declared_unit(page_from_chunk(chunk, number_locale="en")) == "millions"


def test_a_page_chunk_is_a_page_the_verifier_accepts() -> None:
    chunk = page_chunks(parse_doc_name("ABC_2014_10K"), [COVER, INCOME])[1]
    page = page_from_chunk(chunk, number_locale="en", default_scope="consolidated")
    assert (page.doc_id, page.page, page.ticker, page.period) == ("ABC_2014_10K", 1, "ABC", "FY2014")

    slot = Slot(slot_id="s1", metric="net income", ticker="ABC", period="2014")
    assert fits_slot(slot, page)
    # The PDF text has one table cell per line; the quote check joins lines with single spaces.
    claim = Claim(
        slot_id="s1", value=680, unit="millions", quote="Net income 680", doc_id=page.doc_id, page=page.page
    )
    assert verify_claim(claim, slot, page, tau=None).failed == []
    # The prior-year column is on the same page, so a 2013 slot fits it as well.
    assert fits_slot(Slot(slot_id="s2", metric="net income", ticker="ABC", period="2013"), page)
    assert not fits_slot(Slot(slot_id="s3", metric="net income", ticker="XYZ", period="2014"), page)


def test_gold_evidence_ids_of_a_question_are_page_chunk_ids() -> None:
    row = {
        "qid": "q1",
        "question": "What was net income in 2014?",
        "answer": "680",
        "evidences": [{"doc_name": "ABC_2014_10K", "page_num": 1}],
        "origin": "finqa",
        "answer_type": "table",
    }
    sample = lofin_eval_sample(row, "lofin_numeric_50")
    chunk_ids = {chunk.chunk_id for chunk in page_chunks(parse_doc_name("ABC_2014_10K"), [COVER, INCOME])}
    assert sample["gold_evidence_ids"] == [lofin_page_id("ABC_2014_10K", 1)] == ["ABC_2014_10K_1"]
    assert set(sample["gold_evidence_ids"]) <= chunk_ids


def test_page_lengths_counts_pages_longer_than_open_shows() -> None:
    chunks = page_chunks(parse_doc_name("ABC_2014_10K"), ["a" * 10, "b" * 50, "c" * 200])
    lengths = page_lengths(chunks, limit=100)
    assert (lengths["pages"], lengths["longest"], lengths["longer_than_limit"]) == (3, 200, 1)
    assert page_lengths([], limit=100)["pages"] == 0


# --- PDFs --------------------------------------------------------------------------------


def test_locate_pdfs_in_the_authors_layout_or_by_file_name(tmp_path: Path) -> None:
    in_layout = write_pdf(tmp_path, "ABC/10-K/ABC_2014_10K.pdf", [COVER])
    elsewhere = write_pdf(tmp_path, "unpacked/any/XYZ_2023Q2_10Q.pdf", [COVER])
    found, missing = locate_pdfs(tmp_path, ["ABC_2014_10K", "XYZ_2023Q2_10Q", "NOPE_2001_10K"])
    assert found == {"ABC_2014_10K": in_layout, "XYZ_2023Q2_10Q": elsewhere}
    assert missing == ["NOPE_2001_10K"]


@needs_pdf_reader
def test_read_pdf_pages_keeps_the_page_order(tmp_path: Path) -> None:
    path = write_pdf(tmp_path, "ABC_2014_10K.pdf", [COVER, "", INCOME])
    pages, reader = read_pdf_pages(path)
    assert reader in {"pymupdf", "pypdf"}
    assert len(pages) == 3
    assert "ABC CORP" in pages[0] and not pages[1].strip()
    assert "Net income" in pages[2] and "680" in pages[2]


@needs_pdf_reader
def test_build_corpus_reads_what_is_there_and_reports_what_is_not(tmp_path: Path) -> None:
    write_pdf(tmp_path, "ABC/10-K/ABC_2014_10K.pdf", [COVER, "", INCOME, NOTES])
    (tmp_path / "BAD_2014_10K.pdf").write_bytes(b"this is not a PDF")
    chunks, report = build_corpus(tmp_path, ["ABC_2014_10K", "BAD_2014_10K", "GONE_2014_10K"])
    assert [chunk.chunk_id for chunk in chunks] == ["ABC_2014_10K_0", "ABC_2014_10K_2", "ABC_2014_10K_3"]
    assert (report["documents_wanted"], report["documents_read"]) == (3, 1)
    assert report["documents_missing"] == ["GONE_2014_10K"]
    assert list(report["documents_unreadable"]) == ["BAD_2014_10K"]
    assert (report["pages"], report["pages_with_text"]) == (4, 3)


# --- company labels ----------------------------------------------------------------------


def test_a_page_carries_the_company_name_when_one_is_given() -> None:
    document = parse_doc_name("CMCSA_2015_10K")
    assert page_chunks(document, [COVER])[0].metadata.company == "CMCSA"
    named = page_chunks(document, [COVER, INCOME], company="Comcast")[1]
    assert named.metadata.company == "Comcast"
    # The document is still named by its ticker, so the gold evidence ids do not change.
    assert (named.metadata.doc_id, named.chunk_id) == ("CMCSA_2015_10K", "CMCSA_2015_10K_1")
    page = page_from_chunk(named, number_locale="en", default_scope="consolidated")
    assert fits_slot(Slot(slot_id="s1", metric="net income", ticker="Comcast", period="2015"), page)
    assert not fits_slot(Slot(slot_id="s1", metric="net income", ticker="CMCSA", period="2015"), page)


def test_company_names_file_is_read_and_two_tickers_may_not_share_a_label(tmp_path: Path) -> None:
    path = tmp_path / "names.json"
    path.write_text(json.dumps({"names": {"CMCSA": " Comcast ", "KO": "Coca-Cola", "X": ""}}), encoding="utf-8")
    assert load_company_names(path) == {"CMCSA": "Comcast", "KO": "Coca-Cola"}
    path.write_text(json.dumps({"names": {"KO": "Coca-Cola", "COKE": "coca cola"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_company_names(path)


def test_the_company_names_of_the_fixed_set_cover_every_ticker_in_it() -> None:
    fixed_sets = ROOT / "data" / "eval" / "fixed_sets"
    names = load_company_names(fixed_sets / "lofin_company_names.json")
    documents = json.loads((fixed_sets / "lofin_numeric_50.json").read_text(encoding="utf-8"))["documents"]
    tickers = {parse_doc_name(name).ticker for name in documents}
    assert tickers <= set(names)
    assert names["COR"] == "AmerisourceBergen"  # the name its 2005 document carries


@needs_pdf_reader
def test_build_corpus_labels_pages_with_company_names_and_reports_the_rest(tmp_path: Path) -> None:
    write_pdf(tmp_path, "CMCSA_2015_10K.pdf", [COVER])
    write_pdf(tmp_path, "ZZZ_2015_10K.pdf", [COVER])
    chunks, report = build_corpus(tmp_path, ["CMCSA_2015_10K", "ZZZ_2015_10K"], {"CMCSA": "Comcast"})
    assert {chunk.metadata.doc_id: chunk.metadata.company for chunk in chunks} == {
        "CMCSA_2015_10K": "Comcast",
        "ZZZ_2015_10K": "ZZZ",
    }
    assert (report["tickers"], report["tickers_without_company_name"]) == (2, ["ZZZ"])


# --- evidence pages ----------------------------------------------------------------------


def _sample(sample_id: str, question: str, doc_name: str, page_num: int) -> dict:
    return {
        "sample_id": sample_id,
        "question": question,
        "metadata": {"evidences": [{"doc_name": doc_name, "page_num": page_num}]},
    }


def test_evidence_report_counts_found_and_missing_pages() -> None:
    chunks = page_chunks(parse_doc_name("ABC_2014_10K"), [COVER, "", INCOME, NOTES])
    samples = [
        _sample("q1", "What was the net income of ABC in 2014?", "ABC_2014_10K", 2),
        _sample("q2", "What are the lease commitments?", "ABC_2014_10K", 1),  # a blank page
        _sample("q3", "What was revenue?", "XYZ_2014_10K", 0),
    ]
    report = evidence_report(samples, chunks)
    assert (report["questions"], report["questions_with_all_evidence_pages"]) == (3, 1)
    assert (report["found"], report["page_missing"], report["document_missing"]) == (1, 1, 1)
    assert {problem["sample_id"]: problem["problem"] for problem in report["problems"]} == {
        "q2": "page_missing",
        "q3": "document_missing",
    }


def test_page_offset_votes_show_a_numbering_that_is_one_off() -> None:
    chunks = page_chunks(parse_doc_name("ABC_2014_10K"), [COVER, INCOME, NOTES])
    question = "What were the consolidated operations net income figures approved by the board?"
    right = evidence_report([_sample("q1", question, "ABC_2014_10K", 1)], chunks)
    assert right["page_offset_votes"] == {"-1": 0, "0": 1, "+1": 0, "tie": 0}
    # Had the benchmark counted pages from 1, its "page 2" would be our page 1: the page before.
    one_off = evidence_report([_sample("q1", question, "ABC_2014_10K", 2)], chunks)
    assert one_off["page_offset_votes"]["-1"] == 1


def test_evidence_report_lists_gold_pages_longer_than_open_shows() -> None:
    chunks = page_chunks(parse_doc_name("ABC_2014_10K"), ["net income " * 40])
    report = evidence_report([_sample("q1", "net income?", "ABC_2014_10K", 0)], chunks, open_chars=100)
    assert report["evidence_pages_longer_than_open"] == ["ABC_2014_10K_0"]


# --- archives ----------------------------------------------------------------------------

WANTED = ["ABC_2014_10K", "XYZ_2023Q2_10Q"]
MEMBERS = {
    "pdfs/ABC/10-K/ABC_2014_10K.pdf": b"%PDF-abc",
    "pdfs/XYZ/10-Q/XYZ_2023Q2_10Q.pdf": b"%PDF-xyz",
    "pdfs/OTHER/10-K/OTHER_2014_10K.pdf": b"%PDF-other",
    "pdfs/readme.txt": b"not a pdf",
}


def _tar_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _assert_only_wanted(out_dir: Path) -> None:
    assert sorted(path.name for path in out_dir.iterdir()) == ["ABC_2014_10K.pdf", "XYZ_2023Q2_10Q.pdf"]
    assert (out_dir / "ABC_2014_10K.pdf").read_bytes() == b"%PDF-abc"


def test_extract_wanted_from_a_zip(tmp_path: Path) -> None:
    archive = tmp_path / "pdfs.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, data in MEMBERS.items():
            bundle.writestr(name, data)
    copied, missing = extract_wanted(archive, WANTED, tmp_path / "out")
    assert (copied, missing) == (WANTED, [])
    _assert_only_wanted(tmp_path / "out")


def test_extract_wanted_from_a_tar_file_and_from_a_stream(tmp_path: Path) -> None:
    data = _tar_bytes(MEMBERS)
    archive = tmp_path / "pdfs.tar.gz"
    archive.write_bytes(data)
    assert extract_wanted(archive, WANTED, tmp_path / "from_file") == (WANTED, [])
    _assert_only_wanted(tmp_path / "from_file")
    assert extract_wanted(io.BytesIO(data), WANTED, tmp_path / "from_stream") == (WANTED, [])
    _assert_only_wanted(tmp_path / "from_stream")


def test_extract_wanted_reports_what_the_archive_does_not_hold(tmp_path: Path) -> None:
    copied, missing = extract_wanted(io.BytesIO(_tar_bytes(MEMBERS)), [*WANTED, "GONE_2001_10K"], tmp_path / "out")
    assert (copied, missing) == (WANTED, ["GONE_2001_10K"])


def test_extract_wanted_never_writes_outside_the_output_folder(tmp_path: Path) -> None:
    data = _tar_bytes({"../../escape/ABC_2014_10K.pdf": b"%PDF-abc"})
    out_dir = tmp_path / "deep" / "out"
    assert extract_wanted(io.BytesIO(data), ["ABC_2014_10K"], out_dir) == (["ABC_2014_10K"], [])
    assert [path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.pdf")] == [
        "deep/out/ABC_2014_10K.pdf"
    ]


# --- settings ----------------------------------------------------------------------------


def test_the_lofin_base_config_differs_from_the_base_config_in_the_index_name_only() -> None:
    def settings(name: str) -> list[str]:
        lines = (ROOT / "configs" / name).read_text(encoding="utf-8").splitlines()
        return [line for line in lines if line.strip() and not line.lstrip().startswith("#")]

    base, lofin = settings("base.yaml"), settings("base_lofin.yaml")
    assert len(base) == len(lofin)
    changed = [(a, b) for a, b in zip(base, lofin) if a != b]
    assert changed == [("  collection_name: vg_rag_financial", "  collection_name: vg_rag_lofin")]
