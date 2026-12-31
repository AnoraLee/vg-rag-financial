"""Build the page index input for the LOFin benchmark from its PDF filings.

    # 1. Copy the PDFs of a fixed question set out of the benchmark's archive. The archive is a
    #    file, or "-" to read a tar archive from standard input (a download piped in, so the
    #    whole archive never has to be stored).
    python scripts/13_build_lofin_corpus.py extract --archive LOFin-1.4k_pdfs.tar.gz \
        --manifest data/eval/fixed_sets/lofin_numeric_50.json

    # 2. Read the PDFs page by page into data/processed/lofin_chunks.jsonl and check that the
    #    gold evidence pages of the question set are there.
    python scripts/13_build_lofin_corpus.py build \
        --manifest data/eval/fixed_sets/lofin_numeric_50.json \
        --eval-file data/eval/lofin_numeric_50.jsonl \
        --company-names data/eval/fixed_sets/lofin_company_names.json

    # 3. Index and run, with the LOFin base config (its own index name):
    python scripts/02_build_index.py --dataset lofin --base-config configs/base_lofin.yaml --recreate
    python scripts/08_run_agent.py --mode vg_rag --dataset lofin --numeric-only \
        --eval-file data/eval/lofin_numeric_50.jsonl --base-config configs/base_lofin.yaml \
        --run-name lofin50_vg_rag

One PDF page is one chunk, numbered from 0 as in LOFin's gold evidence. With --company-names a
page carries its company's name instead of the ticker, because the questions write the name.
Reading PDFs needs PyMuPDF (pip install pymupdf). The PDFs, the chunks and the report stay out
of git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vg_rag.eval.fixed_set import read_jsonl  # noqa: E402
from vg_rag.ingestion.loaders import save_chunks_jsonl  # noqa: E402
from vg_rag.ingestion.lofin_corpus import (  # noqa: E402
    build_corpus,
    evidence_report,
    extract_wanted,
    load_company_names,
    page_lengths,
)

DEFAULT_PDF_DIR = "data/raw/lofin/pdfs"
OPEN_CHARS = 6000  # what OPEN shows of one page (AgentConfig.open_chars)


def wanted_documents(args: argparse.Namespace) -> list[str]:
    """The documents to work on: those of the manifest, or every PDF under the PDF folder."""
    if getattr(args, "all_documents", False):
        return sorted({path.stem for path in Path(args.pdf_root).rglob("*.pdf")})
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    return list(manifest["documents"])


def run_extract(args: argparse.Namespace) -> int:
    wanted = wanted_documents(args)
    archive = sys.stdin.buffer if args.archive == "-" else Path(args.archive)
    copied, missing = extract_wanted(archive, wanted, args.out_dir)
    print(f"[13] copied {len(copied)} of {len(wanted)} PDFs into {args.out_dir}")
    if missing:
        print(f"[13] not in this archive ({len(missing)}): {', '.join(missing)}")
    return 0 if not missing else 1


def run_build(args: argparse.Namespace) -> int:
    wanted = wanted_documents(args)
    names = load_company_names(args.company_names) if args.company_names else {}
    chunks, report = build_corpus(args.pdf_root, wanted, names)
    report["page_lengths"] = page_lengths(chunks, OPEN_CHARS)
    print(
        f"[13] read {report['documents_read']} of {report['documents_wanted']} documents with "
        f"{', '.join(report['pdf_reader']) or 'no reader'}: {report['pages']} pages, "
        f"{report['pages_with_text']} with text"
    )
    lengths = report["page_lengths"]
    if lengths["pages"]:
        print(
            f"[13] page length in characters: median {lengths['median']}, 90% under {lengths['p90']}, "
            f"longest {lengths['longest']}; {lengths['longer_than_limit']} pages are longer than "
            f"the {OPEN_CHARS} that OPEN shows"
        )
    unnamed = report["tickers_without_company_name"]
    print(
        f"[13] company labels: {report['tickers'] - len(unnamed)} of {report['tickers']} tickers "
        f"carry a company name"
        + (f"; these keep their ticker: {', '.join(unnamed)}" if unnamed and names else "")
    )
    for name in report["documents_missing"]:
        print(f"[13] no PDF for {name}")
    for name, reason in report["documents_unreadable"].items():
        print(f"[13] could not read {name}: {reason}")

    if args.eval_file:
        evidence = evidence_report(read_jsonl(args.eval_file), chunks, OPEN_CHARS)
        report["evidence"] = evidence
        votes = evidence["page_offset_votes"]
        print(
            f"[13] gold evidence: {evidence['found']} of {evidence['evidence_pages']} pages are in the "
            f"corpus; {evidence['questions_with_all_evidence_pages']} of {evidence['questions']} "
            f"questions have all their pages"
        )
        print(
            f"[13] page numbering check (which page holds the question's words): page as given "
            f"{votes['0']}, the page before {votes['-1']}, the page after {votes['+1']}, tie {votes['tie']}"
        )
        if evidence["evidence_pages_longer_than_open"]:
            print(
                f"[13] {len(evidence['evidence_pages_longer_than_open'])} gold pages are longer than "
                f"what OPEN shows: {', '.join(evidence['evidence_pages_longer_than_open'])}"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_chunks_jsonl(chunks, out)
    report_path = out.with_name(out.stem.removesuffix("_chunks") + "_corpus_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[13] wrote {len(chunks)} page chunks to {out} and the report to {report_path}")

    incomplete = report["documents_missing"] or report["documents_unreadable"]
    return 1 if incomplete and not args.allow_missing else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="Copy the wanted PDFs out of an archive.")
    extract.add_argument("--archive", required=True, help='A .zip or .tar(.gz) file, or "-" for a tar on stdin.')
    extract.add_argument("--manifest", required=True, help="Fixed-set manifest listing the documents.")
    extract.add_argument("--out-dir", default=DEFAULT_PDF_DIR)
    extract.set_defaults(run=run_extract)

    build = commands.add_parser("build", help="Read the PDFs into page chunks and check the evidence pages.")
    build.add_argument("--pdf-root", default=DEFAULT_PDF_DIR)
    build.add_argument("--manifest", default=None, help="Fixed-set manifest listing the documents.")
    build.add_argument("--all-documents", action="store_true", help="Use every PDF under --pdf-root.")
    build.add_argument("--eval-file", default=None, help="Questions whose gold evidence pages to check.")
    build.add_argument(
        "--company-names",
        default=None,
        help='JSON file with a "names" object: ticker -> the company label its pages carry.',
    )
    build.add_argument("--out", default="data/processed/lofin_chunks.jsonl")
    build.add_argument("--allow-missing", action="store_true", help="Exit 0 even when documents are missing.")
    build.set_defaults(run=run_build)

    args = parser.parse_args()
    if args.command == "build" and not args.manifest and not args.all_documents:
        parser.error("build needs --manifest or --all-documents")
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
