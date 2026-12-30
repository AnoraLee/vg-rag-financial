# Data Engineering Pipeline (Medallion Architecture)

`vg-rag-financial` separates raw ingestion, cleaning/quality gating, and indexing into a reproducible **Bronze → Silver → Gold** pipeline.

```mermaid
flowchart LR
    HF[HuggingFace Hub] -- "00_crawl_raw_data.py + HF_TOKEN" --> B["Bronze: data/raw/&lt;dataset&gt;/ + manifest.json"]
    B -- "01_clean_and_prepare_data.py" --> S["Silver: data/staged/&lt;dataset&gt;_docs.jsonl"]
    B -- "Failed DQ gate" --> Q["Quarantine: data/staged/quarantine/"]
    S -- "Table-aware chunking + dedup" --> G["Gold: data/processed/&lt;dataset&gt;_chunks.jsonl"]
    S -- "Stratified split" --> E["Eval: data/eval/*_{eval,dev,test}.jsonl"]
    G --> P["EDA Report: data/eval/reports/*_data_profile.md"]
```

## Authentication (`HF_TOKEN`)

1. Create a read-only token at https://huggingface.co/settings/tokens.
2. Put it into `.env` (gitignored, never commit):
   ```dotenv
   HF_TOKEN=hf_your_token_here
   ```

## Dataset Formats & Cleaning Strategies

| Dataset | Real HuggingFace Format | Bronze Crawl Strategy | Silver Cleaning Strategy |
|---|---|---|---|
| `PatronusAI/financebench` | `financebench_merged.jsonl` (150 SEC 10-K/10-Q QA rows) | Full download (`<1 MB`) | Fix PDF split words (`Balance Shee t`), broken currency lines (`$\n5,363`), remove TOC/footers/standalone page numbers |
| `VietFinTabGroup/VietFinTab` | 10,383 `.jpg` + `.xml` (PubTables-1M) + 1,000 `.json` OCR boxes (~3.82 GB total) | Selective crawl: `metadata.jsonl` + `.json` + matching `.xml` (skips 3.5+ GB of JPGs unless `--include-images`) | Reconstruct clean Markdown pipe tables using PubTables-1M XML row/col grid alignment (with vertical clustering fallback) |
| `vduydong/ocr_annual_financials` | 18,200+ hierarchical `.txt` reports with inline HTML `<table>` markup | Selective crawl by `--tickers`, `--years`, and `--max-files` | Convert inline HTML `<table>` (incl. `colspan`, `<th>`, `<td>`) to Markdown pipe tables + Unicode NFC normalization |

## Quality Gate & Lineage

- **Bronze manifest**: `data/raw/<dataset>/manifest.json` records exact HuggingFace git `revision` SHA, crawl timestamp, filters, file sizes, and SHA-256 checksums.
- **Silver validation & quarantine**: rejects empty `doc_id`, documents below minimum non-whitespace length, or high replacement/non-printable character ratio into `data/staged/quarantine/<dataset>_rejected.jsonl`.
- **Deduplication**: SHA-256 hash on normalized text keyed by `(dataset, company, year, content_sha256)`.
- **Deterministic stratified split**: `dev` / `test` splits grouped by `question_type` (or `company`) using a fixed seed (`42`).
