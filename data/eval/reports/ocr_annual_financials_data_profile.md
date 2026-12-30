# Data Quality & Profiling Report — `ocr_annual_financials`

## Pipeline Counts

| Stage / Metric | Count |
|---|---:|
| Raw records (Bronze) | 12 |
| Valid unique docs (Silver) | 12 |
| Quarantined records | 0 |
| Duplicates removed | 0 |
| Final chunks (Gold) | 601 |
| Table chunks | 445 (74.0%) |
| Eval samples (total) | 0 |
| Eval samples (numeric) | 0 |

## Chunk Length Distribution (characters)

| Min | Median | P95 | Max |
|---:|---:|---:|---:|
| 165 | 3378 | 3591 | 6839 |

## Metadata Fill Rates (Gold Chunks)

| Field | Fill Rate |
|---|---:|
| `company` | 100.0% |
| `year` | 100.0% |
| `period` | 100.0% |
| `scope` | 100.0% |
| `section` | 73.5% |
| `unit` | 38.9% |
| `currency` | 100.0% |
| `note_ref` | 4.7% |
