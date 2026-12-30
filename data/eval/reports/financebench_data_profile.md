# Data Quality & Profiling Report — `financebench`

## Pipeline Counts

| Stage / Metric | Count |
|---|---:|
| Raw records (Bronze) | 150 |
| Valid unique docs (Silver) | 144 |
| Quarantined records | 0 |
| Duplicates removed | 6 |
| Final chunks (Gold) | 160 |
| Table chunks | 0 (0.0%) |
| Eval samples (total) | 150 |
| Eval samples (numeric) | 52 |

## Chunk Length Distribution (characters)

| Min | Median | P95 | Max |
|---:|---:|---:|---:|
| 67 | 1320 | 3462 | 3594 |

## Metadata Fill Rates (Gold Chunks)

| Field | Fill Rate |
|---|---:|
| `company` | 100.0% |
| `year` | 100.0% |
| `period` | 96.2% |
| `scope` | 58.1% |
| `section` | 50.6% |
| `unit` | 78.1% |
| `currency` | 88.1% |
| `note_ref` | 1.9% |
