# Data Quality & Profiling Report — `vietfintab`

## Pipeline Counts

| Stage / Metric | Count |
|---|---:|
| Raw records (Bronze) | 200 |
| Valid unique docs (Silver) | 115 |
| Quarantined records | 0 |
| Duplicates removed | 85 |
| Final chunks (Gold) | 115 |
| Table chunks | 115 (100.0%) |
| Eval samples (total) | 0 |
| Eval samples (numeric) | 0 |

## Chunk Length Distribution (characters)

| Min | Median | P95 | Max |
|---:|---:|---:|---:|
| 123 | 413 | 2224 | 3256 |

## Metadata Fill Rates (Gold Chunks)

| Field | Fill Rate |
|---|---:|
| `company` | 100.0% |
| `year` | 100.0% |
| `period` | 100.0% |
| `scope` | 1.7% |
| `section` | 0.0% |
| `unit` | 60.0% |
| `currency` | 100.0% |
| `note_ref` | 0.0% |
