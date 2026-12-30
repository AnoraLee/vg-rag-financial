# vg-rag-financial

**Verifier-Guided Multi-Step RAG with Rule-Based Verification for Financial Reports**

Bilingual (English + Vietnamese) graduation thesis framework targeting:
- [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench)
- [VietFinTabGroup/VietFinTab](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab)
- [vduydong/ocr_annual_financials](https://huggingface.co/datasets/vduydong/ocr_annual_financials)

## Tech Stack

- **Environment**: `uv` + Python 3.11
- **LLM (primary)**: Local Ollama (`qwen3:4b`, OpenAI-compatible, `/no_think` mode for JSON extraction)
- **LLM (comparison)**: Gemini API (`gemini-2.5-flash`, OpenAI-compatible)
- **Embedding**: `BAAI/bge-m3` (`FlagEmbedding`, Dense 1024-dim + Sparse Lexical)
- **Vector Store**: Qdrant Local Embedded (`storage/qdrant/`, Hybrid Dense + Sparse RRF + payload filters, no Docker)
- **Verifier**: Rule-Based Verification (`R1`–`R5`) + safe Python AST symbolic calculator

## Project Structure

```text
vg-rag-financial/
├── configs/                 # YAML configs (base, llm_ollama, llm_gemini, verifier_rules, experiments/)
├── data/                    # raw/, processed/, eval/ (raw & processed are gitignored)
├── storage/qdrant/          # Local embedded Qdrant storage (gitignored)
├── outputs/                 # runs/, reports/, logs/ (gitignored)
├── src/vg_rag/              # Core package (schemas, config, llm, ingestion, indexing, retrieval, verifier, pipeline, eval)
├── scripts/                 # End-to-end CLI scripts (01..05)
├── tests/                   # Offline unit tests (calculator, R1-R5, Qdrant, pipelines)
└── docs/                    # Architecture, R1-R5 spec, experiment log
```

## Quickstart

### 1. Configure `.env`
```powershell
Copy-Item .env.example .env
# Add your HuggingFace token (HF_TOKEN=hf_...) into .env
```

### 2. Crawl Bronze raw data from HuggingFace Hub
```powershell
uv run python scripts/00_crawl_raw_data.py --dataset financebench
uv run python scripts/00_crawl_raw_data.py --dataset vietfintab --max-tables 200
uv run python scripts/00_crawl_raw_data.py --dataset ocr_annual_financials --tickers FPT VCB SSI --years 2022 2023 --max-files 30
```

### 3. Clean, validate, deduplicate, split & profile (Silver → Gold)
```powershell
uv run python scripts/01_clean_and_prepare_data.py --dataset financebench
```

See [docs/data_pipeline.md](docs/data_pipeline.md) for the Medallion DE architecture details.

### 4. Build Qdrant Local hybrid index
Stop Ollama first if running `bge-m3` on CUDA (4 GB VRAM):
```powershell
ollama stop qwen3:4b
uv run python scripts/02_build_index.py --dataset financebench --device cpu --recreate
```

### 5. Run Baseline, Multi-Step, and VG-RAG
Ensure `EMBEDDER_DEVICE=cpu` in `.env` so `qwen3:4b` uses GPU VRAM:
```powershell
uv run python scripts/03_run_baseline.py --dataset financebench
uv run python scripts/04_run_vg_rag.py --mode multistep --dataset financebench
uv run python scripts/04_run_vg_rag.py --mode vg_rag --dataset financebench
```

To compare with Gemini API:
```powershell
uv run python scripts/04_run_vg_rag.py --mode vg_rag --dataset financebench --llm-config configs/llm_gemini.yaml
```

### 6. Compare experiment runs
```powershell
uv run python scripts/05_evaluate.py --dataset financebench --runs outputs/runs/baseline_financebench_ollama.jsonl outputs/runs/vg_rag_financebench_ollama.jsonl --output outputs/reports/comparison.md
```

## Development Checks

```powershell
uv run ruff check src scripts tests
uv run pytest -v
```

See [docs/architecture.md](docs/architecture.md) and [docs/verifier_rules_spec.md](docs/verifier_rules_spec.md) for design details.
