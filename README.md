# vg-rag-financial

**Verifier-Guided Multi-Step RAG with Rule-Based Verification for Financial Reports**  
*Hệ thống Multi-Step RAG có Kiểm chứng Luật Tài chính cho Báo cáo Tài chính (Song ngữ Anh – Việt)*

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package_Manager-uv-purple.svg)](https://docs.astral.sh/uv/)
[![Vector DB: Qdrant Local](https://img.shields.io/badge/Vector_DB-Qdrant_Local-red.svg)](https://qdrant.tech/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 1. Tổng quan đề tài

Các hệ thống RAG tiêu chuẩn khi áp dụng lên báo cáo tài chính (BCTC) thường gặp bốn nhóm lỗi nghiêm trọng:
1. **Lệch thực thể, kỳ báo cáo và phạm vi (`entity` / `period` / `scope`)**: nhầm số liệu giữa các năm (`FY2021` vs `FY2022`), quý (`Q2 2023`), hoặc giữa BCTC hợp nhất (`consolidated`) và riêng công ty mẹ (`separate`).
2. **Lệch đơn vị và tiền tệ (`unit` / `currency`)**: cộng/trừ nhầm giữa nghìn, triệu, tỷ hoặc giữa `USD` và `VND`.
3. **Ảo giác số liệu & sai phép tính (`grounding` / `arithmetic`)**: đặc biệt phổ biến trên mô hình ngôn ngữ nhỏ (SLM 4B) khi tự tính phần trăm tăng trưởng hoặc biên lợi nhuận.
4. **Thiếu dữ kiện tham chiếu chéo (`footnotes`)**: bỏ sót các thuyết minh (`Note X` / `Thuyết minh X`) được tham chiếu trực tiếp từ bảng BCTC chính.

**`vg-rag-financial`** giải quyết các vấn đề trên bằng kiến trúc **Verifier-Guided Multi-Step RAG (VG-RAG)** kết hợp:
- **Hybrid Retrieval (Dense + Sparse RRF)** trên `BAAI/bge-m3` và **Qdrant Local Embedded** có lọc metadata chặt chẽ (không cần Docker).
- **Rule-Based Verifier (`R1`–`R5`)** + **bộ tính toán Python AST an toàn** để phát hiện lỗi có cấu trúc và điều hướng tự sửa (`auto_correct_r4`, `re_retrieve` kèm metadata filter, hoặc `re_reason`).
- **Pipeline Data Engineering chuẩn Medallion** (`Bronze → Silver → Quarantine → Gold`) hỗ trợ 3 bộ dữ liệu tài chính thực tế (Anh + Việt).
- **Tối ưu phần cứng phổ thông (RTX 2050 — 4 GB VRAM, 16 GB RAM)**: chạy mặc định bằng Ollama `qwen3:4b` cục bộ, và chuyển đổi sang Gemini API chỉ bằng 1 dòng cấu hình (chuẩn OpenAI-compatible).

---

## 2. Kiến trúc hệ thống

```mermaid
flowchart LR
    Q["Financial Question"] --> REQ["Query Requirements Extractor"]
    REQ --> RET["Hybrid Retriever (BGE-M3 + Qdrant RRF)"]
    RET --> LLM["OpenAI-Compatible LLM (qwen3:4b / Gemini)"]
    LLM --> DRAFT["Structured DraftAnswer JSON"]
    DRAFT --> VER["Rule-Based Verifier (R1-R5 + Python AST)"]
    VER -- "Pass" --> OUT["Verified Answer + Trace"]
    VER -- "Fail: R4 only" --> AUTO["Deterministic Python Auto-Correct"]
    AUTO --> VER
    VER -- "Fail: R1/R5 re_retrieve" --> RET
    VER -- "Fail: R2/R3 re_reason" --> LLM
```

Chi tiết kiến trúc và chiến lược tách VRAM khi lập chỉ mục / suy luận xem tại [docs/architecture.md](docs/architecture.md).

---

## 3. Bộ luật kiểm chứng tài chính (`R1`–`R5`)

Tất cả các luật được thiết kế song ngữ Anh – Việt và có thể bật/tắt độc lập trong [configs/verifier_rules.yaml](configs/verifier_rules.yaml) để phục vụ **Ablation Study**:

| Luật | Tên luật | Nội dung kiểm chứng | Hành động điều hướng |
|---|---|---|---|
| **R1** | Period / Entity / Scope | Kiểm tra công ty, năm tài chính, quý (`Q1–Q4` / `Quý 1–4`), và phạm vi (`consolidated`/hợp nhất vs `separate`/riêng). | `re_retrieve` (kèm filter metadata) |
| **R2** | Unit / Scale / Currency | Kiểm tra đồng nhất thang đo (`thousands`/`millions`/`billions`, `nghìn`/`triệu`/`tỷ đồng`, `%`) và tiền tệ (`USD`/`VND`/`EUR`). | `re_reason` |
| **R3** | Numerical Grounding | Mọi con số trong `facts` phải truy vết được về văn bản của `chunk_id` được trích dẫn (hỗ trợ dấu phẩy, số âm kế toán `(1,234)`). | `re_reason` / `re_retrieve` |
| **R4** | Symbolic Arithmetic | Tính lại biểu thức `formula` bằng **Python AST sandbox** an toàn; đối chiếu với `numeric_answer` và hỗ trợ tự sửa trực tiếp khi chỉ sai R4. | `re_calculate` / `auto_correct_r4` |
| **R5** | Completeness & Footnotes | Chặn câu trả lời rỗng/thiếu trích dẫn; kiểm tra sự tồn tại của `chunk_id`, loại báo cáo (`section`) và thuyết minh tham chiếu chéo (`Note X` / `Thuyết minh X`). | `re_retrieve` / `re_reason` |

Đặc tả chi tiết xem tại [docs/verifier_rules_spec.md](docs/verifier_rules_spec.md).

---

## 4. Dữ liệu & Pipeline Data Engineering (`Bronze → Silver → Gold`)

Dự án tích hợp 3 nguồn dữ liệu công khai từ HuggingFace Hub qua pipeline chuẩn **Medallion**:
- **Bronze (`data/raw/`)**: crawl có xác thực (`HF_TOKEN`), chọn lọc tránh tải ảnh nặng, lưu Git `revision` SHA và mã băm SHA-256 trong `manifest.json`.
- **Silver (`data/staged/`)**: chuẩn hóa Unicode NFC, sửa lỗi tách chữ PDF (`Balance Shee t`, `Cash Flow s`), giữ nguyên số 1–3 chữ số, lọc trang hành chính/kiểm toán thừa, chuyển HTML `<table>` / XML+JSON sang bảng Markdown chuẩn, kiểm định chất lượng (chuyển bản ghi lỗi sang `data/staged/quarantine/`) và khử trùng lặp theo SHA-256.
- **Gold (`data/processed/` & `data/eval/`)**: chunking bảo toàn bảng, trích xuất metadata tự động theo từng chunk (ưu tiên mã biểu mẫu `Mẫu số B 01/02/03/09`), chia tập `dev`/`test` phân tầng cố định (`seed=42`) và xuất báo cáo Data Quality / EDA.

| Dataset (HuggingFace) | Định dạng gốc | Bronze (`data/raw/`) | Silver (`data/staged/`) | Gold (`data/processed/`) | Eval (`data/eval/`) |
|---|---|---|---|---|---|
| [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench) | JSONL (150 mẫu 10-K/10-Q Mỹ) | 2 file (`0.92 MB`) | 144 docs duy nhất (6 trùng, 0 lỗi) | **160 chunks** (`100%` `company`/`year`, `96.2%` `period`) | **150 mẫu** (`52` số học) chia `dev=45` / `test=105` |
| [VietFinTabGroup/VietFinTab](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) | 10,383 ảnh JPG + XML PubTables-1M + 1,000 JSON (`"ocr"`) | 317 file (`3.56 MB`, bỏ JPG nặng) | 115 bảng duy nhất (85 trùng, 0 lỗi) | **115 bảng Markdown** (`100%` bảng chuẩn, đúng thứ tự đọc nhiều dòng) | Chưa có Q&A |
| [vduydong/ocr_annual_financials](https://huggingface.co/datasets/vduydong/ocr_annual_financials) | 18,200+ file `.txt` có HTML `<table>` (FPT, VCB, SSI; 2022–2023) | 14 file (`2.67 MB`, có `manifest.json`) | 12 báo cáo duy nhất (giảm `18.9%` rác hành chính) | **601 chunks** (`74.0%` bảng Markdown, `100%` `company`/`year`/`period`/`scope`/`currency`) | Chưa có Q&A |

Chi tiết thiết kế DE xem tại [docs/data_pipeline.md](docs/data_pipeline.md).

---

## 5. Tech Stack & Cấu hình phần cứng mục tiêu

| Thành phần | Lựa chọn | Vai trò & Lý do |
|---|---|---|
| Môi trường | `uv` + Python 3.11 | Quản lý gói nhanh, tái lập được (`uv.lock`) |
| LLM chính (Local) | Ollama — `qwen3:4b` | Chạy vừa RTX 2050 (4 GB VRAM), tắt thinking mode (`reasoning_effort="none"`, `think=False`), miễn phí cho vòng lặp multi-step & ablation |
| LLM đối chứng (Cloud) | Gemini API — `gemini-3.5-flash-lite` *(cấu hình qua `GEMINI_MODEL`)* | Endpoint OpenAI-compatible, tốc độ cao, dùng để so sánh SLM 4B vs LLM cloud |
| Embedding | `BAAI/bge-m3` (`FlagEmbedding`) | Song ngữ Anh–Việt, tối đa 8,192 tokens, xuất đồng thời Dense (1024-d) + Sparse/Lexical |
| Vector Store | Qdrant Local Embedded (`storage/qdrant/`) | Hỗ trợ native Hybrid Dense + Sparse RRF + Payload Filtering, không cần Docker |
| Symbolic Calculator | Python AST evaluator ([calculator.py](src/vg_rag/verifier/calculator.py)) | Đánh giá biểu thức toán học an toàn, triệt tiêu lỗi tính nhẩm của LLM |

---

## 6. Kết quả thực nghiệm sơ bộ (`financebench_dev.jsonl`, 10 mẫu đầu)

So sánh giữa **Baseline Single-Step Hybrid RAG** và **VG-RAG (`R1`–`R5`)** trên cùng bộ chỉ mục Qdrant Local (`BAAI/bge-m3`, `top_k=3`, `max_steps=3`):

| Run | LLM | Mode | Samples | Num Acc* | Evid Recall | Pass Rate | Self-Corr | Avg Steps | Avg Lat (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_dev10` | `qwen3:4b` (local) | `baseline` | 10 | N/A | 40.00% | 0.00% | 0.00% | 1.00 | 20.91 |
| `vgrag_dev10` | `qwen3:4b` (local) | `vg_rag` | 10 | N/A | **80.00%** | **80.00%** | **30.00%** | 1.70 | 29.14 |
| `baseline_dev10_gemini` | `gemini-3.5-flash-lite` | `baseline` | 10 | N/A | 40.00% | 0.00% | 0.00% | 1.00 | 6.39 |
| `vgrag_dev10_gemini` | `gemini-3.5-flash-lite` | `vg_rag` | 10 | N/A | **80.00%** | **100.00%** | **30.00%** | 1.40 | 6.74 |

**Nhận xét chính:**
- **Tăng gấp đôi Evidence Recall (`40.00% → 80.00%`)** trên cả hai LLM nhờ bộ lọc metadata `company` / `year` / `scope` tự động từ `QueryRequirements` và cơ chế `re_retrieve` của Verifier.
- **Tự sửa lỗi hiệu quả (`Self-Correction Rate = 30.00%`)**: đưa tỷ lệ vượt qua bộ luật `R1`–`R5` lên **80.00%** với mô hình cục bộ 4B (`qwen3:4b`) và **100.00%** với `gemini-3.5-flash-lite`.
- **Chi phí vòng lặp thấp**: với `gemini-3.5-flash-lite`, độ trễ trung bình chỉ tăng nhẹ từ `6.39s` → `6.74s` (`1.40` bước/câu).

*\*Lưu ý: 10 mẫu đầu của `financebench_dev.jsonl` thuộc nhóm câu hỏi định tính (`domain-relevant`), do đó `Num Acc = N/A`. Toàn bộ kết quả trên đầy đủ tập `dev` (45 mẫu), `test` (105 mẫu, gồm 52 câu số học) và các bài Ablation `R1`–`R5` sẽ được cập nhật liên tục trong [docs/experiment_log.md](docs/experiment_log.md).*

---

## 7. Cấu trúc thư mục

```text
vg-rag-financial/
├── configs/
│   ├── base.yaml                       # Đường dẫn, embedder, retrieval, pipeline defaults
│   ├── llm_ollama.yaml                 # Cấu hình Ollama local (qwen3:4b)
│   ├── llm_gemini.yaml                 # Cấu hình Gemini OpenAI-compatible
│   ├── verifier_rules.yaml             # Bật/tắt R1-R5 & ngưỡng sai số cho ablation
│   └── experiments/                    # baseline.yaml, multistep.yaml, vg_rag.yaml
├── data/
│   ├── raw/                            # Bronze: dữ liệu gốc từ HuggingFace + manifest.json (gitignored)
│   ├── staged/                         # Silver: tài liệu đã làm sạch + quarantine/ (gitignored)
│   ├── processed/                      # Gold: chunks chuẩn hóa JSONL (gitignored)
│   └── eval/                           # Gold: splits dev/test (gitignored) & reports/ EDA
├── storage/qdrant/                     # Chỉ mục Qdrant Local Embedded (gitignored)
├── outputs/                            # runs/ JSONL traces & reports/ Markdown (gitignored)
├── src/vg_rag/
│   ├── config.py & schemas.py          # Config loader & Pydantic contracts
│   ├── llm/                            # OpenAI-compatible client & prompt templates
│   ├── ingestion/                      # crawler.py, cleaner.py, chunker.py, loaders.py, profiler.py
│   ├── indexing/                       # embedder.py (BGE-M3) & qdrant_store.py (Hybrid RRF)
│   ├── retrieval/                      # hybrid_retriever.py (kèm filter relaxation)
│   ├── verifier/                       # calculator.py (AST), rules.py (R1-R5), engine.py
│   ├── pipeline/                       # baseline_rag.py, multistep_rag.py, vg_rag.py
│   └── eval/                           # metrics.py & runner.py
├── scripts/
│   ├── 00_crawl_raw_data.py            # Bronze: crawl từ HuggingFace Hub
│   ├── 01_clean_and_prepare_data.py    # Silver → Gold: làm sạch, dedup, chunk, split, profile
│   ├── 02_build_index.py               # Build Qdrant Local hybrid index
│   ├── 03_run_baseline.py              # Chạy Baseline Single-Step RAG
│   ├── 04_run_vg_rag.py                # Chạy Multi-Step hoặc VG-RAG
│   └── 05_evaluate.py                  # Tổng hợp bảng so sánh từ nhiều file JSONL traces
├── tests/                              # 36 unit tests offline (calculator, DE, Qdrant, R1-R5, pipelines)
└── docs/                               # architecture.md, data_pipeline.md, verifier_rules_spec.md, experiment_log.md
```

---

## 8. Hướng dẫn tái lập (Quickstart — PowerShell)

### Bước 1: Cài đặt môi trường & cấu hình `.env`
```powershell
uv sync
Copy-Item .env.example .env
```
Mở `.env` và điền các biến cần thiết:
```dotenv
# HuggingFace (khuyến nghị để crawl nhanh, tránh rate limit)
HF_TOKEN=hf_your_token_here

# LLM chính (Local Ollama)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:4b

# LLM đối chứng (Gemini API — lấy key tại https://aistudio.google.com/apikey)
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Đặt cpu khi chạy RAG/eval song song với Ollama để nhường trọn 4 GB VRAM cho qwen3:4b
EMBEDDER_DEVICE=cpu
```

### Bước 2: Crawl dữ liệu Bronze từ HuggingFace Hub
```powershell
uv run python scripts/00_crawl_raw_data.py --dataset financebench
uv run python scripts/00_crawl_raw_data.py --dataset vietfintab --max-tables 200
uv run python scripts/00_crawl_raw_data.py --dataset ocr_annual_financials --tickers FPT VCB SSI --years 2022 2023 --max-files 30
```

### Bước 3: Làm sạch, kiểm định, chia `dev`/`test` & xuất báo cáo EDA (Silver → Gold)
```powershell
uv run python scripts/01_clean_and_prepare_data.py --dataset all
```
Báo cáo chất lượng dữ liệu được lưu tại `data/eval/reports/<dataset>_data_profile.md`.

### Bước 4: Build chỉ mục Qdrant Local (`BAAI/bge-m3`)
```powershell
# Nếu dùng GPU (--device cuda), tắt Ollama trước để giải phóng 4 GB VRAM
ollama stop qwen3:4b
uv run python scripts/02_build_index.py --dataset financebench --device cpu --recreate
```

### Bước 5: Chạy thực nghiệm & so sánh kết quả
Chạy với **Ollama local (`qwen3:4b`)**:
```powershell
uv run python scripts/03_run_baseline.py --dataset financebench --eval-file data/eval/financebench_dev.jsonl --limit 10 --run-name baseline_dev10
uv run python scripts/04_run_vg_rag.py --mode multistep --dataset financebench --eval-file data/eval/financebench_dev.jsonl --limit 10 --run-name multistep_dev10
uv run python scripts/04_run_vg_rag.py --mode vg_rag --dataset financebench --eval-file data/eval/financebench_dev.jsonl --limit 10 --run-name vgrag_dev10
```

Chạy đối chứng với **Gemini API** (thêm `--llm-config configs/llm_gemini.yaml`):
```powershell
uv run python scripts/03_run_baseline.py --dataset financebench --eval-file data/eval/financebench_dev.jsonl --limit 10 --llm-config configs/llm_gemini.yaml --run-name baseline_dev10_gemini
uv run python scripts/04_run_vg_rag.py --mode vg_rag --dataset financebench --eval-file data/eval/financebench_dev.jsonl --limit 10 --llm-config configs/llm_gemini.yaml --run-name vgrag_dev10_gemini
```

Tổng hợp bảng so sánh Markdown:
```powershell
uv run python scripts/05_evaluate.py `
  --dataset financebench `
  --eval-file data/eval/financebench_dev.jsonl `
  --runs outputs/runs/baseline_dev10.jsonl outputs/runs/vgrag_dev10.jsonl outputs/runs/baseline_dev10_gemini.jsonl outputs/runs/vgrag_dev10_gemini.jsonl `
  --output outputs/reports/comparison_dev10.md
```

---

## 9. Kiểm thử & Chất lượng mã nguồn

Toàn bộ 36 unit tests đều chạy **offline** (không cần GPU, Ollama hay mạng):

```powershell
uv run ruff check src scripts tests
uv run pytest -v
```

---

## 10. Tài liệu liên quan

- [docs/architecture.md](docs/architecture.md) — Kiến trúc tổng thể & chiến lược quản lý VRAM.
- [docs/data_pipeline.md](docs/data_pipeline.md) — Thiết kế pipeline DE Medallion & chiến lược làm sạch cho 3 dataset.
- [docs/verifier_rules_spec.md](docs/verifier_rules_spec.md) — Đặc tả chi tiết bộ luật kiểm chứng `R1`–`R5` & cấu hình ablation.
- [docs/experiment_log.md](docs/experiment_log.md) — Nhật ký theo dõi các lượt thực nghiệm và bảng so sánh.
- [LICENSE](LICENSE) — Giấy phép mã nguồn MIT.
