# Kiến trúc hệ thống

`vg-rag-financial` xây dựng quy trình hỏi đáp nhiều bước trên báo cáo tài chính tiếng Anh và tiếng Việt mà không huấn luyện lại mô hình ngôn ngữ. Toàn bộ phần truy hồi và suy luận được thiết kế để chạy được trên máy cá nhân GPU 4 GB VRAM (RTX 2050, 16 GB RAM) hoặc trên Google Colab T4.

## Sơ đồ luồng theo slot (`src/vg_rag/agent/`)

```mermaid
flowchart LR
    Q["Câu hỏi q, mốc τ"] --> DEC["Phân rã slot S(q)"]
    DEC --> ENV["Môi trường khóa thời điểm D_τ (SEARCH / OPEN)"]
    ENV --> ACT["LLM sinh N ứng viên hành động"]
    ACT --> CHK["Sáu phép kiểm tra ϕ (time, quote, num, ent, per, scope)"]
    CHK --> PHI["Tính tiến độ Φ(s_t) & chọn ứng viên tốt nhất"]
    PHI -- "Φ = 1" --> CALC["Python tính slot dẫn xuất → Trả lời"]
    PHI -- "Còn ngân sách" --> ENV
    PHI -- "Hết T bước / kho rỗng" --> REF["Từ chối (mạnh / yếu) kèm lý do"]
```

Bên cạnh luồng theo slot ở trên, `src/vg_rag/pipeline/` giữ ba luồng mức câu trả lời nguyên khối (`baseline`, `multistep`, `vg_rag` với năm luật `R1`–`R5`) và hai mốc biên (`closed_book`, `oracle`).

## Thành phần kỹ thuật

| Thành phần | Lựa chọn trong kho mã | Ghi chú |
|---|---|---|
| Mô hình chính (cục bộ) | Ollama `qwen3:4b` | Chạy vừa 4 GB VRAM, tắt chuỗi suy luận (`think=False`), chế độ đầu ra JSON |
| Mô hình đối chứng (API) | `gemini-3.5-flash-lite` | Gọi qua cổng tương thích OpenAI, dùng cùng bộ client và cấu trúc dữ liệu |
| Mô hình nhúng | `BAAI/bge-m3` (`FlagEmbedding`) | Hỗ trợ tiếng Anh và tiếng Việt, sinh đồng thời vector dày (1024 chiều) và trọng số từ vựng thưa |
| Kho chỉ mục | Qdrant Local (`storage/qdrant/`) | Chạy nhúng trực tiếp trên đĩa, kết hợp điểm bằng RRF và lọc theo payload |
| Tính toán số học | `verifier/calculator.py` & `agent/slots.py` | Đánh giá biểu thức qua cây cú pháp Python (`ast`), không để LLM tự tính nhẩm |

## Chia VRAM trên máy 4 GB

1. Khi lập chỉ mục (`scripts/02_build_index.py --device cuda`): tắt Ollama trước (`ollama stop qwen3:4b`) để `bge-m3` dùng GPU ở chế độ FP16. Với tập nhỏ như `FinanceBench` (160 đoạn), có thể lập chỉ mục thẳng trên CPU (`--device cpu`).
2. Khi chạy hỏi đáp và đánh giá (`scripts/03`–`08`): đặt `EMBEDDER_DEVICE=cpu` trong `.env` để dành toàn bộ VRAM cho `qwen3:4b`, còn `bge-m3` chỉ mã hóa câu truy vấn ngắn trên CPU.

## Bố cục mô-đun trong `src/vg_rag/`

- `schemas.py`, `config.py`: cấu trúc dữ liệu dùng chung và bộ nạp cấu hình YAML + `.env`.
- `ingestion/`: tải dữ liệu từ HuggingFace (`crawler.py`), làm sạch văn bản và bảng (`cleaner.py`), tách đoạn giữ bảng (`chunker.py`), nạp tập đánh giá (`loaders.py`) và thống kê dữ liệu (`profiler.py`).
- `indexing/`, `retrieval/`: nhúng `bge-m3`, lưu trữ Qdrant Local RRF và truy hồi lai có nới dần bộ lọc metadata.
- `verifier/`: bộ tính biểu thức an toàn (`calculator.py`), sáu phép kiểm tra nhận định mức slot (`claim_checks.py`) và năm luật kiểm tra bản nháp (`rules.py`, `engine.py`).
- `agent/`: môi trường tìm kiếm khóa thời điểm (`environment.py`), phân rã slot (`slots.py`), vòng lặp hành động (`loop.py`) cùng các cấu hình `VG-RAG`, `ReAct`, `Self-Eval Search`, `Retry-on-Reject`, `Single-pass`, `Multi-rollout Voting`.
- `pipeline/`: `baseline_rag.py`, `multistep_rag.py`, `vg_rag.py` và `extra_baselines.py` (`ClosedBookPipeline`, `OracleRetrievalPipeline`).
- `eval/`: độ đo số học & recall (`metrics.py`), độ đo có từ chối `Cov`/`Acc`/`SelAcc` (`selective.py`), trình chạy thực nghiệm (`runner.py`) và trình đọc vết (`trace_view.py`).
