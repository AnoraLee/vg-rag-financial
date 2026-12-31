# Nhật ký thực nghiệm

Theo dõi các lượt chạy chuẩn hóa lưu trong `outputs/runs/` và `outputs/reports/`.

## 1. Các lượt chạy luồng `R1`–`R5` trên FinanceBench

Chỉ mục: 160 đoạn bằng chứng `FinanceBench` (`BAAI/bge-m3`, `top_k=3`, `max_steps=3`, chưa khóa thời điểm công bố).

| Ngày | Tên lượt chạy | Tập | Mô hình | Chế độ | Luật bật | Num Acc | Evid Recall | Pass Rate | Self-Corr | Số bước TB | Giây/câu | Ghi chú |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-30 | `baseline_dev10` | `dev` (10 câu đầu) | `qwen3:4b` | `baseline` | Không | – | 40,00% | – | – | 1,00 | 20,91 | 10 câu định tính |
| 2026-12-30 | `vgrag_dev10` | `dev` (10 câu đầu) | `qwen3:4b` | `vg_rag` | R1–R5 | – | 80,00% | 80,00% | 30,00% | 1,70 | 29,14 | 10 câu định tính |
| 2026-12-30 | `baseline_dev45_gemini` | `dev` (45 câu, 15 số) | `gemini-3.5-flash-lite` | `baseline` | Không | 86,67% | 74,44% | – | – | 1,00 | 5,40 | Không lọc metadata |
| 2026-12-30 | `multistep_dev45_gemini` | `dev` (45 câu, 15 số) | `gemini-3.5-flash-lite` | `multistep` | Không | 66,67% | 85,56% | – | – | 2,29 | 9,57 | Tách tối đa 3 truy vấn con |
| 2026-12-30 | `vgrag_dev45_gemini` | `dev` (45 câu, 15 số) | `gemini-3.5-flash-lite` | `vg_rag` | R1–R5 | 100,00% | 93,33% | 88,89% | 11,11% | 1,22 | 5,99 | Lỗi bước 1: R2=1, R3=3, R4=4, R5=5 |
| 2026-12-30 | `baseline_test105_gemini` | `test` (105 câu, 37 số) | `gemini-3.5-flash-lite` | `baseline` | Không | 45,95% | 65,00% | – | – | 1,00 | 21,03 | Dính HTTP 429 (47/105 câu rỗng, 14/37 câu số) |
| 2026-12-30 | `multistep_test105_gemini` | `test` (105 câu, 37 số) | `gemini-3.5-flash-lite` | `multistep` | Không | 64,86% | 73,10% | – | – | 1,88 | 28,18 | Dính HTTP 429 (26/105 câu rỗng, 1/37 câu số) |
| 2026-12-30 | `vgrag_test105_gemini` | `test` (105 câu, 37 số) | `gemini-3.5-flash-lite` | `vg_rag` | R1–R5 | 83,78% | 91,19% | 81,90% | 11,43% | 1,33 | 6,10 | 0 câu rỗng; lỗi bước 1: R1=2, R2=3, R3=1, R4=12, R5=19 |

## 2. Các lượt chạy theo slot cùng ngân sách (`scripts/08_run_agent.py`)

Cập nhật tiếp vào bảng dưới sau khi chạy `bash scripts/run_dev_all.sh` hoặc `notebooks/baselines.ipynb` với `configs/llm_ollama.yaml` và tổng hợp bằng `scripts/07_selective_table.py`:

| Ngày | Tên lượt chạy | Tập | Mô hình | Phương pháp | Cov | Acc | SelAcc | Gọi LLM/câu | Giây/câu | Ghi chú |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
