# Nhật ký thực nghiệm

Theo dõi các lượt chạy chuẩn hóa lưu trong `outputs/runs/` và `outputs/reports/` theo quy ước định danh production:

```text
{dataset}__{split}__{method}__{model}[__{tag}]
```

Ví dụ: `outputs/runs/financebench__numeric__vg_rag__qwen3-14b.jsonl`, `outputs/reports/financebench__numeric__vg_rag__qwen3-14b.json`, `outputs/reports/comparison__financebench__numeric__qwen3-14b.md`.

> Ghi chú dọn dẹp: các thư mục tạm (`pytest-*`, `tmp*`, `offline-check-*`), lượt smoke-test 10 câu định tính cũ (`baseline_dev10`, `vgrag_dev10` trên `qwen3:4b`) và bản lưu `test105_gemini` bị lỗi HTTP 429 đã được xóa khỏi `outputs/`. Bộ lưu trữ lịch sử hợp lệ duy nhất còn lại nằm trong `outputs/archive/hosted-api/` dưới tên chuẩn (`financebench__dev__*__gemini-3.5-flash-lite`).

## 1. Các lượt chạy luồng `R1`–`R5` trên FinanceBench

Chỉ mục: 160 đoạn bằng chứng `FinanceBench` (`BAAI/bge-m3`, `top_k=3`, `max_steps=3`, chưa khóa thời điểm công bố).

| Ngày | Tên lượt chạy | Tập | Mô hình | Chế độ | Luật bật | Num Acc | Evid Recall | Pass Rate | Self-Corr | Số bước TB | Giây/câu | Ghi chú |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-30 | `baseline_dev10` | `dev` (10 câu đầu) | `qwen3:4b` | `baseline` | Không | – | 40,00% | – | – | 1,00 | 20,91 | 10 câu định tính |
| 2026-12-30 | `vgrag_dev10` | `dev` (10 câu đầu) | `qwen3:4b` | `vg_rag` | R1–R5 | – | 80,00% | 80,00% | 30,00% | 1,70 | 29,14 | 10 câu định tính |

## 2. Các lượt chạy theo slot cùng ngân sách (`scripts/08_run_agent.py`)

Môi trường: Google Colab `Tesla T4 (15360 MiB)`, `Ollama 0.40.26` (`num_ctx=6144`, `disable_thinking=true`), commit `5c8213a`, chỉ mục 160 đoạn bằng chứng `FinanceBench` (`BAAI/bge-m3`, `top_k=3`, chưa khóa thời điểm), tập `financebench_dev.jsonl` (`--numeric-only`: 15 câu số), ngân sách tối đa $B = 19$ lần gọi LLM/câu, 0 câu lỗi/rỗng.

| Ngày | Tên lượt chạy | Tập | Mô hình | Phương pháp | Cov | Acc | SelAcc | Evid Recall | Gọi LLM/câu | Giây/câu | Ghi chú |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-31 | `dev_closed_book` | `dev` (15 số) | `qwen3:4b` | `closed_book` | 100,0% | 0,0% | 0,0% | 0,00% | 1,00 | 2,42 | Trả lời 15/15, đúng 0/15 |
| 2026-12-31 | `dev_single_pass_slots_unchecked` | `dev` (15 số) | `qwen3:4b` | `single_pass_unchecked` | 46,7% | 40,0% | 85,7% | 83,33% | 2,13 | 7,70 | Trả lời 7/15, đúng 6/15 (sai `id_04700`); từ chối: `not_understood=2, weak=6` |
| 2026-12-31 | `dev_single_pass_slots` | `dev` (15 số) | `qwen3:4b` | `single_pass_checked` | 13,3% | 13,3% | 100,0% | 83,33% | 2,13 | 10,24 | Trả lời 2/15, đúng 2/15; từ chối: `not_understood=2, weak=11` |
| 2026-12-31 | `dev_retry_on_reject` | `dev` (15 số) | `qwen3:4b` | `retry_on_reject` | 26,7% | 20,0% | 75,0% | 83,33% | 12,13 | 27,88 | Trả lời 4/15, đúng 3/15 (sai công thức `id_09724`); từ chối: `not_understood=2, weak=9` |
| 2026-12-31 | `dev_self_eval` | `dev` (15 số) | `qwen3:4b` | `self_eval` | 20,0% | 20,0% | 100,0% | 83,33% | 14,53 | 26,35 | Trả lời 3/15, đúng 3/15; từ chối: `not_understood=2, weak=10` |
| 2026-12-31 | `dev_hirec` | `dev` (15 số) | `qwen3:4b` | `hirec` | 20,0% | 20,0% | 100,0% | 86,67% | 3,40 | 13,13 | Trả lời 3/15, đúng 3/15; `Evid Recall` cao nhất nhóm 4B; từ chối: `not_understood=2, weak=10` |
| 2026-12-31 | `dev_voting` | `dev` (15 số) | `qwen3:4b` | `voting` ($3 \times 6$) | 33,3% | 33,3% | 100,0% | 73,33% | 16,87 | 39,44 | Trả lời 5/15, đúng 5/15; từ chối: `not_understood=2, weak=6, agent=2` |
| 2026-12-31 | `dev_react` | `dev` (15 số) | `qwen3:4b` | `react` ($18 \times 1$) | 40,0% | 40,0% | 100,0% | 73,33% | 16,87 | 42,13 | Trả lời 6/15, đúng 6/15; từ chối: `not_understood=2, weak=7` |
| 2026-12-31 | `dev_vg_rag` | `dev` (15 số) | `qwen3:4b` | `verifier_guided` ($6 \times 3$) | 33,3% | 33,3% | 100,0% | 83,33% | 15,67 | 28,43 | Cấu hình chính $T=6, N=3$; trả lời 5/15, đúng 5/15; từ chối: `not_understood=2, weak=8` |
| 2026-12-31 | `dev_vg_rag_t9_n2` | `dev` (15 số) | `qwen3:4b` | `verifier_guided` ($9 \times 2$) | 26,7% | 26,7% | 100,0% | 83,33% | 15,27 | 28,57 | Khảo sát ngân sách $T=9, N=2$; trả lời 4/15, đúng 4/15; từ chối: `not_understood=2, weak=9` |
| 2026-12-31 | `dev_vg_rag_t18_n1` | `dev` (15 số) | `qwen3:4b` | `verifier_guided` ($18 \times 1$) | 6,7% | 6,7% | 100,0% | 80,00% | 16,67 | 42,54 | Khảo sát $T=18, N=1$ (`w/o candidate selection`); trả lời 1/15, đúng 1/15 |
| 2026-12-31 | `dev_react_qwen3_14b` | `dev` (15 số) | `qwen3:14b` | `react` ($18 \times 1$) | 66,7% | 66,7% | 100,0% | 93,33% | 15,53 | 130,20 | Tham chiếu LLM lớn mở; trả lời 10/15, đúng 10/15 (`8/8 L1`, `2/2 L2`); từ chối: `not_understood=1, weak=3, agent=1` |
| 2026-12-31 | `dev_oracle` | `dev` (15 số) | `qwen3:4b` | `oracle` (R1–R5) | 40,0% | 26,7% | 66,7% | 100,00% | 1,00 | 7,22 | 6/15 đạt R1–R5 (4 câu khớp đơn vị; `Num Acc` thô 40,0%); lỗi bước 1: `R3=1, R4=7, R5=4` |

## Điều kiện so sánh các lượt R1–R5

- *Khác biệt bộ lọc truy hồi đầu:* Trong `eval/runner.py`, luồng `pipeline/vg_rag.py` nhận trường `known_company` của mẫu đánh giá để lọc metadata ngay từ lần truy hồi đầu, trong khi `baseline` và `multistep` truy hồi không lọc. Trong các luồng theo slot mới (`src/vg_rag/agent/`), mọi phương pháp đều tự trích mã doanh nghiệp từ câu hỏi theo cùng một cách, không nhận nhãn ngoài.
- *Điều kiện từ chối:* `pipeline/vg_rag.py` luôn xuất bản nháp cuối cùng kể cả khi hết `max_steps=3` mà chưa đạt đủ `R1`–`R5`. Điều kiện chỉ trả lời khi $\Phi(s_t) = 1$ và phân tách từ chối mạnh/yếu được thực thi đầy đủ trong `src/vg_rag/agent/`.
