# Nhật ký thực nghiệm

Theo dõi các lượt chạy chuẩn hóa lưu trong `outputs/runs/` và `outputs/reports/` theo quy ước định danh production:

```text
{dataset}__{split}__{method}__{model}[__{tag}]
```

Ví dụ: `outputs/runs/financebench__numeric__vg_rag__qwen3-14b.jsonl`, `outputs/reports/financebench__numeric__vg_rag__qwen3-14b.json`, `outputs/reports/comparison__financebench__numeric__qwen3-14b.md`.

## 1. Baseline Qwen3-14B trên bốn benchmark (302 câu)

Môi trường: Google Colab `L4`, `Ollama` (`num_ctx=6144`, `disable_thinking=true`), commit `721b1fa97a981638a4168c717f3ac58244ebf521`, chỉ mục `BAAI/bge-m3`.

| Bộ dữ liệu | Tập | Tổng | Đúng | Sai | Từ chối | Acc | Giây/câu |
|---|---|---:|---:|---:|---:|---:|---:|
| FinanceBench | `numeric` | 52 | 25 | 27 | 0 | 48,1% | 16,5 |
| FinQA | `test_100` | 100 | 33 | 67 | 0 | 33,0% | 26,4 |
| TAT-QA | `test_100` | 100 | 42 | 58 | 0 | 42,0% | 32,4 |
| LOFin | `numeric_50` | 50 | 9 | 41 | 0 | 18,0% | 34,9 |
| **Gộp** | — | **302** | **109** | **193** | **0** | **36,1%** | **28,1** |

## Điều kiện so sánh các lượt R1–R5

- *Khác biệt bộ lọc truy hồi đầu:* Trong `eval/runner.py`, luồng `pipeline/vg_rag.py` nhận trường `known_company` của mẫu đánh giá để lọc metadata ngay từ lần truy hồi đầu, trong khi `baseline` và `multistep` truy hồi không lọc. Trong các luồng theo slot mới (`src/vg_rag/agent/`), mọi phương pháp đều tự trích mã doanh nghiệp từ câu hỏi theo cùng một cách, không nhận nhãn ngoài.
- *Điều kiện từ chối:* `pipeline/vg_rag.py` luôn xuất bản nháp cuối cùng kể cả khi hết `max_steps=3` mà chưa đạt đủ `R1`–`R5`. Điều kiện chỉ trả lời khi $\Phi(s_t) = 1$ và phân tách từ chối mạnh/yếu được thực thi đầy đủ trong `src/vg_rag/agent/`.
