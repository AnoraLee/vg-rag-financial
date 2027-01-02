# Nhật ký thực nghiệm

Theo dõi các lượt chạy chuẩn hóa lưu trong `outputs/runs/` và `outputs/reports/` theo quy ước định danh production:

```text
{dataset}__{split}__{method}__{model}[__{tag}]
```

Ví dụ: `outputs/runs/financebench__numeric__vg_rag__qwen3-14b.jsonl`, `outputs/reports/financebench__numeric__vg_rag__qwen3-14b.json`, `outputs/reports/comparison__financebench__numeric__qwen3-14b.md`.

## 1. Baseline Qwen3-14B trên bốn benchmark (302 câu)

Môi trường: Google Colab (FinanceBench dùng NVIDIA L4, FinQA, TAT-QA và LOFin dùng Tesla T4 theo từng `environment.txt`), `Ollama` (`num_ctx=6144`, `disable_thinking=true`), commit `721b1fa97a981638a4168c717f3ac58244ebf521`, chỉ mục `BAAI/bge-m3`.

| Bộ dữ liệu | Tập | Tổng | Đúng | Sai | Từ chối | Acc | Giây/câu |
|---|---|---:|---:|---:|---:|---:|---:|
| FinanceBench | `numeric` | 52 | 25 | 27 | 0 | 48,1% | 16,5 |
| FinQA | `test_100` | 100 | 33 | 67 | 0 | 33,0% | 26,4 |
| TAT-QA | `test_100` | 100 | 42 | 58 | 0 | 42,0% | 32,4 |
| LOFin | `numeric_50` | 50 | 9 | 41 | 0 | 18,0% | 34,9 |
| **Gộp** | — | **302** | **109** | **193** | **0** | **36,1%** | **28,1** |

## 2. Kiểm tra lại từ trace

Nguồn cục bộ là `../vg_rag_outputs/721b1fa97a98/`. Thư mục `outputs/` trong kho dùng cho lượt chạy tại máy. Đã ghép từng trace với tập câu hỏi trong `<dataset>/corpus.zip` bằng `sample_id`, kiểm tra đủ ID duy nhất theo bốn manifest và chấm lại bằng `eval.selective.outcome`. Không có dòng `ERROR (`. Bảng kiểm tra cục bộ nằm ở `outputs/baseline_audit_721b1fa97a98/per_question.csv` và không được Git theo dõi. File CSV tổng tách FinanceBench thành dev 9/15 và test 16/37. Hai phần này đã được cộng một lần.

| Bộ dữ liệu | Recall trung bình | Đúng, đủ | Đúng, thiếu | Đúng, không có | Sai, đủ | Sai, thiếu | Sai, không có |
|---|---:|---:|---:|---:|---:|---:|---:|
| FinanceBench | 80,29% | 22 | 2 | 1 | 16 | 6 | 5 |
| FinQA | 74,05% | 29 | 3 | 1 | 31 | 27 | 9 |
| TAT-QA | 67,33% | 30 | 12 | 0 | 27 | 9 | 22 |
| LOFin | 36,00% | 7 | 0 | 2 | 11 | 0 | 30 |
| **Tổng** | **66,60%** | **88** | **17** | **4** | **85** | **42** | **66** |

Đủ nghĩa là truy hồi được toàn bộ ID chuẩn, thiếu nghĩa là có giao nhưng chưa đủ, không có nghĩa là giao rỗng. Recall trung bình tính trên từng câu. Một đoạn khác có thể chứa cùng thông tin. Bốn câu đúng với giao rỗng cần đọc thủ công trước khi đánh giá tính có căn cứ.

Ví dụ `financebench_id_00283` hỏi chi phí Pfizer **còn phải trả** cho việc tách Upjohn. Baseline truy hồi đủ, trả 700 triệu USD, trong khi đáp án chuẩn là 77,78 triệu USD. Bản nháp ghi nhận khoảng 90% đã phát sinh nhưng không có công thức. Cần kiểm tra vai trò của số liệu trong phép tính, kể cả khi trích dẫn đúng.

Trên ba tập đủ metadata, baseline đạt **67/202** (33,2%), sai 135, từ chối 0. Các trace dev cũ tại `../ketqua/runs/` thuộc đợt thăm dò riêng, không đưa vào bảng 202 câu. Không dùng chênh lệch thời gian giữa L4 và T4 để quy kết tốc độ cho thuật toán.

### Kiểm tra dữ liệu đầu vào

Lệnh dưới đây đọc trực tiếp gói FinQA. Có thể bỏ tham số `--trace` khi chỉ cần kiểm tra corpus.

```bash
uv run python scripts/17_audit_benchmark.py \
  --archive ../vg_rag_outputs/721b1fa97a98/finqa/corpus.zip \
  --manifest data/eval/fixed_sets/finqa_test_100.json \
  --trace ../vg_rag_outputs/721b1fa97a98/finqa/test_100/qwen3_14b/baseline_suite/runs/finqa__test_100__baseline__qwen3-14b.jsonl
```

Cả 302 câu đều có nội dung và khớp câu hỏi trong trace sau khi bỏ khoảng trắng hai đầu. Không có ID đoạn trùng hay tham chiếu đến đoạn bị thiếu trong bằng chứng chuẩn và kết quả truy hồi. Số điểm trong từng chỉ mục Qdrant khớp số dòng corpus tương ứng.

| Bộ dữ liệu | Đoạn trong chỉ mục | Câu sai thiếu giá trị số | Trong đó truy hồi đủ |
|---|---:|---:|---:|
| FinanceBench | 160 | 4 | 0 |
| FinQA | 3.211 | 16 | 4 |
| TAT-QA | 588 | 12 | 4 |
| LOFin | 7.082 | 16 | 2 |
| Tổng | 11.041 | 48 | 10 |

Trong 85 câu sai dù truy hồi đủ, 75 câu có giá trị số trong `final_numeric`. Đây là nhóm cần kiểm tra cách đọc cột, đơn vị, dấu và công thức. Mười câu còn lại có `final_numeric: null`. Baseline tính các câu này là sai dù văn bản có thể nói rằng thiếu thông tin.

Ở FinQA, 415 đoạn lặp nội dung sau khi bỏ khoảng trắng hai đầu. Có 405 đoạn chỉ chứa dấu chấm dưới tiêu đề. Không đoạn dấu chấm nào nằm trong bằng chứng chuẩn hoặc trường `retrieved_chunk_ids` của baseline. Khi dựng lại từ nguồn bằng bộ lọc mới, FinQA còn 2.806 đoạn. Thứ tự 100 ID câu hỏi và mọi tham chiếu bằng chứng vẫn nguyên vẹn.

### Thử nghiệm T9/N2 trên tập dev

Trong `../ketqua/runs/dev_vg_rag_t9_n2.jsonl`, tác tử trả lời đúng 4 câu và từ chối 11 câu. Sáu câu bị từ chối có lỗi `failed quote` ở bước cuối. Trên cả 15 câu, tác tử lặp lại truy vấn đã thực hiện 34 lần (`already made`).

Ví dụ, ở câu hỏi về tài sản ngắn hạn của Nike, tác tử trích “Total current assets $16,525”. Trang nguồn ghi “Total current assets” rồi xuống dòng ghi “16,525”. Dấu đô la được thêm vào làm trích dẫn trượt chế độ khớp chính xác. Thay đổi số ứng viên mỗi bước không trực tiếp sửa lỗi này.

Trace dev chưa xác định được phiên bản mô hình nên được giữ riêng với bảng Qwen3-14B. Để so sánh `vg_rag_adaptive` với T9/N2 trên 202 câu, dùng cùng gói `721b1fa97a98` cho tất cả phương pháp. Nếu đổi sang FinQA đã lọc, cần chạy lại cả baseline trên cùng chỉ mục.

## 3. Điều kiện so sánh các lượt R1–R5

- *Khác biệt bộ lọc truy hồi đầu:* Trong `eval/runner.py`, luồng `pipeline/vg_rag.py` nhận trường `known_company` của mẫu đánh giá để lọc metadata ngay từ lần truy hồi đầu, trong khi `baseline` và `multistep` truy hồi không lọc. Trong các luồng theo slot mới (`src/vg_rag/agent/`), mọi phương pháp đều tự trích mã doanh nghiệp từ câu hỏi theo cùng một cách, không nhận nhãn ngoài.
- *Điều kiện từ chối:* `pipeline/vg_rag.py` luôn xuất bản nháp cuối cùng kể cả khi hết `max_steps=3` mà chưa đạt đủ `R1`–`R5`. Điều kiện chỉ trả lời khi $\Phi(s_t) = 1$ và phân tách từ chối mạnh/yếu được thực thi đầy đủ trong `src/vg_rag/agent/`.
