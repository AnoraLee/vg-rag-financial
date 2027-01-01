# Kiến trúc hệ thống

## Từ dữ liệu đến câu trả lời

```mermaid
flowchart TD
    D[Hồ sơ, bảng hoặc PDF] --> I[ingestion: chuẩn hóa và tách đoạn]
    I --> B[indexing: nhúng đoạn với BGE-M3]
    B --> Q[(Qdrant Local)]
    E[Câu hỏi và đáp án đánh giá] --> R[eval.runner]
    R --> A[agent: điền từng số liệu]
    R --> P[pipeline: sinh cả bản nháp]
    Q --> H[retrieval: tìm đoạn theo câu hỏi và metadata]
    H --> A
    H --> P
    A --> V[claim_checks: kiểm chứng nhận định]
    V --> A
    P --> F[rules: kiểm chứng bản nháp khi bật]
    F --> P
    A --> T[trace JSONL và báo cáo]
    P --> T
```

## Hai cách trả lời

| Preset | Đường chạy | Kết quả |
|---|---|---|
| `vg_rag` | `scripts/08_run_agent.py` → `agent/` | Tách câu hỏi thành các số liệu cần tìm (slot). Chọn hành động theo tiến độ kiểm chứng, tính giá trị dẫn xuất hoặc ghi lý do từ chối. |
| `single_pass_slots`, `react`, `hirec` và các đối chứng theo slot | Cùng script, cùng môi trường tìm kiếm | Thay chiến lược tìm bằng chứng. Single-pass đọc một lượt, ReAct chọn hành động tuần tự, HiREC chọn tài liệu rồi chọn trang. |
| `baseline`, `multistep`, `single_pass_verified`, `verify_loop` | `scripts/03` hoặc `04` → `pipeline/` | Sinh bản nháp đầy đủ. Hai preset cuối kiểm tra R1–R5. Khi hết bước, verify_loop có thể xuất bản nháp còn vi phạm. |
| `closed_book`, `oracle` | `scripts/06_run_extra_baselines.py` | Đo khả năng trả lời khi chỉ có câu hỏi hoặc khi được cấp sẵn bằng chứng vàng. |

FinanceBench và LOFin hiện chạy với khóa thời điểm tắt. Khi cung cấp ngày công bố và mốc hỏi, môi trường chỉ cho thấy các trang đã công bố trước hoặc tại mốc đó.

## Trách nhiệm của từng thư mục

- `ingestion/` đọc nguồn, chuẩn hóa bảng và tạo JSONL. `indexing/` nhúng đoạn và lưu vector dày, thưa cùng metadata trong Qdrant.
- `retrieval/` xếp hạng bằng RRF và nới bộ lọc khi thiếu kết quả. Mỗi retriever giữ tối đa 64 vector truy vấn gần đây để dùng lại khi đổi bộ lọc.
- `llm/` gửi prompt qua API tương thích OpenAI. `verifier/` đối chiếu số, trích dẫn, metadata và tính biểu thức bằng Python.
- `eval/` ghi từng câu vào trace, chạy tiếp theo sample_id và tính điểm. `schemas.py` quy định cấu trúc dữ liệu, `config.py` nạp YAML và biến môi trường.
- `cli.py` lấy preset từ pyproject.toml và gọi script tương ứng. Notebook dùng cùng CLI để chạy mô hình, sau đó đọc trace để lập bảng.

## Dữ liệu trên Colab

Qdrant và trọng số mô hình chạy trên ổ cục bộ. Notebook nén chỉ mục đã đóng, các đoạn và tập câu hỏi thành corpus.zip. Khi gắn Drive, phiên sau cùng commit và dataset có thể khôi phục gói này. Trace và báo cáo ghi thẳng vào thư mục của lượt chạy. Giới hạn một câu và lượt đầy đủ dùng cùng sample_id để tiếp tục phần còn thiếu.
