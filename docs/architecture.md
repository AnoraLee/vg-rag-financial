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

Notebook và bộ chạy mặc định dùng `vg_rag_t9_n2`. Tác tử có tối đa 9 bước và xét 2 ứng viên mỗi bước. Tách slot dùng 1 hoặc 2 lần gọi, nên tổng tối đa là 19 nếu tách thành công ngay và 20 nếu cần thử lại. Mỗi bước chỉ thực hiện một thao tác. Một câu cần 6 số nguồn và 1 lần tìm kiếm cần ít nhất 7 bước. Preset `vg_rag` giữ cấu hình 6 bước × 3 ứng viên để đối chiếu. Phiên bản này cũng cung cấp preset CLI `vg_rag_adaptive` (`scripts/08_run_agent.py --mode vg_rag_adaptive`, phân bổ số ứng viên theo ngân sách còn lại và tiến độ theo mục 4 của [methodology.md](methodology.md)); cấu hình này chưa có điểm benchmark hay mức cải thiện đã xác minh. Vòng lặp có kiểm chứng bỏ qua đề xuất đã ghi có cùng slot, số, đơn vị, trang và trích dẫn. Đổi trích dẫn vẫn cho phép kiểm tra lại.

FinanceBench và LOFin hiện chạy với khóa thời điểm tắt. Khi cung cấp ngày công bố và mốc hỏi, môi trường chỉ cho thấy các trang đã công bố trước hoặc tại mốc đó.

## Trách nhiệm của từng thư mục

- `ingestion/` đọc nguồn, chuẩn hóa bảng và tạo JSONL. `indexing/` nhúng đoạn và lưu vector dày, thưa cùng metadata trong Qdrant.
- `retrieval/` xếp hạng bằng RRF và nới bộ lọc khi thiếu kết quả. Mỗi retriever giữ tối đa 64 vector truy vấn gần đây để dùng lại khi đổi bộ lọc.
- `llm/` gửi prompt qua API tương thích OpenAI. `verifier/` đối chiếu số, trích dẫn, metadata và tính biểu thức bằng Python.
- `eval/` ghi từng câu vào trace, chạy tiếp theo sample_id và tính điểm. `schemas.py` quy định cấu trúc dữ liệu, `config.py` nạp YAML và biến môi trường.
- `cli.py` lấy preset từ pyproject.toml và gọi script tương ứng. Notebook dùng cùng CLI để chạy mô hình, sau đó đọc trace để lập bảng.

## Dữ liệu trên Colab

Qdrant và trọng số mô hình chạy trên ổ cục bộ. Notebook nén chỉ mục đã đóng, các đoạn và tập câu hỏi thành `corpus.zip`. Khi gắn Drive, phiên sau có thể khôi phục đúng gói corpus đã đóng băng (ví dụ gói lưu trữ baseline `721b1fa97a98`) để so sánh công bằng khi chạy [compare_rag_methods.ipynb](../notebooks/compare_rag_methods.ipynb) với revision mã nguồn có thể chọn. Tính toàn vẹn của gói corpus, manifest và trace được kiểm tra bằng `scripts/17_audit_benchmark.py --archive PATH --manifest PATH [--trace PATH]`. Trace và báo cáo ghi thẳng vào thư mục của lượt chạy. Giới hạn một câu và lượt đầy đủ dùng cùng `sample_id` để tiếp tục phần còn thiếu.

## Quyết định trong một lượt chạy

Trong [loop.py](../src/vg_rag/agent/loop.py), `prepare` kiểm tra từng hành động. `choose` bỏ qua ứng viên không hợp lệ và tính tiến độ giả định cho PROPOSE. SEARCH và OPEN giữ nguyên điểm ở bước chọn vì chưa có nhận định mới. Khi hòa điểm, ứng viên hợp lệ đầu tiên được chọn. Nếu tất cả đều lỗi, bước đó ghi lỗi của ứng viên đầu và vẫn tiêu ngân sách.

`execute` chỉ thực hiện một hành động. Khi dừng, `decide` mở lại trang, kiểm tra các nhận định, giữ nhận định đạt đầu tiên của từng slot nguồn và tính công thức. Có thể đạt Φ = 1 nhưng vẫn phải từ chối nếu công thức không tính được. Với luồng này, `num_steps` đếm lần gọi mô hình, còn `steps` chứa cả bản ghi tách slot và kiểm tra cuối.

Xem [thiết kế thí nghiệm](methodology.md) để phân biệt cơ chế hiện có với chính sách phân bổ ngân sách đề xuất (`vg_rag_adaptive`).
