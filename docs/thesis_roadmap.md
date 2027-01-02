# Lộ trình luận văn VG-RAG cho hỏi đáp tài chính

## 1. Bài toán và câu hỏi nghiên cứu

Đầu vào là câu hỏi định lượng và kho báo cáo tài chính. Đầu ra là giá trị số có bằng chứng, hoặc quyết định từ chối kèm lý do. Một đáp án có thể đúng tình cờ dù truy hồi sai tài liệu. Ngược lại, lấy được đoạn chuẩn vẫn có thể đọc nhầm cột, đơn vị hoặc kỳ báo cáo. Vì vậy cần đo riêng chất lượng truy hồi, độ đúng của đáp án và tỷ lệ từ chối.

| Câu hỏi nghiên cứu | Phép so sánh | Dấu hiệu cần đọc |
|---|---|---|
| RQ1. Baseline thường thất bại ở đâu? | Chia các câu đúng và sai theo mức truy hồi bằng chứng chuẩn | Đếm riêng đủ, thiếu và không tìm được đoạn chuẩn |
| RQ2. Kiểm chứng trong quá trình tìm đáp án ảnh hưởng thế nào? | So sánh VG-RAG, ReAct, HiREC, Single-pass slots và baseline trên cùng ID | Số câu sai chuyển thành đúng hoặc từ chối, đồng thời đếm câu đúng bị mất |
| RQ3. Phân bổ ngân sách ảnh hưởng thế nào đến câu cần nhiều số liệu? | So sánh T6/N3, T9/N2 và preset `vg_rag_adaptive` (chưa có điểm đo) ở cùng ngân sách 18 lần gọi sau tách slot | Đo độ chính xác, số lần hết bước và số lần gọi thực tế theo nhóm số slot |
| RQ4. QLoRA có cải thiện kết quả không? | Giữ nguyên phương pháp suy luận và đổi từ mô hình gốc sang mô hình có adapter | Chênh lệch điểm theo cặp trên cùng câu, kèm thay đổi độ phủ và chi phí |

RQ1 đã có [bảng đối chiếu 302 câu](experiment_log.md). Xem [phương pháp luận](methodology.md) để kiểm tra giả thuyết phân bổ ngân sách của RQ3 (`vg_rag_adaptive`). RQ2–RQ4 là câu hỏi thực nghiệm còn mở.

## 2. Từ dữ liệu đến kết quả

```mermaid
flowchart LR
    D["Báo cáo, bảng, văn bản"] --> I["Chuẩn hóa đoạn và metadata"]
    I --> B["BGE-M3: vector dày và thưa"]
    B --> Q[("Qdrant")]
    U["Câu hỏi"] --> P["Chiến lược trả lời"]
    P --> R["Tra cứu bằng chứng"]
    Q --> R
    R --> P
    P --> O["Trả lời hoặc từ chối"]
    O --> T["Trace theo sample_id"]
    T --> E["Chấm điểm và phân tích lỗi"]
    G["Đáp án và ID bằng chứng chuẩn"] --> E
```

Hình mô tả luồng chính. Đối chứng Oracle là trường hợp riêng, được cấp bằng chứng chuẩn. Trong kiến trúc hiện tại, baseline sinh một bản nháp qua nhánh `pipeline/`. VG-RAG, ReAct, HiREC và Single-pass slots dùng nhánh `agent/`. Khi viết phương pháp luận, cần phân biệt VG-RAG theo slot với preset `verify_loop` kiểm chứng bản nháp.

## 3. Bên trong VG-RAG

Ví dụ minh họa: “Doanh thu năm 2024 tăng bao nhiêu phần trăm so với năm 2023?” Câu hỏi cần hai số nguồn cùng doanh nghiệp, cùng phạm vi và đơn vị tương thích. Sau khi kiểm chứng các số nguồn, hệ thống có thể tính 100 × (doanh thu 2024 − doanh thu 2023) / doanh thu 2023 nếu mẫu số khác 0. Đây là ví dụ giải thích thuật toán.

```mermaid
flowchart TD
    A["Câu hỏi"] --> S["Tách slot nguồn và phép tính"]
    S --> K{"Chỉ mục có tài liệu phù hợp cho từng slot nguồn?"}
    K -->|Không| F["Từ chối và lưu lý do"]
    K -->|Có| C["Sinh N hành động ứng viên"]
    C --> V["Tính Φ giả định cho từng ứng viên hợp lệ"]
    V --> X["Chọn một hành động để thực hiện"]
    X --> H["SEARCH, OPEN, PROPOSE, CALC hoặc REFUSE"]
    H --> D{"Trạng thái sau hành động"}
    D -->|"Đủ điều kiện trả lời"| Y["Xuất đáp án và trace"]
    D -->|"Còn slot mở và còn ngân sách"| C
    D -->|"Từ chối hoặc hết ngân sách"| F
```

- **Slot** mô tả số liệu cần tìm, chẳng hạn doanh thu của một công ty trong một năm. **Claim** gắn giá trị đề xuất với trang và trích dẫn. Bộ kiểm chứng kiểm tra thời điểm, trích dẫn, giá trị số, doanh nghiệp, kỳ và phạm vi báo cáo theo điều kiện áp dụng.
- **Φ** là tiến độ trung bình của các slot. Khi một đề xuất chưa đạt, phản hồi chỉ ra kiểm tra nào thất bại. Đề xuất đã ghi với cùng slot, số, đơn vị, trang và trích dẫn được lọc để tránh lặp. Xem `src/vg_rag/agent/loop.py` và `src/vg_rag/verifier/claim_checks.py`.
- **T9/N2** cho phép chín bước, mỗi bước hai ứng viên. **T6/N3** cho phép sáu bước, mỗi bước ba ứng viên. Cả hai dành 18 lần gọi cho hành động. Tách slot dùng 1–2 lần gọi, đưa tổng lên tối đa 19 hoặc 20 tùy số lần thử. Nhiều bước hơn có thể giúp điền thêm slot, nhưng mỗi bước có ít ứng viên hơn. Hiệu quả cần được đo.

## 4. Bằng chứng hiện có và cải tiến cần kiểm tra

| Quan sát thực tế | Giả thuyết cần kiểm tra | Hình hoặc bảng trong luận văn |
|---|---|---|
| Baseline đúng 109/302 câu. Trong 193 câu sai có 85 câu đã lấy đủ đoạn chuẩn, 42 câu lấy thiếu và 66 câu không lấy được đoạn chuẩn | Kiểm chứng từng số liệu có thể giảm lỗi sau truy hồi | Hình 1: cột chồng ba trạng thái truy hồi trong các câu sai, theo dataset |
| Trên LOFin, 30/41 câu sai không lấy được đoạn chuẩn | Tìm tài liệu rồi tìm trang bằng HiREC có thể cải thiện truy hồi | Hình 2: recall và Acc của baseline, HiREC, VG-RAG trên LOFin |
| Một câu cần sáu số nguồn và một lần tìm đã cần ít nhất bảy hành động nếu mỗi số được đề xuất riêng | T9/N2 có thể giảm trường hợp hết bước so với T6/N3 | Bảng ablation: số câu, đúng, từ chối do hết bước, số lần gọi theo nhóm slot |
| Phản hồi lỗi và lọc đề xuất lặp đã có trong mã | Cần tách tác dụng của từng thay đổi trước khi quy kết mức tăng điểm | Chọn một trace trước/sau trên cùng ID; nếu tuyên bố tác dụng riêng, chạy thêm ablation chỉ đổi đúng cơ chế đó |

Khi minh họa bằng trace, ghi ID câu, hành động, trang, trích dẫn, kết quả kiểm tra và quyết định cuối. Một trace giải thích cơ chế; bảng trên toàn bộ tập mới đo được hiệu quả.

## 5. Thứ tự thực nghiệm và tiêu chí hoàn thành

| Bước | Việc thực hiện | Hoàn thành khi |
|---|---|---|
| 1. Khóa dữ liệu | Lưu manifest ID, commit, phiên bản mô hình, cấu hình truy hồi và môi trường. Kiểm toán gói corpus/manifest/trace bằng `scripts/17_audit_benchmark.py`. Với bộ câu hỏi đã xem kết quả, ghi rõ việc sử dụng trong quá trình phát triển | Báo cáo xác định được mỗi con số đến từ tập, gói corpus và lượt chạy nào |
| 2. Xác nhận baseline | Dùng bốn trace hiện có của gói `721b1fa97a98` (đã kiểm toán 302 dòng). Báo cáo 302 câu cho mô tả tổng thể. Tính riêng FinanceBench 52 + FinQA 100 + LOFin 50 cho so sánh chung | Hai mốc là 109/302 (36,1%) và 67/202 (33,2%). TAT-QA thiếu metadata mà verifier theo slot đang yêu cầu |
| 3. Chạy đối chứng | Dùng `notebooks/compare_rag_methods.ipynb` (cho phép chọn revision mã agent, dùng lại đúng corpus đóng băng của `721b1fa97a98` để so sánh công bằng). Chạy thử một câu, sau đó chạy đủ Single-pass slots, ReAct, HiREC và VG-RAG T9/N2 trên ba tập. Ghi GPU, thời gian và units thực dùng | Có 4 × 202 = 808 kết quả câu–phương pháp, ID khớp manifest, các lỗi thực thi được xử lý. Không trộn điểm giữa gói `721b1fa97a98` và bản dựng FinQA mới nếu chưa chạy lại baseline trên cùng corpus |
| 4. Đo đóng góp của thiết kế | Thêm T6/N3 và preset `vg_rag_adaptive` (theo mục 4 của [methodology.md](methodology.md), chưa có điểm đo) để so với T9/N2. Giữ nguyên câu hỏi, corpus, prompt, mô hình, retriever và ngưỡng chấm ngoài biến đang xét. Nếu phân nhóm theo slot, dùng cùng cách gán nhóm cho mọi lượt | Có bảng so sánh theo cặp, số mẫu từng nhóm, trần và số lần gọi thực tế. Với nhóm nhỏ, báo cáo số đếm |
| 5. Fine-tune | Tạo train.jsonl, kiểm tra trùng lặp với tập đánh giá, chạy QLoRA trên toàn bộ dữ liệu huấn luyện. Lưu hash dữ liệu, cấu hình, adapter, train loss. Tích hợp adapter vào backend suy luận với tên model riêng và xác nhận đã nạp đúng | Có trace của mô hình sau fine-tune. Muốn kết luận cho phương pháp nào thì chạy lại chính phương pháp đó trên cùng ID và cùng quy tắc chấm |
| 6. Tổng hợp | Ghép trace bằng sample_id. Báo cáo từng tập rồi mới gộp. Ghi nhận khác biệt GPU, phiên bản và điều kiện lọc; nếu cần so thời gian trực tiếp, chạy trên cùng loại GPU | Mỗi kết luận dẫn đến bảng, hình hoặc trace. Tách kết quả đã đo khỏi giả thuyết còn mở |

Với 500 Colab units, ưu tiên hoàn thành bước 3 trước khi mở rộng ablation và fine-tune. Dùng chi phí thực đo của lượt FinanceBench để lập ngân sách còn lại. Bộ baseline cũ chạy FinanceBench trên L4, ba tập còn lại trên T4.

### Cấu hình notebook fine-tune QLoRA (`notebooks/finetune_qwen3_14b_qlora.ipynb`)

Chạy trong một phiên GPU Colab Pro+ riêng (ưu tiên A100 40 GB), đọc `MyDrive/vg_rag_training/train.jsonl` với mỗi dòng gồm hai chuỗi `prompt` và `completion` (tách biệt hoàn toàn với các tập đánh giá; notebook huấn luyện trên toàn bộ mẫu đầu vào và báo lỗi nếu trùng prompt).

Cấu hình mặc định huấn luyện adapter PEFT trên `Qwen/Qwen3-14B` ở NF4, rank `16`, alpha `32`, dropout `0,05`, learning rate `1e-4`, 1 epoch, batch size `1`, tích lũy gradient `8` bước, độ dài tối đa `1.024` token cho cả prompt lẫn đáp án; chỉ tính loss trên token đáp án và token kết thúc. Google Drive lưu checkpoint mỗi 10 bước optimizer và adapter cuối; đổi `RUN_LABEL` cho mỗi lượt độc lập. Để đánh giá bản đã tinh chỉnh, cần nạp adapter cùng đúng base/revision trong runtime hỗ trợ PEFT hoặc chuyển đổi sang định dạng triển khai tương thích với Ollama (`qwen3:14b`, `num_ctx=6144`, timeout 240 giây). Chi phí mỗi lượt bằng số giờ sử dụng runtime nhân mức units/giờ của phiên đó.

## 6. Từ trace đến bảng và hình bảo vệ

1. **Bảng kết quả chính:** phương pháp, số câu, đúng, sai, từ chối, Acc, độ phủ, SelAcc, evidence recall, giây/câu. Tính Acc = đúng / tổng; độ phủ = đã trả lời / tổng; SelAcc = đúng / đã trả lời. Nếu phương pháp từ chối tất cả thì để SelAcc là không xác định. Số gộp tính từ số đếm, tránh lấy trung bình đơn giản các phần trăm theo tập.
2. **Hình so sánh chính:** cột chồng đúng, sai, từ chối trên cùng 202 câu. Thêm bảng chuyển trạng thái 3 × 3 theo từng ID giữa hai phương pháp để thấy số câu sai được sửa và số câu đúng bị mất.
3. **Hình chi phí:** mỗi phương pháp một điểm, trục ngang là giây/câu hoặc số lần gọi, trục dọc là Acc. Ghi GPU và số mẫu. Chi phí thấp đi kèm nhiều từ chối cần được đọc cùng bảng độ phủ.
4. **Hình trước/sau QLoRA:** hai điểm cho mỗi phương pháp đã chạy đủ hai phiên bản. Giữ nguyên tập câu hỏi. Train loss mô tả quá trình tối ưu adapter; mức cải thiện trả lời phải lấy từ kết quả đánh giá.

## 7. Bố cục bản thảo

| Chương | Trọng tâm | Sản phẩm đưa vào |
|---|---|---|
| 1. Giới thiệu | Bài toán số liệu tài chính, động cơ và câu hỏi nghiên cứu | Một ví dụ minh họa và phạm vi đóng góp |
| 2. Cơ sở và nghiên cứu liên quan | Truy hồi lai, RAG nhiều bước, kiểm chứng bằng chứng, hỏi đáp có từ chối và QLoRA | Bảng đối chiếu công trình sau khi đọc và trích dẫn nguồn gốc; phân biệt phương pháp gốc với triển khai trong dự án |
| 3. Phương pháp đề xuất | Dữ liệu, hai nhánh xử lý, slot, claim, Φ, hành động, dừng và ngân sách | Hai sơ đồ ở trên, một ví dụ từng bước và bảng điều kiện kiểm chứng |
| 4. Thực nghiệm | Tập câu hỏi, đối chứng, chỉ số, môi trường, ablation và QLoRA | Bảng kết quả, hình chi phí, phân tích lỗi và truy vết một câu |
| 5. Kết luận và giới hạn | Trả lời từng RQ theo số liệu; nêu phạm vi khái quát hóa và chi phí | Tóm tắt đánh đổi giữa đúng, sai, từ chối; nói rõ giới hạn metadata, tập cố định và GPU |

Nguồn nội bộ: `docs/architecture.md`, `docs/data_pipeline.md`, `docs/verifier_rules_spec.md`, `docs/methodology.md`, `docs/experiment_log.md`, `scripts/08_run_agent.py`, `scripts/17_audit_benchmark.py`, `pyproject.toml`, ba notebook trong `notebooks/` và bốn trace baseline trong thư mục cùng cấp `../vg_rag_outputs/721b1fa97a98/`.
