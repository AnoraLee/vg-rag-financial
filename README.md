# VG-RAG cho báo cáo tài chính

VG-RAG trả lời câu hỏi số bằng cách tìm đoạn báo cáo chứa từng số liệu, đối chiếu bằng chứng rồi tính kết quả. Ví dụ, để tính tăng trưởng doanh thu, hệ thống cần tìm doanh thu của hai kỳ và kiểm tra doanh nghiệp, kỳ, đơn vị trước khi tính.

## Chạy trên Colab

Để lấy baseline Qwen3-14B cho báo cáo, tải [notebook chạy cả bốn benchmark](notebooks/baseline_all_datasets.ipynb) lên Colab, chọn GPU và chạy tất cả các ô. Google Drive lưu trace của 302 câu và bảng `baseline__qwen3-14b__benchmarks.csv`. Bảng chấm gộp trọn bộ 52 câu số FinanceBench cùng ba bộ còn lại. Nếu một tập lỗi, notebook tiếp tục các tập còn lại và báo tên tập cần chạy tiếp.

Trong cùng notebook chạy cả bốn benchmark, chọn `METHOD = "hirec"` cho lượt HiREC 202 câu (FinanceBench 52, FinQA 100, LOFin 50). TAT-QA thiếu metadata cho kiểm chứng slot. Lượt HiREC ghi CSV riêng.

Mở [notebook thực nghiệm](notebooks/compare_rag_methods.ipynb), chọn GPU và đặt `BRANCH` thành nhánh chứa mã muốn chạy. **Run all** mặc định thử VG-RAG với một câu trong tập 52 câu số FinanceBench. Xem giây/câu và vết trả lời trước khi chọn quy mô thực nghiệm.

Để chạy đủ tập, đặt `FULL_RUN = True`, chạy lại ô tham số rồi ô “Chạy và xem kết quả”. Mặc định notebook so sánh VG-RAG, single-pass có kiểm chứng, ReAct và HiREC trên cùng tập. Có thể đổi `METHODS` để thêm đối chứng, hoặc chọn LOFin với `DATASET = "lofin"`, `SPLIT = "numeric_50"`.

Hai bộ bổ sung dùng cùng notebook. Chọn `DATASET = "finqa"` hoặc `DATASET = "tatqa"`, đặt `SPLIT = "test_100"`. Mỗi tập có 100 câu số cố định. Đưa `"baseline"` vào `METHODS` khi cần so sánh với RAG một lượt. [Cách chọn câu, đơn vị và bằng chứng](docs/data_pipeline.md#finqa-và-tat-qa)

Google Drive lưu chỉ mục cùng dữ liệu đã chuẩn bị và kết quả theo commit, bộ dữ liệu, tập câu hỏi, mô hình và nhãn lượt chạy. Giữ nguyên cấu hình để tiếp tục sau khi ngắt phiên. Đổi `RUN_LABEL` khi cần đo lại độc lập. Kết thúc phiên GPU sau khi lấy kết quả.

### Fine-tune Qwen3-14B

Mở [notebook QLoRA](notebooks/finetune_qwen3_14b_qlora.ipynb) trong một phiên GPU riêng, ưu tiên A100 40 GB. Đặt tệp huấn luyện ở `MyDrive/vg_rag_training/train.jsonl`, mỗi dòng có hai chuỗi `prompt` và `completion`. Chọn dữ liệu huấn luyện riêng với các tập dùng báo cáo. Notebook huấn luyện trên toàn bộ prompt trong tệp đầu vào và báo lỗi nếu prompt trùng.

Mặc định huấn luyện adapter trên `Qwen/Qwen3-14B` ở NF4, rank 16, alpha 32, dropout 0,05 và learning rate 0,0001. Một epoch dùng batch 1, tích lũy gradient 8 bước và tối đa 1.024 token cho cả prompt lẫn đáp án. Chỉ token của đáp án và token kết thúc được tính loss. Drive lưu checkpoint mỗi 10 bước optimizer và adapter cuối. Đổi `RUN_LABEL` để chạy độc lập với cùng dữ liệu và tham số.

Notebook đánh giá dùng mô hình gốc `qwen3:14b` qua Ollama, context 6.144 token và timeout 240 giây mỗi yêu cầu. Notebook huấn luyện xuất adapter định dạng PEFT. Để đánh giá bản đã tinh chỉnh, cần nạp adapter cùng đúng base/revision trong một runtime hỗ trợ PEFT hoặc chuyển đổi sang định dạng triển khai tương thích. Chi phí mỗi lượt bằng số giờ sử dụng runtime nhân mức units/giờ của phiên đó.

## Chạy trên máy cá nhân

Cần Python 3.11 trở lên, uv và máy chủ Ollama cho cấu hình mặc định. Sao chép `.env.example` thành `.env`, cài mô hình và khởi động Ollama với `OLLAMA_CONTEXT_LENGTH=6144`. Đặt `EMBEDDER_DEVICE=cpu` khi hỏi đáp.

```sh
uv sync --frozen
ollama pull qwen3:14b
uv run vg-rag prepare --dataset financebench
uv run vg-rag index --dataset financebench --device cpu
uv run vg-rag check-llm
uv run vg-rag run baseline --split numeric
uv run vg-rag run vg_rag_t9_n2 single_pass_slots react --split numeric
uv run vg-rag compare --split numeric
uv run vg-rag trace vg_rag_t9_n2 --split numeric --only W,R
```

## Đọc dự án

| Mục | Dùng khi |
|---|---|
| [Kiến trúc](docs/architecture.md) | Theo dấu một câu hỏi từ CLI đến đoạn nguồn và câu trả lời |
| [Dữ liệu](docs/data_pipeline.md) | Chuẩn bị FinanceBench, LOFin hoặc hai kho bảng tiếng Việt |
| [Luật kiểm chứng](docs/verifier_rules_spec.md) | Tra điều kiện để một số liệu hoặc bản nháp được chấp nhận |
| [Nhật ký thực nghiệm](docs/experiment_log.md) | Đọc kết quả đã đo, ngân sách gọi mô hình và điều kiện so sánh |
| [Cấu hình](configs/) và [preset](pyproject.toml) | Đổi mô hình, chỉ mục, luật hoặc phương pháp. Xem tên preset bằng `uv run vg-rag run --list` |
| [Scripts](scripts/) và [tests](tests/) | Chạy riêng từng bước hoặc kiểm tra bằng `uv run pytest -q` |

Độ phủ (Cov) cho biết hệ thống trả lời bao nhiêu câu số. Acc tính tỷ lệ đúng trên toàn bộ câu số, SelAcc tính tỷ lệ đúng trong số câu hệ thống đã trả lời. Vết JSONL lưu bằng chứng và hành động của từng câu để đối chiếu với bảng điểm.

Khóa luận Tốt nghiệp ngành Khoa học Máy tính, Trường Đại học Tôn Đức Thắng. Lê Hoài An, Nguyễn Tuấn Khôi. GVHD PGS.TS. Lê Anh Cường. [Giấy phép mã nguồn MIT](LICENSE).
