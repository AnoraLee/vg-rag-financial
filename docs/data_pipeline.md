# Quy trình xử lý dữ liệu

Kho mã tách riêng bước tải dữ liệu gốc, bước làm sạch/kiểm tra chất lượng và bước tách đoạn lập chỉ mục để có thể chạy lại từng phần mà không phải tải lại từ mạng.

```mermaid
flowchart LR
    HF["HuggingFace Hub"] -- "00_crawl_raw_data.py" --> RAW["data/raw/<dataset>/ + manifest.json"]
    RAW -- "01_clean_and_prepare_data.py" --> STG["data/staged/<dataset>_docs.jsonl"]
    RAW -- "Không đạt kiểm tra" --> QUA["data/staged/quarantine/"]
    STG -- "Tách đoạn giữ bảng + khử trùng" --> PROC["data/processed/<dataset>_chunks.jsonl"]
    STG -- "Chia tập cố định (seed=42)" --> EVAL["data/eval/*_{eval,dev,test}.jsonl"]
    PROC --> REP["data/eval/reports/*_data_profile.md"]
```

## Xác thực HuggingFace

Tạo token chỉ đọc tại https://huggingface.co/settings/tokens và khai báo trong `.env` (file này đã nằm trong `.gitignore`):

```dotenv
HF_TOKEN=hf_...
```

Không có token vẫn tải được các bộ công khai, nhưng dễ gặp giới hạn tần suất hơn khi tải nhiều file lẻ.

## Đặc điểm ba bộ dữ liệu và cách làm sạch

| Bộ dữ liệu | Định dạng trên HuggingFace | Cách tải (`data/raw/`) | Xử lý làm sạch (`data/staged/` → `data/processed/`) |
|---|---|---|---|
| `PatronusAI/financebench` | `financebench_merged.jsonl` (150 mẫu hỏi đáp 10-K/10-Q Mỹ) | Tải trọn bộ (`0.92 MB`) | Nối từ bị tách do trích PDF (`Balance Shee t`), ghép dòng ký hiệu tiền tệ bị đứt (`$\n5,363`), bỏ mục lục và số trang rời |
| `VietFinTabGroup/VietFinTab` | 10.383 ảnh `.jpg` + `.xml` (PubTables-1M) + 1.000 file `.json` OCR (~3.82 GB) | Chỉ tải `metadata.jsonl`, `.json` và `.xml` tương ứng; bỏ qua ảnh `.jpg` trừ khi truyền `--include-images` | Dựng lại bảng Markdown theo lưới dòng/cột trong XML PubTables-1M (có phương án gom dòng theo tọa độ dọc khi thiếu XML) |
| `vduydong/ocr_annual_financials` | Hơn 18.200 file `.txt` chứa thẻ HTML `<table>` theo mã chứng khoán và năm | Tải chọn lọc theo `--tickers`, `--years` và `--max-files` | Chuyển bảng HTML (`colspan`, `<th>`, `<td>`) sang bảng Markdown, chuẩn hóa Unicode NFC và lọc trang hành chính/kiểm toán đầu báo cáo |

## Kiểm soát chất lượng và truy nguyên

- Truy nguyên bản gốc: `data/raw/<dataset>/manifest.json` lưu mã commit (`revision`) trên HuggingFace, thời điểm tải, tham số lọc, kích thước và mã băm SHA-256 của từng file.
- Cách ly bản ghi lỗi: tài liệu thiếu `doc_id`, quá ngắn sau khi bỏ khoảng trắng, hoặc có tỷ lệ ký tự lỗi cao được tách sang `data/staged/quarantine/<dataset>_rejected.jsonl`.
- Khử trùng lặp: tính SHA-256 trên văn bản đã chuẩn hóa theo khóa `(dataset, company, year, content_sha256)`.
- Chia tập cố định: các mẫu đánh giá được chia phân tầng theo `question_type` (hoặc `company`) thành `dev` (30%) và `test` (70%) với `seed=42`.

## Tập câu hỏi dùng để báo cáo

- **FinanceBench numeric** ghép 15 câu số dev và 37 câu số test bằng `scripts/12_make_fixed_set.py merge`. Danh sách ID chuẩn nằm ở `data/eval/fixed_sets/financebench_numeric.json`. Dùng dev riêng khi điều chỉnh prompt để giữ test cho đánh giá cuối.
- **LOFin numeric_50** dùng `scripts/lofin_prepare.sh` để chọn câu theo manifest đã lưu, lấy các PDF liên quan và tạo một đoạn cho mỗi trang. Các câu có nguồn FinanceBench được loại khi chọn tập. Chỉ mục dùng collection trong `configs/base_lofin.yaml`. Notebook kiểm tra danh sách PDF thiếu hoặc không đọc được trước khi lập chỉ mục.
- **VietFinTab và OCR Annual Financials** cung cấp bảng và văn bản tiếng Việt để thử nhập liệu và truy hồi. Hai nguồn này chưa có tập hỏi đáp đi kèm trong kho mã.

Khi có `manifest.json`, bước làm sạch chỉ đọc các tệp đã chọn ở lượt tải đó. Thư mục cũ thiếu manifest vẫn dùng được với các tệp có sẵn. Lệnh index và run tự chọn collection theo dataset. Nếu từng lập chỉ mục tiếng Việt vào collection dùng chung, hãy lập lại chỉ mục cho dataset tương ứng trước khi chạy.

## FinQA và TAT-QA

Hai tập `test_100` dùng 100 câu từ phần test công khai của mỗi nguồn. Script sắp ID bằng SHA-256, chọn tối đa một câu cho mỗi trang FinQA hoặc ngữ cảnh TAT-QA và lưu danh sách ID ở `data/eval/fixed_sets/`. Mỗi bộ có collection Qdrant riêng. Chỉ bảng và văn bản nguồn được lập chỉ mục.

- **FinQA** chọn đáp án số có thể đọc trực tiếp và khớp với kết quả chương trình trong sai số làm tròn. Câu hỏi có thêm mã công ty và năm báo cáo. Script loại các báo cáo nằm trong bộ LOFin 50 vì 48 câu LOFin có nguồn gốc FinQA. Bằng chứng được ánh xạ tới dòng bảng hoặc câu văn. [FinQA, Chen và cộng sự](https://github.com/czyssrs/FinQA)
- **TAT-QA** chọn câu số học có đáp án số và vị trí bằng chứng. Câu hỏi và đoạn nguồn dùng chung mã ngữ cảnh vì đề gốc tham chiếu một bảng cụ thể. Nếu nhãn có thang đo, câu hỏi yêu cầu trả lời theo thang đó. Bằng chứng được chấm ở mức bảng hoặc đoạn văn. Nguồn dữ liệu của Zhu và cộng sự dùng [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [TAT-QA](https://github.com/NExTplusplus/TAT-QA)

Chạy tại máy cá nhân cho FinQA, hoặc thay `finqa` bằng `tatqa` cho TAT-QA.

Với FinQA, tác tử mở lại trích dẫn theo ID của từng dòng bảng hoặc câu văn và giữ số trang gốc. Với TAT-QA, baseline một lượt chấm được trên cả 100 câu. Các phương pháp slot có kiểm chứng cần thông tin công ty và phạm vi báo cáo có nguồn đối chiếu. Corpus hiện thiếu hai trường này, nên trình chạy dừng trước khi gọi mô hình. Khi báo cáo, ghi các cấu hình đó là **N/A**.

```bash
uv run vg-rag prepare --dataset finqa
uv run vg-rag index --dataset finqa
uv run vg-rag run baseline --dataset finqa --split test_100
```

Báo cáo riêng từng tập theo đúng, sai, từ chối và giây/câu. Hai tập dùng chỉ số đúng số của dự án. Phép đo TAT-QA cho sẵn thang trả lời và mã ngữ cảnh, còn FinQA giới hạn kho tìm kiếm ở các trang được chọn. Khi so trước và sau fine-tune, giữ nguyên danh sách ID, chỉ mục, prompt và quy tắc chấm. Dành các tập này cho đánh giá cuối.
