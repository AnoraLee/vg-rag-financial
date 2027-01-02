# VG-RAG — Hỏi đáp định lượng trên báo cáo tài chính

VG-RAG (*Verifier-Guided Retrieval-Augmented Generation*) là dự án nghiên cứu cách dùng bằng chứng trong báo cáo tài chính để trả lời câu hỏi cần tính toán. Câu hỏi nghiên cứu là liệu việc kiểm tra từng số liệu ngay trong quá trình truy hồi có giúp tăng tỷ lệ trả lời đúng khi giới hạn số lần gọi mô hình hay không.

Ví dụ, để tính tăng trưởng doanh thu, hệ thống cần xác định doanh thu của hai kỳ, kiểm tra doanh nghiệp, phạm vi báo cáo, đơn vị và trích dẫn, rồi tính `100 × (doanh thu kỳ mới − doanh thu kỳ cũ) / doanh thu kỳ cũ`. Nếu thiếu bằng chứng hoặc mẫu số bằng 0, tác tử có thể từ chối trả lời.

- **Chạy lần đầu trên máy cá nhân** — [Mục 1](#1-chạy-baseline-trên-financebench) hướng dẫn từ cài đặt đến kiểm tra kết quả của 52 câu FinanceBench.
- **Tái lập thí nghiệm trên Colab** — [Mục 2](#2-tái-lập-trên-google-colab-pro) hướng dẫn tạo hoặc dùng lại dữ liệu và chỉ mục trên Google Drive.
- **Chuẩn bị dữ liệu** — [Mục 3](#3-nguồn-dữ-liệu-và-quy-trình-làm-sạch) liệt kê nguồn, tiêu chí chọn mẫu và cách xử lý từng bộ dữ liệu.
- **Kiểm tra kết quả** — [Mục 5](#5-đọc-và-kiểm-tra-kết-quả) mô tả tệp đầu ra, cách đọc từng câu và tiêu chí chấm điểm.
- **Tìm mã nguồn** — [Mục 7](#7-cấu-trúc-dự-án) giải thích chức năng của từng thư mục.

## 1. Chạy baseline trên FinanceBench

Baseline truy hồi một lần bằng [BGE-M3](https://huggingface.co/BAAI/bge-m3) và Qdrant, kết hợp tìm kiếm theo ngữ nghĩa và từ khóa. Mô hình Qwen3-14B nhận ba đoạn xếp hạng cao nhất để sinh câu trả lời. Cấu hình này không áp dụng bước kiểm chứng cuối của VG-RAG.

### Cài đặt môi trường

Cần có Git, Python từ 3.11, [uv](https://docs.astral.sh/uv/) và [Ollama](https://ollama.com/). Lần chạy đầu cần kết nối mạng để tải thư viện, dữ liệu và mô hình. Các lệnh dưới đây chạy từ thư mục gốc của dự án sau khi sao chép kho mã.

```bash
git clone https://github.com/AnoraLee/vg-rag-financial.git
cd vg-rag-financial
uv sync --frozen
uv run vg-rag run --list
```

Khởi động Ollama với độ dài ngữ cảnh 6.144 token. Nếu Ollama đã chạy nền, hãy đặt biến môi trường cho tiến trình đó rồi khởi động lại. Chỉ chạy một máy chủ trên cổng `11434`.

**Bash trên Linux hoặc macOS**

```bash
OLLAMA_CONTEXT_LENGTH=6144 ollama serve
```

**PowerShell trên Windows**

```powershell
$env:OLLAMA_CONTEXT_LENGTH = "6144"
ollama serve
```

Mở cửa sổ dòng lệnh thứ hai tại thư mục dự án, tải mô hình và kiểm tra phản hồi.

```bash
ollama pull qwen3:14b
uv run python scripts/09_check_llm.py --strict
```

[configs/llm_ollama.yaml](configs/llm_ollama.yaml) đặt địa chỉ mặc định là `http://localhost:11434/v1`, nhiệt độ `0.0`, giới hạn đầu ra 1.024 token và thời gian chờ 240 giây mỗi yêu cầu. [configs/base.yaml](configs/base.yaml) đặt bộ mã hóa BGE-M3 trên CPU để dành bộ nhớ GPU cho mô hình sinh.

Có thể tạo `.env` theo [.env.example](.env.example) nếu cần thay đổi cấu hình. Để trống hoặc bỏ dòng `HF_TOKEN` khi tải dữ liệu công khai mà không đăng nhập. Không đưa khóa truy cập vào Git.

### Chuẩn bị dữ liệu và tạo chỉ mục

```bash
uv run vg-rag prepare --dataset financebench
uv run python scripts/12_make_fixed_set.py check --manifest data/eval/fixed_sets/financebench_numeric.json --file data/eval/financebench_numeric.jsonl
uv run vg-rag index --dataset financebench --device cpu
```

Lệnh `prepare` tải và xử lý dữ liệu. Lệnh `check` đối chiếu ID câu hỏi với danh sách cố định trong kho mã. Chỉ tiếp tục khi đủ **52 ID duy nhất**. Lệnh `index` mã hóa các đoạn văn bản và ghi chỉ mục vào `storage/qdrant/`. Có thể dùng `--device cuda` khi môi trường PyTorch hỗ trợ CUDA.

**Lưu ý khi chạy lại** — `index` mặc định tạo lại bộ sưu tập Qdrant của tập dữ liệu đã chọn. Dùng `--append` để giữ các điểm cũ khi bổ sung dữ liệu. Khi thay đổi quy tắc làm sạch, hãy dựng lại chỉ mục để loại các đoạn không còn trong dữ liệu mới.

### Chạy toàn bộ 52 câu FinanceBench

```bash
uv run vg-rag run baseline --dataset financebench --split numeric
```

Mỗi câu hoàn thành được ghi vào tệp JSONL để có thể tiếp tục nếu phiên chạy bị gián đoạn. Nếu `final_answer` bắt đầu bằng `ERROR (`, xem các bước trong `steps` và kiểm tra lại kết nối Ollama.

Khi chạy xong, kiểm tra tệp kết quả có đủ câu và xem các câu sai.

```bash
uv run python scripts/12_make_fixed_set.py check --manifest data/eval/fixed_sets/financebench_numeric.json --file outputs/runs/financebench__numeric__baseline__qwen3-14b.jsonl
uv run vg-rag trace baseline --dataset financebench --split numeric --only W
```

## 2. Tái lập trên Google Colab Pro+

Chọn môi trường GPU và cho phép notebook gắn Google Drive. Dữ liệu cần giữ qua các phiên nằm trong `MyDrive/vg_rag_outputs/`. Lượt baseline tham chiếu dùng GPU L4 cho FinanceBench và T4 cho ba bộ còn lại.

| Thứ tự | Notebook | Cách chạy và kết quả cần kiểm tra |
|---|---|---|
| 1 | [Baseline trên bốn bộ dữ liệu](notebooks/baseline_all_datasets.ipynb) | Chọn **Run all**. Notebook dùng phiên bản `721b1fa97a98` và lưu `corpus.zip` theo từng bộ, kết quả từng câu và bảng `baseline__qwen3-14b__benchmarks.csv`. Nếu đã có đủ các tệp này trên Drive, có thể chuyển sang bước 2. |
| 2 | [So sánh các phương pháp](notebooks/compare_rag_methods.ipynb) | Đặt `GIT_REF` thành mã commit đầy đủ chứa các phương pháp cần chạy. Chọn **Run all** để chạy đủ 202 câu cho từng phương pháp. Notebook dùng lại kết quả baseline trên cùng ID. |
| Tùy chọn | [Tinh chỉnh Qwen3-14B bằng QLoRA](notebooks/finetune_qwen3_14b_qlora.ipynb) | Dùng phiên GPU riêng. Chuẩn bị `MyDrive/vg_rag_training/train.jsonl`, mỗi dòng có hai chuỗi `prompt` và `completion`. Tách dữ liệu huấn luyện khỏi tập đánh giá. Notebook xuất bộ trọng số bổ sung PEFT. Hai notebook trên dùng mô hình gốc qua Ollama. |

Notebook so sánh đọc dữ liệu từ `MyDrive/vg_rag_outputs/721b1fa97a98/<dataset>/corpus.zip`. Kết quả đầy đủ nằm trong `MyDrive/vg_rag_outputs/<12 ký tự đầu của commit>/comparison_202/qwen3_14b/`, gồm `by_dataset.csv` và `comparison_202.csv`.

`GIT_REF = "HEAD"` lấy phiên bản mới nhất trên kho Git từ xa. Các thay đổi chỉ có trên máy cá nhân sẽ không xuất hiện trong Colab. Để tái lập, ghi lại mã commit mà notebook in ra. Nếu mất kết nối, chạy lại với cùng phiên bản và cấu hình. Tránh mở hai phiên cùng ghi vào một thư mục.

### Đọc kết quả từ Google Drive trên máy cá nhân

Colab và máy cá nhân dùng chung thư mục **`vg_rag_outputs`**. Giữ nguyên các thư mục con theo mã commit. Thư mục `outputs/` trong kho mã chỉ dành cho các lượt chạy cục bộ.

1. Cài [Google Drive cho máy tính](https://www.google.com/drive/download/) và đăng nhập bằng tài khoản đã gắn vào Colab. Mở thư mục `My Drive/vg_rag_outputs` trong trình quản lý tệp để kiểm tra quyền truy cập. Không cần tải từng tệp kết quả bằng trình duyệt.
2. Tại thư mục gốc của dự án, chạy lệnh dưới đây. Kiểm tra đường dẫn nguồn được in ra để tránh dùng nhầm bản cũ.

```bash
uv run python scripts/18_results.py
```

Trên Windows, công cụ tự tìm thư mục Drive đã gắn. Nếu đường dẫn khác, đặt biến môi trường `VG_RAG_OUTPUTS` trỏ đến chính thư mục `vg_rag_outputs`. Ví dụ trong PowerShell, thay `G:` bằng ổ Drive thực tế.

```powershell
$env:VG_RAG_OUTPUTS = 'G:\My Drive\vg_rag_outputs'
uv run python scripts/18_results.py
```

Khi chưa gắn Drive, công cụ có thể đọc bản lưu có sẵn tại `../vg_rag_outputs/`. Bản lưu này không tự cập nhật từ Colab. Xem [hướng dẫn quản lý kết quả](docs/results_workflow.md) để kiểm tra một lượt so sánh và xuất bảng cho luận văn.

## 3. Nguồn dữ liệu và quy trình làm sạch

Tập câu hỏi đánh giá và kho văn bản dùng để truy hồi là hai thành phần riêng. [data/eval/fixed_sets/](data/eval/fixed_sets/) lưu danh sách ID giúp xác định chính xác câu hỏi của từng thí nghiệm. Dữ liệu gốc, chỉ mục và kết quả chạy được tạo trên máy hoặc trên Drive.

| Nguồn | Tập đánh giá | Cách tạo dữ liệu cho dự án |
|---|---|---|
| [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) | `numeric` · 52 câu | Đọc phần bằng chứng trong `financebench_merged.jsonl`, chuẩn hóa văn bản, loại tài liệu trùng và liên kết lại câu hỏi với các đoạn bằng chứng. Kho truy hồi này chỉ gồm các trích đoạn được cung cấp. |
| [FinQA](https://github.com/czyssrs/FinQA/blob/main/dataset/test.json) | `test_100` · 100 câu | Đối chiếu đáp án với kết quả chương trình theo độ chính xác đã công bố, chọn tối đa một câu mỗi trang và loại báo cáo trùng với LOFin. Ghép tiêu đề bảng vào từng hàng. Bỏ câu chỉ có dấu câu, giữ nguyên chỉ số câu gốc. |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA/blob/master/dataset_raw/tatqa_dataset_test_gold.json) | `test_100` · 100 câu | Chọn câu hỏi số học có đáp án số và tham chiếu hợp lệ. Mỗi ngữ cảnh đóng góp tối đa một câu. Tách bảng và các đoạn văn, giữ mã ngữ cảnh và thang đo đáp án. |
| [LOFin](https://huggingface.co/datasets/HYdsl/Open-domain_Financial_QA) | `numeric_50` · 50 câu | Chọn theo [danh sách cố định](data/eval/fixed_sets/lofin_numeric_50.json), loại câu có nguồn gốc FinanceBench. Trích các báo cáo cần dùng từ [gói PDF](https://drive.google.com/file/d/1jCLEmpz7xE9pob81GOXhI21oYwnP5cfR/view) và tạo một đoạn cho mỗi trang. |

Dự án cũng hỗ trợ xử lý bảng từ [VietFinTab](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) và tài liệu [OCR Annual Financials](https://huggingface.co/datasets/vduydong/ocr_annual_financials). Hai nguồn tiếng Việt này chưa có tập hỏi đáp đi kèm trong kho mã và không đóng góp vào kết quả 302 câu.

### Theo dõi quá trình làm sạch FinanceBench

| Thư mục | Nội dung và cách kiểm tra |
|---|---|
| `data/raw/financebench/` | Dữ liệu tải từ nguồn. Giữ bản gốc để chạy lại bước làm sạch. |
| `data/staged/` | Văn bản đã chuẩn hóa và loại trùng. Tài liệu thiếu ID, dưới 30 ký tự sau khi bỏ khoảng trắng hoặc có trên 15% ký tự lỗi được tách vào `quarantine/`. |
| `data/processed/` | Mỗi dòng của `financebench_chunks.jsonl` chứa mã đoạn, nội dung và siêu dữ liệu dùng để lập chỉ mục. |
| `data/eval/` | `financebench_eval.jsonl` chứa toàn bộ câu hỏi. `financebench_numeric.jsonl` chỉ chứa câu có đáp án số. |
| `data/eval/reports/` | Báo cáo JSON và Markdown cho biết số bản ghi đầu vào, tài liệu bị loại, tài liệu trùng và số đoạn sau khi tách. |

[Báo cáo FinanceBench](data/eval/reports/financebench_data_profile.md) ghi nhận 150 bản ghi, 6 tài liệu trùng, 144 tài liệu duy nhất và 160 đoạn sau khi tách. Việc loại trùng tài liệu vẫn giữ lại 150 câu hỏi. Để xử lý lại dữ liệu đã tải, dùng `uv run vg-rag prepare --dataset financebench --skip-crawl`.

### Chạy baseline trên các bộ còn lại

FinQA và TAT-QA dùng [script chuẩn bị riêng](scripts/16_prepare_benchmark.py) để kiểm tra SHA-256 của tệp nguồn và tạo trực tiếp các đoạn cùng tập câu hỏi. Tham số `--skip-crawl` cho phép dùng tệp nguồn đã lưu trong `data/raw/`.

```bash
uv run vg-rag prepare --dataset finqa
uv run vg-rag index --dataset finqa --device cpu
uv run vg-rag run baseline --dataset finqa --split test_100

uv run vg-rag prepare --dataset tatqa
uv run vg-rag index --dataset tatqa --device cpu
uv run vg-rag run baseline --dataset tatqa --split test_100
```

LOFin cần Bash, PyMuPDF và gdown. [Script chuẩn bị LOFin](scripts/lofin_prepare.sh) đọc gói PDF khoảng 22,5 GB theo luồng và chỉ lưu các PDF cần thiết. Nếu đã có gói này, đặt biến `ARCHIVE` thành đường dẫn đến tệp trước khi chạy.

```bash
uv run --with pymupdf --with gdown bash scripts/lofin_prepare.sh
```

Kiểm tra `data/processed/lofin_corpus_report.json` trước khi lập chỉ mục. Nếu `documents_missing` hoặc `documents_unreadable` có phần tử, cần bổ sung hoặc trích xuất lại tài liệu tương ứng.

```bash
uv run vg-rag index --dataset lofin --device cpu
uv run vg-rag run baseline --dataset lofin --split numeric_50
```

**Khác biệt giữa các phiên bản FinQA.** Bản lưu `721b1fa97a98` có 3.211 đoạn. Bộ lọc hiện tại loại 405 đoạn có phần thân chỉ gồm dấu chấm, còn 2.806 đoạn và giữ nguyên 100 ID câu hỏi. Khi đánh giá trên bản mới, chạy lại cả baseline và phương pháp đề xuất trên cùng chỉ mục. Không dùng trực tiếp điểm baseline cũ để đo mức cải thiện của bản mới.

## 4. So sánh các phương pháp

Các phương pháp theo *slot* tách câu hỏi thành những đại lượng cần tìm và phép tính cần thực hiện. Với mỗi đại lượng lấy từ báo cáo, tác tử đề xuất giá trị kèm đơn vị, trích dẫn và vị trí nguồn. Bộ kiểm chứng đối chiếu đề xuất với bằng chứng trước khi quyết định trả lời.

| Tên cấu hình | Vai trò trong thí nghiệm |
|---|---|
| `baseline` | Truy hồi một lần rồi sinh đáp án trực tiếp. |
| `single_pass_slots` | Truy hồi một lần, sinh các đại lượng và kiểm chứng cuối. |
| `react` | Chọn một hành động mỗi bước, tối đa 18 bước sau khi tách câu hỏi. |
| `hirec` | Chọn tài liệu trước khi tìm trang và đọc số liệu. |
| `vg_rag_t9_n2` | Sinh hai hành động ứng viên mỗi bước, tối đa chín bước. |
| `vg_rag_adaptive` | Sinh từ một đến ba ứng viên theo số đại lượng còn thiếu, tiến độ kiểm chứng và ngân sách còn lại. |

Hai cấu hình VG-RAG trong bảng có cùng ngân sách 18 lần gọi sinh ứng viên sau bước tách câu hỏi. Bước tách câu hỏi có thể cần hai lần gọi nếu lần đầu không thành công. Khi so sánh chi phí, cần tính cả các lần thử lại.

Ví dụ dưới đây chạy các phương pháp trên cùng 52 câu FinanceBench. Nhãn `exp01` tách kết quả thí nghiệm khỏi lượt baseline ở mục 1.

```bash
uv run vg-rag run baseline single_pass_slots react hirec vg_rag_t9_n2 vg_rag_adaptive --dataset financebench --split numeric --tag exp01
uv run vg-rag compare --dataset financebench --split numeric --tag exp01 --output outputs/reports/financebench_exp01.md
```

Để so sánh trên 202 câu, dùng thêm FinQA và LOFin theo đúng tên tập ở mục 3. TAT-QA thiếu thông tin doanh nghiệp và phạm vi báo cáo cần cho bộ kiểm chứng nên chỉ dùng để đánh giá baseline.

## 5. Đọc và kiểm tra kết quả

Mỗi lần chạy có định danh `<dataset>__<split>__<method>__<model>[__<tag>]`. Ví dụ, lượt baseline ở mục 1 tạo các tệp sau.

```text
outputs/
├── runs/
│   └── financebench__numeric__baseline__qwen3-14b.jsonl
└── reports/
    ├── financebench__numeric__baseline__qwen3-14b.json
    └── financebench__numeric__baseline__qwen3-14b.md
```

Tệp JSONL lưu một dòng cho mỗi câu hỏi. Tệp JSON lưu số liệu tổng hợp để xử lý tiếp. Tệp Markdown trình bày báo cáo để đọc và đối chiếu.

| Trường trong JSONL | Ý nghĩa |
|---|---|
| `sample_id`, `question` | Ghép kết quả với câu hỏi và đáp án chuẩn trong `data/eval/`. |
| `final_answer`, `final_numeric`, `final_unit` | Câu trả lời, giá trị số và đơn vị mô hình trả về. |
| `retrieved_chunk_ids`, `cited_chunk_ids` | Các đoạn đã truy hồi và các đoạn được trích dẫn. |
| `verified`, `steps` | Kết quả kiểm chứng và diễn biến từng bước. Một câu qua kiểm chứng vẫn có thể sai so với đáp án chuẩn. |
| `latency_seconds` | Thời gian xử lý câu hỏi, tính bằng giây. |

Chương trình tiếp tục theo `sample_id` khi tìm thấy tệp kết quả cùng tên. Khi thay đổi dữ liệu, mô hình, lời nhắc hoặc thuật toán, dùng `--tag` mới để tránh dùng lại câu trả lời cũ.

Để xem một trường hợp cụ thể, lấy `sample_id` trong JSONL rồi dùng lệnh `trace`.

```bash
uv run vg-rag trace baseline --dataset financebench --split numeric --question financebench_id_00283
```

Nếu đã tải bản lưu Colab về máy, [công cụ kiểm tra dữ liệu](scripts/17_audit_benchmark.py) có thể đọc trực tiếp tệp ZIP và đối chiếu với danh sách ID. Ví dụ dưới đây giả định thư mục `vg_rag_outputs/` nằm cùng cấp với thư mục dự án.

```bash
uv run python scripts/17_audit_benchmark.py --archive ../vg_rag_outputs/721b1fa97a98/finqa/corpus.zip --manifest data/eval/fixed_sets/finqa_test_100.json --trace ../vg_rag_outputs/721b1fa97a98/finqa/test_100/qwen3_14b/baseline_suite/runs/finqa__test_100__baseline__qwen3-14b.jsonl
```

Đọc `errors` và `warnings` trong kết quả JSON. Công cụ kiểm tra ID, câu hỏi rỗng, đáp án số không hợp lệ, đoạn trùng nội dung và tham chiếu bằng chứng bị thiếu. Kết quả `ok: true` xác nhận các kiểm tra cấu trúc đã đạt. Độ chính xác của nhãn và ý nghĩa của từng trích dẫn vẫn cần được đối chiếu với báo cáo nguồn.

### Chỉ số đánh giá

| Chỉ số | Cách tính |
|---|---|
| Độ chính xác (Acc) | Số câu đúng chia cho tổng số câu có đáp án số, kể cả câu bị từ chối. |
| Độ bao phủ (Cov) | Số câu được trả lời chia cho tổng số câu có đáp án số. |
| Độ chính xác có điều kiện (SelAcc) | Số câu đúng chia cho số câu được trả lời. Không xác định nếu hệ thống từ chối toàn bộ. |
| Độ thu hồi bằng chứng | Với mỗi câu có bằng chứng chuẩn, lấy số ID chuẩn đã truy hồi chia cho tổng số ID chuẩn, rồi tính trung bình trên các câu. |

[Bộ chấm số](src/vg_rag/eval/metrics.py) dùng `math.isclose` với sai số tương đối 2% và sai số tuyệt đối 0,05. [Quy tắc chấm](src/vg_rag/eval/selective.py) tính mọi đầu ra của baseline là một lần trả lời, kể cả khi văn bản nói rằng thiếu thông tin. Với phương pháp có kiểm chứng cuối, câu không vượt qua kiểm chứng được tính là từ chối.

## 6. Kết quả tham chiếu

Bảng dưới đây được chấm lại từ các tệp kết quả của Qwen3-14B tại phiên bản [`721b1fa97a98`](https://github.com/AnoraLee/vg-rag-financial/commit/721b1fa97a981638a4168c717f3ac58244ebf521). Đây là kết quả của baseline một lượt truy hồi.

| Bộ dữ liệu | Số câu | Đúng | Sai | Từ chối | Acc |
|---|---:|---:|---:|---:|---:|
| FinanceBench | 52 | 25 | 27 | 0 | 48,1% |
| FinQA | 100 | 33 | 67 | 0 | 33,0% |
| TAT-QA | 100 | 42 | 58 | 0 | 42,0% |
| LOFin | 50 | 9 | 41 | 0 | 18,0% |
| **Tổng** | **302** | **109** | **193** | **0** | **36,1%** |

Trên ba bộ dùng để so sánh với tác tử theo slot, baseline trả lời đúng **67/202 câu (33,2%)**. FinanceBench được tính một lần trên đủ 52 câu. Một số câu từng được dùng trong quá trình phát triển nên kết quả gộp mang tính mô tả.

Trong 193 câu sai, 85 câu đã truy hồi đủ các đoạn bằng chứng chuẩn. Riêng LOFin, 30 trong 41 câu sai không truy hồi được đoạn chuẩn nào. [Nhật ký thực nghiệm](docs/experiment_log.md) phân tích hai nhóm lỗi này. Hiện chưa có kết quả đầy đủ trên 202 câu để kết luận `vg_rag_adaptive` cải thiện độ chính xác.

## 7. Cấu trúc dự án

```text
vg-rag-financial/
├── configs/                 Cấu hình mô hình, truy hồi, thí nghiệm và quy tắc
├── data/                    Dữ liệu gốc, dữ liệu đã xử lý và tập đánh giá
├── docs/                    Phương pháp, kiến trúc và nhật ký thực nghiệm
├── notebooks/               Quy trình chạy trên Colab
├── scripts/                 Các chương trình chuẩn bị dữ liệu, chạy và chấm điểm
├── src/vg_rag/
│   ├── ingestion/           Đọc, làm sạch và chia đoạn tài liệu
│   ├── indexing/            Mã hóa văn bản và ghi chỉ mục Qdrant
│   ├── retrieval/           Truy hồi kết hợp và lọc theo siêu dữ liệu
│   ├── llm/                 Giao tiếp với mô hình và mẫu lời nhắc
│   ├── pipeline/            Baseline và các luồng kiểm chứng bản nháp
│   ├── agent/               Tách câu hỏi, tìm bằng chứng và chọn hành động
│   ├── verifier/            Kiểm tra số liệu, trích dẫn và phép tính
│   ├── eval/                Chấm điểm, so sánh và đọc kết quả từng câu
│   └── cli.py               Điểm vào của lệnh vg-rag
├── storage/qdrant/          Chỉ mục cục bộ
├── outputs/                 Kết quả từng câu và báo cáo tổng hợp
├── thesis/                  Luận văn XeLaTeX, các chương, hình và bảng kết quả
├── tests/                   Kiểm thử tự động
├── pyproject.toml           Phụ thuộc, lệnh CLI và cấu hình các phương pháp
└── uv.lock                  Phiên bản thư viện dùng để tái lập môi trường
```

Để kiểm tra mã nguồn và chạy kiểm thử, dùng các lệnh sau.

```bash
uv run ruff check .
uv run pytest -q -rs
```

Một số kiểm thử LOFin cần tệp câu hỏi gốc hoặc thư viện đọc PDF. Có thể chạy `uv run --with pypdf pytest -q -rs` để bổ sung thư viện trong môi trường tạm. Tùy chọn `-rs` hiển thị lý do bỏ qua từng kiểm thử.

## 8. Viết luận văn bằng XeLaTeX

Tệp gốc là [thesis/main.tex](thesis/main.tex). Mỗi chương nằm trong một tệp riêng. Để cập nhật bảng baseline từ các kết quả đã kiểm tra, chạy từ thư mục gốc của dự án.

```bash
uv run python scripts/18_results.py --tex thesis/tables/results.tex
```

Sau đó biên dịch bằng XeLaTeX theo [hướng dẫn luận văn](thesis/README.md). Để đưa cả kết quả so sánh vào bảng, thêm `--comparison` kèm 12 ký tự đầu của commit đã chạy trên Colab.

## Tài liệu và thông tin dự án

- [Kiến trúc hệ thống](docs/architecture.md) và [quy trình xử lý dữ liệu](docs/data_pipeline.md)
- [Phương pháp nghiên cứu](docs/methodology.md) và [đặc tả bộ kiểm chứng](docs/verifier_rules_spec.md)
- [Nhật ký thực nghiệm](docs/experiment_log.md) và [lộ trình khóa luận](docs/thesis_roadmap.md)

Khóa luận tốt nghiệp ngành Khoa học máy tính, Trường Đại học Tôn Đức Thắng.

Sinh viên thực hiện — Lê Hoài An, Nguyễn Tuấn Khôi.

Giảng viên hướng dẫn — PGS.TS. Lê Anh Cường.

Mã nguồn được phát hành theo [giấy phép MIT](LICENSE). Khi sử dụng lại dữ liệu và mô hình, hãy tham khảo điều kiện sử dụng của từng nguồn liên kết ở trên.
