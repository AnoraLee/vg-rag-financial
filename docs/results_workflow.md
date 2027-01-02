# Từ kết quả Colab đến bảng thực nghiệm

Colab ghi trực tiếp từng câu vào `MyDrive/vg_rag_outputs/` theo mã commit, đồng thời ô cuối của mỗi notebook tự đóng gói kết quả hoàn tất của lượt chạy hiện tại thành một tệp ZIP trong `/content` và kích hoạt tải về trình duyệt một lần. Trên máy cá nhân, [scripts/18_results.py](../scripts/18_results.py) đọc thư mục đã đồng bộ qua Google Drive cho máy tính hoặc bản lưu cục bộ đã giải nén. Chương trình dùng các tệp JSONL và câu hỏi trong `corpus.zip` để chấm lại. Các tệp CSV là báo cáo để đọc nhanh.

## Thiết lập một lần

### Cách 1: Tải ZIP tự động qua trình duyệt khi ngồi máy

1. Mở cài đặt trình duyệt (Chrome hoặc Edge → **Downloads** / **Tệp đã tải xuống**), đặt thư mục tải mặc định về thư mục lưu kết quả cùng cấp với kho mã, ví dụ `D:\university_subject\graduation_thesis\vg_rag_outputs`.
2. **Tắt tùy chọn hỏi vị trí lưu mỗi lần tải** (*Ask where to save each file before downloading* / *Hỏi vị trí lưu từng tệp trước khi tải xuống*). Nếu trình duyệt hỏi quyền tải tự động từ `colab.research.google.com` ở lần đầu, chọn cho phép để lượt **Run all** lưu thẳng tệp ZIP mà không dừng chờ xác nhận.
3. Sau khi notebook tải xong `vg_rag_baseline_302__<model>__<commit12>.zip` hoặc `vg_rag_comparison_202__<model>__<commit12>.zip`, **bắt buộc giải nén tệp ZIP này ngay vào `vg_rag_outputs`** trước khi chạy trình đọc cục bộ. `scripts/18_results.py` chỉ đọc cây thư mục `<12 ký tự commit>/...` đã giải nén (giữ nguyên bốn tệp `corpus.zip` bên trong thư mục baseline), không đọc trực tiếp gói ZIP tổng vừa tải về. Đường dẫn bên trong gói đã bắt đầu từ `<12 ký tự commit>/`, nên giải nén thẳng vào `vg_rag_outputs` sẽ tạo đúng cấu trúc:

```powershell
$outputDir = 'D:\university_subject\graduation_thesis\vg_rag_outputs'
$archiveName = Read-Host 'Tên tệp ZIP vừa tải'
Expand-Archive -LiteralPath (Join-Path $outputDir $archiveName) -DestinationPath $outputDir -Force
```

### Cách 2: Đồng bộ Google Drive (dùng cho chạy ngầm, khóa máy hoặc máy ngủ)

Để nhận ZIP qua trình duyệt, giữ máy thức và tab Colab kết nối đến khi tải xong. Nếu muốn cho máy ngủ, dùng **Google Drive cho máy tính**. Trong thời gian runtime Colab còn chạy, notebook ghi kết quả vào `MyDrive/vg_rag_outputs/<12 ký tự commit>/`. Máy cá nhân có thể đồng bộ các tệp đã ghi khi kết nối trở lại.

1. Đăng nhập [Google Drive cho máy tính](https://www.google.com/drive/download/) bằng tài khoản đã gắn trong Colab. Mở thư mục `vg_rag_outputs` trong Drive của tôi. Khi dùng chế độ truyền trực tuyến, Drive có thể tải nội dung cần đọc theo yêu cầu.
2. Mở terminal tại thư mục chứa `pyproject.toml` và chạy `uv run python scripts/18_results.py`. Kiểm tra dòng `Source` để biết chính xác bản dữ liệu đang dùng.
3. Nếu vị trí tự nhận diện chưa đúng, truyền đường dẫn trực tiếp. Ví dụ trên PowerShell với ổ Drive là `G:`.

```powershell
uv run python scripts/18_results.py --root 'G:\My Drive\vg_rag_outputs'
```

Để lưu vị trí cho những phiên PowerShell và Codex sau (trỏ tới ổ Drive hoặc thư mục cục bộ như `D:\university_subject\graduation_thesis\vg_rag_outputs`), dùng đường dẫn thực tế trên máy. Lệnh dưới đây chỉ cần chạy một lần. Khởi động lại ứng dụng sau khi đặt biến.

```powershell
[Environment]::SetEnvironmentVariable('VG_RAG_OUTPUTS', 'G:\My Drive\vg_rag_outputs', 'User')
```

Thứ tự tìm kiếm là `--root`, biến môi trường hệ điều hành `VG_RAG_OUTPUTS`, các ổ Drive trên Windows rồi đến `../vg_rag_outputs` (ví dụ `D:\university_subject\graduation_thesis\vg_rag_outputs`). Chọn thư mục **chứa các thư mục commit**. Nếu chỉ có bản lưu cùng cấp với dự án, các lần chạy mới trên Colab sẽ chưa xuất hiện cho tới khi tệp ZIP mới được giải nén vào đó hoặc Drive được kết nối.

## Vị trí các tệp

```text
vg_rag_outputs/
├── 721b1fa97a98/
│   ├── financebench/
│   │   ├── corpus.zip
│   │   └── numeric/qwen3_14b/baseline_suite/runs/
│   ├── finqa/
│   ├── lofin/
│   └── tatqa/
└── <12 ký tự đầu của commit so sánh>/
    └── comparison_202/qwen3_14b/
        ├── financebench/runs/
        ├── finqa/runs/
        ├── lofin/runs/
        ├── by_dataset.csv
        └── comparison_202.csv
```

Giữ nguyên cấu trúc thư mục do notebook tạo. Thư mục `outputs/` bên trong dự án dành cho các lệnh chạy trực tiếp trên máy. Không đưa các tệp kết quả, chỉ mục hay thông tin đăng nhập Drive vào Git.

## Kiểm tra sau mỗi lần chạy

**Baseline.** Chạy lệnh sau để kiểm tra 302 câu, xem số đúng, sai, từ chối và liệt kê các thư mục so sánh đã tìm thấy.

```bash
uv run python scripts/18_results.py
```

**So sánh.** Sao chép 12 ký tự đầu của commit mà notebook đã in ra. Ví dụ PowerShell sau yêu cầu nhập đúng mã này để kiểm tra và xuất bảng trong cùng một lệnh.

```powershell
$revision = Read-Host 'Mã commit so sánh (12 ký tự)'
uv run python scripts/18_results.py --comparison $revision --tex thesis/tables/results.tex
```

Mỗi phương pháp phải có đúng 52 câu FinanceBench, 100 câu FinQA và 50 câu LOFin. Năm phương pháp tạo 1.010 kết quả. Dòng baseline đối chứng chỉ tính trên cùng 202 câu. Bảng tổng hợp của baseline vẫn dùng 302 câu, bao gồm TAT-QA.

**Chỉ xuất baseline.** Dùng lệnh dưới đây khi luận văn chưa có kết quả so sánh. Lệnh này thay toàn bộ tệp bảng bằng bảng baseline. Nếu cần giữ cả hai bảng, dùng lệnh có `--comparison`.

```bash
uv run python scripts/18_results.py --tex thesis/tables/results.tex
```

Biên dịch lại [thesis/main.tex](../thesis/main.tex) bằng XeLaTeX. Nếu dùng Overleaf, cập nhật `tables/results.tex` trong dự án Overleaf sau khi xuất. Không cần đưa tệp ZIP, JSONL hay chỉ mục lên Overleaf.

## Khi chưa thấy kết quả

| Dấu hiệu | Cách kiểm tra |
|---|---|
| Đã tải tệp `vg_rag_*.zip` nhưng `18_results.py` chưa nhận | Giải nén trực tiếp tệp ZIP vào `vg_rag_outputs` (tránh tạo thêm một lớp thư mục mang tên tệp ZIP); giữ nguyên các tệp `corpus.zip` bên trong. |
| Máy ngủ hoặc đóng tab nên trình duyệt không tự tải ZIP | Kết quả vẫn đã được ghi tự động vào `MyDrive/vg_rag_outputs/<12 ký tự commit>/`; dùng Google Drive cho máy tính để đồng bộ rồi chạy `18_results.py`. |
| Chỉ thấy baseline | Kiểm tra dòng `Source`, tài khoản Drive và thư mục commit mà notebook so sánh đã ghi. |
| Đã thấy thư mục commit nhưng thiếu ID | Chờ Drive đồng bộ rồi kiểm tra lại. Nếu Colab bị ngắt, chạy lại cùng commit và cấu hình để tiếp tục. |
| Trùng ID, câu hỏi khác hoặc lỗi thực thi | Xem đường dẫn và ID báo lỗi. Đối chiếu tệp nguồn với manifest và chạy lại notebook tương ứng. Không ghép các lượt chạy khác phiên bản. |
| Lệnh xuất bảng thất bại nhưng vẫn thấy bảng cũ | Tệp đã xuất trước đó có thể vẫn còn. Kiểm tra mã phiên bản dưới bảng và trạng thái lệnh trước khi đưa vào luận văn. |
