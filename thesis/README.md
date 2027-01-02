# Bản thảo Khóa luận Tốt nghiệp (LaTeX / XeLaTeX)

> **Lưu ý quan trọng:** Đây là cấu trúc bản nháp học thuật viết bằng LaTeX (`report`, 12pt, khổ A4), **không phải biểu mẫu chính thức** của Trường Đại học Tôn Đức Thắng. Trước khi nộp bản chính thức, sinh viên cần rà soát và điều chỉnh lại lề trang, trang bìa, phông chữ, mã số sinh viên và các quy định trình bày hiện hành của Khoa/Trường.

## 1. Cấu trúc thư mục

```text
thesis/
├── README.md                        Hướng dẫn biên dịch và cập nhật bảng kết quả
├── main.tex                         Tệp gốc XeLaTeX (nhúng metadata, chương, phụ lục, tài liệu tham khảo)
├── metadata.tex                     Thông tin biên tập trang bìa (tên đề tài, sinh viên, GVHD, ngày nộp)
├── references.bib                   Tài liệu tham khảo đã xác minh (BibTeX, kiểu unsrt)
├── frontmatter/
│   ├── titlepage.tex                Trang bìa bản nháp
│   ├── abstract.tex                 Tóm tắt tiếng Việt và Abstract tiếng Anh
│   ├── acknowledgements.tex         Lời cảm ơn
│   └── abbreviations.tex            Danh mục từ viết tắt
├── chapters/
│   ├── ch1_introduction.tex         Chương 1: Giới thiệu
│   ├── ch2_related_work.tex         Chương 2: Cơ sở lý thuyết và nghiên cứu liên quan
│   ├── ch3_methodology.tex          Chương 3: Phương pháp đề xuất
│   ├── ch4_experiments.tex          Chương 4: Thực nghiệm và đánh giá
│   └── ch5_conclusions.tex          Chương 5: Kết luận và hướng phát triển
├── appendices/
│   └── app_reproduction.tex         Phụ lục A: Hướng dẫn tái lập thực nghiệm
├── figures/                         Thư mục chứa hình ảnh/biểu đồ (\graphicspath{{figures/}})
└── tables/                          Thư mục chứa tệp bảng kết quả tự động (tables/results.tex)
```

## 2. Biên dịch trên Overleaf

1. Nén toàn bộ thư mục `thesis/` thành tệp `.zip` (hoặc đồng bộ trực tiếp thư mục này lên Overleaf).
2. Vào **Menu → Settings**:
   - **Compiler:** chọn **XeLaTeX** (bắt buộc vì dùng `fontspec` nạp trực tiếp các tệp `.otf` của `TeX Gyre Termes` hỗ trợ tiếng Việt).
   - **Main document:** chọn `main.tex`.
3. Nhấn **Recompile**. Bộ phông `TeX Gyre Termes` (`texgyretermes-*.otf`) và toàn bộ các gói chuẩn (`fontspec`, `geometry`, `amsmath`, `amssymb`, `booktabs`, `array`, `graphicx`, `setspace`, `hyperref`) đều có sẵn trên Overleaf, không cần tải phông hay tệp `.sty` ngoài.

## 3. Biên dịch cục bộ bằng XeLaTeX

Cần cài đặt TeX Live (có gói `tex-gyre` / `collection-fontsrecommended`) hoặc MiKTeX có `xelatex` và `bibtex`. Tệp `main.tex` nạp trực tiếp theo tên tệp `.otf` (`texgyretermes-regular.otf`, `-bold`, `-italic`, `-bolditalic`) nên hoạt động cả trên bản TeX Live độc lập chưa đăng ký phông với `fontconfig`.

Chạy đủ bốn lượt sau bên trong thư mục `thesis/` (lượt `xelatex` đầu tạo `.aux`, lượt `bibtex` tạo danh mục tham khảo `.bbl`, hai lượt `xelatex` kế tiếp cập nhật nhãn trích dẫn, mục lục và tham chiếu chéo):

```bash
cd thesis
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

Hoặc dùng `latexmk` nếu có cài đặt:

```bash
cd thesis
latexmk -xelatex -bibtex -interaction=nonstopmode main.tex
```

Không đưa các tệp trung gian và tệp PDF biên dịch (`*.aux`, `*.bbl`, `*.blg`, `*.log`, `*.out`, `*.toc`, `*.lof`, `*.lot`, `*.fdb_latexmk`, `*.fls`, `main.pdf`) vào Git. Có thể dọn sạch sau khi xem bản dựng bằng `latexmk -C` hoặc xóa thủ công các tệp phụ trợ.

## 4. Sinh và làm mới bảng kết quả (`thesis/tables/results.tex`)

Kho mã **không** lưu sẵn số liệu bịa đặt hay tệp kết quả tự sinh trong `thesis/tables/`. Tệp `main.tex` sử dụng `\IfFileExists{tables/results.tex}{...}{...}` để biên dịch an toàn với khung thông báo dự phòng khi tệp bảng chưa tồn tại.

Khi đã có dữ liệu chạy thực nghiệm đầy đủ, chạy lệnh sau tại **thư mục gốc dự án** để sinh hoặc cập nhật bảng kết quả:

```bash
uv run python scripts/18_results.py --tex thesis/tables/results.tex
```

Nếu muốn tổng hợp một phiên bản so sánh cụ thể (theo 12 ký tự hex đầu của mã commit), bổ sung tùy chọn `--comparison <12hex>`:

```bash
uv run python scripts/18_results.py --comparison <12hex> --tex thesis/tables/results.tex
```

**Quy ước định dạng đoạn bảng `tables/results.tex`:**
- Chỉ chứa một hoặc nhiều bảng `tabular` dùng gói `booktabs` độc lập.
- Không bọc môi trường float (`table`) bên trong tệp đoạn.
- Bề rộng mỗi bảng tối đa `14 cm` (nằm gọn trong vùng văn bản rộng `15 cm` của `main.tex`).

## 5. Tùy chỉnh nhanh

- **Thông tin bìa và tên đề tài:** chỉnh sửa trực tiếp tại `thesis/metadata.tex`.
- **Kiểu sắp xếp tài liệu tham khảo:** mặc định dùng `\bibliographystyle{unsrt}` (đánh số theo thứ tự trích dẫn); có thể đổi sang `plain` (sắp theo bảng chữ cái) tại dòng `\bibliographystyle` trong `thesis/main.tex`.
- **Chèn hình vẽ:** đặt tệp PNG/PDF vào `thesis/figures/`, gọi `\includegraphics[width=0.9\linewidth]{ten_hinh.pdf}` trong các chương, sau đó bỏ chú thích khối `\listoffigures` trong `thesis/main.tex` để hiển thị Danh mục hình vẽ.
