# vg-rag-financial

Mã nguồn thực nghiệm cho đề tài **VG-RAG (Verifier-Guided Multi-Step RAG)**: định hướng tìm kiếm nhiều bước trên báo cáo tài chính song ngữ Anh – Việt bằng bộ kiểm chứng dựa trên luật, không huấn luyện lại mô hình ngôn ngữ.

[Tổng quan & Phương pháp](#tổng-quan-và-phương-pháp) · [Yêu cầu & Cài đặt](#yêu-cầu-và-cài-đặt) · [Dữ liệu & Chỉ mục](#dữ-liệu-và-lập-chỉ-mục) · [Chạy thực nghiệm](#chạy-thực-nghiệm) · [Đánh giá & Phân tích vết](#đánh-giá-và-phân-tích-vết) · [Kết quả hiện có](#kết-quả-thực-nghiệm) · [Cấu trúc mã nguồn](#cấu-trúc-mã-nguồn)

## Tổng quan và phương pháp

Khi áp dụng RAG một lượt hoặc các vòng lặp agent tự do (như ReAct) lên báo cáo tài chính, hệ thống thường gặp bốn loại sai lệch khó kiểm soát trên mô hình ngôn ngữ nhỏ (SLM 4B):
1. Truy hồi lệch doanh nghiệp, kỳ kế toán (`FY2022` vs `FY2023`, quý vs năm) hoặc phạm vi báo cáo (`consolidated`/hợp nhất vs `separate`/công ty mẹ).
2. Rò rỉ thông tin theo thời gian (look-ahead bias) khi truy cập tài liệu hoặc bản đính chính công bố sau mốc thời điểm hỏi $\tau$.
3. Trích dẫn không khớp nguyên văn trang nguồn, nhầm thang đơn vị (`nghìn`/`triệu`/`tỷ đồng`, `USD`/`VND`) hoặc đọc lệch dấu số âm kế toán `(1,234)`.
4. Sai số học khi mô hình tự tính nhẩm tỷ số tài chính và tốc độ tăng trưởng.

Thay vì huấn luyện mô hình chấm điểm riêng (như Self-RAG hay Process Reward Model) hoặc chỉ đặt bộ lọc ở đầu ra cuối, **VG-RAG** đưa chính bộ kiểm chứng tất định vào từng bước của vòng lặp tìm kiếm trong môi trường khóa thời điểm $\mathcal{D}_\tau = \{d \in \mathcal{D} : \text{pub}(d) \le \tau\}$:

```mermaid
flowchart LR
    Q["Câu hỏi (q, τ)"] --> DEC["Phân rã slot S(q)"]
    DEC --> IDX{"Idx_τ(σ) = ∅?"}
    IDX -- "Có" --> REFS["Từ chối mạnh (chưa công bố tại τ)"]
    IDX -- "Không" --> ENV["Môi trường D_τ (SEARCH / OPEN)"]
    ENV --> CAND["Sinh N ứng viên hành động"]
    CAND --> VER["6 phép kiểm tra ϕ (không gọi LLM)"]
    VER --> SEL["Chọn theo Φ(s_t) & phản hồi mẫu F_t"]
    SEL -- "Φ(s_t) = 1" --> CALC["Python AST tính slot dẫn xuất → Trả lời"]
    SEL -- "Φ(s_t) < 1, t < T" --> ENV
    SEL -- "Hết T bước" --> REFW["Từ chối yếu (nêu slot & lý do thiếu)"]
```

### Hai tầng kiểm chứng trong kho mã

Toàn bộ phép kiểm tra đều là hàm tất định bằng Python (không tốn lượt gọi LLM) và dùng chung cho cả bước định hướng lẫn bước chấp nhận cuối:

| Thành phần | Vị trí mã nguồn | Các phép kiểm tra | Vai trò |
|---|---|---|---|
| Kiểm chứng mức nhận định ($K = 6$) | `src/vg_rag/verifier/claim_checks.py` | $\phi_{\text{time}}$ ($\text{pub}(d) \le \tau$), $\phi_{\text{quote}}$ (khớp nguyên văn sau chuẩn hóa), $\phi_{\text{num}}$ (khớp giá trị & quy đổi đơn vị EN/VI), $\phi_{\text{ent}}$ (mã DN), $\phi_{\text{per}}$ (kỳ báo cáo), $\phi_{\text{scope}}$ (hợp nhất/riêng) | Tính tiến độ từng bước $\Phi(s_t) \in [0, 1]$, chọn ứng viên trong $N$ hành động và sinh phản hồi theo mẫu cố định $\mathcal{F}_t$ cho các phương pháp theo slot (`src/vg_rag/agent/`). |
| Kiểm chứng mức bản nháp (`R1`–`R5`) | `src/vg_rag/verifier/rules.py` | `R1` (doanh nghiệp/kỳ/phạm vi), `R2` (đơn vị/tiền tệ), `R3` (đối chiếu số với đoạn nguồn), `R4` (tính lại `formula` qua cây cú pháp Python `ast`), `R5` (đủ trích dẫn, mục báo cáo & thuyết minh `Note X`) | Kiểm tra và điều hướng sửa lỗi (`re_retrieve`, `re_reason`, `auto_correct_r4`) cho các luồng câu trả lời nguyên khối (`src/vg_rag/pipeline/`). |

### Các phương pháp và ngân sách gọi mô hình

Mọi preset dưới đây được khai báo sẵn trong bảng `[tool.vg_rag.presets]` của [pyproject.toml](pyproject.toml). Các phương pháp nhiều bước theo slot dùng chung bước phân rã slot (1 lần gọi LLM), cùng không gian hành động (`SEARCH`, `OPEN`, `PROPOSE`, `CALC`, `ANSWER`, `REFUSE`), cùng 6 phép kiểm tra cuối và cùng ngân sách tối đa $B = 1 + T \times N = 19$ lần gọi LLM/câu:

| Preset (`vg-rag run <tên>`) | Nhóm | Cấu hình ngân sách LLM / câu | Mục đích đối chứng |
|---|---|---|---|
| `vg_rag` | Theo slot | $1 + 6 \times 3 = 19$ ($T=6$ bước, $N=3$ ứng viên/bước) | Phương pháp đề xuất: chọn ứng viên theo $\Phi(s_t)$, phản hồi mẫu $\mathcal{F}_t$ từng bước và luật dừng/từ chối |
| `react` | Theo slot | $1 + 18 \times 1 = 19$ ($T=18$ bước, $N=1$) | Tách đóng góp riêng của tìm kiếm nhiều bước không có tín hiệu kiểm chứng dẫn đường |
| `retry_on_reject` | Theo slot | $1 + 1 + 8 \times 2 = 18$ (tối đa 9 lượt thử lại kiểu Reflexion) | So sánh phản hồi sau từng hành động với chiến lược chạy lại cả lượt khi bị loại ở cuối |
| `self_eval` | Theo slot | $1 + 18 = 19$ (chia sẻ 18 lần gọi giữa sinh ứng viên và LLM tự chấm) | Đối chứng trực tiếp bộ kiểm chứng dựa trên luật với LLM tự đánh giá trên cùng vòng lặp |
| `voting` | Theo slot | $1 + 3 \times 6 = 19$ (3 quỹ đạo ReAct độc lập ở `temp=0.7`, bỏ phiếu theo giá trị) | Mở rộng tìm kiếm bằng đồng thuận đa đường suy luận không có bộ đánh giá từng bước |
| `hirec` | Theo slot | $1 + 17 + 1 = 19$ (truy hồi 2 tầng Tài liệu→Đoạn văn + LLM lọc bằng chứng & sinh truy vấn bù) | Đối chứng chuyên biệt BCTC (Choe et al., Findings of ACL): LLM tự lọc bằng chứng & kiểm tra khả trả lời thay cho bộ luật |
| `single_pass_slots` | Theo slot | $1 + 1 = 2$ (truy hồi 1 lần, sinh nhận định, áp dụng 6 phép kiểm cuối) | Mốc xuất phát một lượt có kiểm chứng cuối trên cùng biểu diễn slot |
| `single_pass_slots_unchecked` | Theo slot | $1 + 1 = 2$ (bỏ bước kiểm chứng cuối) | Đo lượng nhận định sai bị bước kiểm chứng cuối loại bỏ |
| `vg_rag_t18_n1`, `vg_rag_t9_n2` | Ablation slot | $1 + 18 \times 1 = 19$ và $1 + 9 \times 2 = 19$ | Khảo sát cách chia ngân sách giữa độ sâu số bước $T$ và độ rộng số ứng viên $N$ |
| `closed_book` | Mốc biên | $1$ (không truy hồi tài liệu) | Đo mức ghi nhớ sẵn từ dữ liệu tiền huấn luyện của mô hình |
| `oracle` | Mốc biên | $1$ (đưa trực tiếp đoạn bằng chứng vàng + kiểm chứng `R1`–`R5`) | Cận trên của khâu đọc hiểu khi truy hồi đạt 100% |
| `baseline`, `single_pass_verified` | Nguyên khối | $1$ (không kiểm chứng / có kiểm chứng `R1`–`R5` ở cuối) | Baseline RAG lai một lượt mức câu trả lời đầy đủ |
| `multistep`, `verify_loop` | Nguyên khối | $2$ (tách tối đa 3 truy vấn con) / $1\text{–}3$ (vòng lặp sửa theo `R1`–`R5`) | Luồng tách truy vấn và vòng lặp tự sửa mức bản nháp ban đầu |

## Yêu cầu và cài đặt

- Phần mềm: Python `>= 3.11`, trình quản lý gói [uv](https://docs.astral.sh/uv/), và [Ollama](https://ollama.com/) nếu chạy mô hình cục bộ (`qwen3:4b`).
- Phần cứng mục tiêu: chạy được trên laptop GPU **4 GB VRAM** (RTX 2050, 16 GB RAM) nhờ tách pha sử dụng VRAM — `BAAI/bge-m3` nhúng câu truy vấn trên CPU (`EMBEDDER_DEVICE=cpu`) để nhường toàn bộ VRAM cho `qwen3:4b`, hoặc chạy trọn bộ trên Google Colab T4 qua [notebooks/baselines.ipynb](notebooks/baselines.ipynb).

```powershell
git clone https://github.com/AnoraLee/vg-rag-financial.git
cd vg-rag-financial

# Cài đặt đúng phiên bản trong uv.lock và đăng ký lệnh CLI `vg-rag`
uv sync
Copy-Item .env.example .env
```

Cập nhật các khóa cần thiết trong `.env` (file này nằm trong `.gitignore`, không commit lên Git):

```dotenv
HF_TOKEN=hf_...                        # Khuyến nghị khi tải dữ liệu từ HuggingFace Hub

LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:4b

GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
GEMINI_API_KEY=...                     # Chỉ cần khi chạy đối chứng với --llm gemini
GEMINI_MODEL=gemini-3.5-flash-lite

EMBEDDER_DEVICE=cpu                    # Giữ cpu khi chạy song song với Ollama trên GPU 4 GB
```

Lưu ý với Ollama `0.40+`: trường `num_ctx` gửi qua giao thức OpenAI không tự thay đổi cửa sổ ngữ cảnh đã nạp của máy chủ. Trước khi chạy thực nghiệm cục bộ, nên đặt biến môi trường `OLLAMA_CONTEXT_LENGTH=6144` khi khởi động `ollama serve`, sau đó xác nhận cấu hình thực tế bằng:

```powershell
uv run vg-rag check-llm
```

Lệnh trên kiểm tra đồng thời độ dài ngữ cảnh đang nạp trên Ollama, chế độ ép JSON (`response_format`), việc tắt chuỗi suy luận ngầm (`think=False`) và thời gian phản hồi cho một câu phân rã slot.

## Dữ liệu và lập chỉ mục

Quy trình dữ liệu tách làm hai pha độc lập: tải bản gốc kèm biên bản SHA-256 (`data/raw/<dataset>/manifest.json`), sau đó chuẩn hóa Unicode NFC, sửa chữ bị đứt do trích PDF, dựng lại bảng Markdown từ XML PubTables-1M hoặc thẻ HTML `<table>`, cách ly bản ghi lỗi vào `data/staged/quarantine/`, khử trùng theo SHA-256, tách đoạn bảo toàn bảng và chia tập `dev`/`test` cố định (`seed=42`).

```powershell
# Tải, làm sạch và chia tập cho FinanceBench (mặc định trong pyproject.toml)
uv run vg-rag prepare

# Hoặc tải chọn lọc và chuẩn hóa đồng thời cả 3 bộ dữ liệu Anh - Việt
uv run vg-rag prepare --dataset vietfintab --max-tables 200
uv run vg-rag prepare --dataset ocr_annual_financials --tickers FPT VCB SSI --years 2022 2023 --max-files 30
uv run vg-rag prepare --dataset all --skip-crawl

# Lập chỉ mục lai (Dense 1024-d + Sparse Lexical RRF) vào Qdrant Local (storage/qdrant/)
# Nếu dùng --device cuda trên máy 4 GB VRAM, chạy `ollama stop qwen3:4b` trước
uv run vg-rag index --dataset financebench --device cpu
```

| Bộ dữ liệu | Định dạng gốc | Bản gốc đã tải (`data/raw/`) | Đầu ra chuẩn hóa (`data/processed/`) | Tập đánh giá (`data/eval/`) |
|---|---|---|---|---|
| [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench) | JSONL hồ sơ SEC 10-K/10-Q/8-K Mỹ | 150 bản ghi (`0.92 MB`) | 144 tài liệu duy nhất (bỏ 6 trùng) → **160 chunks** | **150 câu** (52 câu số: `dev=45` gồm 15 số, `test=105` gồm 37 số) |
| [VietFinTabGroup/VietFinTab](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) | Ảnh BCTC Việt Nam + XML PubTables-1M + JSON OCR | 317 file XML/JSON (`3.56 MB`, bỏ qua ảnh `.jpg` nặng) | 115 bảng duy nhất (bỏ 85 trùng) → **115 bảng Markdown** | Dùng kiểm thử khâu dựng bảng & truy hồi (chưa có Q&A) |
| [vduydong/ocr_annual_financials](https://huggingface.co/datasets/vduydong/ocr_annual_financials) | Văn bản BCTC kiểm toán Việt Nam chứa HTML `<table>` | 14 báo cáo FPT, VCB, SSI năm 2022–2023 (`2.67 MB`) | 12 báo cáo duy nhất (lọc `18,9%` trang hành chính) → **601 chunks** (`74,0%` có bảng) | Kho mở rộng BCTC hợp nhất & công ty mẹ (chưa có Q&A) |

Báo cáo kiểm kê độ phủ metadata (`company`, `year`, `period`, `scope`, `section`, `unit`, `currency`, `note_ref`) và phân phối độ dài đoạn của từng bộ được lưu sẵn tại [data/eval/reports/](data/eval/reports/).

## Chạy thực nghiệm

CLI `vg-rag` đọc trực tiếp cấu hình từ `[tool.vg_rag]` trong [pyproject.toml](pyproject.toml) (mặc định: `--dataset financebench`, `--split dev`, `--llm ollama` ứng với [configs/llm_ollama.yaml](configs/llm_ollama.yaml) ở `temperature: 0.0`).

```powershell
# Liệt kê toàn bộ 16 preset và lệnh thành phần tương ứng (dấu * thuộc default_suite)
uv run vg-rag run --list

# Chạy thử nhanh 5 câu đầu để kiểm tra toàn bộ đường ống
uv run vg-rag run vg_rag single_pass_slots react --limit 5

# Chạy các phương pháp cụ thể trên tập dev (lưu vào outputs/runs/dev_<preset>.jsonl)
uv run vg-rag run vg_rag react retry_on_reject self_eval voting hirec

# Chạy tuần tự toàn bộ 13 cấu hình trong default_suite (tự bỏ qua câu lỗi lẻ và in bảng tổng hợp cuối lượt)
uv run vg-rag run --all --keep-going

# Chạy trên tập test hoặc đổi sang mô hình đối chứng Gemini API
uv run vg-rag run vg_rag --split test --llm gemini
```

### Chạy Ablation

Các công tắc cắt bỏ thành phần của `VG-RAG` có thể truyền trực tiếp sau dấu `--` cho luồng theo slot, hoặc chỉnh trong [configs/verifier_rules.yaml](configs/verifier_rules.yaml) cho luồng `R1`–`R5`:

```powershell
# Bỏ phản hồi lý do lỗi (chỉ giữ chọn ứng viên theo Φ)
uv run vg-rag run vg_rag --run-name dev_vgrag_no_feedback -- --no-feedback

# Chỉ sinh N=1 ứng viên mỗi bước (bỏ chọn ứng viên, chỉ giữ phản hồi)
uv run vg-rag run vg_rag --run-name dev_vgrag_n1 -- --candidates 1

# Bỏ gắn nhãn khớp/lệch metadata trên trang trả về sau SEARCH
uv run vg-rag run vg_rag --run-name dev_vgrag_no_tags -- --no-page-tags

# Bỏ từ chối mạnh dựa trên tra cứu chỉ mục trước khi tìm kiếm
uv run vg-rag run vg_rag --run-name dev_vgrag_no_strong_refusal -- --no-strong-refusal

# Thay đổi tỷ lệ chia ngân sách 18 bước sau tách slot (T=18,N=1 hoặc T=9,N=2)
uv run vg-rag run vg_rag_t18_n1 vg_rag_t9_n2
```

Trên Linux/macOS hoặc máy ảo Colab, ngoài lệnh `vg-rag run --all` ở trên, có thể chạy `bash scripts/run_dev_all.sh` (hỗ trợ ghi log từng lượt vào `outputs/logs/` và chạy tiếp phần dở nếu phiên bị ngắt).

## Đánh giá và phân tích vết

Kho mã cung cấp hai nhóm thước đo không cần gọi lại mô hình trên các file vết JSONL đã lưu:

1. **Thước đo có từ chối (`src/vg_rag/eval/selective.py`)** — dùng cho các phương pháp có điều kiện chấp nhận cuối trên tập câu hỏi số:
   - `Cov` (Coverage): tỷ lệ câu hỏi trả lời được mà hệ thống đưa ra câu trả lời đạt kiểm chứng.
   - `Acc` (Accuracy): tỷ lệ câu hỏi vừa được trả lời vừa khớp đáp án vàng.
   - `SelAcc` (`Acc / Cov`): độ chính xác tính riêng trên các câu hệ thống đã chịu trả lời.
2. **Thước đo chẩn đoán vòng lặp (`src/vg_rag/eval/metrics.py`)** — dùng cho các luồng `R1`–`R5`:
   - `Num Acc` (sai số tương đối $\le 2\%$, `abs_tol=0.05`), `Evidence Recall` trên tập đoạn bằng chứng vàng, `Pass Rate` (tỷ lệ đạt `R1`–`R5`), `Self-Correction Rate` (tỷ lệ sai ở bước 1 nhưng sửa đạt ở bước sau), số bước và thời gian trung bình.

```powershell
# Đối chiếu từng câu hỏi số (C = đúng, W = sai, R = từ chối) kèm bảng Cov / Acc / SelAcc
uv run vg-rag compare --split dev

# Xuất bảng đối chiếu Num Acc / Evidence Recall / Pass Rate cho các lượt chạy R1-R5 trên tập test
uv run vg-rag compare --split test --legacy --output outputs/reports/test105_gemini_comparison.md

# Xem tóm tắt hành động của những câu trả lời sai hoặc bị từ chối trong một lượt chạy
uv run vg-rag trace vg_rag --split dev --only W,R

# Xem chi tiết từng bước và 500 ký tự JSON gốc mô hình sinh ra cho một câu hỏi cụ thể
uv run vg-rag trace vg_rag --split dev --question financebench_id_07966 --raw 500
```

Ký hiệu hành động trong dòng tóm tắt của `vg-rag trace`: `S` (`SEARCH`), `O` (`OPEN`), `P+` (`PROPOSE` đạt đủ 6 phép kiểm tra), `P-` (`PROPOSE` trượt ít nhất 1 phép), `P` (nhận định chỉ ghi nhận, chưa chấm ở bước đó), `C` (`CALC`), `H` (1 vòng truy hồi phân cấp & lọc bằng chứng của `HiREC`), `T` (1 lượt sinh nhận định của baseline theo lượt), `A` (`ANSWER`), `X` (agent tự chọn `REFUSE`), `?` (đầu ra không đọc được thành hành động hợp lệ).

## Kết quả thực nghiệm

Bảng dưới đây ghi nhận các lượt đã chạy đủ tập của ba luồng `R1`–`R5` ban đầu (`baseline`, `multistep`, `verify_loop` — lưu dưới tên `vgrag_*`) trên chỉ mục 160 đoạn bằng chứng của `FinanceBench` (`BAAI/bge-m3`, `top_k=3`, `max_steps=3`, chưa bật khóa thời điểm công bố) và lượt đối chứng sơ bộ trên 10 câu đầu tập `dev` với `qwen3:4b` cục bộ:

| Lượt chạy | Tập đánh giá | Mô hình | Chế độ | Num Acc | Evid Recall | Pass Rate | Self-Corr | Số bước TB | Giây/câu |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_dev45_gemini` | `dev` (45 câu, 15 câu số) | `gemini-3.5-flash-lite` | `baseline` | 86,67% (13/15) | 74,44% | – | – | 1,00 | 5,40 |
| `multistep_dev45_gemini` | `dev` (45 câu, 15 câu số) | `gemini-3.5-flash-lite` | `multistep` | 66,67% (10/15) | 85,56% | – | – | 2,29 | 9,57 |
| `vgrag_dev45_gemini` | `dev` (45 câu, 15 câu số) | `gemini-3.5-flash-lite` | `vg_rag` | 100,00% (15/15) | 93,33% | 88,89% | 11,11% | 1,22 | 5,99 |
| `baseline_test105_gemini` | `test` (105 câu, 37 câu số) | `gemini-3.5-flash-lite` | `baseline` | 45,95% (17/37) | 65,00% | – | – | 1,00 | 21,03* |
| `multistep_test105_gemini` | `test` (105 câu, 37 câu số) | `gemini-3.5-flash-lite` | `multistep` | 64,86% (24/37) | 73,10% | – | – | 1,88 | 28,18* |
| `vgrag_test105_gemini` | `test` (105 câu, 37 câu số) | `gemini-3.5-flash-lite` | `vg_rag` | 83,78% (31/37) | 91,19% | 81,90% | 11,43% | 1,33 | 6,10 |
| `baseline_dev10` | 10 câu đầu `dev` (0 câu số) | `qwen3:4b` (Ollama) | `baseline` | – | 40,00% | – | – | 1,00 | 20,91 |
| `vgrag_dev10` | 10 câu đầu `dev` (0 câu số) | `qwen3:4b` (Ollama) | `vg_rag` | – | 80,00% | 80,00% | 30,00% | 1,70 | 29,14 |

Phân bố vi phạm phát hiện ở bước 1 trên `vgrag_test105_gemini`: `R1 = 2`, `R2 = 3`, `R3 = 1`, `R4 = 12`, `R5 = 19`; 12/105 câu (`11,43%`) vi phạm ở bước 1 được sửa đạt ở các bước kế tiếp.

**Ghi chú phương pháp luận khi đọc bảng trên:**
- *Khác biệt bộ lọc truy hồi đầu:* Trong `eval/runner.py`, luồng `pipeline/vg_rag.py` nhận trường `known_company` của mẫu đánh giá để lọc metadata ngay từ lần truy hồi đầu, trong khi `baseline` và `multistep` truy hồi không lọc. Để tách riêng đóng góp của khâu kiểm chứng khỏi bộ lọc, nếu chỉ xét **24 câu số trên tập `test` mà cả `baseline` và `vg_rag` đều truy hồi đủ đoạn bằng chứng vàng**, `Num Acc` vẫn tăng từ **`58,33%` lên `87,50%`**. Trong các luồng theo slot mới (`src/vg_rag/agent/`), mọi phương pháp đều tự trích mã doanh nghiệp từ câu hỏi theo cùng một cách, không nhận nhãn ngoài.
- *Ảnh hưởng của giới hạn tần suất API (dấu `*`):* Hai lượt `baseline_test105_gemini` và `multistep_test105_gemini` chạm giới hạn HTTP 429 của gói miễn phí; các câu vẫn lỗi sau 5 lần thử lại được ghi nhận là chuỗi rỗng và tính sai (`47/105` câu rỗng ở `baseline`, trong đó có `14/37` câu số; `26/105` câu rỗng ở `multistep`, trong đó có `1/37` câu số; `0/105` ở `vgrag_test105_gemini`), đồng thời kéo thời gian trung bình mỗi câu tăng lên do thời gian chờ backoff.
- *Điều kiện từ chối:* `pipeline/vg_rag.py` luôn xuất bản nháp cuối cùng kể cả khi hết `max_steps=3` mà chưa đạt đủ `R1`–`R5` (`18,10%` trên tập `test`). Điều kiện chỉ trả lời khi $\Phi(s_t) = 1$ và phân tách từ chối mạnh/yếu được thực thi đầy đủ trong `src/vg_rag/agent/` (theo dõi tiến độ tại [docs/experiment_log.md](docs/experiment_log.md)).

## Cấu trúc mã nguồn

```text
vg-rag-financial/
├── pyproject.toml                  # Khai báo phụ thuộc, CLI `vg-rag` và bảng preset `[tool.vg_rag]`
├── configs/
│   ├── base.yaml                   # Đường dẫn, tham số BGE-M3, Qdrant RRF (top_k=3) và max_steps
│   ├── llm_ollama.yaml             # Cấu hình qwen3:4b cục bộ (temperature=0.0, num_ctx=6144, think=False)
│   ├── llm_gemini.yaml             # Cấu hình gemini-3.5-flash-lite qua cổng OpenAI-compatible
│   ├── verifier_rules.yaml         # Công tắc bật/tắt R1-R5, ngưỡng sai số và auto_correct_r4_only
│   └── experiments/                # Cấu hình cho baseline, multistep, single_pass_verified, vg_rag
├── data/
│   ├── raw/                        # Dữ liệu gốc tải từ HuggingFace + manifest.json (gitignored)
│   ├── staged/                     # Tài liệu sau làm sạch, khử trùng và quarantine/ (gitignored)
│   ├── processed/                  # Chunks chuẩn hóa JSONL dùng lập chỉ mục (gitignored)
│   └── eval/                       # Tập dev/test (gitignored) và báo cáo kiểm kê tại reports/
├── notebooks/
│   └── baselines.ipynb             # Notebook chạy trọn bộ 13 cấu hình với Ollama trên Google Colab T4
├── scripts/
│   ├── 00_crawl_raw_data.py        # Tải dữ liệu gốc có lọc theo mã/năm và ghi SHA-256 manifest
│   ├── 01_clean_and_prepare_data.py# Làm sạch văn bản/bảng, tách đoạn, chia dev/test, xuất báo cáo dữ liệu
│   ├── 02_build_index.py           # Nhúng BGE-M3 và xây dựng chỉ mục Qdrant Local
│   ├── 03_run_baseline.py          # Single-pass Hybrid RAG mức câu trả lời nguyên khối
│   ├── 04_run_vg_rag.py            # Multi-Step RAG và vòng lặp kiểm chứng R1-R5
│   ├── 05_evaluate.py              # Tổng hợp bảng Num Acc / Evidence Recall / Pass Rate
│   ├── 06_run_extra_baselines.py   # Closed-book LLM và Oracle Retrieval
│   ├── 07_selective_table.py       # Tính và xuất bảng Cov / Acc / SelAcc
│   ├── 08_run_agent.py             # Các phương pháp theo slot cùng ngân sách (VG-RAG, ReAct, Retry, ...)
│   ├── 09_check_llm.py             # Chẩn đoán máy chủ LLM (độ dài ngữ cảnh thực, JSON mode, tốc độ)
│   ├── 10_compare_runs.py          # Ma trận đối chiếu kết quả C/W/R từng câu giữa các lượt chạy
│   ├── 11_show_traces.py           # Trình đọc vết hành động từng bước từ file JSONL
│   └── run_dev_all.sh              # Script Bash chạy tuần tự và lưu log trên tập dev
├── src/vg_rag/
│   ├── cli.py & __main__.py        # Điểm vào CLI thống nhất `vg-rag`
│   ├── config.py & schemas.py      # Bộ nạp cấu hình và hợp đồng dữ liệu Pydantic
│   ├── agent/                      # Môi trường khóa thời điểm, tách slot, vòng lặp VG-RAG/ReAct/Self-Eval/Voting
│   ├── verifier/                   # Sáu phép kiểm tra nhận định (claim_checks.py), R1-R5 và AST calculator
│   ├── pipeline/                   # Luồng baseline, multistep, vg_rag (R1-R5) và extra_baselines
│   ├── ingestion/                  # Crawler, cleaner, table-aware chunker, loader, profiler
│   ├── indexing/ & retrieval/      # BGE-M3 embedder, Qdrant hybrid store và progressive filter relaxation
│   ├── llm/                        # OpenAI-compatible client (có backoff retry) và prompt templates
│   └── eval/                       # Hàm chấm số học, Cov/Acc/SelAcc, runner và trace_view
├── tests/                          # 147 bài kiểm thử đơn vị chạy hoàn toàn ngoại tuyến
└── docs/                           # Tài liệu thiết kế chi tiết cho từng phân hệ
```

### Kiểm thử và kiểm tra chất lượng mã

Toàn bộ **147 bài kiểm thử đơn vị** trong `tests/` (bao phủ bộ tính toán `ast`, quy trình làm sạch bảng EN/VI, Qdrant Local store, 6 phép kiểm tra nhận định, khóa thời điểm $\tau$, vòng lặp agent theo slot, các luật `R1`–`R5` và CLI `pyproject.toml`) đều dùng mock/dữ liệu tĩnh, không cần GPU, Ollama hay mạng Internet:

```powershell
uv run ruff check src scripts tests
uv run pytest -v
```

## Tài liệu chi tiết và thông tin đề tài

- Tài liệu kỹ thuật:
  - [docs/architecture.md](docs/architecture.md) — Kiến trúc mô-đun và chiến lược chia VRAM trên GPU 4 GB.
  - [docs/data_pipeline.md](docs/data_pipeline.md) — Quy trình tải, làm sạch bảng XML/HTML và kiểm soát chất lượng dữ liệu.
  - [docs/verifier_rules_spec.md](docs/verifier_rules_spec.md) — Đặc tả toán học của 6 phép kiểm tra mức slot và 5 luật `R1`–`R5`.
  - [docs/experiment_log.md](docs/experiment_log.md) — Nhật ký theo dõi toàn bộ các lượt thực nghiệm.
- Thực hiện trong khuôn khổ Khóa luận Tốt nghiệp ngành Khoa học Máy tính — Khoa Công nghệ Thông tin, Trường Đại học Tôn Đức Thắng (Lê Hoài An, Nguyễn Tuấn Khôi; GVHD: PGS.TS. Lê Anh Cường).
- Mã nguồn phát hành theo giấy phép [MIT License](LICENSE). Lưu ý các tập dữ liệu gốc (`FinanceBench`, `ocr_annual_financials`) tuân theo giấy phép phi thương mại `CC BY-NC 4.0` của tác giả bộ dữ liệu.
