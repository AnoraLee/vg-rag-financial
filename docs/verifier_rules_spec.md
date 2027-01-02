# Đặc tả bộ kiểm chứng

Kho mã có hai tầng kiểm chứng tất định bằng mã Python (không gọi mô hình ngôn ngữ để chấm):
1. Sáu phép kiểm tra mức nhận định (`src/vg_rag/verifier/claim_checks.py`), dùng cho luồng phân rã slot trong `src/vg_rag/agent/`.
2. Năm luật mức bản nháp `R1`–`R5` (`src/vg_rag/verifier/rules.py`), dùng cho luồng câu trả lời nguyên khối trong `src/vg_rag/pipeline/vg_rag.py`.

## 1. Sáu phép kiểm tra mức nhận định (`claim_checks.py`)

Mỗi câu hỏi được phân rã thành các slot tra cứu $\sigma = (\text{metric}, \text{ticker}, \text{period}, \text{scope})$ và các slot dẫn xuất (công thức trên các slot khác). Một nhận định $c = (\sigma, v, u, e, d, k)$ gắn giá trị $v$, đơn vị $u$ và câu trích $e$ với trang $k$ của tài liệu $d$.

| Ký hiệu | Tên trong mã | Điều kiện đạt | Phản hồi khi không đạt |
|---|---|---|---|
| $\phi_{\text{time}}$ | `time` | Tài liệu $d$ có ngày công bố $\text{pub}(d) \le \tau$ (luôn đạt khi lượt chạy không đặt mốc $\tau$). | Báo tài liệu nằm ngoài mốc thời điểm hỏi |
| $\phi_{\text{quote}}$ | `quote` | Câu trích $e$ xuất hiện nguyên văn trong trang $d[k]$ sau chuẩn hóa Unicode NFC và khoảng trắng (có chế độ `VG_QUOTE_MATCH=loose` cho thực nghiệm so sánh trên cùng dòng bảng). | Yêu cầu mở lại trang và chép đúng nguyên văn |
| $\phi_{\text{num}}$ | `num` | Giá trị $v$ với đơn vị $u$ khớp con số trong câu trích $e$ sau khi quy đổi đơn vị (hỗ trợ cả định dạng số Việt Nam `1.234,5`, tiếng Anh `1,234.5`, số âm trong ngoặc và đơn vị khai báo ở đầu bảng). | Yêu cầu chọn câu trích có chứa con số hoặc sửa số theo câu trích |
| $\phi_{\text{ent}}$ | `ent` | Mã doanh nghiệp của tài liệu khớp với slot. | Gợi ý `SEARCH` lại với bộ lọc doanh nghiệp |
| $\phi_{\text{per}}$ | `per` | Kỳ báo cáo của số liệu khớp với kỳ của slot. | Gợi ý `SEARCH` với bộ lọc kỳ hoặc đọc đúng cột kỳ trên trang |
| $\phi_{\text{scope}}$ | `scope` | Phạm vi báo cáo (`consolidated`/hợp nhất hoặc `separate`/riêng) khớp với slot. | Gợi ý `SEARCH` lại với bộ lọc phạm vi |

Điểm tiến độ của một nhận định là tỷ lệ phép kiểm tra đạt $g(c) \in [0, 1]$, và tín hiệu trạng thái $\Phi(s_t)$ là trung bình tiến độ trên các slot của câu hỏi. Các slot dẫn xuất được tính bằng Python khi toàn bộ slot thành phần đã đạt $g = 1$.

## 2. Năm luật mức bản nháp `R1`–`R5` (`rules.py`)

Dùng cho `VerifierGuidedRAGPipeline` và `OracleRetrievalPipeline`. Mỗi vi phạm trả về `action` thuộc `{"re_retrieve", "re_reason", "re_calculate"}` kèm gợi ý truy vấn hoặc bộ lọc Qdrant.

| Luật | Tên cấu hình | Nội dung kiểm tra | Hành động chính |
|---|---|---|---|
| `R1` | `r1_period_entity_scope` | Đối chiếu doanh nghiệp, năm tài chính, quý (`Q1 2023` / `Quý 1 2023`) và phạm vi hợp nhất/riêng của các đoạn trích dẫn với câu hỏi. | `re_retrieve` kèm bộ lọc metadata |
| `R2` | `r2_unit_scale` | Kiểm tra tính nhất quán thang đơn vị (`thousands`/`nghìn`, `millions`/`triệu`, `billions`/`tỷ`, `%`) và tiền tệ (`USD`, `VND`, `EUR`). | `re_reason` |
| `R3` | `r3_numerical_grounding` | Mọi giá trị trong `ExtractedFact` phải xuất hiện trong đoạn `chunk_id` được dẫn (hỗ trợ dấu phẩy, sai số làm tròn và số âm trong ngoặc). | `re_reason` (hoặc `re_retrieve` nếu thiếu đoạn) |
| `R4` | `r4_symbolic_arithmetic` | Tính lại `draft.formula` bằng `calculator.py` (`ast` chỉ cho phép toán tử số học và `abs`, `round`, `min`, `max`, `pow`, `sum`) rồi so với `draft.numeric_answer`. Hỗ trợ tự điền kết quả tính khi chỉ vi phạm `R4`. | `re_calculate` |
| `R5` | `r5_section_note_completeness` | Kiểm tra mọi `chunk_id` trích dẫn có trong tập đã truy hồi, đủ loại báo cáo (`income_statement`, `balance_sheet`, `cash_flow`) và thuyết minh tham chiếu chéo (`Note X` / `Thuyết minh X`). | `re_retrieve` theo `section` / `note_ref` |

Cấu hình bật/tắt từng luật cho ablation đặt tại `configs/verifier_rules.yaml`:

```yaml
r1_period_entity_scope: true
r2_unit_scale: true
r3_numerical_grounding: true
r4_symbolic_arithmetic: true
r5_section_note_completeness: true
relative_tolerance: 0.01
absolute_tolerance: 0.0001
auto_correct_r4_only: true
```

## 3. Giới hạn của luật và cách diễn giải

- `check_per` chấp nhận kỳ khớp metadata hoặc kỳ xuất hiện trong nội dung theo quy tắc phân tích năm và quý. Trên một trang có cả hai cột 2022 và 2023, một số ở cột 2022 vẫn có thể vượt qua phép kiểm tra cho năm 2023.
- `check_num` đối chiếu số trong câu trích. Khi nguồn in số âm, luật có thể chấp nhận cả trị tuyệt đối. Nếu thiếu đơn vị nguồn, phép đối chiếu chỉ xét chữ số. Cần kiểm tra thủ công dấu, thang đo và nhãn dòng trong phân tích lỗi.
- Với slot nguồn, `slot_progress` lấy điểm cao nhất trong các nhận định đã ghi, mặc định 0. Với slot dẫn xuất, điểm bằng tiến độ nhỏ nhất của các toán hạng. Phiên bản hiện tại có thể cho điểm tối đa dù mô hình chọn nhầm công thức.
- `decide` thực hiện kiểm tra cuối độc lập. Thiếu số liệu hợp lệ hoặc công thức không tính được dẫn đến từ chối yếu. Từ chối mạnh phản ánh danh mục tài liệu hiện có và metadata của nó. Một lỗi tách slot hoặc thiếu metadata có thể gây từ chối dù báo cáo thực tế có chứa số liệu.

Khi so sánh, tách tỷ lệ vượt kiểm chứng khỏi độ chính xác theo đáp án chuẩn. Quy tắc chấm số trong [metrics.py](../src/vg_rag/eval/metrics.py) dùng ngưỡng riêng, khác ngưỡng của R4.
