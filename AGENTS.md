# AGENTS.md — Codex CLI + Antigravity Workflow

Dự án `vg-rag-financial` dùng quy trình phân vai hai agent:
- **Codex CLI**: Kiến trúc sư, lập kế hoạch, điều phối và kiểm duyệt độc lập (Orchestrator / Verifier).
- **Antigravity (`antigravity_code` MCP tool)**: Agent tạo/sửa code (Implementer).

## Quy trình chuẩn khi triển khai tính năng hoặc sửa bug

1. **Phân tích & Lập kế hoạch (Codex)**:
   - Đọc các file liên quan trong `src/vg_rag/`, `tests/`, `configs/`, `scripts/`.
   - Xác định rõ phạm vi file cần tạo/sửa, hành vi mong đợi, ràng buộc và tiêu chí nghiệm thu.
   - Khi người dùng yêu cầu giao việc qua Antigravity (hoặc với các thay đổi code không tầm thường), **không** tự viết code triển khai trực tiếp — hãy giao cho Antigravity qua MCP tool `antigravity_code`.

2. **Giao việc cho Antigravity (`antigravity_code`)**:
   - Gọi tool `antigravity_code` với:
     - `model`: `"gemini-4-carbon-medium"`
     - `cwd`: `"d:/university_subject/graduation_thesis/vg-rag-financial"`
     - `mode`: `"auto"` (hoặc `"accept-edits"` nếu chỉ muốn sửa file, `"plan"` nếu chỉ cần khảo sát/lập kế hoạch)
     - `prompt`: Đặc tả đầy đủ (danh sách file được phép sửa, yêu cầu kỹ thuật, edge cases, không phá vỡ API hiện có).
   - Luôn nhắc trong `prompt`: **không** chạy `git commit`, `git push`, hoặc các lệnh git phá hủy lịch sử.
   - Ghi lại `conversation_id` trả về từ Antigravity để dùng lại khi cần sửa lỗi theo vòng lặp.

3. **Verify độc lập (Codex)**:
   - Chạy `git status` và `git diff` để kiểm tra:
     - Logic, edge cases, kiểu dữ liệu và xử lý lỗi.
     - Không sửa lan ngoài phạm vi, không lỡ đụng vào file dữ liệu/secret (`.env`, `data/`, `storage/`, `outputs/`).
   - Chạy kiểm tra chất lượng và test thực tế của dự án:
     - `uv run ruff check .`
     - `uv run pytest tests/<file_lien_quan>.py` (và `uv run pytest` đầy đủ khi thay đổi rộng).

4. **Vòng lặp sửa lỗi (tối đa 3 vòng)**:
   - Nếu lint/test fail hoặc review phát hiện lỗi, gọi lại `antigravity_code` với `conversation_id` đã lưu (hoặc `continue_session: true`), truyền nguyên văn lỗi/traceback và yêu cầu sửa cụ thể.
   - Quay lại bước 3 sau mỗi vòng.
   - Nếu quá 3 vòng vẫn chưa đạt, dừng lại và báo cáo rõ nguyên nhân + trạng thái `git diff` cho người dùng.

## Phạm vi thực nghiệm và kết quả Colab

- Khi người dùng yêu cầu benchmark, dùng toàn bộ tập cố định. Baseline gồm 302 câu. Mỗi phương pháp theo slot dùng 202 câu trên FinanceBench, FinQA và LOFin. FinanceBench luôn dùng `numeric` đủ 52 ID. Không đề xuất một lượt chạy giới hạn trước khi chạy đầy đủ.
- Khi người dùng yêu cầu kiểm tra kết quả Colab, chạy `uv run python scripts/18_results.py` từ gốc kho mã. Ghi rõ thư mục nguồn đã đọc. Kiểm tra lượt so sánh bằng `--comparison` kèm 12 ký tự đầu của commit. Nếu có nhiều lượt, phân biệt theo mã commit, không gộp các thư mục.
- Xem [quy trình nhận kết quả](docs/results_workflow.md) trước khi yêu cầu người dùng tải dữ liệu. Chỉ cập nhật bảng trong `thesis/tables/results.tex` từ lượt đủ ID và đã chấm lại thành công. Không dùng các tệp `*.partial.csv` để kết luận.

## Ghi chú
- Có thể gọi `antigravity_models` khi cần xem danh sách model Antigravity CLI hỗ trợ để truyền vào tham số `model` của `antigravity_code`.
- Luôn báo cáo trung thực kết quả lệnh test/lint đã chạy thực tế.
