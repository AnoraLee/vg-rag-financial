# Phương pháp luận và đề xuất cải tiến VG-RAG

## 1. Vấn đề nghiên cứu

Một tác tử có thể tìm đúng trang rồi dùng sai đại lượng. Trong [lượt baseline](experiment_log.md), 85/193 câu sai đã có đủ đoạn chuẩn trong danh sách truy hồi. Tỷ lệ này là 44,0% **trong nhóm sai**. Nếu đổi mẫu số sang toàn bộ câu truy hồi đủ, 85/173 câu vẫn sai (49,1%). Đây là hai đại lượng khác nhau. Cả hai đều chưa xác định được lỗi do đọc bảng, do lập công thức hay do cách chấm.

Khóa luận khảo sát hai quyết định của tác tử. Thứ nhất, khi nào cần lấy thêm bằng chứng hoặc sửa nhận định? Thứ hai, với số lần gọi hữu hạn, mỗi bước nên sinh bao nhiêu hành động để lựa chọn?

## 2. Vị trí trong nghiên cứu về Agentic RAG

| Công trình | Ý tưởng liên quan | Cách đối chiếu trong khóa luận |
|---|---|---|
| [ReAct, Yao và cộng sự](https://arxiv.org/abs/2210.03629) | Đan xen suy luận và hành động để thu nhận quan sát mới | Bản ReAct của dự án dùng cùng slot và công cụ với VG-RAG, sinh một hành động mỗi bước và kiểm chứng cuối lượt. |
| [Self-RAG, Asai và cộng sự](https://arxiv.org/abs/2310.11511) | Học truy hồi và tự đánh giá qua các token phản tư | VG-RAG dùng sáu phép kiểm tra có thể truy vết. Preset self_eval dùng LLM chấm nhận định, không tái lập quy trình huấn luyện Self-RAG. |
| [Corrective RAG, Yan và cộng sự](https://arxiv.org/abs/2401.15884) | Đánh giá chất lượng tài liệu truy hồi để chọn hành động tiếp theo | VG-RAG đánh giá từng số liệu kèm trích dẫn. HiREC trong dự án là đối chứng riêng về chọn tài liệu và trang. |

Agentic RAG là nhóm phương pháp. Đóng góp cần đánh giá ở đây là cách dùng kết quả kiểm chứng để điều phối hành động trong bài toán tài chính. Các đối chứng dùng chung môi trường của dự án nên kết quả chỉ mô tả những bản triển khai này.

## 3. Phương pháp đang có

Với câu hỏi q và kho tài liệu D, mô hình sinh tập slot S và chỉ định slot trả lời. Slot nguồn mô tả chỉ tiêu, doanh nghiệp, kỳ và phạm vi. Slot dẫn xuất chứa công thức. Mỗi nhận định đề xuất một giá trị, đơn vị, trang và trích dẫn cho một slot nguồn.

Gọi g(c) là số [phép kiểm tra](verifier_rules_spec.md) đạt chia cho sáu. Tiến độ ρ của slot nguồn là g lớn nhất trong các nhận định đã ghi, bằng 0 nếu chưa có. Với slot dẫn xuất, ρ là tiến độ nhỏ nhất của các toán hạng. Điểm Φ là trung bình ρ trên S. Điểm này đo mức đáp ứng luật, không ước lượng xác suất đáp án đúng.

Ví dụ minh họa với hai slot doanh thu và một slot tăng trưởng, nếu hai số nguồn đạt lần lượt 6/6 và 5/6 thì Φ = (1 + 5/6 + 5/6)/3 = 8/9. Tác tử cần sửa nhận định thứ hai. Khi cả hai số đạt, chương trình tính công thức. Nếu doanh thu kỳ trước bằng 0, phép chia vẫn thất bại dù Φ = 1.

Mỗi bước, tác tử sinh N ứng viên rồi chọn một hành động hợp lệ có Φ giả định cao nhất. Tìm kiếm và mở trang tạo thêm quan sát nhưng không trực tiếp tăng Φ. Chính sách hiện tại ưu tiên ứng viên xuất hiện trước khi hòa điểm. [Kiến trúc](architecture.md) mô tả kiểm tra cuối, điều kiện dừng và trace.

## 4. Đề xuất thử nghiệm phân bổ số ứng viên theo tiến độ

**Trạng thái** — Giả thuyết cho RQ3, đã có preset CLI `vg_rag_adaptive` trong bản phát hành này, **chưa có điểm benchmark** và chưa có bằng chứng cải thiện thực nghiệm. T6/N3 chỉ thực hiện tối đa sáu hành động. Một câu cần tìm kiếm một lần rồi ghi sáu số riêng biệt đã cần tối thiểu bảy hành động. Ngược lại, sinh một ứng viên duy nhất ở mọi bước khiến tác tử không thể chọn giữa nhiều đề xuất.

Đặt B = 18 lần gọi sau khi tách slot. Trước bước t, b là số lần gọi còn lại và u là số slot nguồn chưa có nhận định đạt. Thử chính sách sau với bộ kiểm chứng tất định.

1. Dừng khi b = 0 hoặc đạt điều kiện dừng hiện hành.
2. Chọn mức mong muốn k = 2 ở bước đầu hoặc khi bước trước tìm thấy trang mới hay tăng Φ. Nếu cả hai đều không xảy ra, đặt k = 3 để thử thêm phương án.
3. Đặt N = min(k, max(1, b − u)). Sinh N ứng viên, trừ N khỏi b và thực hiện một hành động theo chính sách hiện có. Nếu b ≤ u, dành một lần gọi cho bước hiện tại. Khi đó không còn bảo đảm đủ lượt để hoàn tất.
4. Lưu b, u, N, số trang mới và Φ trước/sau trong trace. Chỉ dùng trạng thái tác tử quan sát được. Không đọc đáp án hoặc bằng chứng chuẩn khi chọn N.

Ví dụ, còn 5 lần gọi và 4 số nguồn chưa đạt thì chỉ sinh 1 ứng viên. Nếu còn 8 lần gọi cho 2 số và vừa có một bước không tiến triển, sinh 3 ứng viên. Rủi ro là một lần OPEN hữu ích có thể chưa làm tăng Φ, khiến bước sau tốn thêm chi phí. Cần đếm cả các lần tăng N không dẫn đến tiến bộ.

## 5. Thiết kế đánh giá

| Phép thử | Biến thay đổi | Câu hỏi cần trả lời |
|---|---|---|
| Baseline, Single-pass slots, ReAct, HiREC, VG-RAG | Toàn bộ chiến lược | Phương pháp nào có kết quả tốt hơn trong cùng môi trường? |
| VG-RAG bật và tắt phản hồi bằng `--no-feedback` | Tắt thông báo lỗi và đổi cách hiển thị từ nhận định đã xác minh sang nhận định gần nhất | Toàn bộ thông tin phản hồi giúp sửa bao nhiêu câu? |
| T6/N3, T9/N2, T18/N1 và `vg_rag_adaptive` | Phân bổ 18 lần gọi sau tách slot | Câu nhiều slot có bớt hết ngân sách không? |
| Đề xuất với k cố định bằng 2, vẫn giữ phần dự trữ | Chỉ bỏ tăng k khi không tiến triển | Lợi ích đến từ dự trữ hay từ sinh thêm ứng viên? |

Chốt trước danh sách [202 câu](data_pipeline.md), cùng một gói corpus/chỉ mục đóng băng (như gói lưu trữ baseline `721b1fa97a98`, kiểm toán bằng `scripts/17_audit_benchmark.py`), cấu hình retriever, phiên bản mô hình, tham số sinh, quy tắc chấm và số lần lặp. Không trộn kết quả giữa gói `721b1fa97a98` và bản dựng FinQA mới (đã lọc câu chỉ chứa dấu câu) nếu chưa chạy lại baseline trên cùng bản dựng mới. Dùng cùng một bản phân rã đã lưu cho thí nghiệm cô lập chính sách. Nếu chạy toàn luồng, ghi riêng số lần tách lại và báo cáo cả biến thiên giữa các lượt. Tách slot có thể mất hai lần gọi. Tổng tối đa khi đó là 20. Chỉ so thời gian trực tiếp trên cùng phần cứng.

**Chỉ số chính** là chênh lệch Acc trên từng cặp ID. Tính đúng bằng `math.isclose` với ngưỡng tương đối 0,02 và tuyệt đối 0,05 theo [mã chấm](../src/vg_rag/eval/metrics.py). Báo cáo số đúng, sai, từ chối, độ phủ, SelAcc, recall bằng chứng, số lần gọi và thời gian mỗi câu. Nếu không trả lời câu nào, SelAcc không xác định. Không gộp lỗi thực thi vào từ chối.

**Độ bất định** — Lập ma trận chuyển trạng thái đúng, sai, từ chối giữa hai lượt. Với so sánh chính giữa chính sách đề xuất và T9/N2, lấy mẫu lại theo cặp ID trong từng bộ 10.000 lần, giữ số câu mỗi bộ và tính khoảng phân vị 95% cho chênh lệch Acc. Nếu nhiều câu cùng báo cáo, kiểm tra độ nhạy bằng lấy mẫu theo báo cáo. Khoảng này phản ánh biến thiên lấy mẫu trên tập đã chọn, chưa bao gồm biến thiên do sinh ngẫu nhiên.

**Điều kiện diễn giải** — Nếu số câu sai giảm nhưng số câu đúng không tăng, báo cáo sự chuyển dịch sang từ chối. Phân tích riêng trường hợp đúng chuyển thành sai hoặc từ chối. Không kết luận cơ chế kiểm chứng có tác dụng riêng từ so sánh hai hệ thống thay đổi đồng thời nhiều thành phần, và không suy diễn mức tăng điểm chưa có số đo thực nghiệm. Tập đã dùng để thiết kế cần được ghi rõ trong [lộ trình](thesis_roadmap.md).
