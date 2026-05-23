# Báo Cáo Cá Nhân — Lab Day 08: RAG Pipeline

**Họ và tên:** Dương Phương Thảo
**Vai trò trong nhóm:** Eval Owner / Documentation Owner
**Ngày nộp:** 2026-05-23
**Độ dài yêu cầu:** 500–800 từ

---

## 1. Tôi đã làm gì trong lab này?

Trong lab này, tôi chịu trách nhiệm chính cho Sprint 4 (Evaluation) và phần documentation toàn pipeline.

**Sprint 4 — Eval:**
Tôi implement toàn bộ hệ thống chấm điểm trong `eval.py`. Thay vì dùng single-judge như gợi ý ban đầu, tôi xây dựng **Ensemble LLM-as-Judge** theo kiến trúc Panel of Experts: GPT-4o (OpenAI) + Claude Sonnet 4.6 (Anthropic) + Prometheus-2 (optional qua Together AI). Ba judge từ ba nhà cung cấp khác nhau, aggregate bằng majority vote để triệt tiêu self-preference bias. Tôi cũng implement `score_context_recall()` theo rule-based partial-match (không cần LLM) vì đây là metric đo retrieval quality có ground-truth rõ ràng.

**Documentation:**
Tôi điền đầy đủ `docs/architecture.md` (từ TODO thành tài liệu kỹ thuật hoàn chỉnh) và cập nhật `docs/tuning-log.md` với kết quả scorecard thực tế từ ensemble judge, bao gồm phân tích so sánh single-judge vs ensemble.

Công việc của tôi kết nối với Sprint 1–3 (các bạn khác) bởi vì eval.py gọi `rag_answer()` từ Sprint 2/3 — nếu pipeline chưa chạy, scorecard cũng không chạy được.

---

## 2. Điều tôi hiểu rõ hơn sau lab này

**Concept 1 — Self-Preference Bias trong LLM-as-Judge:**
Trước lab này tôi biết khái niệm này từ paper nhưng chưa thực sự thấy nó xảy ra. Khi chạy thực tế, single-judge `gpt-4o-mini` chấm q04 completeness = 5 (kết luận model abstain đúng), trong khi ensemble GPT-4o + Claude đồng thuận chấm = 3 (phát hiện model lẽ ra phải có thể trả lời được). Lenient bias của model nhỏ bị "overruled" khi có thêm judge mạnh hơn từ provider khác. Đây không phải lý thuyết mà là quan sát thực tế từ 10 test questions.

**Concept 2 — Recall ≠ Relevance trong retrieval:**
Hybrid retrieval có context recall = 5.00 (retrieve đúng source) nhưng answer relevance = 4.60 vì q06. Điều này cho thấy: retrieve đúng source không đảm bảo model dùng đúng thông tin từ source đó. BM25 keyword match "escalation" mang về chunk đúng file nhưng sai section, và model bị confused. Recall đo được hay source nào được retrieve, không đo được chunk nào thực sự được sử dụng đúng.

---

## 3. Điều tôi ngạc nhiên hoặc gặp khó khăn

Điều tôi ngạc nhiên nhất là **q06 — variant thất bại hoàn toàn** vì một lý do không ai trong nhóm dự đoán: từ "escalation" xuất hiện trong cả `sla_p1_2026.txt` (escalation SLA) lẫn `access_control_sop.txt` (escalation cấp quyền khẩn cấp). BM25 trong hybrid không phân biệt được ngữ nghĩa hai loại escalation này — nó chỉ thấy exact keyword match — nên đẩy access_control chunk lên top. Dense embedding hiểu được context "P1" là SLA, nên không bị nhầm. Đây là ví dụ điển hình cho trường hợp hybrid tệ hơn dense: khi corpus có cùng một keyword trong hai domain khác nhau, BM25 gây noise thay vì giúp ích.

Một khó khăn kỹ thuật: Claude Sonnet 4.6 đôi khi trả về empty response trong một số edge case (q09 lần đầu). Tôi phải thêm validation check và retry logic trong `_judge_anthropic()`. Anthropic API không có `response_format=json_object` như OpenAI, nên cần strip markdown fences thủ công từ response.

---

## 4. Phân tích một câu hỏi trong scorecard

**Câu hỏi q04:** "Sản phẩm kỹ thuật số có được hoàn tiền không?"

**Expected answer:** "Không. Sản phẩm thuộc danh mục hàng kỹ thuật số (license key, subscription) là ngoại lệ không được hoàn tiền."

**Thực tế:** Cả baseline lẫn variant đều trả lời "Không đủ dữ liệu trong tài liệu nội bộ để trả lời câu hỏi này." — tức là abstain.

**Vấn đề ở đâu?** Thông tin "sản phẩm kỹ thuật số không được hoàn tiền" CÓ trong `policy/refund-v4.pdf` — nhưng nằm trong section "Ngoại lệ" (exceptions), không phải section chính của chính sách. Khi query là câu hỏi yes/no "có được hoàn tiền không?", dense embedding embed câu hỏi thành vector ngữ nghĩa chung về "refund policy", và top-3 chunks được chọn là chunks về quy trình chính (7 ngày, điều kiện hoàn tiền), không phải chunk về ngoại lệ. Section "Ngoại lệ" có similarity score thấp hơn vì không chứa từ "hoàn tiền" nhiều như section chính.

**Lỗi ở đâu trong pipeline?**
- **Indexing:** Chunk "Ngoại lệ" tồn tại (6 chunks từ refund policy), nhưng section heading "Ngoại lệ" không đủ semantic signal.
- **Retrieval:** Top-3 không bao gồm exceptions chunk. Đây là recall miss ở chunk level, không phải source level (nên context_recall = 5 nhưng completeness = 3).
- **Generation:** Grounded prompt đúng — nếu không có context về exceptions, model đúng khi abstain.

**Variant cải thiện không?** Không — cùng vấn đề. BM25 cũng không giúp vì "kỹ thuật số" không xuất hiện nhiều trong chunk exceptions.

**Fix đề xuất:** Thêm metadata field `content_type: exception/main` khi chunk, hoặc dùng query expansion: "sản phẩm kỹ thuật số" → thêm "license key, subscription, ngoại lệ hoàn tiền" để recall chunk exceptions.

---

## 5. Nếu có thêm thời gian, tôi sẽ làm gì?

**Ưu tiên 1 — Query Expansion cho trường hợp exceptions:**
Scorecard cho thấy q04 (completeness=3) và q07 (completeness=2) đều là trường hợp model không tổng hợp được thông tin từ nhiều chunks hoặc bỏ lỡ chunk phụ. Tôi sẽ implement `transform_query(strategy="expansion")` trong `rag_answer.py`: gọi LLM sinh thêm 2-3 sub-terms từ query (ví dụ: "hoàn tiền kỹ thuật số" → thêm "license key, subscription, ngoại lệ") trước khi retrieve.

**Ưu tiên 2 — Metadata filter theo department:**
q06 thất bại vì cross-domain noise giữa `IT Security` (access_control) và `IT` (SLA). Thêm filter `where={"department": "IT"}` khi query về SLA sẽ loại bỏ noise này. Cần thêm department detection step trước retrieval, hoặc để user specify trong query.

---

*Lưu file tại: `reports/individual/duong_phuong_thao.md`*
