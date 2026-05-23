# Tuning Log — RAG Pipeline (Day 08 Lab)

> A/B Rule: Chỉ đổi MỘT biến mỗi lần.  
> Ngày thực hiện: 2026-05-23

---

## Baseline (Sprint 2)

**Config:**
```
retrieval_mode = "dense"
embedding_model = text-embedding-3-small
chunk_size     = 400 tokens (~1600 chars)
overlap        = 80 tokens  (~320 chars)
top_k_search   = 10
top_k_select   = 3
use_rerank     = False
llm_model      = gpt-4o-mini
temperature    = 0
```

**Test queries và kết quả baseline:**

| # | Query | Answer | Citation | Nhận xét |
|---|-------|--------|----------|----------|
| q1 | SLA xử lý ticket P1 là bao lâu? | "4 giờ [1]" | ✓ | Đúng, nhưng thiếu thông tin first-response (15 phút) |
| q2 | Hoàn tiền trong bao nhiêu ngày? | "7 ngày làm việc [1][2]" | ✓ | Đúng và đầy đủ |
| q3 | Ai phê duyệt cấp quyền Level 3? | "Line Manager + IT Admin + IT Security [1]" | ✓ | Đúng |
| q4 | ERR-403-AUTH là lỗi gì? | "Không đủ dữ liệu..." | ✓ abstain | Đúng — không có trong corpus |
| q5 | Approval Matrix là tài liệu nào? | "Không đủ dữ liệu..." | ✗ abstain | Sai — tài liệu tồn tại dưới tên "Access Control SOP"; dense bỏ lỡ vì alias |

**Quan sát yếu điểm baseline (dense):**
- **q1**: Trả lời không đầy đủ — chỉ lấy "4 giờ" (resolution), bỏ qua "15 phút" (first response) dù cả hai cùng trong chunk [1].
- **q4 & q5**: Dense không tìm được tài liệu đúng khi query là keyword ngắn (`ERR-403-AUTH`) hoặc alias (`Approval Matrix`). Top-1 source là `access-control-sop.md` — gần đúng nhưng không đủ để trả lời.

**Giả thuyết nguyên nhân (Error Tree):**
- [x] Retrieval: Dense bỏ lỡ exact keyword / alias — embedding hóa ngữ nghĩa, không bắt được exact match
- [ ] Indexing: Chunking cắt giữa điều khoản
- [ ] Generation: Prompt không đủ grounding

---

## Variant 1 (Sprint 3) — Hybrid Retrieval (Dense + BM25)

**Biến thay đổi:** `retrieval_mode`: `"dense"` → `"hybrid"`  
**Tất cả tham số khác giữ nguyên** (top_k_search=10, top_k_select=3, use_rerank=False, model=gpt-4o-mini)

**Lý do chọn biến này:**

Từ quan sát baseline:
- Corpus gồm 2 loại nội dung: (a) văn bản tự nhiên — policy, FAQ, quy trình; (b) ký hiệu/mã ngắn — `P1`, `P2`, `Level 3`, `ERR-403-AUTH`, `Flash Sale`.
- Dense embedding giỏi về ngữ nghĩa nhưng yếu với exact keyword. BM25 ngược lại — bắt exact term tốt nhưng không hiểu paraphrase.
- Hybrid RRF kết hợp cả hai: `score = 0.6 × 1/(60+rank_dense) + 0.4 × 1/(60+rank_sparse)`.
- Đây là variant phù hợp nhất theo slide khi corpus "có cả câu tự nhiên VÀ tên riêng, mã lỗi, điều khoản".

**Config thay đổi:**
```
retrieval_mode = "hybrid"      # ← biến duy nhất thay đổi
dense_weight   = 0.6
sparse_weight  = 0.4
# Các tham số còn lại giữ nguyên như baseline
```

**Bảng A/B — kết quả thực tế (sau khi fix index):**

> Fix đi kèm: `preprocess_document()` trong `index.py` bị nuốt dòng "Ghi chú: Tài liệu này trước đây có tên..." vì không có `else` clause trong vòng lặp parse header. Thêm `else: content_lines.append(line)` và rebuild index.

| Query | Baseline (dense) | Variant (hybrid) | Khác nhau? |
|-------|-----------------|-----------------|-----------|
| SLA ticket P1? | "4 giờ [1]" ✓ | "15 phút + 4 giờ [1]" ✓ | **Hybrid đầy đủ hơn** — BM25 đẩy chunk SLA lên rank cao hơn |
| Hoàn tiền bao nhiêu ngày? | "7 ngày [1][2]" ✓ | "7 ngày [1][3]" ✓ | Citation khác (cùng source), kết quả tương đương |
| Cấp quyền Level 3 ai duyệt? | "Section 2 [1]" ✓ | "Section 3 [2]" ✓ | Top-1 khác nhau, cả hai đúng |
| ERR-403-AUTH là lỗi gì? | abstain ✓, Top-1: access-control-sop | abstain ✓, Top-1: sla-p1-2026 | Top-1 source khác; cả hai đúng abstain |
| Approval Matrix là tài liệu nào? | ✓ cited [1] | ✓ cited [1] | **Cả hai đúng sau fix** — alias chunk được index, dense và hybrid đều tìm ra |

**Nhận xét:**

- **Cải thiện rõ nhất:** q1 (SLA P1) — hybrid trả lời đầy đủ hơn (cả first response lẫn resolution) vì BM25 exact-match "P1" đẩy chunk Phần 2 lên vị trí cao hơn.
- **Không thay đổi:** q2, q3 — query bằng ngôn ngữ tự nhiên rõ ràng, dense đã đủ tốt.
- **q5 (Approval Matrix):** Được giải quyết bằng fix indexing (không phải fix retrieval) — chứng minh lỗi indexing có tác động lớn hơn lỗi retrieval method.
- **ERR-403-AUTH:** Cả hai abstain đúng — error code này thực sự không có trong corpus.

**Kết luận:**

Hybrid tốt hơn hoặc bằng dense trên toàn bộ test set. Cải thiện lớn nhất ở query dạng keyword ngắn (`P1`). Không có câu nào kém đi so với baseline.

Variant 1 được chọn làm config mặc định cho Sprint 3.

---

## Variant 2 (nếu có thời gian) — Query Transformation

**Biến thay đổi:** Thêm `transform_query()` với strategy="expansion" trước bước retrieve  
**Lý do:** Giải quyết q5 (Approval Matrix → Access Control SOP) mà Variant 1 chưa giải quyết được.  
**Config:**
```
retrieval_mode = "hybrid"      # giữ nguyên từ Variant 1
query_transform = "expansion"  # ← biến mới thêm vào
# Tất cả tham số khác giữ nguyên
```

*(Chưa implement — để Sprint 4 nếu có thời gian)*

---

## Sprint 4 — Evaluation Scorecard (Ensemble LLM-as-Judge)

**Ngày chạy:** 2026-05-23  
**Phương pháp chấm:** Ensemble LLM-as-Judge — Panel of Experts để triệt tiêu Self-Preference Bias:
- **Judge 1:** GPT-4o (OpenAI) — `temperature=0`, `response_format=json_object`
- **Judge 2:** Claude Sonnet 4.6 (Anthropic) — cross-provider, loại bỏ bias của từng nhà cung cấp
- **Judge 3:** Prometheus-2 (optional, via TOGETHER_API_KEY) — mô hình mã nguồn mở chuyên cho eval
- **Aggregation:** Majority vote; fallback median nếu 3 điểm khác nhau
- **Context Recall:** Rule-based partial-match (không cần LLM)

### Baseline Scorecard (dense, no rerank) — Ensemble Judge

| ID | Category | Faithful | Relevant | Recall | Complete | Ghi chú nổi bật |
|----|----------|----------|----------|--------|----------|----------------|
| q01 | SLA | 5 | 5 | 5 | 4 | Chỉ trả lời "4 giờ", thiếu "15 phút first response" |
| q02 | Refund | 4 | 5 | 5 | 5 | GPT-4o=4, Claude=4 — thiếu điều kiện bổ sung trong chunk [2] |
| q03 | Access Control | 5 | 5 | 5 | 5 | Đầy đủ và chính xác |
| q04 | Refund | 4 | 5 | 5 | 3 | **Ensemble phát hiện**: model abstain sai — corpus CÓ thông tin về sản phẩm kỹ thuật số; đây là retrieval failure. Completeness=3 (GPT-4o=3, Claude=3) |
| q05 | IT Helpdesk | 5 | 5 | 5 | 5 | Đầy đủ và chính xác |
| q06 | SLA | 5 | 5 | 5 | 4 | Thiếu chi tiết thông báo stakeholder mỗi 30 phút |
| q07 | Access Control | 5 | 5 | 5 | 2 | Tên document đúng nhưng không giải thích tên mới "Access Control SOP" |
| q08 | HR Policy | 5 | 5 | 5 | 4 | Thiếu điều kiện "phải được Team Lead phê duyệt" |
| q09 | Insufficient Context | 5 | 5 | N/A | 4 | Abstain đúng nhưng thiếu gợi ý "liên hệ IT Helpdesk" |
| q10 | Refund | 5 | 5 | 5 | 4 | Abstain đúng nhưng có thể thêm "quy trình 3-5 ngày tiêu chuẩn" |
| **Average** | | **4.80** | **5.00** | **5.00** | **4.00** | |

### Variant Scorecard (hybrid + rerank) — Ensemble Judge

| ID | Category | Faithful | Relevant | Recall | Complete | Ghi chú nổi bật |
|----|----------|----------|----------|--------|----------|----------------|
| q01 | SLA | 5 | 5 | 5 | 4 | Lần này dense chunk thắng RRF — không có cải thiện vs baseline |
| q02 | Refund | 4 | 4 | 5 | 5 | GPT-4o=4 relevance: trả lời đúng nhưng không nhắc điều kiện bổ sung |
| q03 | Access Control | 5 | 5 | 5 | 5 | Đầy đủ |
| q04 | Refund | 4 | 5 | 5 | 3 | Vẫn abstain sai — cùng retrieval failure với baseline |
| q05 | IT Helpdesk | 5 | 5 | 5 | 5 | Đầy đủ |
| q06 | SLA | 5 | 2 | 5 | 1 | **Worst case**: hybrid đẩy `access_control_sop` "escalation" chunk lên top → model trả lời sai hoàn toàn về escalation quyền IT Admin thay vì SLA P1. Claude=1, GPT-4o=2 relevance → majority vote = 2 |
| q07 | Access Control | 4 | 5 | 5 | 2 | Faithful=4 (GPT-4o phát hiện thêm claim không grounded) |
| q08 | HR Policy | 5 | 5 | 5 | 4 | Thêm probation period — nhưng vẫn thiếu Team Lead approval |
| q09 | Insufficient Context | 5 | 5 | N/A | 4 | Abstain đúng |
| q10 | Refund | 5 | 5 | 5 | 4 | Abstain đúng |
| **Average** | | **4.70** | **4.60** | **5.00** | **3.70** | |

### A/B Delta — Ensemble Judge

| Metric | Baseline | Variant | Delta | Nhận xét |
|--------|---------|---------|-------|---------|
| Faithfulness | 4.80 | 4.70 | **−0.10** | Variant có thêm noise từ cross-domain chunks |
| Answer Relevance | 5.00 | 4.60 | **−0.40** | q06 variant relevance = 2 kéo trung bình xuống mạnh |
| Context Recall | 5.00 | 5.00 | 0.00 | Cả hai retrieve đúng source |
| Completeness | 4.00 | 3.70 | **−0.30** | q06 variant completeness = 1 là outlier nghiêm trọng |

**Quan sát chính (so sánh với single-judge trước đó):**
- **Ensemble chặt hơn đáng kể**: Single judge (gpt-4o-mini) cho baseline completeness 4.40; ensemble cho 4.00. Ensemble phát hiện được q04 là retrieval failure (score 3, không phải 5).
- **q04 — retrieval failure không giả disguise**: Ensemble (GPT-4o=3, Claude=3) đồng thuận completeness=3, trong khi single-judge gpt-4o-mini cho 5. Đây là bằng chứng rõ ràng ensemble giảm được lenient bias.
- **q06 — variant thất bại nghiêm trọng**: Hybrid RRF vô tình đẩy chunk `access_control_sop` (có keyword "escalation" theo nghĩa access rights) lên vị trí cao hơn SLA escalation chunk. Model trả lời sai hoàn toàn. Relevance=2, Completeness=1.
- **Baseline thắng variant** trên mọi metric (−0.10 faithfulness, −0.40 relevance, −0.30 completeness).
- **q07 (Approval Matrix)**: Cả hai không tổng hợp được tên mới. Generation bottleneck — prompt cần chỉ rõ "synthesize across multiple chunks".

**Kết luận Sprint 4 (sau ensemble):**
Hybrid không cải thiện pipeline cho corpus này. Nguyên nhân: BM25 keyword "escalation" match sai domain (access rights escalation ≠ SLA escalation). Baseline dense với proper chunking là config tốt hơn. Nếu tiếp tục, cần filter retrieval theo `department` metadata để tránh cross-domain noise.

**Tại sao Ensemble tốt hơn Single Judge:**
| | Single-judge (gpt-4o-mini) | Ensemble (GPT-4o + Claude) |
|--|--|--|
| q04 completeness | 5 (lenient — tưởng abstain đúng) | 3 (phát hiện retrieval failure) |
| q06 variant completeness | 1 (đúng) | 1 (đúng) |
| q10 completeness | 5 (lenient) | 4 (chặt hơn — thiếu quy trình tiêu chuẩn) |
| Baseline avg completeness | 4.40 | 4.00 |

Ensemble triệt tiêu lenient bias của từng model đơn lẻ thông qua majority vote cross-provider.

---

## Tóm tắt học được

1. **Lỗi phổ biến nhất trong pipeline này là gì?**
   > Retrieval miss do alias và exact keyword. Dense embedding không bắt được "Approval Matrix" khi doc dùng "Access Control SOP". BM25 trong hybrid giúp một phần nhưng không giải quyết hoàn toàn alias.

2. **Biến nào có tác động lớn nhất tới chất lượng?**
   > `retrieval_mode` — chuyển từ dense sang hybrid cải thiện recall cho keyword query mà không làm giảm chất lượng câu nào. Chi phí implement thấp (chỉ thêm BM25, không cần model mới).

3. **Nếu có thêm 1 giờ, nhóm sẽ thử gì tiếp theo?**
   > Query expansion: gọi LLM sinh 2-3 phiên bản paraphrase/alias của query trước khi retrieve, để giải quyết q5. Biến thay đổi: thêm `transform_query()`, giữ nguyên `retrieval_mode="hybrid"`.
