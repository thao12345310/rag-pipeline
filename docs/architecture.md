# Architecture — RAG Pipeline (Day 08 Lab)

> Ngày hoàn thành: 2026-05-23

## 1. Tổng quan kiến trúc

```
[Raw Docs (.txt)]
    ↓
[index.py: Preprocess → Chunk → Embed → Store]
    ↓
[ChromaDB Vector Store (cosine similarity)]
    ↓
[rag_answer.py: Query → Retrieve (Dense/Sparse/Hybrid) → Select → Generate]
    ↓
[Grounded Answer + Citation [1][2][3]]
```

**Mô tả ngắn gọn:**
Nhóm xây dựng một RAG pipeline nội bộ phục vụ nhân viên IT/CS/HR tra cứu chính sách và quy trình công ty. Hệ thống index 5 tài liệu nội bộ (30 chunks), hỗ trợ dense và hybrid retrieval, sinh câu trả lời có citation từ LLM với grounded prompt bắt buộc abstain khi không đủ thông tin.

---

## 2. Indexing Pipeline (Sprint 1)

### Tài liệu được index
| File | Nguồn | Department | Số chunk |
|------|-------|-----------|---------|
| `policy_refund_v4.txt` | policy/refund-v4.pdf | CS | 6 |
| `sla_p1_2026.txt` | support/sla-p1-2026.pdf | IT | 5 |
| `access_control_sop.txt` | it/access-control-sop.md | IT Security | 8 |
| `it_helpdesk_faq.txt` | support/helpdesk-faq.md | IT | 6 |
| `hr_leave_policy.txt` | hr/leave-policy-2026.pdf | HR | 5 |
| **Tổng** | | | **30** |

### Quyết định chunking
| Tham số | Giá trị | Lý do |
|---------|---------|-------|
| Chunk size | 400 tokens (~1600 chars) | Đủ dài để giữ ngữ cảnh điều khoản, không quá dài gây "lost in the middle" |
| Overlap | 80 tokens (~320 chars) | Tránh cắt giữa điều khoản liền mạch |
| Chunking strategy | Section heading–based (`=== ... ===`) + paragraph fallback | Tài liệu có cấu trúc rõ ràng theo section; tách theo section giữ nguyên ngữ nghĩa từng phần |
| Metadata fields | source, section, department, effective_date, access | Phục vụ filter theo phòng ban, freshness (effective_date), citation chính xác |

### Preprocess
- Extract metadata từ header lines (`Source:`, `Department:`, `Effective Date:`, `Access:`)
- Normalize khoảng trắng (`\n{3,}` → `\n\n`)
- **Bug fix (Sprint 3):** `preprocess_document()` ban đầu nuốt dòng `"Ghi chú: Tài liệu này trước đây có tên..."` vì thiếu `else` clause. Thêm `else: content_lines.append(line)` → alias được index, dense và hybrid đều tìm ra.

### Embedding model
- **Model**: `text-embedding-3-small` (OpenAI)
- **Vector store**: ChromaDB PersistentClient
- **Similarity metric**: Cosine distance (ChromaDB hnsw:space=cosine)

---

## 3. Retrieval Pipeline (Sprint 2 + 3)

### Baseline (Sprint 2)
| Tham số | Giá trị |
|---------|---------|
| Strategy | Dense (embedding similarity) |
| Top-k search | 10 |
| Top-k select | 3 |
| Rerank | Không |

### Variant (Sprint 3) — Hybrid + Rerank
| Tham số | Giá trị | Thay đổi so với baseline |
|---------|---------|------------------------|
| Strategy | Hybrid (Dense + BM25 via RRF) | dense → hybrid |
| Top-k search | 10 | không đổi |
| Top-k select | 3 | không đổi |
| RRF weights | dense=0.6, sparse=0.4 | mới |
| Rerank | top-k truncation (pass-through) | use_rerank=True flag bật |
| Query transform | Không | không đổi |

**Lý do chọn variant này:**
Corpus có 2 loại nội dung: (a) văn bản tự nhiên (policy, FAQ, quy trình) và (b) ký hiệu/mã ngắn (`P1`, `P2`, `Level 3`, `ERR-403-AUTH`). Dense embedding giỏi ngữ nghĩa nhưng yếu exact keyword. BM25 ngược lại. Hybrid RRF (`score = 0.6×1/(60+rank_dense) + 0.4×1/(60+rank_sparse)`) kết hợp cả hai — phù hợp theo slide "corpus có cả câu tự nhiên VÀ mã lỗi, điều khoản."

### Hybrid RRF — luồng chi tiết
```
Query
 ├─→ retrieve_dense()   → top-10 dense chunks (cosine similarity)
 └─→ retrieve_sparse()  → top-10 BM25 chunks (exact keyword)
        ↓
 Reciprocal Rank Fusion:
   score(doc) = 0.6 × 1/(60 + rank_dense) + 0.4 × 1/(60 + rank_sparse)
        ↓
 Sort by RRF score → top-10 merged → select top-3
```

---

## 4. Generation (Sprint 2)

### Grounded Prompt Template
```
You are a grounded QA assistant. Answer ONLY using the provided context below.
Rules:
1. If the context does not explicitly contain the answer, respond exactly:
   "Không đủ dữ liệu trong tài liệu nội bộ để trả lời câu hỏi này."
2. Do NOT use any prior knowledge or inference beyond what is written.
3. Cite sources using brackets like [1], [2] when the context supports your answer.
4. Keep your answer concise and factual.
5. Respond in the same language as the question.

Question: {query}

Context:
[1] {source} | {section} | score={score}
{chunk_text}
[2] ...

Answer:
```

### LLM Configuration
| Tham số | Giá trị |
|---------|---------|
| Model | gpt-4o-mini |
| Temperature | 0 (output ổn định cho eval) |
| Max tokens | 512 |

---

## 5. Evaluation (Sprint 4)

### Ensemble LLM-as-Judge (Panel of Experts)

Giải quyết Self-Preference Bias bằng cách dùng nhiều judge từ nhiều nhà cung cấp:

| Judge | Model | Provider | Vai trò |
|-------|-------|----------|---------|
| Judge 1 | GPT-4o | OpenAI | Primary judge, stronger than gpt-4o-mini |
| Judge 2 | Claude Sonnet 4.6 | Anthropic | Cross-provider, cancels OpenAI self-preference |
| Judge 3 | Prometheus-2 (optional) | Together AI / HuggingFace | Open-source eval model, fine-tuned cho scoring |

**Aggregation:** Majority vote; fallback median nếu 3 điểm khác nhau.

| Metric | Cách chấm | Thang |
|--------|-----------|-------|
| Faithfulness | Ensemble: answer có grounded trong retrieved chunks? | 1–5 |
| Answer Relevance | Ensemble: answer có trả lời đúng question? | 1–5 |
| Context Recall | Rule-based: expected_sources ⊆ retrieved_sources? (partial match) | 0–5 |
| Completeness | Ensemble: answer có đủ key points so với expected_answer? | 1–5 |

### Scorecard kết quả (10 câu hỏi)
| Metric | Baseline (dense) | Variant (hybrid) | Delta |
|--------|-----------------|-----------------|-------|
| Faithfulness | 4.80/5 | 4.70/5 | −0.10 |
| Answer Relevance | 5.00/5 | 4.60/5 | −0.40 |
| Context Recall | 5.00/5 | 5.00/5 | 0.00 |
| Completeness | 4.00/5 | 3.70/5 | −0.30 |

**Verdict: Baseline (dense) thắng variant (hybrid) trên ensemble judge.** Nguyên nhân: hybrid keyword "escalation" cross-domain confusion ở q06.

---

## 6. Failure Mode Checklist

| Failure Mode | Triệu chứng | Cách kiểm tra |
|-------------|-------------|---------------|
| Index lỗi | Retrieve về docs cũ / sai version | `inspect_metadata_coverage()` trong index.py |
| Chunking tệ | Chunk cắt giữa điều khoản | `list_chunks()` và đọc text preview |
| Retrieval lỗi | Không tìm được expected source | `score_context_recall()` trong eval.py |
| Generation lỗi | Answer không grounded / bịa | `score_faithfulness()` trong eval.py |
| Token overload | Context quá dài → lost in the middle | Kiểm tra độ dài context_block |
| Judge bias | LLM judge chấm abstain = 5 kể cả khi model nên trả lời được | Đọc thủ công các case abstain |

---

## 7. Diagram

```mermaid
graph LR
    A[User Query] --> B[Query Embedding\ntext-embedding-3-small]
    A --> BM[BM25 Tokenize]
    B --> C[ChromaDB\nCosine Search top-10]
    BM --> D[BM25 Score top-10]
    C --> E[RRF Fusion\n0.6×dense + 0.4×sparse]
    D --> E
    E --> F[Top-3 Chunks]
    F --> G[Build Context Block\nwith citation index]
    G --> H[Grounded Prompt]
    H --> I[gpt-4o-mini\ntemp=0]
    I --> J[Answer + Citations]
```
