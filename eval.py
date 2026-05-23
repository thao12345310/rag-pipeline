"""
eval.py — Sprint 4: Evaluation & Scorecard
==========================================
Mục tiêu Sprint 4 (60 phút):
  - Chạy 10 test questions qua pipeline
  - Chấm điểm theo 4 metrics: Faithfulness, Relevance, Context Recall, Completeness
  - So sánh baseline vs variant
  - Ghi kết quả ra scorecard

Definition of Done Sprint 4:
  ✓ Demo chạy end-to-end (index → retrieve → answer → score)
  ✓ Scorecard trước và sau tuning
  ✓ A/B comparison: baseline vs variant với giải thích vì sao variant tốt hơn

A/B Rule (từ slide):
  Chỉ đổi MỘT biến mỗi lần để biết điều gì thực sự tạo ra cải thiện.
  Đổi đồng thời chunking + hybrid + rerank + prompt = không biết biến nào có tác dụng.
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from rag_answer import rag_answer

# =============================================================================
# CẤU HÌNH
# =============================================================================

TEST_QUESTIONS_PATH = Path(__file__).parent / "data" / "test_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"

# Cấu hình baseline (Sprint 2)
BASELINE_CONFIG = {
    "retrieval_mode": "dense",
    "top_k_search": 10,
    "top_k_select": 3,
    "use_rerank": False,
    "label": "baseline_dense",
}

# Cấu hình variant (Sprint 3 — điều chỉnh theo lựa chọn của nhóm)
# TODO Sprint 4: Cập nhật VARIANT_CONFIG theo variant nhóm đã implement
VARIANT_CONFIG = {
    "retrieval_mode": "hybrid",   # Hoặc "dense" nếu chỉ đổi rerank
    "top_k_search": 10,
    "top_k_select": 3,
    "use_rerank": True,           # Hoặc False nếu variant là hybrid không rerank
    "label": "variant_hybrid_rerank",
}


# =============================================================================
# SCORING FUNCTIONS
# 4 metrics từ slide: Faithfulness, Answer Relevance, Context Recall, Completeness
# =============================================================================

def _judge_openai(prompt: str) -> Dict[str, Any]:
    """GPT-4o judge — stronger than gpt-4o-mini, reduces lenient bias."""
    import json as _json, os
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=256,
        response_format={"type": "json_object"},
    )
    return _json.loads(response.choices[0].message.content)


def _judge_anthropic(prompt: str) -> Dict[str, Any]:
    """Claude Sonnet 4.6 judge — cross-provider to cancel self-preference bias."""
    import json as _json, os
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        temperature=0,
        messages=[{"role": "user", "content": prompt + "\n\nRespond with valid JSON only."}],
    )
    raw = response.content[0].text.strip() if response.content else ""
    if not raw:
        raise ValueError("Claude returned empty response")
    # Strip markdown fences if present
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    return _json.loads(raw.strip())


def _judge_prometheus(prompt: str) -> Optional[Dict[str, Any]]:
    """
    Prometheus-2 judge (open-source evaluation model) via Together AI.
    Requires TOGETHER_API_KEY. Skips gracefully if key not set.

    Prometheus-2 is fine-tuned specifically for LLM evaluation tasks —
    less self-preference bias than GPT/Claude on their own outputs.
    Alternative: run locally via HuggingFace (prometheus-eval/prometheus-7b-v2.0).
    M-Prometheus (multilingual variant) is better for Vietnamese/mixed-language corpora.
    """
    import os, json as _json
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI  # Together AI exposes an OpenAI-compatible endpoint
        client = OpenAI(api_key=api_key, base_url="https://api.together.xyz/v1")
        response = client.chat.completions.create(
            model="prometheus-eval/prometheus-7b-v2.0",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=256,
        )
        return _json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"  [Prometheus-2 skipped: {e}]")
        return None


def _ensemble_judge(prompt: str) -> Dict[str, Any]:
    """
    Panel of Experts: GPT-4o + Claude Sonnet 4.6 + Prometheus-2 (optional).

    Giải quyết Self-Preference Bias: mỗi model có xu hướng ưu ái output của chính
    mình (hoặc output cùng nhà cung cấp). Ensemble nhiều provider triệt tiêu bias đó.

    Aggregation: majority vote (điểm xuất hiện nhiều nhất).
    Nếu không có majority (3 điểm khác nhau), dùng median làm fallback.
    """
    from collections import Counter

    judges_results: List[tuple] = []

    # Judge 1: GPT-4o
    try:
        r = _judge_openai(prompt)
        judges_results.append(("gpt-4o", int(r["score"]), r.get("reason", "")))
    except Exception as e:
        print(f"  [GPT-4o judge error: {e}]")

    # Judge 2: Claude Sonnet 4.6
    try:
        r = _judge_anthropic(prompt)
        judges_results.append(("claude-sonnet-4-6", int(r["score"]), r.get("reason", "")))
    except Exception as e:
        print(f"  [Claude judge error: {e}]")

    # Judge 3: Prometheus-2 (optional — skips if TOGETHER_API_KEY not set)
    r3 = _judge_prometheus(prompt)
    if r3:
        try:
            judges_results.append(("prometheus-2", int(r3["score"]), r3.get("reason", "")))
        except Exception:
            pass

    if not judges_results:
        return {"score": None, "reason": "All judges failed", "judges": []}

    scores = [s for _, s, _ in judges_results]
    counts = Counter(scores)
    max_count = max(counts.values())
    majority_candidates = [s for s, c in counts.items() if c == max_count]

    if len(majority_candidates) == 1:
        final_score = majority_candidates[0]
        method = "majority_vote"
    else:
        # Tie (e.g. 3 different scores) — median as fallback
        final_score = round(sum(scores) / len(scores))
        method = "median_fallback"

    judge_details = [{"model": m, "score": s, "reason": r} for m, s, r in judges_results]
    score_summary = " | ".join(f"{m}={s}" for m, s, _ in judges_results)

    return {
        "score": final_score,
        "reason": f"[{method}] {score_summary}",
        "method": method,
        "judges": judge_details,
    }


def score_faithfulness(
    answer: str,
    chunks_used: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Faithfulness: Câu trả lời có bám đúng chứng cứ đã retrieve không?

    Thang điểm 1-5:
      5: Mọi thông tin trong answer đều có trong retrieved chunks
      4: Gần như hoàn toàn grounded, 1 chi tiết nhỏ chưa chắc chắn
      3: Phần lớn grounded, một số thông tin có thể từ model knowledge
      2: Nhiều thông tin không có trong retrieved chunks
      1: Câu trả lời không grounded, phần lớn là model bịa
    """
    if not answer or answer.startswith("ERROR") or answer == "PIPELINE_NOT_IMPLEMENTED":
        return {"score": None, "notes": "Pipeline error — không chấm được"}

    context_text = "\n\n".join(c.get("text", "") for c in chunks_used)
    prompt = f"""You are an evaluation judge. Given the retrieved context and a model answer, rate faithfulness on a scale of 1-5.

Faithfulness measures: Does every claim in the answer appear in the retrieved context? The model should NOT use prior knowledge.

Scale:
5 = Every statement is directly supported by the context
4 = Almost fully grounded, one minor uncertain detail
3 = Mostly grounded, some info may come from model knowledge
2 = Several claims not found in context
1 = Answer is largely hallucinated / not from context

Special case: If the answer says "Không đủ dữ liệu" (abstain) and the context does not contain the answer, score = 5 (correct abstain is faithful).

Retrieved context:
{context_text[:2000]}

Model answer:
{answer}

Respond with JSON only: {{"score": <int 1-5>, "reason": "<one sentence>"}}"""

    try:
        result = _ensemble_judge(prompt)
        return {"score": result["score"], "notes": result.get("reason", ""), "judges": result.get("judges", [])}
    except Exception as e:
        return {"score": None, "notes": f"Judge error: {e}"}


def score_answer_relevance(
    query: str,
    answer: str,
) -> Dict[str, Any]:
    """
    Answer Relevance: Answer có trả lời đúng câu hỏi người dùng hỏi không?

    Thang điểm 1-5:
      5: Answer trả lời trực tiếp và đầy đủ câu hỏi
      4: Trả lời đúng nhưng thiếu vài chi tiết phụ
      3: Trả lời có liên quan nhưng chưa đúng trọng tâm
      2: Trả lời lạc đề một phần
      1: Không trả lời câu hỏi
    """
    if not answer or answer.startswith("ERROR") or answer == "PIPELINE_NOT_IMPLEMENTED":
        return {"score": None, "notes": "Pipeline error — không chấm được"}

    prompt = f"""You are an evaluation judge. Rate how well the answer addresses the user's question, on a scale of 1-5.

Answer Relevance measures: Does the answer directly address the core of the question?

Scale:
5 = Directly and fully answers the question
4 = Answers correctly but missing a minor detail
3 = Somewhat relevant but misses the main point
2 = Partially off-topic
1 = Does not answer the question

Special case: If the question asks about something truly not in the corpus and the answer says "Không đủ dữ liệu" (correct abstain), score = 5.

Question: {query}

Answer: {answer}

Respond with JSON only: {{"score": <int 1-5>, "reason": "<one sentence>"}}"""

    try:
        result = _ensemble_judge(prompt)
        return {"score": result["score"], "notes": result.get("reason", ""), "judges": result.get("judges", [])}
    except Exception as e:
        return {"score": None, "notes": f"Judge error: {e}"}


def score_context_recall(
    chunks_used: List[Dict[str, Any]],
    expected_sources: List[str],
) -> Dict[str, Any]:
    """
    Context Recall: Retriever có mang về đủ evidence cần thiết không?
    Câu hỏi: Expected source có nằm trong retrieved chunks không?

    Đây là metric đo retrieval quality, không phải generation quality.

    Cách tính đơn giản:
        recall = (số expected source được retrieve) / (tổng số expected sources)

    Ví dụ:
        expected_sources = ["policy/refund-v4.pdf", "sla-p1-2026.pdf"]
        retrieved_sources = ["policy/refund-v4.pdf", "helpdesk-faq.md"]
        recall = 1/2 = 0.5

    TODO Sprint 4:
    1. Lấy danh sách source từ chunks_used
    2. Kiểm tra xem expected_sources có trong retrieved sources không
    3. Tính recall score
    """
    if not expected_sources:
        # Câu hỏi không có expected source (ví dụ: "Không đủ dữ liệu" cases)
        return {"score": None, "recall": None, "notes": "No expected sources"}

    retrieved_sources = {
        c.get("metadata", {}).get("source", "")
        for c in chunks_used
    }

    # TODO: Kiểm tra matching theo partial path (vì source paths có thể khác format)
    found = 0
    missing = []
    for expected in expected_sources:
        # Kiểm tra partial match (tên file)
        expected_name = expected.split("/")[-1].replace(".pdf", "").replace(".md", "")
        matched = any(expected_name.lower() in r.lower() for r in retrieved_sources)
        if matched:
            found += 1
        else:
            missing.append(expected)

    recall = found / len(expected_sources) if expected_sources else 0

    return {
        "score": round(recall * 5),  # Convert to 1-5 scale
        "recall": recall,
        "found": found,
        "missing": missing,
        "notes": f"Retrieved: {found}/{len(expected_sources)} expected sources" +
                 (f". Missing: {missing}" if missing else ""),
    }


def score_completeness(
    query: str,
    answer: str,
    expected_answer: str,
) -> Dict[str, Any]:
    """
    Completeness: Answer có thiếu điều kiện ngoại lệ hoặc bước quan trọng không?
    Câu hỏi: Answer có bao phủ đủ thông tin so với expected_answer không?

    Thang điểm 1-5:
      5: Answer bao gồm đủ tất cả điểm quan trọng trong expected_answer
      4: Thiếu 1 chi tiết nhỏ
      3: Thiếu một số thông tin quan trọng
      2: Thiếu nhiều thông tin quan trọng
      1: Thiếu phần lớn nội dung cốt lõi

    LLM-as-Judge: so sánh answer vs expected_answer.
    """
    if not answer or answer.startswith("ERROR") or answer == "PIPELINE_NOT_IMPLEMENTED":
        return {"score": None, "notes": "Pipeline error — không chấm được"}
    if not expected_answer:
        return {"score": None, "notes": "No expected answer to compare"}

    prompt = f"""You are an evaluation judge. Compare the model answer against the expected answer and rate completeness on a scale of 1-5.

Completeness measures: Does the model answer cover all the key points in the expected answer?

Scale:
5 = All key points from expected answer are present
4 = Missing one minor detail
3 = Missing some important information
2 = Missing much of the important content
1 = Missing most of the core content

Special case: If expected answer says the information is not available and the model also says "Không đủ dữ liệu", score = 5.

Question: {query}

Expected answer: {expected_answer}

Model answer: {answer}

Respond with JSON only: {{"score": <int 1-5>, "missing_points": ["<point1>", ...], "reason": "<one sentence>"}}"""

    try:
        result = _ensemble_judge(prompt)
        notes = result.get("reason", "")
        return {"score": result["score"], "notes": notes, "judges": result.get("judges", [])}
    except Exception as e:
        return {"score": None, "notes": f"Judge error: {e}"}


# =============================================================================
# SCORECARD RUNNER
# =============================================================================

def run_scorecard(
    config: Dict[str, Any],
    test_questions: Optional[List[Dict]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Chạy toàn bộ test questions qua pipeline và chấm điểm.

    Args:
        config: Pipeline config (retrieval_mode, top_k, use_rerank, ...)
        test_questions: List câu hỏi (load từ JSON nếu None)
        verbose: In kết quả từng câu

    Returns:
        List scorecard results, mỗi item là một row

    TODO Sprint 4:
    1. Load test_questions từ data/test_questions.json
    2. Với mỗi câu hỏi:
       a. Gọi rag_answer() với config tương ứng
       b. Chấm 4 metrics
       c. Lưu kết quả
    3. Tính average scores
    4. In bảng kết quả
    """
    if test_questions is None:
        with open(TEST_QUESTIONS_PATH, "r", encoding="utf-8") as f:
            test_questions = json.load(f)

    results = []
    label = config.get("label", "unnamed")

    print(f"\n{'='*70}")
    print(f"Chạy scorecard: {label}")
    print(f"Config: {config}")
    print('='*70)

    for q in test_questions:
        question_id = q["id"]
        query = q["question"]
        expected_answer = q.get("expected_answer", "")
        expected_sources = q.get("expected_sources", [])
        category = q.get("category", "")

        if verbose:
            print(f"\n[{question_id}] {query}")

        # --- Gọi pipeline ---
        try:
            result = rag_answer(
                query=query,
                retrieval_mode=config.get("retrieval_mode", "dense"),
                top_k_search=config.get("top_k_search", 10),
                top_k_select=config.get("top_k_select", 3),
                use_rerank=config.get("use_rerank", False),
                verbose=False,
            )
            answer = result["answer"]
            chunks_used = result["chunks_used"]

        except NotImplementedError:
            answer = "PIPELINE_NOT_IMPLEMENTED"
            chunks_used = []
        except Exception as e:
            answer = f"ERROR: {e}"
            chunks_used = []

        # --- Chấm điểm ---
        faith = score_faithfulness(answer, chunks_used)
        relevance = score_answer_relevance(query, answer)
        recall = score_context_recall(chunks_used, expected_sources)
        complete = score_completeness(query, answer, expected_answer)

        row = {
            "id": question_id,
            "category": category,
            "query": query,
            "answer": answer,
            "expected_answer": expected_answer,
            "faithfulness": faith["score"],
            "faithfulness_notes": faith["notes"],
            "relevance": relevance["score"],
            "relevance_notes": relevance["notes"],
            "context_recall": recall["score"],
            "context_recall_notes": recall["notes"],
            "completeness": complete["score"],
            "completeness_notes": complete["notes"],
            "config_label": label,
        }
        results.append(row)

        if verbose:
            print(f"  Answer: {answer[:100]}...")
            print(f"  Faithful: {faith['score']} | Relevant: {relevance['score']} | "
                  f"Recall: {recall['score']} | Complete: {complete['score']}")

    # Tính averages (bỏ qua None)
    for metric in ["faithfulness", "relevance", "context_recall", "completeness"]:
        scores = [r[metric] for r in results if r[metric] is not None]
        avg = sum(scores) / len(scores) if scores else None
        print(f"\nAverage {metric}: {avg:.2f}" if avg else f"\nAverage {metric}: N/A (chưa chấm)")

    return results


# =============================================================================
# A/B COMPARISON
# =============================================================================

def compare_ab(
    baseline_results: List[Dict],
    variant_results: List[Dict],
    output_csv: Optional[str] = None,
) -> None:
    """
    So sánh baseline vs variant theo từng câu hỏi và tổng thể.

    TODO Sprint 4:
    Điền vào bảng sau để trình bày trong báo cáo:

    | Metric          | Baseline | Variant | Delta |
    |-----------------|----------|---------|-------|
    | Faithfulness    |   ?/5    |   ?/5   |  +/?  |
    | Answer Relevance|   ?/5    |   ?/5   |  +/?  |
    | Context Recall  |   ?/5    |   ?/5   |  +/?  |
    | Completeness    |   ?/5    |   ?/5   |  +/?  |

    Câu hỏi cần trả lời:
    - Variant tốt hơn baseline ở câu nào? Vì sao?
    - Biến nào (chunking / hybrid / rerank) đóng góp nhiều nhất?
    - Có câu nào variant lại kém hơn baseline không? Tại sao?
    """
    metrics = ["faithfulness", "relevance", "context_recall", "completeness"]

    print(f"\n{'='*70}")
    print("A/B Comparison: Baseline vs Variant")
    print('='*70)
    print(f"{'Metric':<20} {'Baseline':>10} {'Variant':>10} {'Delta':>8}")
    print("-" * 55)

    for metric in metrics:
        b_scores = [r[metric] for r in baseline_results if r[metric] is not None]
        v_scores = [r[metric] for r in variant_results if r[metric] is not None]

        b_avg = sum(b_scores) / len(b_scores) if b_scores else None
        v_avg = sum(v_scores) / len(v_scores) if v_scores else None
        delta = (v_avg - b_avg) if (b_avg and v_avg) else None

        b_str = f"{b_avg:.2f}" if b_avg else "N/A"
        v_str = f"{v_avg:.2f}" if v_avg else "N/A"
        d_str = f"{delta:+.2f}" if delta else "N/A"

        print(f"{metric:<20} {b_str:>10} {v_str:>10} {d_str:>8}")

    # Per-question comparison
    print(f"\n{'Câu':<6} {'Baseline F/R/Rc/C':<22} {'Variant F/R/Rc/C':<22} {'Better?':<10}")
    print("-" * 65)

    b_by_id = {r["id"]: r for r in baseline_results}
    for v_row in variant_results:
        qid = v_row["id"]
        b_row = b_by_id.get(qid, {})

        b_scores_str = "/".join([
            str(b_row.get(m, "?")) for m in metrics
        ])
        v_scores_str = "/".join([
            str(v_row.get(m, "?")) for m in metrics
        ])

        # So sánh đơn giản
        b_total = sum(b_row.get(m, 0) or 0 for m in metrics)
        v_total = sum(v_row.get(m, 0) or 0 for m in metrics)
        better = "Variant" if v_total > b_total else ("Baseline" if b_total > v_total else "Tie")

        print(f"{qid:<6} {b_scores_str:<22} {v_scores_str:<22} {better:<10}")

    # Export to CSV
    if output_csv:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = RESULTS_DIR / output_csv
        combined = baseline_results + variant_results
        if combined:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=combined[0].keys())
                writer.writeheader()
                writer.writerows(combined)
            print(f"\nKết quả đã lưu vào: {csv_path}")


# =============================================================================
# REPORT GENERATOR
# =============================================================================

def generate_scorecard_summary(results: List[Dict], label: str) -> str:
    """
    Tạo báo cáo tóm tắt scorecard dạng markdown.

    TODO Sprint 4: Cập nhật template này theo kết quả thực tế của nhóm.
    """
    metrics = ["faithfulness", "relevance", "context_recall", "completeness"]
    averages = {}
    for metric in metrics:
        scores = [r[metric] for r in results if r[metric] is not None]
        averages[metric] = sum(scores) / len(scores) if scores else None

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    md = f"""# Scorecard: {label}
Generated: {timestamp}

## Summary

| Metric | Average Score |
|--------|--------------|
"""
    for metric, avg in averages.items():
        avg_str = f"{avg:.2f}/5" if avg else "N/A"
        md += f"| {metric.replace('_', ' ').title()} | {avg_str} |\n"

    md += "\n## Per-Question Results\n\n"
    md += "| ID | Category | Faithful | Relevant | Recall | Complete | Notes |\n"
    md += "|----|----------|----------|----------|--------|----------|-------|\n"

    for r in results:
        md += (f"| {r['id']} | {r['category']} | {r.get('faithfulness', 'N/A')} | "
               f"{r.get('relevance', 'N/A')} | {r.get('context_recall', 'N/A')} | "
               f"{r.get('completeness', 'N/A')} | {r.get('faithfulness_notes', '')[:50]} |\n")

    return md


# =============================================================================
# MAIN — Chạy evaluation
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Sprint 4: Evaluation & Scorecard")
    print("=" * 60)

    # Kiểm tra test questions
    print(f"\nLoading test questions từ: {TEST_QUESTIONS_PATH}")
    try:
        with open(TEST_QUESTIONS_PATH, "r", encoding="utf-8") as f:
            test_questions = json.load(f)
        print(f"Tìm thấy {len(test_questions)} câu hỏi")

        # In preview
        for q in test_questions[:3]:
            print(f"  [{q['id']}] {q['question']} ({q['category']})")
        print("  ...")

    except FileNotFoundError:
        print("Không tìm thấy file test_questions.json!")
        test_questions = []

    # --- Chạy Baseline ---
    print("\n--- Chạy Baseline ---")
    print("Lưu ý: Cần hoàn thành Sprint 2 trước khi chạy scorecard!")
    try:
        baseline_results = run_scorecard(
            config=BASELINE_CONFIG,
            test_questions=test_questions,
            verbose=True,
        )

        # Save scorecard
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        baseline_md = generate_scorecard_summary(baseline_results, "baseline_dense")
        scorecard_path = RESULTS_DIR / "scorecard_baseline.md"
        scorecard_path.write_text(baseline_md, encoding="utf-8")
        print(f"\nScorecard lưu tại: {scorecard_path}")

    except NotImplementedError:
        print("Pipeline chưa implement. Hoàn thành Sprint 2 trước.")
        baseline_results = []

    # --- Chạy Variant ---
    print("\n--- Chạy Variant ---")
    try:
        variant_results = run_scorecard(
            config=VARIANT_CONFIG,
            test_questions=test_questions,
            verbose=True,
        )
        variant_md = generate_scorecard_summary(variant_results, VARIANT_CONFIG["label"])
        variant_path = RESULTS_DIR / "scorecard_variant.md"
        variant_path.write_text(variant_md, encoding="utf-8")
        print(f"\nScorecard lưu tại: {variant_path}")
    except NotImplementedError:
        print("Pipeline chưa implement variant.")
        variant_results = []

    # --- A/B Comparison ---
    if baseline_results and variant_results:
        compare_ab(
            baseline_results,
            variant_results,
            output_csv="ab_comparison.csv",
        )
