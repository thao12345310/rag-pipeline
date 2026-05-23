"""eval_ragas.py — Chạy RAGAS evaluation trên golden_dataset.csv.

Pipeline:
  1. Load golden_dataset.csv
  2. Với mỗi câu hỏi, gọi rag_answer() để lấy model response + retrieved chunks
  3. Build RAGAS EvaluationDataset
  4. Chấm 4 metric: Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
  5. Lưu kết quả ra results/ragas_scorecard.csv và results/ragas_summary.md

Run:
  python eval_ragas.py                # chạy hết 65 câu
  python eval_ragas.py --limit 10     # chỉ chạy 10 câu đầu (smoke test)
  python eval_ragas.py --types factual,tricky   # lọc theo type
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
DATASET_PATH = ROOT / "data" / "golden_dataset.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def collect_samples(df: pd.DataFrame, retrieval_mode: str, top_k_search: int, top_k_select: int, use_rerank: bool) -> list[dict]:
    """Chạy pipeline cho từng câu hỏi, trả về list samples cho RAGAS."""
    from rag_answer import rag_answer

    samples = []
    n = len(df)
    for i, row in enumerate(df.itertuples(index=False), 1):
        qid = row.id
        question = row.question
        ground_truth = row.ground_truth

        print(f"[{i}/{n}] {qid}: {question[:60]}...", flush=True)

        try:
            result = rag_answer(
                query=question,
                retrieval_mode=retrieval_mode,
                top_k_search=top_k_search,
                top_k_select=top_k_select,
                use_rerank=use_rerank,
                verbose=False,
            )
            answer = result["answer"]
            chunks_used = result["chunks_used"]
        except Exception as e:
            print(f"  ERROR: {e}")
            answer = f"ERROR: {e}"
            chunks_used = []

        retrieved_contexts = [c.get("text", "") for c in chunks_used] or [""]

        samples.append({
            "id": qid,
            "user_input": question,
            "response": answer,
            "retrieved_contexts": retrieved_contexts,
            "reference": ground_truth,
            "type": row.type,
            "category": row.category,
            "difficulty": row.difficulty,
        })

    return samples


def run_ragas(samples: list[dict]) -> pd.DataFrame:
    """Run RAGAS evaluation on the collected samples."""
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", temperature=0)
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small")
    )

    # Strip metadata fields RAGAS doesn't need
    ragas_samples = [
        {
            "user_input": s["user_input"],
            "response": s["response"],
            "retrieved_contexts": s["retrieved_contexts"],
            "reference": s["reference"],
        }
        for s in samples
    ]
    dataset = EvaluationDataset.from_list(ragas_samples)

    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        ContextPrecision(),
        ContextRecall(),
    ]

    print(f"\nRunning RAGAS on {len(samples)} samples × {len(metrics)} metrics...")
    print(f"Judge LLM: gpt-4o-mini | Embedding: text-embedding-3-small\n")

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        show_progress=True,
    )

    df = result.to_pandas()
    # Attach metadata columns
    df["id"] = [s["id"] for s in samples]
    df["type"] = [s["type"] for s in samples]
    df["category"] = [s["category"] for s in samples]
    df["difficulty"] = [s["difficulty"] for s in samples]
    return df


def write_summary(df: pd.DataFrame, out_md: Path, config_label: str) -> None:
    metric_cols = [c for c in df.columns if c in {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}]

    lines = [
        f"# RAGAS Scorecard — {config_label}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Total samples: {len(df)}",
        "",
        "## Overall averages",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for m in metric_cols:
        avg = df[m].dropna().mean()
        lines.append(f"| {m} | {avg:.3f} |")

    if "type" in df.columns:
        lines.extend(["", "## By question type", "", "| Type | N | " + " | ".join(metric_cols) + " |", "|" + "---|" * (2 + len(metric_cols))])
        for t, sub in df.groupby("type"):
            row = f"| {t} | {len(sub)} | " + " | ".join(f"{sub[m].dropna().mean():.3f}" for m in metric_cols) + " |"
            lines.append(row)

    if "difficulty" in df.columns:
        lines.extend(["", "## By difficulty", "", "| Difficulty | N | " + " | ".join(metric_cols) + " |", "|" + "---|" * (2 + len(metric_cols))])
        for d, sub in df.groupby("difficulty"):
            row = f"| {d} | {len(sub)} | " + " | ".join(f"{sub[m].dropna().mean():.3f}" for m in metric_cols) + " |"
            lines.append(row)

    lines.extend(["", "## Per-question scores", "", "| id | type | difficulty | " + " | ".join(metric_cols) + " |", "|" + "---|" * (3 + len(metric_cols))])
    for _, r in df.iterrows():
        scores = " | ".join(f"{r[m]:.3f}" if pd.notna(r[m]) else "N/A" for m in metric_cols)
        lines.append(f"| {r['id']} | {r['type']} | {r['difficulty']} | {scores} |")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Run only first N samples (smoke test)")
    parser.add_argument("--types", type=str, default=None, help="Comma-separated types to keep (factual,ambiguous,tricky,out-of-context)")
    parser.add_argument("--retrieval-mode", default="dense", choices=["dense", "hybrid"])
    parser.add_argument("--top-k-search", type=int, default=10)
    parser.add_argument("--top-k-select", type=int, default=3)
    parser.add_argument("--use-rerank", action="store_true")
    parser.add_argument("--label", default="baseline_dense", help="Config label for output files")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set in .env", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    if args.types:
        wanted = {t.strip() for t in args.types.split(",")}
        df = df[df["type"].isin(wanted)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)

    print(f"Loaded {len(df)} samples from {DATASET_PATH.name}")
    print(f"Config: mode={args.retrieval_mode} top_k_search={args.top_k_search} top_k_select={args.top_k_select} rerank={args.use_rerank}")
    print()

    samples = collect_samples(
        df,
        retrieval_mode=args.retrieval_mode,
        top_k_search=args.top_k_search,
        top_k_select=args.top_k_select,
        use_rerank=args.use_rerank,
    )

    result_df = run_ragas(samples)

    out_csv = RESULTS_DIR / f"ragas_scorecard_{args.label}.csv"
    out_md = RESULTS_DIR / f"ragas_summary_{args.label}.md"

    result_df.to_csv(out_csv, index=False, quoting=csv.QUOTE_ALL)
    write_summary(result_df, out_md, args.label)

    print(f"\n=== RAGAS DONE ===")
    print(f"CSV : {out_csv}")
    print(f"MD  : {out_md}")
    print()
    print("Overall averages:")
    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if m in result_df.columns:
            avg = result_df[m].dropna().mean()
            print(f"  {m:<22} {avg:.3f}")


if __name__ == "__main__":
    main()
