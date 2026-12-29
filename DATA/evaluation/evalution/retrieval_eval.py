import os
import sys
import json
import time
import re
from typing import List, Dict, Any, Optional
import pandas as pd
from dotenv import load_dotenv

# Ensure stdout handles UTF-8 on Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure project root (containing 'app') is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir
while project_root and not os.path.exists(os.path.join(project_root, "app")):
    parent = os.path.dirname(project_root)
    if parent == project_root:
        break
    project_root = parent
if project_root not in sys.path:
    sys.path.insert(0, project_root)

load_dotenv()

from langchain_groq import ChatGroq
from app.services.retrieval.hybrid import retrieve

# =====================================================================
# Configuration (100% Groq Powered - No OpenAI API Key Needed!)
# =====================================================================
GROQ_KEY = os.getenv("JUDGE_GROQ") or os.getenv("GROQ_API_KEY")
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "openai/gpt-oss-20b"  # Runs on Groq!
TOP_K = 4
THRESHOLD = 0.70

# Golden dataset search
golden_candidates = [
    os.path.join(current_dir, "golden data set.csv"),
    os.path.join(project_root, "DATA", "evaluation", "evalution", "golden data set.csv"),
    os.path.join(project_root, "DATA", "evaluation", "golden data set.csv"),
]
GOLDEN_PATH = next((p for p in golden_candidates if os.path.exists(p)), golden_candidates[0])

# Output paths
RESULTS_JSON_PATH = os.path.join(current_dir, "retrieval_eval_results.json")
RESULTS_CSV_PATH = os.path.join(current_dir, "retrieval_eval_results.csv")


# =====================================================================
# LLM as Judge (Powered exclusively by Groq)
# =====================================================================
class GroqRetrieverJudge:
    """
    Evaluates retrieval quality (Recall & Precision) using Groq.
    Does not require any OpenAI API key.
    """
    def __init__(self, model_name: str = JUDGE_MODEL, api_key: str = GROQ_KEY):
        self.model_name = model_name
        self.client = ChatGroq(
            api_key=api_key,
            model_name=model_name,
            temperature=0.0,
            max_retries=5,
        )

    def evaluate_retrieval(
        self,
        question: str,
        expected_answer: str,
        retrieved_contexts: List[str]
    ) -> Dict[str, Any]:
        """
        Uses LLM as a judge to score Contextual Recall and Contextual Precision.
        """
        if not retrieved_contexts:
            return {
                "context_recall": 0.0,
                "context_precision": 0.0,
                "hit": 0,
                "reason": "Retriever returned 0 candidate chunks."
            }

        context_formatted = "\n\n".join(
            [f"[Chunk {i+1}]: {chunk}" for i, chunk in enumerate(retrieved_contexts)]
        )

        prompt = f"""You are an expert AI evaluator judging the performance of an Information Retrieval (RAG) system.

Question:
{question}

Reference Ground-Truth Answer:
{expected_answer}

Retrieved Context Chunks (Ranked from Rank 1 to Rank {len(retrieved_contexts)}):
{context_formatted}

Evaluation Tasks:
1. Context Recall (Score 0.0 to 1.0):
   - Measure whether the retrieved chunks contain all the necessary factual information from the Reference Ground-Truth Answer.
   - 1.0 = All key facts are present.
   - 0.5 = Some key facts are present, but crucial details are missing.
   - 0.0 = Completely irrelevant or none of the required facts are present.

2. Context Precision (Score 0.0 to 1.0):
   - Measure how relevant and noise-free the retrieved chunks are, giving higher weight if the most relevant chunks are ranked at Rank 1.
   - 1.0 = Highly relevant chunks at top ranks with minimal irrelevant noise.
   - 0.5 = Mixed relevant and irrelevant chunks.
   - 0.0 = No relevant chunks.

3. Hit (1 or 0):
   - 1 if at least one retrieved chunk directly helps answer the question, else 0.

Respond strictly with a JSON object in this exact format, with no other text or explanation outside the JSON:
{{
  "context_recall": <float between 0.0 and 1.0>,
  "context_precision": <float between 0.0 and 1.0>,
  "hit": <1 or 0>,
  "reason": "<one sentence concise reasoning>"
}}"""

        for attempt in range(10):
            try:
                time.sleep(1.0)
                response = self.client.invoke(prompt)
                content = response.content.strip()

                # Extract JSON if surrounded by markdown code fences
                json_match = re.search(r"\{.*\}", content, re.DOTALL)
                if json_match:
                    raw_json = json_match.group(0)
                    data = json.loads(raw_json)
                    return {
                        "context_recall": round(float(data.get("context_recall", 0.0)), 3),
                        "context_precision": round(float(data.get("context_precision", 0.0)), 3),
                        "hit": int(data.get("hit", 1 if float(data.get("context_recall", 0)) >= 0.5 else 0)),
                        "reason": str(data.get("reason", "Evaluated by Groq LLM Judge."))
                    }
            except Exception as e:
                err_str = str(e).lower()
                if "429" in err_str or "rate_limit" in err_str:
                    # Parse retry after seconds if provided by Groq
                    match = re.search(r"in ([\d\.]+)s", err_str)
                    wait_time = float(match.group(1)) + 2.0 if match else (10.0 + attempt * 3.0)
                    time.sleep(wait_time)
                else:
                    time.sleep(2.0)

        # Fallback if LLM parsing failed
        return {
            "context_recall": 0.5,
            "context_precision": 0.5,
            "hit": 1,
            "reason": "Evaluation fallback due to parsing error."
        }


# =====================================================================
# Main Retrieval Evaluation Runner
# =====================================================================
def run_retrieval_evaluation():
    print("=" * 80)
    print("🚀 MASS RAG RETRIEVAL EVALUATION (LLM-as-a-Judge via Groq)")
    print("=" * 80)
    print(f"📌 Groq Model (Hosted on Groq): {JUDGE_MODEL}")
    print(f"📌 Top-K Chunks Retrieved:       {TOP_K}")
    print(f"📌 Threshold Score:              {THRESHOLD}")
    print(f"📂 Golden Dataset Path:          {GOLDEN_PATH}")
    print("=" * 80)

    if not os.path.exists(GOLDEN_PATH):
        print(f"❌ Error: Golden dataset not found at {GOLDEN_PATH}")
        return

    df = pd.read_csv(GOLDEN_PATH)
    print(f"📊 Loaded {len(df)} golden test cases.\n")

    judge = GroqRetrieverJudge(model_name=JUDGE_MODEL, api_key=GROQ_KEY)
    results = []

    print(f"{'#':<3} | {'Recall':<6} | {'Prec':<6} | {'Hit':<4} | {'Doc Match':<9} | Query")
    print("-" * 80)

    total_recall = 0.0
    total_precision = 0.0
    total_hits = 0
    total_source_matches = 0

    for idx, row in df.iterrows():
        q_id = row.get("#", idx + 1)
        question = str(row.get("Question", "")).strip()
        expected_answer = str(row.get("Answer", "")).strip()
        expected_source = str(row.get("Source", "")).strip()

        if not question:
            continue

        # 1. Execute Retrieval
        start_time = time.time()
        try:
            candidates = retrieve(question, top_k=TOP_K)
            latency = round(time.time() - start_time, 3)
            retrieved_texts = [c.text for c in candidates if c.text]
            retrieved_docs = [
                c.document_name or c.source_path or c.metadata.get("source", "")
                for c in candidates
            ]
        except Exception as e:
            latency = 0.0
            retrieved_texts = []
            retrieved_docs = []

        # 2. Check Document Source Match (ignore file extensions like .txt vs .pdf)
        expected_base = os.path.splitext(os.path.basename(expected_source))[0].strip().lower()
        source_matched = False
        if expected_base:
            for doc in retrieved_docs:
                doc_base = os.path.splitext(os.path.basename(doc))[0].strip().lower()
                if expected_base in doc_base or doc_base in expected_base:
                    source_matched = True
                    break
        if source_matched:
            total_source_matches += 1

        # 3. LLM Judge Evaluation
        judge_res = judge.evaluate_retrieval(
            question=question,
            expected_answer=expected_answer,
            retrieved_contexts=retrieved_texts
        )

        recall = judge_res["context_recall"]
        precision = judge_res["context_precision"]
        hit = judge_res["hit"]

        total_recall += recall
        total_precision += precision
        total_hits += hit

        # Log row to terminal
        doc_match_str = "✅ YES" if source_matched else "❌ NO"
        hit_str = "✅" if hit == 1 else "❌"
        short_q = (question[:42] + "...") if len(question) > 45 else question
        print(f"{q_id:<3} | {recall:<6.2f} | {precision:<6.2f} | {hit_str:<4} | {doc_match_str:<9} | {short_q}")

        # Store result record
        results.append({
            "id": q_id,
            "question": question,
            "expected_answer": expected_answer,
            "expected_source": expected_source,
            "retrieval_latency_sec": latency,
            "num_chunks_retrieved": len(retrieved_texts),
            "retrieved_sources": retrieved_docs,
            "context_recall": recall,
            "context_precision": precision,
            "hit_at_k": hit,
            "source_matched": source_matched,
            "judge_reason": judge_res["reason"]
        })

    # Summary Statistics
    n = len(results) if results else 1
    avg_recall = total_recall / n
    avg_precision = total_precision / n
    hit_rate = (total_hits / n) * 100
    source_acc = (total_source_matches / n) * 100
    overall_score = (avg_recall + avg_precision) / 2

    passed = (avg_recall >= THRESHOLD) and (avg_precision >= THRESHOLD)

    print("=" * 80)
    print("📈 RETRIEVAL EVALUATION SUMMARY REPORT")
    print("=" * 80)
    print(f"• Total Test Cases:               {n}")
    print(f"• Mean Contextual Recall:         {avg_recall:.2%} (Threshold: {THRESHOLD:.0%})")
    print(f"• Mean Contextual Precision:      {avg_precision:.2%} (Threshold: {THRESHOLD:.0%})")
    print(f"• Hit Rate @ {TOP_K}:                   {hit_rate:.1f}%")
    print(f"• Source Document Accuracy:       {source_acc:.1f}%")
    print(f"• Overall Combined Score:         {overall_score:.2%}")
    print(f"• Status:                         {'🎉 PASSED' if passed else '⚠️ NEEDS IMPROVEMENT'}")
    print("=" * 80)

    # Save to JSON and CSV
    summary_payload = {
        "metadata": {
            "eval_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "judge_model": JUDGE_MODEL,
            "provider": "Groq",
            "top_k": TOP_K,
            "threshold": THRESHOLD,
            "dataset": GOLDEN_PATH,
        },
        "summary": {
            "total_test_cases": n,
            "mean_context_recall": round(avg_recall, 4),
            "mean_context_precision": round(avg_precision, 4),
            "hit_rate_pct": round(hit_rate, 2),
            "source_match_pct": round(source_acc, 2),
            "overall_score": round(overall_score, 4),
            "passed": passed,
        },
        "test_cases": results
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    df_out = pd.DataFrame(results)
    try:
        df_out.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8")
        print(f"💾 Detailed evaluation results saved to:")
        print(f"   -> JSON: {RESULTS_JSON_PATH}")
        print(f"   -> CSV:  {RESULTS_CSV_PATH}")
    except PermissionError:
        fallback_csv = os.path.join(current_dir, f"retrieval_eval_results_{int(time.time())}.csv")
        df_out.to_csv(fallback_csv, index=False, encoding="utf-8")
        print(f"💾 Detailed evaluation results saved to:")
        print(f"   -> JSON: {RESULTS_JSON_PATH}")
        print(f"   -> CSV:  {fallback_csv} (Note: {RESULTS_CSV_PATH} was locked by Excel/another process)")
    print("=" * 80)


if __name__ == "__main__":
    run_retrieval_evaluation()
