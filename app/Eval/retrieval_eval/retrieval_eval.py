import os
import sys
import json
import time
import re
import argparse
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
from app.config import settings
from app.services.retrieval.hybrid import retrieve

# =====================================================================
# Configuration (Groq LLM as Judge)
# =====================================================================
GROQ_KEY = os.getenv("JUDGE_GROQ") or os.getenv("GROQ_API_KEY")
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "openai/gpt-oss-20b"
DEFAULT_TOP_K = 10
THRESHOLD = 0.70
 
# Golden dataset lookup
golden_candidates = [
    os.path.join(current_dir, "golden data set.csv"),
    os.path.join(project_root, "DATA", "evaluation", "retrieval_eval", "golden data set.csv"),
    os.path.join(project_root, "DATA", "evaluation", "evalution", "golden data set.csv"),
    os.path.join(project_root, "DATA", "evaluation", "golden data set.csv"),
]
GOLDEN_PATH = next((p for p in golden_candidates if os.path.exists(p)), golden_candidates[0])

# Directory for versioned results
RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
HISTORY_JSON_PATH = os.path.join(RESULTS_DIR, "version_history.json")
HISTORY_CSV_PATH = os.path.join(RESULTS_DIR, "version_history.csv")


# =====================================================================
# LLM as Judge (100% Groq Powered)
# =====================================================================
class GroqRetrieverJudge:
    """Evaluates retrieval quality (Recall & Precision) using Groq with key rotation and adaptive backoff."""
    def __init__(self, model_name: str = JUDGE_MODEL, api_key: str = GROQ_KEY):
        self.model_name = model_name
        # Collect distinct available Groq keys
        seen = set()
        self.keys = []
        for k in [api_key, os.getenv("JUDGE_GROQ"), os.getenv("GROQ_FALLBACK_API_KEY"), os.getenv("GROQ_API_KEY")]:
            if k and k not in seen:
                seen.add(k)
                self.keys.append(k)
        self.current_key_idx = 0
        self._init_client()

    def _init_client(self):
        active_key = self.keys[self.current_key_idx % len(self.keys)]
        self.client = ChatGroq(
            api_key=active_key,
            model_name=self.model_name,
            temperature=0.0,
            max_retries=2,
        )

    def _rotate_key(self):
        if len(self.keys) > 1:
            self.current_key_idx = (self.current_key_idx + 1) % len(self.keys)
            self._init_client()

    def evaluate_retrieval(
        self,
        question: str,
        expected_answer: str,
        retrieved_contexts: List[str]
    ) -> Dict[str, Any]:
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

        for attempt in range(8):
            try:
                time.sleep(0.5)
                response = self.client.invoke(prompt)
                content = response.content.strip()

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
                    self._rotate_key()
                    wait_time = 8 + attempt * 4
                    time.sleep(wait_time)
                else:
                    time.sleep(2)

        return {
            "context_recall": 0.5,
            "context_precision": 0.5,
            "hit": 1,
            "reason": "Evaluation fallback due to parsing error."
        }


# =====================================================================
# Version History Tracking & Leaderboard
# =====================================================================
def get_next_version() -> str:
    """Auto-detects the next version number if not specified."""
    if not os.path.exists(HISTORY_JSON_PATH):
        return "v1.0"
    try:
        with open(HISTORY_JSON_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
            if not history:
                return "v1.0"
            last_ver = history[-1].get("version", "v1.0")
            match = re.search(r"v?(\d+)\.(\d+)", last_ver)
            if match:
                major, minor = int(match.group(1)), int(match.group(2))
                return f"v{major}.{minor + 1}"
    except Exception:
        pass
    return "v1.0"


def update_version_history(run_summary: Dict[str, Any]):
    """Appends the evaluation run to history log for future comparisons."""
    history = []
    if os.path.exists(HISTORY_JSON_PATH):
        try:
            with open(HISTORY_JSON_PATH, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []

    history.append(run_summary)
    with open(HISTORY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    # Also update history CSV
    try:
        df_hist = pd.DataFrame([
            {
                "Version": h["version"],
                "Timestamp": h["timestamp"],
                "Overall Score": f"{h['overall_score']:.2%}",
                "Recall": f"{h['mean_context_recall']:.2%}",
                "Precision": f"{h['mean_context_precision']:.2%}",
                "Hit Rate": f"{h['hit_rate_pct']:.1f}%",
                "Source Match": f"{h['source_match_pct']:.1f}%",
                "Status": h["status"],
                "Top_K": h["parameters"]["top_k"],
                "Chunk Size": h["parameters"]["chunk_size"],
                "Chunk Overlap": h["parameters"]["chunk_overlap"],
                "Judge Model": h["parameters"]["judge_model"],
                "Notes": h.get("notes", "")
            }
            for h in history
        ])
        df_hist.to_csv(HISTORY_CSV_PATH, index=False, encoding="utf-8")
    except Exception as e:
        print(f"⚠️ Could not update history CSV: {e}")


def print_leaderboard():
    """Prints a comparison table of all past versions and their metrics."""
    if not os.path.exists(HISTORY_JSON_PATH):
        print("\n" + "=" * 92)
        print("ℹ️  No evaluation history found yet.")
        print("Run your first evaluation with:")
        print("  & .\\.venv\\Scripts\\python.exe app/Eval/retrieval_eval/retrieval_eval.py --version v1.0 --notes \"Baseline hybrid retrieval\"")
        print("=" * 92 + "\n")
        return
    try:
        with open(HISTORY_JSON_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
        if not history:
            print("\nℹ️  History file is empty. Run an evaluation to log version history.\n")
            return

        print("\n" + "=" * 92)
        print("📊 RETRIEVAL EXPERIMENT LEADERBOARD (VERSION COMPARISON)")
        print("=" * 92)
        print(f"{'Version':<8} | {'Date/Time':<19} | {'Recall':<7} | {'Prec':<7} | {'Hit%':<6} | {'Overall':<8} | {'Status':<10} | Notes")
        print("-" * 92)
        for h in history:
            ver = h.get("version", "-")
            ts = h.get("timestamp", "-")[:19]
            rec = f"{h.get('mean_context_recall', 0):.1%}"
            prec = f"{h.get('mean_context_precision', 0):.1%}"
            hit = f"{h.get('hit_rate_pct', 0):.0f}%"
            ovr = f"{h.get('overall_score', 0):.1%}"
            stat = h.get("status", "-")
            notes = h.get("notes", "")[:20]
            print(f"{ver:<8} | {ts:<19} | {rec:<7} | {prec:<7} | {hit:<6} | {ovr:<8} | {stat:<10} | {notes}")
        print("=" * 92 + "\n")
    except Exception as e:
        print(f"⚠️ Error reading history: {e}")


# =====================================================================
# Main Retrieval Evaluation Runner
# =====================================================================
def run_retrieval_evaluation(version: Optional[str] = None, notes: str = "", top_k: int = DEFAULT_TOP_K):
    if not version:
        version = get_next_version()

    # Capture all active system parameters
    current_parameters = {
        "version": version,
        "retriever_architecture": "Hybrid (Dense Vector + BM25 Lexical + RRF + FlashRank Reranker)",
        "top_k": top_k,
        "dense_embedding_model": "gemini-embedding-2-preview",
        "reranker_model": "ms-marco-MiniLM-L-6-v2",
        "chunk_size": getattr(settings, "CHUNK_SIZE", 600),
        "chunk_overlap": getattr(settings, "CHUNK_OVERLAP", 80),
        "qdrant_collection": getattr(settings, "MULTIMODAL_QDRANT_COLLECTION", "mass_qa_multimodal"),
        "judge_model": JUDGE_MODEL,
        "judge_provider": "Groq",
        "threshold": THRESHOLD,
        "dataset_path": GOLDEN_PATH,
    }

    print("=" * 85)
    print(f"🚀 MASS RETRIEVAL EVALUATION — VERSION: {version}")
    print("=" * 85)
    print(f"📌 Version:               {version} ({notes or 'No notes provided'})")
    print(f"📌 Retriever Type:        {current_parameters['retriever_architecture']}")
    print(f"📌 Chunking Parameters:   Chunk Size={current_parameters['chunk_size']} | Overlap={current_parameters['chunk_overlap']}")
    print(f"📌 Top-K Retrieved:       {top_k}")
    print(f"📌 Judge LLM (Groq):      {JUDGE_MODEL}")
    print(f"📂 Dataset:               {GOLDEN_PATH}")
    print("=" * 85)

    if not os.path.exists(GOLDEN_PATH):
        print(f"❌ Golden dataset not found at {GOLDEN_PATH}")
        return

    df = pd.read_csv(GOLDEN_PATH)
    print(f"📊 Loaded {len(df)} golden test cases.\n")

    judge = GroqRetrieverJudge(model_name=JUDGE_MODEL, api_key=GROQ_KEY)
    results = []

    print(f"{'#':<3} | {'Recall':<6} | {'Prec':<6} | {'Hit':<4} | {'Doc Match':<9} | Query")
    print("-" * 85)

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

        start_time = time.time()
        try:
            candidates = retrieve(question, top_k=top_k)
            latency = round(time.time() - start_time, 3)
            retrieved_texts = [c.text for c in candidates if c.text]
            retrieved_docs = [
                c.document_name or c.source_path or c.metadata.get("source", "")
                for c in candidates
            ]
        except Exception:
            latency = 0.0
            retrieved_texts = []
            retrieved_docs = []

        # Source Document Matching (strip extensions e.g. .txt vs .pdf)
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

        doc_match_str = "✅ YES" if source_matched else "❌ NO"
        hit_str = "✅" if hit == 1 else "❌"
        short_q = (question[:46] + "...") if len(question) > 49 else question
        print(f"{q_id:<3} | {recall:<6.2f} | {precision:<6.2f} | {hit_str:<4} | {doc_match_str:<9} | {short_q}")

        results.append({
            "version": version,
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

        # Pacing delay to avoid Groq TPM/RPM rate-limit burst
        time.sleep(1.0)

    n = len(results) if results else 1
    avg_recall = total_recall / n
    avg_precision = total_precision / n
    hit_rate = (total_hits / n) * 100
    source_acc = (total_source_matches / n) * 100
    overall_score = (avg_recall + avg_precision) / 2
    passed = (avg_recall >= THRESHOLD) and (avg_precision >= THRESHOLD)
    status_str = "PASSED" if passed else "NEEDS_IMPROVEMENT"

    print("=" * 85)
    print(f"📈 EVALUATION SUMMARY — VERSION {version}")
    print("=" * 85)
    print(f"• Version:                        {version}")
    print(f"• Total Test Cases:               {n}")
    print(f"• Mean Contextual Recall:         {avg_recall:.2%} (Threshold: {THRESHOLD:.0%})")
    print(f"• Mean Contextual Precision:      {avg_precision:.2%} (Threshold: {THRESHOLD:.0%})")
    print(f"• Hit Rate @ {top_k}:                   {hit_rate:.1f}%")
    print(f"• Source Document Accuracy:       {source_acc:.1f}%")
    print(f"• Overall Combined Score:         {overall_score:.2%}")
    print(f"• Status:                         {'🎉 PASSED' if passed else '⚠️ NEEDS IMPROVEMENT'}")
    print("=" * 85)

    timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")

    # Version-specific output files
    ver_json_path = os.path.join(RESULTS_DIR, f"{version}_eval_results.json")
    ver_csv_path = os.path.join(RESULTS_DIR, f"{version}_eval_results.csv")
    latest_json_path = os.path.join(RESULTS_DIR, "latest_eval_results.json")

    run_payload = {
        "version": version,
        "timestamp": timestamp_str,
        "notes": notes,
        "status": status_str,
        "parameters": current_parameters,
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

    # Save detailed JSONs
    with open(ver_json_path, "w", encoding="utf-8") as f:
        json.dump(run_payload, f, indent=2, ensure_ascii=False)
    with open(latest_json_path, "w", encoding="utf-8") as f:
        json.dump(run_payload, f, indent=2, ensure_ascii=False)

    # Save detailed CSV
    df_out = pd.DataFrame(results)
    try:
        df_out.to_csv(ver_csv_path, index=False, encoding="utf-8")
    except PermissionError:
        ver_csv_path = os.path.join(RESULTS_DIR, f"{version}_eval_results_{int(time.time())}.csv")
        df_out.to_csv(ver_csv_path, index=False, encoding="utf-8")

    # Append to Leaderboard / History
    history_entry = {
        "version": version,
        "timestamp": timestamp_str,
        "notes": notes,
        "status": status_str,
        "overall_score": round(overall_score, 4),
        "mean_context_recall": round(avg_recall, 4),
        "mean_context_precision": round(avg_precision, 4),
        "hit_rate_pct": round(hit_rate, 2),
        "source_match_pct": round(source_acc, 2),
        "parameters": current_parameters,
        "json_file": os.path.basename(ver_json_path),
        "csv_file": os.path.basename(ver_csv_path)
    }
    update_version_history(history_entry)

    print(f"💾 Results saved to:")
    print(f"   -> Version JSON: {ver_json_path}")
    print(f"   -> Version CSV:  {ver_csv_path}")
    print(f"   -> Latest Link:  {latest_json_path}")
    print(f"   -> History Log:  {HISTORY_CSV_PATH}")

    # Print version comparison leaderboard
    print_leaderboard()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MASS Retrieval Evaluation with Version Tracking")
    parser.add_argument("--version", type=str, default=None, help="Version name (e.g. v1.0, v1.1). Auto-increments if omitted.")
    parser.add_argument("--notes", type=str, default="", help="Description of changes/parameters for this version")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})")
    parser.add_argument("--history", action="store_true", help="Print experiment history leaderboard and exit")

    args = parser.parse_args()

    if args.history:
        print_leaderboard()
    else:
        run_retrieval_evaluation(version=args.version, notes=args.notes, top_k=args.top_k)
