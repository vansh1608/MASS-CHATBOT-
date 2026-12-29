# MASS Retrieval Evaluation (LLM as Judge)

This directory contains the dedicated retrieval evaluation suite for the MASS QA RAG system.

## Files
- `retrieval_eval.py`: Evaluation pipeline using Groq LLM as Judge (`openai/gpt-oss-20b` or custom model).
- `golden data set.csv`: 30 curated golden QA pairs with ground-truth sources.
- `retrieval_eval_results.json`: Output report with detailed per-query scores and summary statistics.
- `retrieval_eval_results.csv`: Tabular evaluation results ready for analysis.

## Metrics Evaluated
1. **Contextual Recall**: Did the hybrid retriever capture all factual details from the reference answer?
2. **Contextual Precision**: Are the retrieved chunks relevant, noise-free, and correctly ranked?
3. **Hit Rate @ K**: Was at least one directly useful chunk retrieved in top-k?
4. **Source Document Accuracy**: Does the retrieved chunk's source match the ground-truth document?

## How to Run
From the project root:
```powershell
& .\.venv\Scripts\python.exe DATA/evaluation/retrieval_eval/retrieval_eval.py
```
