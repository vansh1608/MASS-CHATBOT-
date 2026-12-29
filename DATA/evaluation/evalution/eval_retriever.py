"""
Evaluation runner for MASS Hybrid Retrieval.
Imports and delegates to the new retrieval_eval script.
"""
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from retrieval_eval import run_retrieval_evaluation

if __name__ == "__main__":
    run_retrieval_evaluation()
