"""
Enterprise Agentic RAG Entrypoint
Demonstrates execution of the LangGraph cyclic state machine for Petroleum Refining & Process Engineering QA.
"""

import os
import sys
import uuid

# Reconfigure stdout for UTF-8 compatibility on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Ensure repository root is in python path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.agents.graph import rag_agent
from app.agents.agentic_rag_agent import agentic_rag_agent
from app.agents.contracts import AgentRequest


def run_agentic_rag(query: str, thread_id: str = None) -> dict:
    """
    Execute a query through the LangGraph Dynamic ReAct Agentic RAG workflow.
    """
    tid = thread_id or str(uuid.uuid4())
    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "current_query": query,
        "intent": None,
        "tool_calls": [],
        "citations": [],
        "documents": [],
        "iterations": 0,
        "retry_count": 0,
        "evidence_sufficient": True,
        "plan": ["Workflow Initialized"],
        "status": "Starting Dynamic ReAct Agentic RAG...",
        "final_answer": "",
        "confidence": "high"
    }

    config = {"configurable": {"thread_id": tid}}
    result = rag_agent.invoke(initial_state, config=config)
    return result


if __name__ == "__main__":
    test_query = sys.argv[1] if len(sys.argv) > 1 else "What are the operating parameters and crude feed rate for CDU-101?"
    print(f"\n==========================================")
    print(f"🚀 Running Enterprise Dynamic ReAct Agentic RAG")
    print(f"Query: {test_query}")
    print(f"==========================================\n")

    res = run_agentic_rag(test_query)

    print("🧠 Execution Plan & Tool Trace:")
    for step in res.get("plan", []):
        print(f"  - {step}")

    print(f"\n💬 Final Answer:\n{res.get('final_answer')}\n")

    citations = res.get("citations", [])
    if citations:
        print(f"📄 Grounded Sources ({len(citations)}):")
        for i, cit in enumerate(citations, 1):
            doc_name = cit.get("document_name", "Technical Document")
            page = cit.get("page_number", "N/A")
            print(f"  [{i}] {doc_name} (Page: {page})")
