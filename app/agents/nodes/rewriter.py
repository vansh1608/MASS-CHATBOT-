import re
import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm

llm = get_langchain_llm(feature="planner")


def rewriter_node(state: AgentState):
    """
    Query Reformulation Node:
    Invoked when evidence evaluation fails. Rewrites the query using alternate engineering synonyms,
    standard terminology, or broader refinery concepts, then feeds back into hybrid retrieval.
    """
    current_q = state.get("current_query", "")
    orig_msg = state["messages"][-1]["content"] if state.get("messages") else current_q
    retry_count = state.get("retry_count", 0) + 1

    prompt = f"""You are an Expert Petroleum Refining Query Reformulator.
The initial search for the following query yielded insufficient or low-relevance results in the plant knowledge base:
ORIGINAL USER QUERY: "{orig_msg}"
PREVIOUS SEARCH TERM: "{current_q}"

TASK:
Produce an alternate, semantically broadened search query using standard oil refining, process engineering, or plant operation terminology.
Focus on standard equipment names, operating parameters, unit numbers (e.g. CDU-101), or standard operating procedures.

OUTPUT ONLY THE REFORMULATED SEARCH QUERY (NO PREAMBLE OR QUOTES):"""

    with logfire.span("🔄 Query Rewriter Node", retry_count=retry_count, previous_query=current_q):
        try:
            new_query = llm.invoke(prompt).content.strip()
            new_query = re.sub(r'^["\']|["\']$', '', new_query).strip()
            logfire.info(f"[Rewriter] Reformulated query: '{new_query}' (was: '{current_q}')")
        except Exception as e:
            logfire.warning(f"[Rewriter] LLM reformulation error ({e}), using broadened query.")
            new_query = f"{current_q} refinery process"

    return {
        "current_query": new_query,
        "retry_count": retry_count,
        "status": f"Query refined (Attempt {retry_count}): Searching for '{new_query}'...",
        "plan": state.get("plan", []) + [f"Query Rewriter (Attempt {retry_count}): '{new_query}'"]
    }
