import logfire
from app.agents.state import AgentState
from app.services.retrieval.hybrid import retrieve
from app.services.generation.context_builder import ContextBuilder


def retrieve_node(state: AgentState):
    """
    Performs Multi-Stage Hybrid Retrieval V2 (Dense + BM25 + RRF + FlashRank) for technical queries.
    Populates state with documents and traceable structured citations.
    """
    query = state.get("current_query") or (state["messages"][-1]["content"] if state.get("messages") else "")
    retry_count = state.get("retry_count", 0)

    with logfire.span("🔍 Hybrid Retrieval V2 Node", query=query, retry_count=retry_count):
        try:
            candidates = retrieve(query, top_k=5, mode="auto")
            logfire.info(f"[Retriever] Retrieved {len(candidates)} candidates via Hybrid V2.")
        except Exception as e:
            logfire.error(f"[Retriever] Hybrid retrieval error: {e}")
            candidates = []

        # Build structured context string preserving tables and provenance
        context_str, citation_objs = ContextBuilder.build_context(candidates)
        citations = [cit.model_dump() for cit in citation_objs]

        plan_step = f"Retrieved {len(candidates)} candidates via Hybrid V2"
        if retry_count > 0:
            plan_step += f" (Refined Query Iteration {retry_count})"

    return {
        "documents": [context_str] if context_str else [],
        "citations": citations,
        "status": f"Retrieved {len(candidates)} context chunks via Hybrid V2.",
        "plan": state.get("plan", []) + [plan_step]
    }
