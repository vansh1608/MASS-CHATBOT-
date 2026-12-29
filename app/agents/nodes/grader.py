import logfire
from typing import List, Dict, Any, Tuple
from app.agents.state import AgentState


def grader_node(state: AgentState):
    """
    Critique Node (Corrective RAG - CRAG):
    Evaluates relevance and sufficiency of retrieved evidence at both passage-level and collection-level.
    Filters out noise/irrelevant passages and only passes high-signal evidence to LLM synthesis.
    If no relevant evidence remains, marks evidence_sufficient=False to trigger query reformulation.
    """
    query = state.get("current_query", "")
    documents = state.get("documents", [])
    citations = state.get("citations", [])

    with logfire.span("⚖️ Evidence Grader Node", query=query):
        # 1. Structural check: completely empty or trivial content
        total_content_len = sum(len(d.strip()) for d in documents) if documents else 0
        if not documents or total_content_len < 30 or not citations:
            logfire.warning(f"[Grader] Retrieval empty or trivial (content_len={total_content_len}, citations={len(citations)})")
            return {
                "evidence_sufficient": False,
                "confidence": "insufficient",
                "status": "Evidence assessment: Insufficient documentation retrieved.",
                "plan": state.get("plan", []) + ["Evidence Grader: Insufficient evidence — triggered query rewrite"]
            }

        # 2. Passage-level grading & filtering (CRAG chunk-level evaluation)
        query_terms = [t for t in query.lower().split() if len(t) > 3 and t not in {"what", "which", "where", "when", "about", "show", "tell", "does", "have"}]
        
        docs_combined = " ".join(documents).lower()
        filtered_citations: List[Dict[str, Any]] = []
        for cit in citations:
            snippet = cit.get("snippet", "").lower() if cit.get("snippet") else docs_combined
            doc_name = (cit.get("document_name") or "").lower()
            combined_text = f"{snippet} {doc_name}"

            # Check if chunk contains query terms or has high relevance score
            score = cit.get("score")
            matches = [t for t in query_terms if t in combined_text]
            
            # Keep chunk if it has keyword matches or high retrieval score (> 0.40)
            if matches or (score is not None and score >= 0.40) or not query_terms:
                filtered_citations.append(cit)

        # 3. Assess collection sufficiency
        if not filtered_citations:
            logfire.info(f"[Grader] All {len(citations)} chunks rejected as low-relevance noise.")
            return {
                "evidence_sufficient": False,
                "confidence": "insufficient",
                "status": "Evidence assessment: Retrieved passages irrelevant to query.",
                "plan": state.get("plan", []) + ["Evidence Grader: Zero relevant chunks — triggered query rewrite"]
            }

        # Determine confidence level
        if len(filtered_citations) >= 1 and (len(filtered_citations) >= 2 or len(query_terms) >= 2):
            confidence = "high"
        elif len(filtered_citations) >= 1:
            confidence = "medium"
        else:
            confidence = "low"

        # Format pruned document context containing only graded relevant chunks
        pruned_snippets = [
            f"SOURCE [{c.get('source_number', i)}] {c.get('document_name', 'DOC')} (Page: {c.get('page_number', 'N/A')}):\n{c.get('snippet', '')}"
            for i, c in enumerate(filtered_citations, 1)
            if c.get("snippet")
        ]
        pruned_context = "\n\n".join(pruned_snippets) if pruned_snippets else documents[0]

        logfire.info(
            f"[Grader] Evaluation passed: {len(filtered_citations)}/{len(citations)} chunks relevant "
            f"(confidence={confidence}, total_chars={len(pruned_context)})"
        )

        return {
            "documents": [pruned_context],
            "citations": filtered_citations,
            "evidence_sufficient": True,
            "confidence": confidence,
            "status": f"Evidence validated: {len(filtered_citations)} relevant passages retained.",
            "plan": state.get("plan", []) + [
                f"Evidence Grader: Validated {len(filtered_citations)}/{len(citations)} chunks (confidence={confidence})"
            ]
        }
