"""
Agent Tools Suite for MASS Enterprise Dynamic ReAct Agentic RAG.
Exposes modular, LangChain-compatible tools allowing autonomous LLM reasoning across:
1. Hybrid Technical Knowledge Base (Dense Qdrant + Sparse BM25 + FlashRank reranking).
2. Equipment Tag Operational History & Incident Learnings (Long-Term Memory).
3. Episodic Learnings & Troubleshooting Resolutions.
4. Operator Profiles & Engineering Preferences.
"""

import json
import hashlib
import threading
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
import logfire

from app.services.retrieval.hybrid import retrieve
from app.services.generation.context_builder import ContextBuilder
from app.services.cache import cache_service

# Import long term memory singleton dynamically or defensively
try:
    from app.memory.long_term import long_term_memory
except ImportError:
    import importlib
    ltm_mod = importlib.import_module("app.memory.long term")
    long_term_memory = ltm_mod.long_term_memory


# Thread-safe accumulator to capture structured citations across tool calls in a session
_thread_citations: threading.local = threading.local()


def get_captured_citations() -> List[Dict[str, Any]]:
    """Retrieve citations captured in the current execution thread."""
    return getattr(_thread_citations, "citations", [])


def clear_captured_citations() -> None:
    """Clear thread-local citation store."""
    _thread_citations.citations = []


def _record_citations(citations: List[Dict[str, Any]]) -> None:
    if not hasattr(_thread_citations, "citations"):
        _thread_citations.citations = []
    # Deduplicate by chunk_id
    existing_ids = {c.get("chunk_id") for c in _thread_citations.citations if c.get("chunk_id")}
    for c in citations:
        cid = c.get("chunk_id")
        if not cid or cid not in existing_ids:
            _thread_citations.citations.append(c)
            if cid:
                existing_ids.add(cid)


@tool
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """
    Search the MASS Petroleum & Petrochemical Technical Knowledge Base.
    Performs multimodal hybrid retrieval (Dense Qdrant 3072d + BM25 keyword matching + FlashRank reranking).
    Use this tool to find standard operating procedures (SOPs), operating manuals, equipment specifications,
    setpoints, P&ID documentation, safety instrumentation (SIS/SIL), and refinery technical documentation.

    Args:
        query: Specific technical search query, equipment tag, or procedure name.
        top_k: Number of relevant passages to retrieve (default: 5, max: 10).
    """
    with logfire.span("🛠️ Tool: search_knowledge_base", query=query, top_k=top_k):
        try:
            candidates = retrieve(query=query, top_k=min(top_k, 10), mode="auto")
            if not candidates:
                return f"No documentation found in the plant knowledge base for query: '{query}'."

            is_cache_hit = any(getattr(c, "retrieval_source", None) == "cache_layer2_redis" for c in candidates)
            cache_info = (
                "⚡ [TOOL CACHE STATUS: HIT (Redis Layer 2 Retrieval Cache)]\n"
                "• Why HIT: Canonical query fingerprint matched an active entry in Redis.\n"
                "• Performance: Bypassed Qdrant 2048d dense vector search & FlashRank reranking (~1.5ms return).\n\n"
                if is_cache_hit else
                "🔍 [TOOL CACHE STATUS: MISS (First-Time Lookup)]\n"
                "• Why MISS: No active Redis entry found for this query fingerprint.\n"
                "• Action: Executed multimodal Qdrant + BM25 + FlashRank reranking; result cached in Redis for 1 hour.\n\n"
            )

            context_str, citation_objs = ContextBuilder.build_context(candidates)
            cits = [c.model_dump() for c in citation_objs]
            _record_citations(cits)

            return f"{cache_info}RETRIEVED PLANT DOCUMENTATION (Top {len(candidates)} passages):\n\n{context_str}"
        except Exception as e:
            logfire.error(f"Error in search_knowledge_base tool: {e}")
            return f"Error executing knowledge base retrieval: {str(e)}"


@tool
def lookup_equipment_history(equipment_tag: str) -> str:
    """
    Retrieve operational history, past maintenance resolutions, and incident notes
    for a specific plant equipment tag (e.g. CDU-101, P-101, PT-101, ESD-101, PSV-102).

    Args:
        equipment_tag: The exact equipment or instrument tag identifier.
    """
    with logfire.span("🛠️ Tool: lookup_equipment_history", equipment_tag=equipment_tag):
        try:
            clean_tag = equipment_tag.upper().strip()
            cache_key = f"equip_hist:{clean_tag}"
            cached_records = cache_service.get(cache_key)

            if cached_records is not None:
                records = cached_records
                cache_info = (
                    f"⚡ [TOOL CACHE STATUS: HIT (Redis Equipment Cache)]\n"
                    f"• Why HIT: Maintenance history for '{clean_tag}' was already cached in Redis.\n\n"
                )
            else:
                records = long_term_memory.get_equipment_history(clean_tag)
                if records:
                    cache_service.set(cache_key, records, ttl_seconds=3600)
                cache_info = (
                    f"🔍 [TOOL CACHE STATUS: MISS (Live Memory Lookup)]\n"
                    f"• Why MISS: Equipment tag '{clean_tag}' retrieved directly from episodic memory and stored in Redis.\n\n"
                )

            if not records:
                return f"No historical episodic records found for equipment tag '{clean_tag}' in long-term memory."

            formatted = []
            for idx, r in enumerate(records[:5], 1):
                formatted.append(
                    f"[{idx}] {r.get('title')} ({r.get('category')})\n"
                    f"Content: {r.get('content')}"
                )
            return f"{cache_info}HISTORICAL INCIDENT & MAINTENANCE LOGS FOR {clean_tag}:\n\n" + "\n\n".join(formatted)
        except Exception as e:
            logfire.error(f"Error in lookup_equipment_history tool: {e}")
            return f"Error retrieving equipment history: {str(e)}"


@tool
def search_incident_learnings(query: str, top_k: int = 3) -> str:
    """
    Search historical operational incidents, troubleshooting learnings, and engineering resolution notes
    recorded by control room operators and plant engineers across previous shifts.

    Args:
        query: Description of the symptom, abnormal condition, failure mode, or troubleshooting topic.
        top_k: Number of relevant incident notes to retrieve (default: 3).
    """
    with logfire.span("🛠️ Tool: search_incident_learnings", query=query, top_k=top_k):
        try:
            q_hash = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:16]
            cache_key = f"incidents:{q_hash}:{top_k}"
            cached_episodes = cache_service.get(cache_key)

            if cached_episodes is not None:
                episodes = cached_episodes
                cache_info = (
                    f"⚡ [TOOL CACHE STATUS: HIT (Redis Incident Cache)]\n"
                    f"• Why HIT: Incident resolution query for '{query}' was previously retrieved and cached.\n\n"
                )
            else:
                episodes = long_term_memory.search_episodes(query=query, top_k=top_k)
                if episodes:
                    cache_service.set(cache_key, episodes, ttl_seconds=3600)
                cache_info = (
                    f"🔍 [TOOL CACHE STATUS: MISS (Episodic Search)]\n"
                    f"• Why MISS: Incident search executed against episodic database and stored in Redis.\n\n"
                )

            if not episodes:
                return f"No past incident learnings found matching: '{query}'."

            formatted = []
            for idx, ep in enumerate(episodes, 1):
                formatted.append(
                    f"[{idx}] {ep.get('title')} (Similarity: {ep.get('similarity', 0.0):.2f})\n"
                    f"Category: {ep.get('category')} | Tags: {', '.join(ep.get('tags', []))}\n"
                    f"Resolution: {ep.get('content')}"
                )
            return f"{cache_info}HISTORICAL INCIDENTS & ENGINEERING RESOLUTIONS:\n\n" + "\n\n".join(formatted)
        except Exception as e:
            logfire.error(f"Error in search_incident_learnings tool: {e}")
            return f"Error searching incident learnings: {str(e)}"


@tool
def get_operator_profile(user_id: str) -> str:
    """
    Retrieve operator or engineer profile preferences, including preferred measurement units
    (e.g. barg vs psig, deg C vs deg F) and assigned processing unit areas.

    Args:
        user_id: Unique user or operator ID.
    """
    with logfire.span("🛠️ Tool: get_operator_profile", user_id=user_id):
        try:
            profile = long_term_memory.get_or_create_user_profile(user_id)
            return (
                f"OPERATOR PROFILE:\n"
                f"User: {profile.username} ({profile.role})\n"
                f"Assigned Units: {', '.join(profile.assigned_units)}\n"
                f"Preferred Engineering Units: {json.dumps(profile.preferred_units)}"
            )
        except Exception as e:
            logfire.error(f"Error in get_operator_profile tool: {e}")
            return f"Error retrieving user profile: {str(e)}"


@tool
def consult_peer_agent(target_agent_id: str, inquiry: str) -> str:
    """
    Direct Peer-to-Peer (A2A) consultation with another specialized domain agent in the refinery ecosystem.
    Use this tool when you need specialized expertise outside pure standard RAG:
    - target_agent_id='loop_engineering_agent': For instrumentation wiring, ISA-5.1 tags (PT, TT, FT, CV, FV),
      4-20mA/HART signal loops, DCS I/O card mapping, and control valve fail-safe positions.
    - target_agent_id='safety_audit_agent': For Safety Integrity Levels (SIL 1/2/3), Safety Instrumented Systems (SIS),
      emergency shutdown (ESD) 2oo3 voting logic, and process safety interlocks.
    - target_agent_id='qa_technical_agent': For baseline SOP and QA cross-checks.

    Args:
        target_agent_id: The ID of the peer agent to consult ('loop_engineering_agent', 'safety_audit_agent', 'qa_technical_agent').
        inquiry: Specific technical question or parameter you need the specialist to evaluate.
    """
    with logfire.span("🤝 P2P Tool: consult_peer_agent", target=target_agent_id, inquiry=inquiry[:50]):
        from app.agents.a2a.bus import a2a_bus
        from app.agents.a2a.contracts import A2AMessage, A2AIntent
        msg = A2AMessage(
            sender_id="agentic_rag_agent",
            recipient_id=target_agent_id.strip().lower(),
            intent=A2AIntent.CONSULT,
            content=inquiry
        )
        response = a2a_bus.send_message(msg)
        if response.citations:
            _record_citations(response.citations)
        return (
            f"🤝 [PEER-TO-PEER A2A CONSULTATION WITH '{target_agent_id.upper()}']:\n"
            f"Status: {response.status.value} (Latency: {response.execution_time_ms} ms)\n"
            f"Specialist Findings:\n{response.content}"
        )


# Export list of all registered tools for the ReAct Agent
REACT_TOOLS = [
    search_knowledge_base,
    lookup_equipment_history,
    search_incident_learnings,
    get_operator_profile,
    consult_peer_agent
]
