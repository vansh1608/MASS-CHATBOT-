import re
import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm
# Portkey-backed LLM with fallback + cache + retry
llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """
    Intelligent Query Planner & Intent Router for Enterprise Agentic RAG.
    Analyzes conversation history and latest message to:
    1. Detect conversational greetings / memory lookups -> 'CONVERSATIONAL'
    2. Resolve multi-turn pronouns and coreferences (e.g. 'its pressure' -> 'CDU-101 pressure')
    3. Generate high-precision, standalone search queries for technical refinery RAG -> 'TECHNICAL_RAG'
       (including instrumentation, control loops, P&IDs, equipment, and operating manuals).
    """
    user_message = state["messages"][-1]["content"].strip() if state.get("messages") else ""
    user_lower = user_message.lower()

    # Build conversation history
    history = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history += f"{role}: {msg.get('content', '')}\n"

    # Fast-path 1: Deterministic greetings & pleasantries
    if re.match(r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|howdy|who\s+are\s+you)\b", user_lower):
        logfire.info(f"[Planner] Fast-path conversational greeting detected: '{user_message}'")
        return {
            "current_query": "CONVERSATIONAL",
            "intent": "CONVERSATIONAL",
            "status": "Handling conversationally using session memory...",
            "plan": ["Intent: Conversational Greeting", "Retrieval: Skipped"],
            "retry_count": 0,
            "citations": [],
            "documents": []
        }

    # Technical Refinery RAG Query Planning Prompt with Coreference Resolution
    prompt = f"""You are the Master Query Planner for the MASS Petroleum Refining & Industrial Plant QA System.
Analyze the conversation history and the latest user message.

DOMAIN: Petroleum Refining, Crude Distillation (CDU-101), Vacuum Distillation, Process Safety, Piping & Instrumentation Diagrams (P&IDs), Equipment Operating Procedures, Process Chemistry, and Maintenance.

CONVERSATION HISTORY:
{history if history.strip() else 'No prior conversation.'}

LATEST MESSAGE:
"{user_message}"

TASK:
1. If the message is a casual conversation, greeting, or can be answered strictly from the conversation history above, respond with 'CONVERSATIONAL'.
2. If it is a technical question:
   - Resolve any pronouns or implicit references using the conversation history (e.g., if history discusses "CDU-101" and user asks "what is its operating temperature?", resolve to "CDU-101 operating temperature").
   - Output a standalone, keyword-dense search query optimized for vector and BM25 hybrid search.

OUTPUT ONLY 'CONVERSATIONAL' OR THE REFINED SEARCH QUERY (NO QUOTES OR PREAMBLE):"""

    with logfire.span("🧠 Planner Decision"):
        try:
            decision = llm.invoke(prompt).content.strip()
            # Strip outer quotes if any
            decision = re.sub(r'^["\']|["\']$', '', decision).strip()
            logfire.info(f"[Planner] LLM decision: '{decision}'")
        except Exception as e:
            logfire.warning(f"[Planner] LLM invocation failed ({e}), falling back to user message.")
            decision = user_message

    if decision.upper() == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "intent": "CONVERSATIONAL",
            "status": "Handling conversationally using session memory...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
            "retry_count": 0,
            "citations": [],
            "documents": []
        }

    return {
        "current_query": decision,
        "intent": "TECHNICAL_RAG",
        "status": f"Technical research initiated. Searching for: {decision}",
        "plan": ["Intent: Technical Refinery RAG", f"Search Query: {decision}"],
        "retry_count": 0,
        "citations": [],
        "documents": []
    }
