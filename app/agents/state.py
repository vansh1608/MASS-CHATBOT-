from typing import TypedDict, List, Dict, Any, Annotated, Optional
import operator


class AgentState(TypedDict):
    """
    State contract for the Enterprise Dynamic ReAct Agentic RAG state machine.
    Uses Annotated[List[dict], operator.add] to preserve and append conversation history and tool observations across cyclic turns.
    """
    messages: Annotated[List[dict], operator.add]
    current_query: str
    intent: Optional[str]
    tool_calls: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    documents: List[str]
    iterations: int
    retry_count: int
    evidence_sufficient: bool
    plan: List[str]
    status: str
    final_answer: str
    confidence: str
