import pytest
from unittest.mock import MagicMock, patch

from app.agents.state import AgentState
from app.agents.registry import agent_registry
from app.agents.graph import rag_agent, workflow, route_planner, route_grader
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.grader import grader_node
from app.agents.nodes.rewriter import rewriter_node
from app.agents.nodes.responder import generate_node
from app.agents.agentic_rag_agent import agentic_rag_agent, AgenticRAGAgent
from app.agents.contracts import AgentRequest


def test_agentic_rag_agent_registered():
    """Verify AgenticRAGAgent is properly registered in agent_registry."""
    assert agent_registry.has("agentic_rag_agent")
    agent = agent_registry.get("agentic_rag_agent")
    assert agent is not None
    assert "cyclic_planning" in agent.capabilities
    assert "evidence_critique" in agent.capabilities
    assert "query_reformulation" in agent.capabilities


def test_planner_greeting_fast_path():
    """Verify greetings are immediately classified as CONVERSATIONAL without search."""
    state = {
        "messages": [{"role": "user", "content": "Hello, good morning!"}],
        "current_query": "Hello, good morning!",
        "plan": []
    }
    result = planner_node(state)
    assert result["intent"] == "CONVERSATIONAL"
    assert result["current_query"] == "CONVERSATIONAL"


def test_planner_technical_rag_intent():
    """Verify technical engineering queries trigger TECHNICAL_RAG intent."""
    state = {
        "messages": [{"role": "user", "content": "What is the operating pressure and temperature of CDU-101?"}],
        "current_query": "What is the operating pressure and temperature of CDU-101?",
        "plan": []
    }
    result = planner_node(state)
    assert result["intent"] == "TECHNICAL_RAG"


def test_grader_detects_insufficient_evidence():
    """Verify empty or minimal context is flagged as insufficient."""
    state = {
        "current_query": "crude distillation column operating pressure",
        "documents": [],
        "citations": [],
        "plan": []
    }
    result = grader_node(state)
    assert result["evidence_sufficient"] is False
    assert result["confidence"] == "insufficient"


def test_grader_accepts_valid_evidence():
    """Verify substantive context matching query terms is flagged as sufficient."""
    state = {
        "current_query": "crude distillation column operating pressure",
        "documents": [
            "The crude distillation column CDU-101 operates at an atmospheric pressure of 1.2 to 1.5 bar."
        ],
        "citations": [{"source_number": 1, "document_name": "CDU_MANUAL.pdf"}],
        "plan": []
    }
    result = grader_node(state)
    assert result["evidence_sufficient"] is True
    assert result["confidence"] == "high"


def test_rewriter_increments_retry_count():
    """Verify rewriter increments retry count and reformulates query."""
    state = {
        "messages": [{"role": "user", "content": "column pressure limits"}],
        "current_query": "column pressure limits",
        "retry_count": 0,
        "plan": []
    }
    with patch("app.agents.nodes.rewriter.llm") as mock_llm:
        mock_llm.invoke.return_value = MagicMock(content="atmospheric distillation column CDU operating pressure bar")
        result = rewriter_node(state)
        assert result["retry_count"] == 1
        assert "distillation" in result["current_query"]


def test_routing_logic():
    """Verify conditional edge routing functions."""
    # Planner routing
    assert route_planner({"intent": "CONVERSATIONAL"}) == "responder"
    assert route_planner({"intent": "TECHNICAL_RAG"}) == "retriever"
    assert route_planner({"intent": "OTHER"}) == "retriever"

    # Grader routing
    assert route_grader({"evidence_sufficient": True, "retry_count": 0}) == "responder"
    assert route_grader({"evidence_sufficient": False, "retry_count": 0}) == "rewriter"
    assert route_grader({"evidence_sufficient": False, "retry_count": 1}) == "responder"


def test_graph_mermaid_generation():
    """Verify graph exports valid Mermaid syntax without removed loop_node."""
    mermaid = rag_agent.get_graph().draw_mermaid()
    assert "planner" in mermaid
    assert "retriever" in mermaid
    assert "grader" in mermaid
    assert "rewriter" in mermaid
    assert "responder" in mermaid
    assert "loop_node" not in mermaid


def test_agentic_rag_agent_execute_conversational():
    """Verify end-to-end execution of AgenticRAGAgent for conversational turn."""
    req = AgentRequest(request_id="req-test-conv", session_id="sess-conv-1", message="Hi, I am an operator.")
    res = agentic_rag_agent.execute(req)
    assert res.success is True
    assert res.agent_id == "agentic_rag_agent"
    assert res.response != ""


def test_agentic_rag_agent_execute_technical_query():
    """Verify end-to-end execution of AgenticRAGAgent for technical query."""
    req = AgentRequest(request_id="req-test-tech", session_id="sess-tech-1", message="What is the crude distillation unit CDU-101?")
    res = agentic_rag_agent.execute(req)
    assert res.success is True
    assert res.agent_id == "agentic_rag_agent"
    assert res.response != ""
