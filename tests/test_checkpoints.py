import pytest
from fastapi.testclient import TestClient

from app.agents.graph import rag_agent
from app.agents.checkpoint import checkpoint_manager
from app.agents.agentic_rag_agent import agentic_rag_agent
from app.agents.contracts import AgentRequest
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def executed_thread():
    """Seed an execution on a thread to populate checkpoint history."""
    tid = "test-checkpoint-thread-01"
    config = {"configurable": {"thread_id": tid}}
    rag_agent.invoke(
        {"messages": [{"role": "user", "content": "Hello, plant assistant!"}], "current_query": "Hello"},
        config=config
    )
    return tid


def test_checkpoint_manager_get_state(executed_thread):
    """Verify get_state returns valid snapshot with values and checkpoint metadata."""
    snap = checkpoint_manager.get_state(executed_thread)
    assert snap is not None
    assert snap["thread_id"] == executed_thread
    assert snap["checkpoint_id"] is not None
    assert snap["is_completed"] is True
    assert "messages" in snap["values"]
    assert snap["values"]["final_answer"] != ""


def test_checkpoint_manager_get_history(executed_thread):
    """Verify get_history captures node transitions in reverse chronological order."""
    history = checkpoint_manager.get_history(executed_thread)
    assert isinstance(history, list)
    assert len(history) >= 2
    # First item is latest checkpoint
    latest = history[0]
    assert "checkpoint_id" in latest
    assert "summary" in latest
    assert latest["summary"]["has_answer"] is True


def test_checkpoint_manager_rollback(executed_thread):
    """Verify rollback reverts state to a previous historical checkpoint."""
    history = checkpoint_manager.get_history(executed_thread)
    assert len(history) >= 2
    target_cp = history[-1]["checkpoint_id"]

    res = checkpoint_manager.rollback_state(
        thread_id=executed_thread,
        checkpoint_id=target_cp,
        new_values={"status": "Rolled back to initial step"}
    )
    assert res["status"] == "State reverted successfully."
    assert res["source_checkpoint_id"] == target_cp

    # Check updated state
    current = checkpoint_manager.get_state(executed_thread)
    assert current["values"]["status"] == "Rolled back to initial step"


def test_agentic_rag_agent_checkpoint_facade(executed_thread):
    """Verify AgenticRAGAgent convenience methods delegate to checkpoint manager."""
    state = agentic_rag_agent.inspect_state(executed_thread)
    assert state is not None
    assert state["thread_id"] == executed_thread

    hist = agentic_rag_agent.get_checkpoint_history(executed_thread)
    assert len(hist) >= 2


def test_api_checkpoint_endpoints(client, executed_thread):
    """Verify FastAPI /agents/checkpoints endpoints."""
    # 1. GET state
    res = client.get(f"/agents/checkpoints/{executed_thread}")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["checkpoint"]["thread_id"] == executed_thread

    # 2. GET history
    res_hist = client.get(f"/agents/checkpoints/{executed_thread}/history")
    assert res_hist.status_code == 200
    data_hist = res_hist.json()
    assert data_hist["status"] == "success"
    assert data_hist["count"] >= 2
    first_cp = data_hist["history"][-1]["checkpoint_id"]

    # 3. POST rollback
    res_rb = client.post(
        f"/agents/checkpoints/{executed_thread}/rollback",
        json={"checkpoint_id": first_cp, "new_values": {"status": "API Rollback Test"}}
    )
    assert res_rb.status_code == 200
    assert res_rb.json()["status"] == "State reverted successfully."

    # 4. POST resume
    res_res = client.post(
        f"/agents/checkpoints/{executed_thread}/resume",
        json={"message": "Continuing conversation"}
    )
    assert res_res.status_code == 200
    assert "final_answer" in res_res.json()


def test_api_checkpoint_404_on_unknown_thread(client):
    """Verify 404 is returned when thread does not exist."""
    res = client.get("/agents/checkpoints/non-existent-thread-xyz")
    assert res.status_code == 404
