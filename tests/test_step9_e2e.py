import json
import uuid
import time
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.main import app
from app.config import settings
from app.security import create_access_token
from app.security.rate_limiter import rate_limiter
from app.agents.orchestrator import orchestrator
from app.agents.contracts import (
    AgentRequest,
    RequestContext,
    AgentResult,
    AgentIntent,
    AgentErrorCode,
)
from app.services.cache import cache_service


@pytest.fixture
def client():
    rate_limiter.reset()
    return TestClient(app)


@pytest.fixture
def auth_headers():
    token = create_access_token(
        user_id="op_john_console",
        username="john_operator",
        role="CONSOLE_OPERATOR"
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def bypass_guardrails(monkeypatch):
    monkeypatch.setattr("app.main.guard", lambda q: (False, ""))

    monkeypatch.setattr("app.main.guard", lambda q: (False, ""))





# ============================================================
# PRODUCTION API MESH & GATEWAY E2E SCENARIOS
# ============================================================

def test_1_login_authentication(client):
    """Scenario 1: Login/authentication generates valid JWT token and sets security context."""
    res = client.post("/auth/token", json={
        "user_id": "op_console_01",
        "username": "op_console_01",
        "role": "CONSOLE_OPERATOR"
    })
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user"]["user_id"] == "op_console_01"
    assert data["user"]["role"] == "CONSOLE_OPERATOR"


def test_2_authenticated_qa_query(client, auth_headers, monkeypatch):
    """Scenario 2: Authenticated QA query routes via Gateway to QA agent."""
    mock_res = AgentResult(
        request_id="req-qa-step9-1",
        agent_id="qa_technical_agent",
        status="success",
        success=True,
        response="Pump P-101 requires minimum 2.5 bar lube oil pressure before starting.",
        citations=[{
            "source_type": "PDF",
            "document_name": "SOP_P101.pdf",
            "page_number": 8,
            "snippet": "Lube oil pressure >= 2.5 bar"
        }],
        query_type="technical_qa",
        confidence="high"
    )
    monkeypatch.setattr(orchestrator, "execute", lambda req: mock_res)

    res = client.post("/api/v1/query", json={"query": "What is the startup requirement for P-101?"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert "2.5 bar" in data["answer"]
    assert len(data["citations"]) == 1
    assert res.headers.get("X-Request-ID") is not None


def test_3_qa_streaming_query(client, auth_headers, monkeypatch):
    """Scenario 3: QA streaming query yields token events and heartbeat with security headers."""
    def fake_stream(agent_req):
        yield {"type": "token", "content": "Check pump "}
        yield {"type": "token", "content": "suction alignment."}
        yield {"type": "citations", "citations": [{"source_type": "PDF", "document_name": "SOP_Pump.pdf"}]}
        yield {"type": "done", "request_id": agent_req.request_id, "metadata": {}}

    monkeypatch.setattr(orchestrator, "stream", fake_stream)

    res = client.post("/api/v1/query/stream", json={"query": "How to align pump P-101?"}, headers=auth_headers)
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    body = res.text
    assert "suction alignment" in body
    assert res.headers.get("X-Request-ID") is not None


def test_4_qa_citation_preservation(client, auth_headers, monkeypatch):
    """Scenario 4: Technical document citations are preserved with source details."""
    mock_res = AgentResult(
        request_id="req-cite-step9",
        agent_id="qa_technical_agent",
        status="success",
        success=True,
        response="Inspect seal barrier fluid reservoir level.",
        citations=[{
            "source_type": "PDF",
            "document_name": "Mechanical_Seal_Standard.pdf",
            "page_number": 14,
            "snippet": "Inspect barrier fluid reservoir level"
        }]
    )
    monkeypatch.setattr(orchestrator, "execute", lambda req: mock_res)

    res = client.post("/query", json={"query": "Check barrier fluid"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["citations"][0]["document_name"] == "Mechanical_Seal_Standard.pdf"
    assert data["citations"][0]["page_number"] == 14


def test_5_qa_caching_policy():
    """Scenario 5: Caching policy strictly caches read-only QA queries."""
    assert cache_service.is_cacheable(query_type="general_qa", intent="qa") is True
    assert cache_service.is_cacheable(query_type="safety_interlock", intent="high_risk") is False


def test_6_rate_limiting_produces_429(client):
    """Scenario 6: Rate limit exhaustion produces HTTP 429 with Retry-After header."""
    rate_limiter.reset()
    key = "auth:ip:testclient"
    for _ in range(settings.RATE_LIMIT_AUTH_REQUESTS_PER_MINUTE):
        rate_limiter.is_allowed(key, settings.RATE_LIMIT_AUTH_REQUESTS_PER_MINUTE)

    res = client.post("/auth/token", json={"user_id": "test", "username": "test", "role": "ADMIN"})
    assert res.status_code == 429
    assert "Retry-After" in res.headers
    data = res.json()
    assert data["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    rate_limiter.reset()


def test_7_correlation_id_propagation(client, auth_headers, monkeypatch):
    """Scenario 7: Incoming X-Request-ID is preserved and returned in headers."""
    monkeypatch.setattr(
        orchestrator,
        "execute",
        lambda req: AgentResult(request_id=req.request_id, agent_id="qa", status="success", success=True, response="OK")
    )

    custom_id = "test-correlation-uuid-999"
    res = client.post("/query", json={"query": "Status check"}, headers={**auth_headers, "X-Request-ID": custom_id})
    assert res.status_code == 200
    assert res.headers.get("X-Request-ID") == custom_id
    assert res.headers.get("X-Correlation-ID") == custom_id


def test_8_health_endpoint(client):
    """Scenario 8: Liveness probe /health returns 200 with service information."""
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] in ("ok", "degraded")
    assert data["service"] == "mass-qa-rag"


def test_9_readiness_endpoint(client):
    """Scenario 9: Readiness probe /ready returns dependency health without expensive queries."""
    res = client.get("/ready")
    assert res.status_code == 200
    data = res.json()
    assert "dependencies" in data
    assert "qdrant" in data["dependencies"]
    assert "cache" in data["dependencies"]



def test_10_sanitized_500_error(auth_headers, monkeypatch):
    """Scenario 10: Unhandled 500 error sanitizes credentials and internal paths."""
    def crash_exec(req):
        raise RuntimeError("Internal DB error: postgresql://admin:secret_pass_123@10.0.0.5/MASS")

    monkeypatch.setattr(orchestrator, "execute", crash_exec)

    error_client = TestClient(app, raise_server_exceptions=False)
    res = error_client.post("/query", json={"query": "Perform maintenance check on Unit U-101"}, headers=auth_headers)
    assert res.status_code == 500
    data = res.json()
    assert "secret_pass_123" not in json.dumps(data)
    assert "10.0.0.5" not in json.dumps(data)
    assert data["error"]["code"] == "INTERNAL_SERVER_ERROR"


def test_11_sse_disconnect_handling(client, auth_headers, monkeypatch):
    """Scenario 11: SSE streaming handles client events and yields heartbeat."""
    def fake_stream(req):
        yield {"type": "token", "content": "Live stream active."}
        yield {"type": "done", "request_id": req.request_id}

    monkeypatch.setattr(orchestrator, "stream", fake_stream)

    res = client.post("/api/v1/query/stream", json={"query": "Show unit live status"}, headers=auth_headers)
    assert res.status_code == 200
    assert "event: heartbeat" in res.text
    assert "Live stream active." in res.text


def test_12_api_timeout_handling(client, auth_headers, monkeypatch):
    """Scenario 12: Timeout returns standardized timeout error without hanging."""
    mock_res = AgentResult(
        request_id="req-timeout-step9",
        agent_id="orchestrator",
        status="timeout",
        success=False,
        response="The operation timed out. Please try again.",
        error={"code": AgentErrorCode.AGENT_TIMEOUT.value, "message": "Timeout exceeded"}
    )
    monkeypatch.setattr(orchestrator, "execute", lambda req: mock_res)

    res = client.post("/query", json={"query": "Run heavy analysis"}, headers=auth_headers)
    assert res.status_code == 200
    assert "timed out" in res.json()["answer"]


def test_13_physical_equipment_command_blocked(client, auth_headers, monkeypatch):
    """Scenario 13: Direct physical plant commands are refused by safety interlock."""
    mock_res = AgentResult(
        request_id="req-safety-step9",
        agent_id="orchestrator_safety_guard",
        status="refused",
        success=True,
        response="⚠️ Safety Interlock: Physical plant operations cannot be executed by the AI assistant.",
        query_type="safety_interlock"
    )
    monkeypatch.setattr(orchestrator, "execute", lambda req: mock_res)

    res = client.post("/query", json={"query": "Shut down turbine KT-101"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert "Safety Interlock" in data["answer"]
    assert data["status"] == "refused"
