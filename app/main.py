# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
import time
import json
import uuid
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

import sys
if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response, Query, HTTPException, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.config import settings
from app.agents.graph import rag_agent
from app.agents import (
    orchestrator,
    agent_registry,
    AgentRequest,
    AgentResult,
    AgentIntent
)
from app.guardrails import initialize_rails, guard
from app.services.generation import answer_query, stream_answer_query, RAGResponse, SourceCitation
from app.services.cache import cache_service
from app.services.session import conversation_manager, SessionState, ChatMessage

from app.security.middleware import (
    GatewayCorrelationMiddleware,
    SecurityHeadersMiddleware
)
from app.security.rate_limiter import enforce_rate_limit, rate_limiter

# Initialize FastAPI Application
app = FastAPI(
    title="MASS QA Technical Intelligence API Gateway",
    description="Enterprise-grade Multimodal Technical QA & SOP Intelligence Platform.",
    version="3.2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Gateway Middleware Stack (Order: Correlation -> Security Headers -> CORS)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(GatewayCorrelationMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Correlation-ID", "X-Response-Time"]
)

# Initialize Guardrails Engine on startup
@app.on_event("startup")
async def startup_event():
    initialize_rails()
    logfire.info("MASS QA Technical Intelligence Gateway initialized successfully.")


# ============================================================
# REQUEST & RESPONSE SCHEMAS
# ============================================================

class ProductionQueryRequest(BaseModel):
    query: Optional[str] = Field(None, description="Natural language technical question")
    q: Optional[str] = Field(None, description="Alias for query for backwards compatibility")
    question: Optional[str] = Field(None, description="Alias for query for backwards compatibility")
    session_id: Optional[str] = Field(None, description="Unique conversation session UUID")
    thread_id: Optional[str] = Field(None, description="Alias for session_id")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Max citation chunks to retrieve")
    stream: Optional[bool] = Field(False, description="Enable SSE token streaming")
    use_cache: Optional[bool] = Field(True, description="Enable multi-layer semantic caching")
    user_id: Optional[str] = Field("operator_user", description="Operator / user identifier")
    context_metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Operational context metadata")

    def get_query_text(self) -> str:
        return (self.query or self.q or self.question or "").strip()

    def get_session_id(self) -> str:
        return (self.session_id or self.thread_id or str(uuid.uuid4())).strip()


class ProductionQueryResponse(BaseModel):
    request_id: str = Field(..., description="Unique correlation request UUID")
    session_id: str = Field(..., description="Session identifier for thread continuity")
    conversation_id: Optional[str] = Field(None, description="Persistent conversation record ID")
    message_id: Optional[str] = Field(None, description="Unique ID for assistant response message")
    question: str
    answer: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    query_type: Optional[str] = None
    confidence: Optional[str] = None
    status: str = Field("success", description="Overall execution status")
    requires_clarification: bool = Field(False, description="True if query is ambiguous and needs user input")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[Dict[str, Any]] = None


# ============================================================
# EXCEPTION HANDLERS
# ============================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logfire.warning(f"Validation error on {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "The request payload failed structural validation.",
                "details": exc.errors(),
                "request_id": req_id
            }
        },
        headers={"X-Request-ID": req_id}
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    if isinstance(exc.detail, dict):
        err_code = exc.detail.get("code", f"HTTP_{exc.status_code}")
        err_msg = exc.detail.get("message", "An error occurred.")
        err_details = {k: v for k, v in exc.detail.items() if k not in ("code", "message")}
    else:
        err_code = f"HTTP_{exc.status_code}"
        err_msg = str(exc.detail)
        err_details = None

    content = {
        "error": {
            "code": err_code,
            "message": err_msg,
            "request_id": req_id
        }
    }
    if err_details:
        content["error"]["details"] = err_details

    headers = {"X-Request-ID": req_id}
    if exc.headers:
        headers.update(exc.headers)

    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers=headers
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logfire.error(f"Unhandled server error [req_id={req_id}]: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal error occurred while processing the request.",
                "request_id": req_id
            }
        },
        headers={"X-Request-ID": req_id}
    )


# ============================================================
# HEALTH & READINESS ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "message": "MASS QA Technical Intelligence API is live.",
        "version": "3.2.0",
        "service": "mass-qa-rag",
        "features": [
            "Technical QA Hybrid Retrieval",
            "FlashRank Reranking",
            "Grounded Citations",
            "Multi-Layer Caching (Redis + Memory)",
            "SSE Token Streaming",
            "Session & Conversation Management",
            "NeMo Guardrails Gate"
        ]
    }


@app.get("/health")
def health():
    """
    Liveness probe.
    """
    return {
        "status": "ok",
        "service": "mass-qa-rag",
        "version": "3.2.0"
    }


@app.get("/ready")
def ready():
    """
    Readiness probe: validates dependencies and configurations without running expensive queries.
    """
    deps = {
        "qdrant": "configured" if settings.QDRANT_URL else "unconfigured",
        "cache": "connected" if cache_service.is_connected else "in_memory_fallback",
        "llm_gateway": "configured" if settings.GEMINI_API_KEY or settings.GROQ_API_KEY else "unconfigured",
        "guardrails": "initialized"
    }
    is_ready = bool(settings.QDRANT_URL and (settings.GEMINI_API_KEY or settings.GROQ_API_KEY))
    return {
        "status": "ready" if is_ready else "degraded",
        "dependencies": deps
    }


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


# ============================================================
# SESSION & AGENT MANAGEMENT (STREAMLIT & UI SUPPORT)
# ============================================================

@app.get("/sessions/{session_id}")
def get_session_history(session_id: str):
    """
    Retrieve conversation history and messages for a specific session.
    """
    session = conversation_manager.get_or_create_session(session_id, user_id="operator_user")
    return session


@app.delete("/sessions/{session_id}")
def clear_session_history(session_id: str):
    """
    Wipe conversation history for a given session in cache.
    """
    conversation_manager.clear_session(session_id)
    return {"message": f"Session '{session_id}' memory cleared successfully.", "session_id": session_id}


@app.get("/agents")
def list_registered_agents():
    """
    List all agents currently registered in the Agent Foundation registry.
    """
    return {
        "status": "ok",
        "count": len(agent_registry.list_agents()),
        "agents": agent_registry.list_agents()
    }


# ============================================================
# PRODUCTION QA QUERY ENDPOINTS (POST & GET & STREAMING)
# ============================================================

async def _process_query_request(
    request: ProductionQueryRequest,
    raw_request: Optional[Request] = None
):
    """
    Core query execution helper supporting both POST and GET query endpoints.
    """
    if raw_request is not None:
        enforce_rate_limit(raw_request, endpoint_type="stream" if request.stream else "query")

    q = request.get_query_text()
    if not q:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query text cannot be empty."
        )

    session_id = request.get_session_id()
    top_k = request.top_k or 5
    use_cache = request.use_cache if request.use_cache is not None else True
    user_id = request.user_id or "operator_user"
    req_id = getattr(raw_request.state, "request_id", str(uuid.uuid4())) if raw_request and hasattr(raw_request, "state") else str(uuid.uuid4())
    msg_id = str(uuid.uuid4())
    t_start = time.time()

    # 1. NeMo Guardrails & Greetings Fast-Path Gate
    rail_fired, rail_response = guard(q)
    if rail_fired:
        refusal_msg = rail_response or "I can help with questions related to the MASS QA knowledge base, including product functionality, operational procedures, workflows, troubleshooting and technical documentation."
        t_refusal = round((time.time() - t_start) * 1000, 2)

        conversation_manager.add_message(session_id, role="user", content=q, user_id=user_id)
        conversation_manager.add_message(session_id, role="assistant", content=refusal_msg, user_id=user_id)

        if request.stream:
            async def sse_refusal():
                yield {"event": "heartbeat", "data": json.dumps({"type": "heartbeat", "timestamp": time.time()})}
                yield {"data": json.dumps({"type": "token", "content": refusal_msg})}
                yield {"data": json.dumps({"type": "citations", "citations": []})}
                yield {"data": json.dumps({
                    "type": "done",
                    "request_id": req_id,
                    "message_id": msg_id,
                    "conversation_id": session_id,
                    "metadata": {
                        "cached": False,
                        "guardrails_blocked": True,
                        "confidence": "refused",
                        "total_latency_ms": t_refusal
                    }
                })}
            return EventSourceResponse(sse_refusal(), headers={"X-Request-ID": req_id})

        return ProductionQueryResponse(
            request_id=req_id,
            session_id=session_id,
            conversation_id=session_id,
            message_id=msg_id,
            question=q,
            answer=refusal_msg,
            citations=[],
            query_type="out_of_domain",
            confidence="refused",
            metadata={
                "cached": False,
                "guardrails_blocked": True,
                "total_latency_ms": t_refusal
            }
        )

    # 2. Extract sliding conversation context
    conversation_manager.add_message(session_id, role="user", content=q, user_id=user_id)
    history = conversation_manager.get_bounded_history(session_id)

    # 3. Construct AgentRequest for Orchestration
    agent_req = AgentRequest(
        request_id=req_id,
        user_id=user_id,
        user_role="CONSOLE_OPERATOR",
        conversation_id=session_id,
        session_id=session_id,
        message=q,
        top_k=top_k,
        use_cache=use_cache,
        conversation_history=history,
        metadata=request.context_metadata or {}
    )

    # 4. Handle Streaming Request via Orchestrator
    if request.stream:
        async def sse_generator():
            full_answer_chunks = []
            final_citations = []
            yield {"event": "heartbeat", "data": json.dumps({"type": "heartbeat", "timestamp": time.time()})}
            try:
                for event in orchestrator.stream(agent_req):
                    if event.get("type") == "token":
                        full_answer_chunks.append(event.get("content", ""))
                    elif event.get("type") == "citations":
                        final_citations = event.get("citations", [])

                    yield {"data": json.dumps(event)}
            except Exception as ex:
                logfire.error(f"SSE stream error: {ex}")
                yield {"event": "error", "data": json.dumps({"type": "error", "message": "An error occurred during streaming."})}

            complete_answer = "".join(full_answer_chunks)
            if complete_answer:
                conversation_manager.add_message(
                    session_id,
                    role="assistant",
                    content=complete_answer,
                    citations=final_citations,
                    user_id=user_id
                )

        return EventSourceResponse(sse_generator(), headers={"X-Request-ID": req_id})

    # 5. Handle Synchronous Request via Orchestrator
    agent_res: AgentResult = orchestrator.execute(agent_req)

    t_total = time.time() - t_start
    t_total_ms = round(t_total * 1000, 2)
    is_cached = agent_res.metadata.get("cached", False)
    citations_data = agent_res.citations

    # Save to memory cache
    conversation_manager.add_message(
        session_id,
        role="assistant",
        content=agent_res.response,
        citations=citations_data,
        user_id=user_id
    )

    return ProductionQueryResponse(
        request_id=req_id,
        session_id=session_id,
        conversation_id=session_id,
        message_id=msg_id,
        question=q,
        answer=agent_res.response,
        citations=citations_data,
        query_type=agent_res.query_type,
        confidence=agent_res.confidence,
        status=agent_res.status,
        requires_clarification=agent_res.metadata.get("requires_clarification", False),
        error=agent_res.error,
        metadata={
            **agent_res.metadata,
            "cached": is_cached,
            "agent_id": agent_res.agent_id,
            "retrieval_count": agent_res.retrieval_count,
            "grounded": agent_res.grounded,
            "latency_breakdown": agent_res.latency_breakdown,
            "total_latency_ms": t_total_ms
        }
    )


@app.post("/query")
async def query_endpoint(
    request: ProductionQueryRequest,
    raw_request: Request = None
):
    """
    POST QA Query Endpoint: Executes Technical QA retrieval and response generation.
    """
    return await _process_query_request(request, raw_request=raw_request)


@app.get("/query")
async def get_query_endpoint(
    q: Optional[str] = Query(None, description="Natural language query text"),
    query: Optional[str] = Query(None, description="Alias for q"),
    session_id: Optional[str] = Query(None, description="Conversation session UUID"),
    top_k: Optional[int] = Query(5, ge=1, le=20, description="Max citation chunks"),
    use_cache: Optional[bool] = Query(True, description="Enable semantic cache"),
    raw_request: Request = None
):
    """
    GET QA Query Endpoint: Allows simple browser and HTTP GET queries.
    """
    req_obj = ProductionQueryRequest(
        query=query or q,
        session_id=session_id,
        top_k=top_k,
        use_cache=use_cache,
        stream=False
    )
    return await _process_query_request(req_obj, raw_request=raw_request)


@app.post("/query/stream")
async def query_stream_endpoint(
    request: ProductionQueryRequest,
    raw_request: Request = None
):
    """
    Dedicated endpoint for Server-Sent Events (SSE) token streaming responses.
    """
    request.stream = True
    return await _process_query_request(request, raw_request=raw_request)


@app.get("/query/stream")
async def get_query_stream_endpoint(
    q: Optional[str] = Query(None, description="Natural language query text"),
    query: Optional[str] = Query(None, description="Alias for q"),
    session_id: Optional[str] = Query(None, description="Conversation session UUID"),
    top_k: Optional[int] = Query(5, ge=1, le=20, description="Max citation chunks"),
    use_cache: Optional[bool] = Query(True, description="Enable semantic cache"),
    raw_request: Request = None
):
    """
    GET SSE Streaming QA Query Endpoint.
    """
    req_obj = ProductionQueryRequest(
        query=query or q,
        session_id=session_id,
        top_k=top_k,
        use_cache=use_cache,
        stream=True
    )
    return await _process_query_request(req_obj, raw_request=raw_request)


# ============================================================
# CANONICAL API V1 ALIASES
# ============================================================

@app.post("/api/v1/query")
async def api_v1_query(request: ProductionQueryRequest, raw_request: Request = None):
    return await query_endpoint(request, raw_request=raw_request)


@app.get("/api/v1/query")
async def api_v1_get_query(
    q: Optional[str] = Query(None),
    query: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
    top_k: Optional[int] = Query(5),
    use_cache: Optional[bool] = Query(True),
    raw_request: Request = None
):
    return await get_query_endpoint(q=q, query=query, session_id=session_id, top_k=top_k, use_cache=use_cache, raw_request=raw_request)


@app.post("/api/v1/query/stream")
async def api_v1_query_stream(request: ProductionQueryRequest, raw_request: Request = None):
    request.stream = True
    return await query_endpoint(request, raw_request=raw_request)


@app.get("/api/v1/health")
def api_v1_health():
    return health()


@app.get("/api/v1/ready")
def api_v1_ready():
    return ready()


@app.get("/api/v1/agents")
def api_v1_agents():
    return list_registered_agents()
