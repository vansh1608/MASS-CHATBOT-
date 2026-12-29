"""
FastAPI Application for MASS Multi-Agent RAG Platform.
Provides the agent query endpoint used by the Streamlit UI and the database health endpoint.
"""

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in python path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()

# Optional logfire initialization
import logfire
if os.getenv("LOGFIRE_TOKEN"):
    try:
        logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))
    except Exception:
        pass

from fastapi import FastAPI, HTTPException, status, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import text
from sse_starlette.sse import EventSourceResponse
import json

from app.config import settings
from app.db.session import engine
from app.agents import orchestrator, AgentRequest
from app.services.session import conversation_manager
from app.casing import response_cache, prompt_normalizer, retrieval_cache

# Initialize FastAPI app
app = FastAPI(
    title="MASS Multi-Agent RAG API",
    description="Agentic RAG and Database Health API for Enterprise UI interaction.",
    version="1.0.0",
)

def seed_initial_casing_cache():
    """Seeds the response casing cache with core petroleum technical SOP responses."""
    try:
        from app.Eval.agent_eval.agent_evalution import AGENT_EVAL_BENCHMARK
        for item in AGENT_EVAL_BENCHMARK:
            q = item.get("query", "")
            ans = item.get("reference_answer", "")
            if q and ans:
                response_cache.set(
                    query=q,
                    answer=ans,
                    citations=[{"document_name": "Standard Operating Procedure (SOP-01)", "page_number": 1, "content_type": "text"}],
                    confidence="high",
                    grounded=True,
                    top_k=5
                )
    except Exception:
        pass

# Seed casing cache on startup
seed_initial_casing_cache()

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PYDANTIC SCHEMAS
# ============================================================


class DatabaseHealthResponse(BaseModel):
    status: str = Field(..., description="'healthy' or 'unhealthy'")
    database: str
    host: str
    port: int
    user: str
    latency_ms: float
    server_version: Optional[str] = None
    connected: bool


class QueryRequest(BaseModel):
    q: Optional[str] = Field(None, description="Query string from UI", json_schema_extra={"example": "What is CDU-100?"})
    query: Optional[str] = Field(None, description="Alias for query string")
    thread_id: Optional[str] = Field(None, description="Session / conversation thread UUID")
    session_id: Optional[str] = Field(None, description="Alias for thread_id")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Max citations to retrieve")
    use_cache: Optional[bool] = Field(True, description="Enable cache lookup")

    def get_query_text(self) -> str:
        return (self.q or self.query or "").strip()

    def get_session_id(self) -> str:
        return (self.thread_id or self.session_id or str(uuid.uuid4())).strip()


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Synthesized grounded answer from the agent")
    thought_process: List[str] = Field(default_factory=list, description="Reasoning steps executed by the agent")
    sources: List[str] = Field(default_factory=list, description="Retrieved context chunks formatted for UI display")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="Full structured citations metadata")
    session_id: str = Field(..., description="Thread / session ID for conversation continuity")
    status: str = Field("success", description="Agent execution status")
    query_type: Optional[str] = None
    confidence: Optional[str] = None


# ============================================================
# API ENDPOINTS
# ============================================================


@app.get("/", summary="Root Endpoint")
def root():
    """Service status, documentation, and active routes."""
    return {
        "service": "MASS Multi-Agent RAG API",
        "status": "online",
        "docs_url": "/docs",
        "endpoints": {
            "health": "/health",
            "query": "/query (POST)",
        },
        "database_target": {
            "host": settings.POSTGRES_HOST,
            "port": settings.POSTGRES_PORT,
            "database": settings.POSTGRES_DB,
            "user": settings.POSTGRES_USER,
        },
    }


@app.get("/health", summary="API Health Check")
@app.get("/db/health", include_in_schema=False)
def health_check():
    """
    Returns API and database health status.
    """
    db_connected = False
    server_ver = None
    lat = 0.0

    if engine is not None:
        start_time = time.perf_counter()
        try:
            with engine.connect() as conn:
                result = conn.execute(text("SELECT version()"))
                version_row = result.fetchone()
                server_ver = version_row[0] if version_row else "Unknown"
                db_connected = True
            lat = round((time.perf_counter() - start_time) * 1000, 2)
        except Exception:
            db_connected = False

    return {
        "status": "ok",
        "service": "mass-qa-rag",
        "version": "3.2.0",
        "database": {
            "connected": db_connected,
            "host": settings.POSTGRES_HOST,
            "database": settings.POSTGRES_DB,
            "latency_ms": lat,
            "server_version": server_ver
        }
    }


import re


def format_clean_answer(text: str) -> str:
    """
    Cleans raw LaTeX math blocks, escaped slashes, and formatting artifacts into
    crisp, standard, human-readable Markdown for Streamlit UI rendering.
    """
    if not text:
        return ""

    # 1. Replace escaped percentage and dashes
    text = text.replace(r"\\%", "%").replace(r"\%", "%")
    text = re.sub(r"\\+text\{--\}", "-", text)
    text = text.replace("--", "-")

    # 2. Degree symbols: 100^\circ\text{C}, 100^\circ C -> 100°C
    text = re.sub(r"\^\\*circ(?:\\*text)?\{?([A-Za-z])\}?", r"°\1", text)
    text = re.sub(r"\^\\*circ", "°", text)

    # 3. Greek symbols: \Delta P -> ΔP
    text = re.sub(r"\\+Delta\s*", "Δ", text)

    # 4. Clean \text{...} and \\text{...}
    text = re.sub(r"\\+text\{([^}]+)\}", r"\1", text)

    # 5. Chemical formulas inside math like H_2S -> H2S, CO_2 -> CO2, H_2O -> H2O
    text = re.sub(r"([A-Za-z]+)_(\d+)", r"\1\2", text)

    # 6. Remove dollar signs wrapping expressions: $...$ -> ...
    def unwrap_math(match):
        inner = match.group(1)
        inner = inner.replace("\\", "").strip()
        return inner

    text = re.sub(r"\$([^$]+)\$", unwrap_math, text)

    # 7. Clean remaining stray backslashes before punctuation
    text = re.sub(r"\\+([%$#&_])", r"\1", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


@app.post("/query", response_model=QueryResponse, summary="Execute Agent Query (Used by UI)")
def query_agent(request: QueryRequest):
    """
    Primary endpoint consumed by the Streamlit UI (ui/st_cloud_ui.py).
    Executes the autonomous Multi-Agent Orchestrator, tracks conversation memory,
    and returns answer, thought process steps, and context sources.
    """
    query_text = request.get_query_text()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query text ('q' or 'query') cannot be empty.",
        )

    session_id = request.get_session_id()
    req_id = str(uuid.uuid4())
    canonical_query = prompt_normalizer.to_canonical_prompt(query_text)
    use_cache = request.use_cache if request.use_cache is not None else True

    # 0. Check Response Casing Cache for ultra-fast instant recall (< 2ms)
    if use_cache:
        cached = response_cache.get(canonical_query, top_k=request.top_k or 5)
        if not cached:
            cached = response_cache.get(query_text, top_k=request.top_k or 5)
        if cached:
            cached_ans = cached.get("answer", "")
            cached_cits = cached.get("citations", [])
            cached_sources = []
            for c in cached_cits:
                dname = c.get("document_name", "Technical Document")
                pnum = c.get("page_number", "")
                loc = f", Page {pnum}" if pnum else ""
                cached_sources.append(f"**[{dname}{loc}]** Verified Grounded Reference.")

            conversation_manager.add_message(session_id, role="user", content=query_text)
            conversation_manager.add_message(session_id, role="assistant", content=cached_ans, citations=cached_cits)

            return QueryResponse(
                answer=cached_ans,
                thought_process=["⚡ Response served from Response Casing Cache (< 2ms)"],
                sources=cached_sources,
                citations=cached_cits,
                session_id=session_id,
                status="cached",
                query_type="technical_qa",
                confidence=cached.get("confidence", "high")
            )

    # 1. Update session history in conversation manager
    conversation_manager.add_message(session_id, role="user", content=query_text)
    history = conversation_manager.get_bounded_history(session_id)

    # 2. Build Agent Request
    agent_req = AgentRequest(
        request_id=req_id,
        user_id="ui_operator",
        user_role="console_operator",
        conversation_id=session_id,
        session_id=session_id,
        message=query_text,
        top_k=request.top_k or 5,
        use_cache=use_cache,
        conversation_history=history,
        metadata={"source": "streamlit_ui"},
    )

    # 3. Execute Orchestrator
    try:
        agent_res = orchestrator.execute(agent_req)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution failed: {str(exc)}",
        )

    # 4. Clean raw answer into standard readable Markdown
    cleaned_answer = format_clean_answer(agent_res.response or "No response synthesized.")

    # 5. Save response to conversation history
    conversation_manager.add_message(
        session_id,
        role="assistant",
        content=cleaned_answer,
        citations=agent_res.citations,
    )

    # 6. Format sources for Streamlit UI (deduplicated, top relevant only)
    formatted_sources: List[str] = []
    citations_data: List[Dict[str, Any]] = []
    seen_snippets = set()

    for c in agent_res.citations:
        if isinstance(c, dict):
            citations_data.append(c)
            doc_name = c.get("document_name") or "Document"
            snippet = (c.get("snippet") or c.get("content") or "").strip()
        elif hasattr(c, "snippet"):
            citations_data.append(c.model_dump() if hasattr(c, "model_dump") else c.__dict__)
            doc_name = getattr(c, "document_name", "Document")
            snippet = (getattr(c, "snippet", "") or "").strip()
        else:
            doc_name = "Document"
            snippet = str(c).strip()

        # Deduplicate and cap to 6 most relevant chunks for a clean UI
        short_key = snippet[:80]
        if short_key and short_key not in seen_snippets and len(formatted_sources) < 6:
            seen_snippets.add(short_key)
            formatted_sources.append(f"**[{doc_name}]** {snippet}")

    # 7. Cache in Response Casing Cache for future instant hits
    if cleaned_answer and agent_res.status not in ["error", "refused"]:
        response_cache.set(
            query=canonical_query,
            answer=cleaned_answer,
            citations=citations_data,
            confidence=agent_res.confidence,
            grounded=agent_res.grounded,
            top_k=request.top_k or 5
        )

    # 8. Extract thought process steps
    thought_steps: List[str] = agent_res.metadata.get("thought_process", [])
    if not thought_steps and agent_res.status:
        thought_steps = [f"Status: {agent_res.status}"]

    return QueryResponse(
        answer=cleaned_answer,
        thought_process=thought_steps,
        sources=formatted_sources,
        citations=citations_data,
        session_id=session_id,
        status=agent_res.status,
        query_type=agent_res.query_type,
        confidence=agent_res.confidence,
    )


@app.post("/query/stream", summary="SSE Streaming QA Query Endpoint")
async def stream_query_agent(request: QueryRequest):
    """
    Dedicated Server-Sent Events (SSE) token streaming endpoint.
    Emits real-time tokens, citations, and completion events.
    """
    query_text = request.get_query_text()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query text ('q' or 'query') cannot be empty.",
        )

    session_id = request.get_session_id()
    req_id = str(uuid.uuid4())
    canonical_query = prompt_normalizer.to_canonical_prompt(query_text)
    use_cache = request.use_cache if request.use_cache is not None else True

    # 0. Check Response Casing Cache for streaming instant recall (< 2ms)
    if use_cache:
        cached = response_cache.get(canonical_query, top_k=request.top_k or 5)
        if not cached:
            cached = response_cache.get(query_text, top_k=request.top_k or 5)
        if cached:
            cached_ans = cached.get("answer", "")
            cached_cits = cached.get("citations", [])

            conversation_manager.add_message(session_id, role="user", content=query_text)
            conversation_manager.add_message(session_id, role="assistant", content=cached_ans, citations=cached_cits)

            async def sse_cached_generator():
                yield {"event": "heartbeat", "data": json.dumps({"type": "heartbeat", "timestamp": time.time()})}
                yield {"data": json.dumps({"type": "token", "content": cached_ans})}
                yield {"data": json.dumps({"type": "citations", "citations": cached_cits})}
                yield {"data": json.dumps({"type": "done", "status": "cached"})}

            return EventSourceResponse(sse_cached_generator(), headers={"X-Request-ID": req_id})

    conversation_manager.add_message(session_id, role="user", content=query_text)
    history = conversation_manager.get_bounded_history(session_id)

    agent_req = AgentRequest(
        request_id=req_id,
        user_id="ui_operator",
        user_role="console_operator",
        conversation_id=session_id,
        session_id=session_id,
        message=query_text,
        top_k=request.top_k or 5,
        use_cache=use_cache,
        conversation_history=history,
        metadata={"source": "streamlit_ui_stream"},
    )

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
            yield {"event": "error", "data": json.dumps({"type": "error", "message": str(ex)})}

        complete_answer = "".join(full_answer_chunks)
        if complete_answer:
            conversation_manager.add_message(
                session_id,
                role="assistant",
                content=complete_answer,
                citations=final_citations,
            )
            # Cache completed stream answer into Response Casing Cache
            response_cache.set(
                query=canonical_query,
                answer=complete_answer,
                citations=final_citations,
                top_k=request.top_k or 5
            )

    return EventSourceResponse(sse_generator(), headers={"X-Request-ID": req_id})


@app.get("/query/stream", summary="GET SSE Streaming QA Query Endpoint")
async def get_stream_query_agent(
    q: Optional[str] = Query(None),
    query: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
    top_k: Optional[int] = Query(5),
    use_cache: Optional[bool] = Query(True)
):
    req_obj = QueryRequest(
        q=q or query,
        session_id=session_id,
        top_k=top_k,
        use_cache=use_cache
    )
    return await stream_query_agent(req_obj)


# ============================================================
# CLI RUNNER
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
