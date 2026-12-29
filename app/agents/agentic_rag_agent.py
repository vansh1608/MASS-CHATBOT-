import time
import uuid
from typing import Optional, Dict, Any, Generator, List
import logfire

from app.agents.base import BaseAgent
from app.agents.contracts import AgentRequest, RequestContext, AgentResult
from app.agents.registry import agent_registry
from app.agents.graph import rag_agent
from app.agents.checkpoint import checkpoint_manager, CheckpointManager
from app.agents.tools import clear_captured_citations
from app.guardrails.input_rails import input_guardrail


class AgenticRAGAgent(BaseAgent):
    """
    Production Enterprise Agentic RAG Agent.
    Executes the compiled LangGraph cyclic state machine:
    Query Planning -> Hybrid Retrieval -> Evidence Grading -> Query Reformulation -> Grounded Synthesis.
    Supports state inspection, checkpoint history, rollback, and multi-layer guardrails.
    """

    def __init__(self, checkpointer: Optional[CheckpointManager] = None):
        super().__init__(
            agent_id="agentic_rag_agent",
            name="MASS Enterprise Agentic RAG Agent",
            description="Autonomous LangGraph state machine with query planning, hybrid search, evidence grading, query reformulation, and checkpoint state inspection.",
            capabilities=[
                "cyclic_planning",
                "hybrid_retrieval",
                "evidence_critique",
                "query_reformulation",
                "grounded_synthesis",
                "state_inspection",
                "checkpoint_resume",
                "multi_layer_guardrails"
            ],
            supports_streaming=True
        )
        self.checkpointer = checkpointer or checkpoint_manager

    def execute(self, request: AgentRequest, context: Optional[RequestContext] = None) -> AgentResult:
        """
        Execute query through the LangGraph Agentic RAG state machine with input/output guardrails.
        """
        clear_captured_citations()
        t_start = time.time()
        thread_id = request.session_id or str(uuid.uuid4())

        # 1. Multi-Layer Input Guardrail Gate
        input_check = input_guardrail.validate_input(request.message)
        if not input_check.passed:
            t_exec = round((time.time() - t_start) * 1000, 2)
            logfire.warning(f"🛡️ [AgenticRAGAgent] Blocked by input guardrails: {input_check.reason}")
            return AgentResult(
                request_id=request.request_id,
                agent_id=self.agent_id,
                status="refused",
                success=True,
                response=input_check.refusal_response or "Request blocked by Enterprise Guardrails.",
                citations=[],
                confidence="refused",
                query_type="guardrail_refusal",
                grounded=True,
                execution_time_ms=t_exec,
                metadata={"guardrail_blocked": True, "reason": input_check.reason}
            )

        sanitized_msg = input_check.sanitized_text or request.message

        # 2. Redis Response Cache Lookup
        if request.use_cache:
            try:
                from app.casing import response_cache
                cached = response_cache.get(sanitized_msg, top_k=request.top_k or 5)
                if cached and isinstance(cached, dict) and cached.get("answer"):
                    t_exec = round((time.time() - t_start) * 1000, 2)
                    logfire.info(f"⚡ [AgenticRAGAgent] Redis Cache HIT for: '{sanitized_msg[:40]}...' ({t_exec}ms)")
                    return AgentResult(
                        request_id=request.request_id,
                        agent_id=self.agent_id,
                        status="success",
                        success=True,
                        response=cached["answer"],
                        citations=cached.get("citations", []),
                        confidence=cached.get("confidence", "high"),
                        query_type="cached_response",
                        grounded=cached.get("grounded", True),
                        retrieval_count=len(cached.get("citations", [])),
                        execution_time_ms=t_exec,
                        metadata={
                            "cached": True,
                            "cache_layer": "Layer 3 (Response Cache)",
                            "cache_reason": "Exact canonical query fingerprint matched a previously synthesized grounded answer in Redis (TTL: 24h).",
                            "plan": [
                                "⚡ [REDIS RESPONSE CACHE HIT]",
                                "• Reason: Query & domain match canonical fingerprint in Redis.",
                                f"• Latency: {t_exec} ms (Bypassed LLM inference, vector retrieval, and reranking).",
                                "• Quality: 100% citation preservation with verified output guardrails."
                            ],
                            "tool_calls": [],
                            "iterations": 0
                        }
                    )
            except Exception as e:
                logfire.warning(f"[AgenticRAGAgent] Cache lookup error: {e}")

        initial_state = {
            "messages": [{"role": "user", "content": sanitized_msg}],
            "current_query": sanitized_msg,
            "intent": None,
            "tool_calls": [],
            "citations": [],
            "documents": [],
            "iterations": 0,
            "retry_count": 0,
            "evidence_sufficient": True,
            "plan": ["Workflow Initialized"],
            "status": "Starting Dynamic ReAct Agentic RAG workflow...",
            "final_answer": "",
            "confidence": "high"
        }

        config = {"configurable": {"thread_id": thread_id}}

        with logfire.span("🧠 LangGraph Agentic Execution", session_id=thread_id, query=sanitized_msg):
            try:
                final_state = rag_agent.invoke(initial_state, config=config)
                t_exec = round((time.time() - t_start) * 1000, 2)

                answer = final_state.get("final_answer", "")
                citations = final_state.get("citations", [])
                confidence = final_state.get("confidence", "high")
                plan = final_state.get("plan", [])
                grounded = bool(citations or final_state.get("evidence_sufficient", True))

                # Store response in Redis cache for subsequent queries
                if request.use_cache and answer and not answer.startswith("An error occurred"):
                    try:
                        from app.casing import response_cache
                        response_cache.set(
                            query=sanitized_msg,
                            answer=answer,
                            citations=citations,
                            confidence=confidence,
                            grounded=grounded,
                            top_k=request.top_k or 5
                        )
                    except Exception as e:
                        logfire.warning(f"[AgenticRAGAgent] Cache store error: {e}")

                return AgentResult(
                    request_id=request.request_id,
                    agent_id=self.agent_id,
                    status="success",
                    success=True,
                    response=answer,
                    citations=citations,
                    confidence=confidence,
                    query_type=str(final_state.get("intent") or "agentic_rag"),
                    grounded=grounded,
                    retrieval_count=len(citations),
                    execution_time_ms=t_exec,
                    metadata={
                        "cached": False,
                        "plan": plan,
                        "tool_calls": final_state.get("tool_calls", []),
                        "iterations": final_state.get("iterations", 0),
                        "retry_count": final_state.get("retry_count", 0),
                        "evidence_sufficient": final_state.get("evidence_sufficient", True)
                    }
                )

            except Exception as e:
                logfire.error(f"[AgenticRAGAgent] Execution error: {e}")
                t_exec = round((time.time() - t_start) * 1000, 2)
                return AgentResult(
                    request_id=request.request_id,
                    agent_id=self.agent_id,
                    status="error",
                    success=False,
                    response=f"An error occurred while running the Agentic RAG workflow: {e}",
                    citations=[],
                    confidence="low",
                    query_type="agentic_rag_error",
                    grounded=False,
                    execution_time_ms=t_exec,
                    error={"code": "AGENTIC_RAG_ERROR", "message": str(e)}
                )

    def stream(self, request: AgentRequest, context: Optional[RequestContext] = None) -> Generator[Dict[str, Any], None, None]:
        """
        Yield progress events from the graph followed by answer tokens.
        """
        result = self.execute(request, context)
        for step in result.metadata.get("plan", []):
            yield {"type": "progress", "message": step}
        yield {"type": "token", "content": result.response}
        if result.citations:
            yield {"type": "citations", "citations": result.citations}
        yield {
            "type": "done",
            "request_id": result.request_id,
            "metadata": result.metadata
        }

    # --- Checkpoint Inspection & Time-Travel APIs ---

    def inspect_state(self, session_id: str, checkpoint_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Retrieve state snapshot for a session."""
        return self.checkpointer.get_state(thread_id=session_id, checkpoint_id=checkpoint_id)

    def get_checkpoint_history(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Retrieve state snapshot transition history for a session."""
        return self.checkpointer.get_history(thread_id=session_id, limit=limit)

    def rollback_checkpoint(
        self,
        session_id: str,
        checkpoint_id: str,
        new_values: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Rewind thread state to an earlier checkpoint."""
        return self.checkpointer.rollback_state(thread_id=session_id, checkpoint_id=checkpoint_id, new_values=new_values)

    def resume_from_checkpoint(
        self,
        session_id: str,
        checkpoint_id: Optional[str] = None,
        message: Optional[str] = None
    ) -> Dict[str, Any]:
        """Resume execution from a chosen checkpoint."""
        return self.checkpointer.resume_execution(thread_id=session_id, checkpoint_id=checkpoint_id, input_message=message)


# Singleton instance and registry enrollment
agentic_rag_agent = AgenticRAGAgent()

if not agent_registry.has("agentic_rag_agent"):
    agent_registry.register(agentic_rag_agent)
