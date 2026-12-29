"""
Agent-to-Agent (A2A) Peer-to-Peer Communication Bus.
Enables direct, decentralized inter-agent collaboration with loop protection and audit logging.
"""

from typing import Optional, Dict, Any, List
import time
import logfire

from app.agents.a2a.contracts import A2AMessage, A2AResponse, A2AStatus, A2AIntent
from app.agents.registry import agent_registry
from app.agents.contracts import AgentRequest


class A2APeerBus:
    """
    In-memory direct peer-to-peer message dispatcher for autonomous agents.
    Provides:
    1. Dynamic Peer Agent Discovery via AgentRegistry.
    2. Infinite Loop Guard: Rejects messages exceeding max_hops or self-referential cycles.
    3. Direct Synchronous & Asynchronous Peer Message Dispatch.
    4. Full Audit Trail of peer exchanges.
    """

    def __init__(self, default_max_hops: int = 3):
        self.default_max_hops = default_max_hops
        self._audit_ledger: List[Dict[str, Any]] = []

    def get_ledger(self, session_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve historical A2A communication records."""
        if session_id:
            filtered = [entry for entry in self._audit_ledger if entry.get("session_id") == session_id]
            return filtered[-limit:]
        return self._audit_ledger[-limit:]

    def send_message(self, message: A2AMessage) -> A2AResponse:
        """
        Deliver message directly from sender agent to recipient peer agent.
        """
        t_start = time.time()

        # 1. Loop Prevention Guard
        if message.hop_count >= message.max_hops:
            logfire.warning(
                f"🛑 [A2ABus] Hop limit exceeded ({message.hop_count}/{message.max_hops}) "
                f"from '{message.sender_id}' to '{message.recipient_id}'"
            )
            return A2AResponse(
                request_message_id=message.message_id,
                responder_id="a2a_bus",
                recipient_id=message.sender_id,
                status=A2AStatus.REFUSED,
                content=f"A2A Loop Prevention: Message exceeded maximum peer hop budget ({message.max_hops}).",
                metadata={"error": "MAX_HOPS_EXCEEDED", "hop_count": message.hop_count}
            )

        if message.sender_id == message.recipient_id:
            return A2AResponse(
                request_message_id=message.message_id,
                responder_id="a2a_bus",
                recipient_id=message.sender_id,
                status=A2AStatus.REFUSED,
                content="A2A Validation Error: Agent cannot send a peer message to itself.",
                metadata={"error": "SELF_CALL_PROHIBITED"}
            )

        with logfire.span(
            f"🤝 A2A P2P: {message.sender_id} -> {message.recipient_id}",
            intent=message.intent.value,
            hop=message.hop_count
        ):
            # 2. Peer Discovery via AgentRegistry
            peer_agent = agent_registry.get(message.recipient_id)
            if not peer_agent:
                available = [a.get("agent_id") for a in agent_registry.list_agents()]
                logfire.error(f"[A2ABus] Peer agent '{message.recipient_id}' not found. Available: {available}")
                return A2AResponse(
                    request_message_id=message.message_id,
                    responder_id="a2a_bus",
                    recipient_id=message.sender_id,
                    status=A2AStatus.FAILED,
                    content=f"Peer agent '{message.recipient_id}' is not registered. Available peer agents: {available}",
                    metadata={"error": "AGENT_NOT_FOUND", "available_agents": available}
                )

            # 3. Construct AgentRequest for Peer Execution
            peer_req = AgentRequest(
                message=message.content,
                session_id=message.session_id or f"a2a_{message.message_id}",
                use_cache=True,
                metadata={
                    "a2a": True,
                    "sender_id": message.sender_id,
                    "hop_count": message.hop_count + 1,
                    "intent": message.intent.value,
                    **message.context
                }
            )

            try:
                # 4. Invoke Peer Directly
                result = peer_agent.execute(peer_req)
                t_exec = round((time.time() - t_start) * 1000, 2)

                response = A2AResponse(
                    request_message_id=message.message_id,
                    responder_id=message.recipient_id,
                    recipient_id=message.sender_id,
                    status=A2AStatus.SUCCESS if result.success else A2AStatus.FAILED,
                    content=result.response,
                    citations=result.citations or [],
                    confidence=result.confidence,
                    execution_time_ms=t_exec,
                    metadata={
                        "plan": result.metadata.get("plan", []),
                        "tool_calls": result.metadata.get("tool_calls", []),
                        "grounded": result.grounded
                    }
                )

                # 5. Record Audit Entry
                self._audit_ledger.append({
                    "message_id": message.message_id,
                    "response_id": response.response_id,
                    "sender_id": message.sender_id,
                    "recipient_id": message.recipient_id,
                    "intent": message.intent.value,
                    "hop_count": message.hop_count,
                    "status": response.status.value,
                    "execution_time_ms": t_exec,
                    "timestamp": time.time(),
                    "session_id": message.session_id
                })

                return response

            except Exception as e:
                t_exec = round((time.time() - t_start) * 1000, 2)
                logfire.error(f"[A2ABus] Error in peer agent '{message.recipient_id}': {e}")
                return A2AResponse(
                    request_message_id=message.message_id,
                    responder_id=message.recipient_id,
                    recipient_id=message.sender_id,
                    status=A2AStatus.FAILED,
                    content=f"Error executing peer agent '{message.recipient_id}': {str(e)}",
                    execution_time_ms=t_exec,
                    metadata={"error": str(e)}
                )


# Global Peer-to-Peer Bus Singleton
a2a_bus = A2APeerBus()
