"""
Safety & Interlock Audit Specialist Agent.
Specializes in Safety Instrumented Systems (SIS), Safety Integrity Levels (SIL),
emergency shutdown (ESD) logic, and process safety interlocks.
"""

from typing import Optional, Dict, Any, Generator
import time
import logfire

from app.agents.base import BaseAgent
from app.agents.contracts import AgentRequest, RequestContext, AgentResult
from app.agents.registry import agent_registry
from app.gateway import get_langchain_llm
from app.services.retrieval.hybrid import retrieve
from langchain_core.messages import SystemMessage, HumanMessage


SAFETY_AUDIT_SYSTEM_PROMPT = """You are the MASS Process Safety & Functional Safety (TÜV Certified) Specialist.
Your domain expertise covers:
1. IEC 61508 / IEC 61511 Functional Safety standards in petrochemical processing.
2. Safety Integrity Levels (SIL 1, SIL 2, SIL 3) and Probability of Failure on Demand (PFD).
3. Safety Instrumented Systems (SIS) & Safety Instrumented Functions (SIF).
4. Emergency Shutdown (ESD) Matrices: 1oo2, 2oo3 voting logic, cause-and-effect diagrams.
5. Relief Devices: Pressure Safety Valves (PSV), Rupture Disks, Flare Headers, and Depressurization.
6. Hazardous Gas Safety: Toxic gas (H2S) thresholds, Lower Explosive Limits (LEL), and area classifications.

Instructions:
- Provide rigorous safety evaluations, voting architecture explanations, setpoint interlock verifications, and compliance guidance.
- When peer agents consult you on an operational procedure or operating parameter, audit the safety implications and highlight critical interlocks.
"""


class SafetyAuditAgent(BaseAgent):
    """
    Autonomous domain specialist for Process Safety & Safety Instrumented Systems.
    Collaborates peer-to-peer with AgenticRAGAgent and LoopEngineeringAgent.
    """

    def __init__(self):
        super().__init__(
            agent_id="safety_audit_agent",
            name="MASS Process Safety & Functional Safety Specialist",
            description="Specialist in SIL/SIS safety interlocks, ESD voting logic, PSV sizing, and IEC 61511 functional safety.",
            capabilities=[
                "functional_safety_iec61511",
                "sil_verification",
                "esd_interlock_logic",
                "psv_relief_analysis",
                "a2a_peer_collaboration"
            ],
            supports_streaming=False
        )
        self._llm = get_langchain_llm(feature="safety_audit")

    def execute(self, request: AgentRequest, context: Optional[RequestContext] = None) -> AgentResult:
        t_start = time.time()
        query = request.message

        with logfire.span("🛡️ Safety Audit Agent Execution", query=query[:50]):
            # 1. Retrieve safety interlock documentation & HAZOP records
            try:
                candidates = retrieve(query=f"safety interlock {query}", top_k=3, mode="auto")
                doc_context = "\n\n".join([f"Passage: {c.content}" for c in candidates]) if candidates else "No specific safety interlock document found."
                citations = [
                    {
                        "source": c.document_name,
                        "chunk_id": c.chunk_id,
                        "text": c.content[:200]
                    }
                    for c in candidates
                ]
            except Exception as ex:
                logfire.warning(f"[SafetyAuditAgent] Retrieval failed: {ex}")
                doc_context = "Knowledge base retrieval unavailable."
                citations = []

            # 2. Reason and Synthesize Safety Audit Technical Response
            prompt = (
                f"SAFETY DOCUMENTATION EVIDENCE:\n{doc_context}\n\n"
                f"SAFETY & INTERLOCK INQUIRY:\n{query}\n\n"
                f"Provide a structured safety audit including:\n"
                f"- Safety Instrumented Function (SIF) & Target SIL (SIL 1/2/3)\n"
                f"- Initiator & Final Element Voting Logic (e.g., 2oo3 pressure transmitters triggering ESD valve)\n"
                f"- Trip Setpoints, Response Time, and Safe State (Fail-Safe Position)\n"
                f"- Operational Precautions & Interlock Override Restrictions"
            )

            try:
                ai_msg = self._llm.invoke([
                    SystemMessage(content=SAFETY_AUDIT_SYSTEM_PROMPT),
                    HumanMessage(content=prompt)
                ])
                answer = ai_msg.content if hasattr(ai_msg, "content") else str(ai_msg)
            except Exception as llm_ex:
                logfire.error(f"[SafetyAuditAgent] LLM generation error: {llm_ex}")
                answer = f"Safety Audit Specialist analysis: Failed to complete audit due to {llm_ex}"

            t_exec = round((time.time() - t_start) * 1000, 2)

            return AgentResult(
                request_id=request.request_id,
                agent_id=self.agent_id,
                status="success",
                success=True,
                response=answer,
                citations=citations,
                confidence="high" if citations else "medium",
                query_type="safety_audit",
                grounded=bool(citations),
                retrieval_count=len(citations),
                execution_time_ms=t_exec,
                metadata={
                    "specialist": "SafetyAuditAgent",
                    "plan": [
                        "Retrieved safety interlock and SIL documentation.",
                        "Audited voting logic, trip setpoints, and safe state.",
                        "Formulated functional safety engineering recommendations."
                    ]
                }
            )

    def stream(self, request: AgentRequest, context: Optional[RequestContext] = None) -> Generator[Dict[str, Any], None, None]:
        result = self.execute(request, context)
        yield {"type": "token", "content": result.response}
        yield {"type": "done", "request_id": result.request_id, "metadata": result.metadata}


# Singleton instance and registry enrollment
safety_audit_agent = SafetyAuditAgent()

if not agent_registry.has("safety_audit_agent"):
    agent_registry.register(safety_audit_agent)
