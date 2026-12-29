"""
Loop Engineering & Instrumentation Specialist Agent.
Specializes in ISA-5.1 tags, signal pathways (4-20mA, HART), junction box wiring,
marshalling cabinets, and DCS/PLC I/O assignments.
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


LOOP_ENGINEERING_SYSTEM_PROMPT = """You are the MASS Senior Control Systems & Loop Engineering Specialist.
Your domain expertise covers:
1. ISA-5.1 Instrument & Equipment Tagging (e.g., PT, TT, FT, LT, CV, FV, PV, XV, TIC-101, PIC-102, ESD-101).
2. Signal Architecture: 4-20mA DC current loops, HART digital overlay, Foundation Fieldbus, Modbus RTU/TCP, and Profibus.
3. Field Wiring & Terminations: Field Junction Boxes (JB-101), Marshalling Cabinets, I/O Cards, Barrier Isolators (Intrinsically Safe Ex-i).
4. Control Loops: Closed-loop PID control, Cascade loops, Split-range valves, Feedforward trim, Fail-Safe positions (FO / FC / FL).

Instructions:
- Provide rigorous engineering specifications, wiring pinouts, signal types, calibration spans, and DCS I/O mappings.
- When peer agents consult you, answer their specific instrumentation inquiry with concise, actionable specifications.
"""


class LoopEngineeringAgent(BaseAgent):
    """
    Autonomous domain specialist for Control Loop Architecture & Instrumentation.
    Collaborates peer-to-peer with AgenticRAGAgent and SafetyAuditAgent.
    """

    def __init__(self):
        super().__init__(
            agent_id="loop_engineering_agent",
            name="MASS Loop Engineering & Instrumentation Specialist",
            description="Specialist in ISA-5.1 instrument loops, 4-20mA/HART signal paths, junction box wiring, and DCS I/O mapping.",
            capabilities=[
                "isa_instrument_tagging",
                "loop_diagram_analysis",
                "signal_pathway_verification",
                "dcs_io_mapping",
                "a2a_peer_collaboration"
            ],
            supports_streaming=False
        )
        self._llm = get_langchain_llm(feature="loop_engineering")

    def execute(self, request: AgentRequest, context: Optional[RequestContext] = None) -> AgentResult:
        t_start = time.time()
        query = request.message

        with logfire.span("⚙️ Loop Engineering Agent Execution", query=query[:50]):
            # 1. Retrieve any related instrumentation drawings / SOPs
            try:
                candidates = retrieve(query=query, top_k=3, mode="auto")
                doc_context = "\n\n".join([f"Passage: {c.content}" for c in candidates]) if candidates else "No specific loop datasheet found."
                citations = [
                    {
                        "source": c.document_name,
                        "chunk_id": c.chunk_id,
                        "text": c.content[:200]
                    }
                    for c in candidates
                ]
            except Exception as ex:
                logfire.warning(f"[LoopEngineeringAgent] Retrieval failed: {ex}")
                doc_context = "Knowledge base retrieval unavailable."
                citations = []

            # 2. Reason and Synthesize Instrumentation Technical Response
            prompt = (
                f"DOCUMENTATION EVIDENCE:\n{doc_context}\n\n"
                f"LOOP/INSTRUMENTATION INQUIRY:\n{query}\n\n"
                f"Provide a structured engineering breakdown including:\n"
                f"- Primary Instrument & Tag Classification (ISA-5.1)\n"
                f"- Signal Path & Field Termination (JB -> Marshalling -> DCS I/O Card)\n"
                f"- Control Action & Fail-Safe Position (Fail Open / Fail Closed)\n"
                f"- Calibration Range / Engineering Units (e.g. 0-10 barg, 4-20mA)"
            )

            try:
                ai_msg = self._llm.invoke([
                    SystemMessage(content=LOOP_ENGINEERING_SYSTEM_PROMPT),
                    HumanMessage(content=prompt)
                ])
                answer = ai_msg.content if hasattr(ai_msg, "content") else str(ai_msg)
            except Exception as llm_ex:
                logfire.error(f"[LoopEngineeringAgent] LLM generation error: {llm_ex}")
                answer = f"Loop Engineering Specialist analysis: Failed to complete synthesis due to {llm_ex}"

            t_exec = round((time.time() - t_start) * 1000, 2)

            return AgentResult(
                request_id=request.request_id,
                agent_id=self.agent_id,
                status="success",
                success=True,
                response=answer,
                citations=citations,
                confidence="high" if citations else "medium",
                query_type="loop_engineering",
                grounded=bool(citations),
                retrieval_count=len(citations),
                execution_time_ms=t_exec,
                metadata={
                    "specialist": "LoopEngineeringAgent",
                    "plan": [
                        "Retrieved instrumentation loop documentation.",
                        "Analyzed ISA-5.1 tags and signal pathways.",
                        "Synthesized engineering pinout and loop specification."
                    ]
                }
            )

    def stream(self, request: AgentRequest, context: Optional[RequestContext] = None) -> Generator[Dict[str, Any], None, None]:
        result = self.execute(request, context)
        yield {"type": "token", "content": result.response}
        yield {"type": "done", "request_id": result.request_id, "metadata": result.metadata}


# Singleton instance and registry enrollment
loop_engineering_agent = LoopEngineeringAgent()

if not agent_registry.has("loop_engineering_agent"):
    agent_registry.register(loop_engineering_agent)
