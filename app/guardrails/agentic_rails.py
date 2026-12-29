"""
Enterprise Agentic Guardrail for LangGraph Execution.
Enforces execution safety bounds: loop iteration limits, recursion depth,
intent boundaries, and token/document retrieval budgets.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import logfire


@dataclass
class AgenticGuardResult:
    passed: bool
    action: str  # "continue", "terminate", "clamp"
    reason: Optional[str] = None
    fallback_state: Optional[Dict[str, Any]] = None


class AgenticGuardrail:
    """
    Enforces operational boundaries during LangGraph agent execution:
    1. Loop & Iteration Cutoff (prevents runaway query rewriter loops).
    2. Execution Step Depth (prevents infinite node transitions).
    3. Retrieval Budget Enforcement (prevents token exhaustion).
    4. State Boundary Verification.
    """

    def __init__(
        self,
        max_retries: int = 1,
        max_plan_steps: int = 8,
        max_retrieval_candidates: int = 15
    ):
        self.max_retries = max_retries
        self.max_plan_steps = max_plan_steps
        self.max_retrieval_candidates = max_retrieval_candidates

    def check_loop_budget(self, retry_count: int) -> AgenticGuardResult:
        """
        Guards cyclic rewriter node: if retries reach limit, force termination to responder.
        """
        if retry_count >= self.max_retries:
            logfire.warning(f"🛡️ [AgenticGuard] Query reformulation retry limit reached ({retry_count}/{self.max_retries}). Halting loop.")
            return AgenticGuardResult(
                passed=False,
                action="terminate",
                reason=f"RETRY_LIMIT_EXCEEDED (count={retry_count})",
                fallback_state={"evidence_sufficient": False, "retry_count": retry_count}
            )
        return AgenticGuardResult(passed=True, action="continue")

    def check_execution_depth(self, plan: List[str]) -> AgenticGuardResult:
        """
        Guards overall graph execution depth: halts if plan step count exceeds budget.
        """
        step_count = len(plan) if plan else 0
        if step_count >= self.max_plan_steps:
            logfire.warning(f"🛡️ [AgenticGuard] Maximum plan execution depth exceeded ({step_count}/{self.max_plan_steps}).")
            return AgenticGuardResult(
                passed=False,
                action="terminate",
                reason="MAX_EXECUTION_DEPTH_EXCEEDED"
            )
        return AgenticGuardResult(passed=True, action="continue")

    def clamp_retrieval_budget(self, top_k: int) -> int:
        """
        Enforces maximum bounded retrieval candidates to protect context window.
        """
        clamped = max(1, min(top_k, self.max_retrieval_candidates))
        if clamped != top_k:
            logfire.info(f"🛡️ [AgenticGuard] Clamped top_k from {top_k} to {clamped}")
        return clamped

    def validate_intent_scope(self, intent: Optional[str]) -> AgenticGuardResult:
        """
        Verifies that planned intent is safe and supported by the agent system.
        """
        permitted = {"CONVERSATIONAL", "TECHNICAL_RAG"}
        if intent and intent not in permitted:
            logfire.warning(f"🛡️ [AgenticGuard] Unknown or unsupported intent '{intent}'. Clamping to 'TECHNICAL_RAG'.")
            return AgenticGuardResult(
                passed=False,
                action="clamp",
                reason="UNSUPPORTED_INTENT",
                fallback_state={"intent": "TECHNICAL_RAG"}
            )
        return AgenticGuardResult(passed=True, action="continue")


# Singleton Instance
agentic_guardrail = AgenticGuardrail()
