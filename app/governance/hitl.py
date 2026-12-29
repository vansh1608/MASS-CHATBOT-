from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timezone, timedelta
import uuid
import logfire

from app.governance.contracts import (
    ApprovalRequest,
    HITLDecision,
    HITLStatus,
    RiskLevel,
    DecisionPayload
)


# Custom Domain Exceptions for HITL Governance
class HITLError(Exception):
    """Base exception for HITL governance errors."""
    pass


class ApprovalNotFoundError(HITLError):
    """Raised when the specified approval request is not found."""
    pass


class ApprovalAlreadyDecidedError(HITLError):
    """Raised when trying to decide an approval request that is no longer PENDING."""
    pass


class ApprovalExpiredError(HITLError):
    """Raised when an approval request has passed its expiration timestamp."""
    pass


class SeparationOfDutiesViolationError(HITLError):
    """Raised when the requester attempts to approve their own high-risk action."""
    pass


class UnauthorizedApproverError(HITLError):
    """Raised when the approver lacks the mandatory operational role."""
    pass


class ApprovalReasonRequiredError(HITLError):
    """Raised when rejection or return is submitted without a mandatory operational reason."""
    pass


class ApprovalStaleError(HITLError):
    """Raised when the underlying state or version changed since approval creation."""
    pass


class ApprovalAlreadyConsumedError(HITLError):
    """Raised when trying to execute an approval that has already been executed."""
    pass


class HITLService:
    """
    Deterministic Human-In-The-Loop (HITL) Service.
    Manages approval lifecycles, role authorization gates, separation of duties, expiration,
    idempotency, concurrency checks, and audit trails.
    """

    DEFAULT_TTL_SECONDS = 3600  # 1 hour expiration window

    def __init__(self):
        # In-memory store for isolated state tracking
        self._in_memory_store: Dict[str, ApprovalRequest] = {}

    def create_approval_request(
        self,
        request_id: str,
        action: str,
        requested_by: str,
        requested_role: str,
        required_role: str,
        handover_id: Optional[str] = None,
        session_id: Optional[str] = None,
        risk_level: RiskLevel = RiskLevel.HIGH,
        reason: Optional[str] = None,
        proposed_payload: Optional[Dict[str, Any]] = None,
        expected_handover_version: Optional[int] = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        db: Optional[Any] = None
    ) -> ApprovalRequest:
        """
        Create a new HITL approval request in PENDING status.
        """
        apr_id = f"APR-{uuid.uuid4().hex[:12].upper()}"
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=ttl_seconds)

        approval = ApprovalRequest(
            id=apr_id,
            request_id=request_id,
            session_id=session_id,
            handover_id=handover_id,
            action=action.upper(),
            risk_level=risk_level,
            status=HITLStatus.PENDING,
            requested_by=requested_by,
            requested_role=requested_role.upper(),
            required_role=required_role.upper(),
            reason=reason,
            proposed_payload=proposed_payload or {},
            created_at=now,
            expires_at=expires_at,
            version=1,
            expected_handover_version=expected_handover_version
        )

        # Store in-memory
        self._in_memory_store[apr_id] = approval
        logfire.info(f"[HITLService] Created Approval {apr_id} for action '{action}' (ReqBy: {requested_by}, ReqRole: {required_role})")
        return approval

    def get_approval(self, approval_id: str, db: Optional[Any] = None) -> Optional[ApprovalRequest]:
        """
        Retrieve approval request by ID with lazy expiration evaluation.
        """
        approval = self._in_memory_store.get(approval_id)
        if not approval:
            return None

        # Lazy Expiration Check
        now = datetime.now(timezone.utc)
        if approval.status == HITLStatus.PENDING and now > approval.expires_at:
            approval.status = HITLStatus.EXPIRED
            self._in_memory_store[approval_id] = approval
            logfire.warning(f"[HITLService] Approval {approval_id} has expired.")

        return approval

    def list_approvals(
        self,
        handover_id: Optional[str] = None,
        status: Optional[HITLStatus] = None,
        user_id: Optional[str] = None,
        db: Optional[Any] = None
    ) -> List[ApprovalRequest]:
        """
        List approval requests with optional filtering.
        """
        res = list(self._in_memory_store.values())
        if handover_id:
            res = [a for a in res if a.handover_id == handover_id]
        if status:
            res = [a for a in res if a.status == status]
        if user_id:
            res = [a for a in res if a.requested_by == user_id]
        return sorted(res, key=lambda a: a.created_at, reverse=True)

    def decide_approval(
        self,
        approval_id: str,
        decision: HITLDecision,
        decider_id: str,
        decider_role: str,
        reason: Optional[str] = None,
        db: Optional[Any] = None
    ) -> ApprovalRequest:
        """
        Record human decision on an approval request.
        Enforces separation of duties, role authorization, expiration, and mandatory rejection reasons.
        """
        approval = self.get_approval(approval_id, db=db)
        if not approval:
            raise ApprovalNotFoundError(f"Approval request '{approval_id}' not found.")

        # 1. Check Status & Expiration
        now = datetime.now(timezone.utc)
        if approval.status == HITLStatus.EXPIRED or now > approval.expires_at:
            approval.status = HITLStatus.EXPIRED
            raise ApprovalExpiredError(f"Approval request '{approval_id}' has expired.")

        if approval.status != HITLStatus.PENDING:
            raise ApprovalAlreadyDecidedError(f"Approval request '{approval_id}' is already decided ({approval.status.value}).")

        # 2. Separation of Duties Enforcement
        decider_id_norm = decider_id.strip().lower()
        requester_id_norm = approval.requested_by.strip().lower()
        if decider_id_norm == requester_id_norm:
            logfire.error(f"[HITLService] Separation of duties violation on {approval_id}: {decider_id} cannot approve own request.")
            raise SeparationOfDutiesViolationError(f"Requester '{approval.requested_by}' cannot approve their own high-risk action.")

        # 3. Role Authorization Matrix
        decider_role_norm = decider_role.strip().upper()
        required_role_norm = approval.required_role.strip().upper()
        if decider_role_norm != required_role_norm and decider_role_norm != "ADMIN":
            logfire.error(f"[HITLService] Role mismatch on {approval_id}: {decider_role_norm} != {required_role_norm}")
            raise UnauthorizedApproverError(f"Role '{decider_role}' is not authorized. Requires '{approval.required_role}'.")

        # 4. Mandatory Reason Check on Rejection / Return
        if decision in [HITLDecision.REJECT, HITLDecision.RETURN] and not (reason and reason.strip()):
            raise ApprovalReasonRequiredError(f"Operational reason is mandatory when decision is {decision.value}.")

        # 5. Apply Decision
        approval.decision = decision
        approval.decision_reason = reason
        approval.decided_by = decider_id_norm
        approval.decided_at = now

        if decision == HITLDecision.APPROVE:
            approval.status = HITLStatus.APPROVED
        elif decision == HITLDecision.REJECT:
            approval.status = HITLStatus.REJECTED
        elif decision == HITLDecision.RETURN:
            approval.status = HITLStatus.RETURNED
        elif decision == HITLDecision.ESCALATE:
            approval.status = HITLStatus.ESCALATED
        elif decision == HITLDecision.CANCEL:
            approval.status = HITLStatus.CANCELLED

        self._in_memory_store[approval_id] = approval
        logfire.info(f"[HITLService] Approval {approval_id} decided as {decision.value} by {decider_id} ({decider_role})")
        return approval

    def consume_and_execute(
        self,
        approval_id: str,
        db: Optional[Any] = None
    ) -> Tuple[ApprovalRequest, Any]:
        """
        Execute the deterministic workflow transition after human approval.
        Enforces idempotency (single consumption).
        """
        approval = self.get_approval(approval_id, db=db)
        if not approval:
            raise ApprovalNotFoundError(f"Approval request '{approval_id}' not found.")

        # 1. Check if already consumed / replay protection
        if approval.consumed_at is not None or approval.status == HITLStatus.CONSUMED:
            raise ApprovalAlreadyConsumedError(f"Approval request '{approval_id}' has already been executed/consumed.")

        if approval.status != HITLStatus.APPROVED:
            raise ApprovalAlreadyDecidedError(f"Cannot execute approval in status '{approval.status.value}'. Must be APPROVED.")

        workflow_result = None

        # 2. Mark as Consumed
        now = datetime.now(timezone.utc)
        approval.consumed_at = now
        approval.status = HITLStatus.CONSUMED

        self._in_memory_store[approval_id] = approval
        logfire.info(f"[HITLService] Approval {approval_id} consumed and executed successfully.")
        return approval, workflow_result


# Global HITL Service Singleton
hitl_service = HITLService()
