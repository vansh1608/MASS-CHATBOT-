"""
Agent-to-Agent (A2A) Peer-to-Peer Communication Contracts & Protocol.
Defines strongly typed message schemas, peer intents, and response structures.
"""

from enum import Enum
from typing import Optional, Dict, Any, List
import uuid
import time
from pydantic import BaseModel, Field


class A2AIntent(str, Enum):
    """Inter-agent peer communication intents."""
    CONSULT = "CONSULT"        # Ask peer for domain expertise or technical analysis
    VERIFY = "VERIFY"          # Ask peer to critique or audit a proposed parameter / plan
    DELEGATE = "DELEGATE"      # Delegate a sub-task directly to a peer specialist
    INFORM = "INFORM"          # Share telemetry, context updates, or shift notes


class A2AStatus(str, Enum):
    """Status of an A2A peer communication exchange."""
    SUCCESS = "SUCCESS"
    REFUSED = "REFUSED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


class A2AMessage(BaseModel):
    """
    Standard envelope for peer-to-peer agent messages.
    Includes loop prevention (hop_count) and session tracing.
    """
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender_id: str
    recipient_id: str
    intent: A2AIntent = A2AIntent.CONSULT
    content: str
    context: Dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None
    hop_count: int = 0
    max_hops: int = 3
    created_at: float = Field(default_factory=time.time)


class A2AResponse(BaseModel):
    """
    Structured response returned from a peer agent.
    """
    response_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    request_message_id: str
    responder_id: str
    recipient_id: str
    status: A2AStatus = A2AStatus.SUCCESS
    content: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    confidence: str = "high"
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
