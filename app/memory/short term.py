"""
Short-Term Working Memory Engine for MASS Multi-Agent RAG.

Provides bounded, token-aware conversational working memory with:
1. Sliding window turn management & token budget enforcement.
2. Dynamic running summary compression for evicted turns.
3. Industrial entity & operational parameter tracking (e.g. CDU-101, PT-101, setpoints).
4. Multi-tier persistence: Thread-safe local cache with Redis synchronization via cache_service.
5. Direct integration with LangGraph AgentState and OpenAI/Portkey chat message formats.
"""

import re
import time
import uuid
import threading
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
import logfire

from app.services.cache import cache_service


# Regex patterns for industrial entity extraction
EQUIPMENT_TAG_PATTERN = re.compile(
    r'\b(?:[A-Z]{2,4}-[0-9]{3,4}[A-Z]?|[A-Z]{2,4}[0-9]{3,4}|API\s+[0-9]+|ASME\s+[A-Z0-9]+|P&ID|ESD-[0-9]{3}|HAZOP|SIL-[1-4])\b',
    re.IGNORECASE
)
PARAMETER_VALUE_PATTERN = re.compile(
    r'(\b[0-9]+(?:\.[0-9]+)?)\s*(psig?|barg?|kpa|mpa|deg\s*c|°c|deg\s*f|°f|gpm|m3/h|kg/h|rpm|v|a|ma)\b',
    re.IGNORECASE
)


class MemoryTurn(BaseModel):
    """Represents a single conversational interaction turn."""
    turn_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: str  # "user" | "assistant" | "system" | "tool"
    content: str
    token_count: int = 0
    created_at: float = Field(default_factory=time.time)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    equipment_tags: List[str] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if self.token_count == 0 and self.content:
            # Heuristic token estimation: ~4 chars per token for English & technical text
            self.token_count = max(1, len(self.content) // 4)


class ShortTermMemory:
    """
    Thread-safe Short-Term Working Memory for a single conversation thread/session.

    Features:
    - Bounded turn window (max_turns) & token window (max_tokens).
    - Rolling running summary of evicted turns to preserve conversational continuity.
    - Active industrial entity and setpoint tracking.
    - Formats ready for LangGraph AgentState and LLM context injection.
    """

    def __init__(
        self,
        session_id: str = "default_session",
        max_turns: int = 8,
        max_tokens: int = 3000,
        summary_threshold_turns: int = 6,
        auto_extract_entities: bool = True
    ):
        self.session_id = session_id
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.summary_threshold_turns = summary_threshold_turns
        self.auto_extract_entities = auto_extract_entities

        self._lock = threading.RLock()
        self._turns: List[MemoryTurn] = []
        self._running_summary: str = ""
        self._entities: Dict[str, Dict[str, Any]] = {}
        self._created_at: float = time.time()
        self._updated_at: float = time.time()

    @property
    def turn_count(self) -> int:
        with self._lock:
            return len(self._turns)

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return sum(t.token_count for t in self._turns)

    @property
    def running_summary(self) -> str:
        with self._lock:
            return self._running_summary

    def add_turn(
        self,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        equipment_tags: Optional[List[str]] = None
    ) -> MemoryTurn:
        """
        Append a new user or assistant turn to working memory.
        Automatically extracts equipment tags and evicts/summarizes overflow turns.
        """
        with self._lock:
            meta = metadata or {}
            detected_tags = list(equipment_tags or [])

            if self.auto_extract_entities and content:
                extracted = [t.upper() for t in EQUIPMENT_TAG_PATTERN.findall(content)]
                for t in extracted:
                    if t not in detected_tags:
                        detected_tags.append(t)
                    # Track in active entities
                    self.remember_entity(
                        name=t,
                        value={"last_role": role, "referenced_at": time.time()},
                        category="equipment_tag"
                    )

                # Extract industrial parameters (e.g. 150 psig, 350 °C)
                for val, unit in PARAMETER_VALUE_PATTERN.findall(content):
                    param_key = f"{val}_{unit.lower()}"
                    self.remember_entity(
                        name=param_key,
                        value={"value": float(val), "unit": unit, "role": role},
                        category="process_parameter"
                    )

            turn = MemoryTurn(
                role=role,
                content=content,
                metadata=meta,
                equipment_tags=detected_tags
            )

            self._turns.append(turn)
            self._updated_at = time.time()

            # Check if turns exceed bounds
            self._prune_and_summarize()
            return turn

    def get_messages(
        self,
        max_turns: Optional[int] = None,
        include_summary: bool = True
    ) -> List[Dict[str, str]]:
        """
        Export recent turns in standard [{"role": "user"|"assistant", "content": "..."}] format.
        If a running summary exists and include_summary is True, prefixes with a system summary note.
        """
        with self._lock:
            turns_to_use = self._turns if max_turns is None else self._turns[-max_turns:]
            messages: List[Dict[str, str]] = []

            if include_summary and self._running_summary.strip():
                messages.append({
                    "role": "system",
                    "content": f"[Previous Conversation Context Summary]: {self._running_summary}"
                })

            for t in turns_to_use:
                messages.append({"role": t.role, "content": t.content})

            return messages

    def get_context_window(
        self,
        token_budget: Optional[int] = None,
        include_entities: bool = True
    ) -> str:
        """
        Render working memory as a formatted context block for LLM prompt conditioning.
        """
        with self._lock:
            budget = token_budget or self.max_tokens
            blocks: List[str] = []

            # 1. Running summary
            if self._running_summary.strip():
                blocks.append(f"PREVIOUS CONVERSATION SUMMARY:\n{self._running_summary.strip()}")

            # 2. Active entities
            if include_entities and self._entities:
                eq_tags = [name for name, d in self._entities.items() if d.get("category") == "equipment_tag"]
                params = [f"{d['value']['value']} {d['value']['unit']}" for name, d in self._entities.items() if d.get("category") == "process_parameter"]
                entity_summary_parts = []
                if eq_tags:
                    entity_summary_parts.append(f"Active Equipment/Standards: {', '.join(eq_tags)}")
                if params:
                    entity_summary_parts.append(f"Referenced Setpoints: {', '.join(params)}")
                if entity_summary_parts:
                    blocks.append("WORKING ENTITY STATE:\n" + "\n".join(entity_summary_parts))

            # 3. Recent turns (from oldest to newest within token budget)
            recent_turns = []
            current_tokens = sum(len(b) // 4 for b in blocks)

            for t in reversed(self._turns):
                cost = t.token_count
                if current_tokens + cost > budget and recent_turns:
                    break
                recent_turns.append(t)
                current_tokens += cost

            recent_turns.reverse()
            if recent_turns:
                dialogue = []
                for t in recent_turns:
                    speaker = "User" if t.role == "user" else ("Assistant" if t.role == "assistant" else t.role.capitalize())
                    dialogue.append(f"{speaker}: {t.content}")
                blocks.append("RECENT DIALOGUE:\n" + "\n".join(dialogue))

            return "\n\n".join(blocks)

    def remember_entity(self, name: str, value: Any, category: str = "general") -> None:
        """Record or update an active working memory entity or operational variable."""
        with self._lock:
            self._entities[name] = {
                "name": name,
                "value": value,
                "category": category,
                "updated_at": time.time()
            }
            self._updated_at = time.time()

    def recall_entity(self, name: str) -> Optional[Any]:
        """Recall an entity or variable by name."""
        with self._lock:
            entity_data = self._entities.get(name)
            return entity_data["value"] if entity_data else None

    def get_active_entities(self, category: Optional[str] = None) -> Dict[str, Any]:
        """Return all tracked working entities, optionally filtered by category."""
        with self._lock:
            if category:
                return {k: v for k, v in self._entities.items() if v.get("category") == category}
            return dict(self._entities)

    def forget_entity(self, name: str) -> bool:
        """Remove an entity from working memory."""
        with self._lock:
            if name in self._entities:
                del self._entities[name]
                self._updated_at = time.time()
                return True
            return False

    def clear(self) -> None:
        """Reset all working memory (turns, entities, and summaries)."""
        with self._lock:
            self._turns.clear()
            self._running_summary = ""
            self._entities.clear()
            self._updated_at = time.time()

    def _prune_and_summarize(self) -> None:
        """
        Internal prune routine: If turns exceed max_turns or max_tokens,
        folds the oldest turns into the running summary.
        """
        # Lock is already held by caller
        if len(self._turns) <= self.max_turns and self.total_tokens <= self.max_tokens:
            return

        excess_count = len(self._turns) - self.max_turns
        if excess_count <= 0 and self.total_tokens > self.max_tokens:
            excess_count = 1

        if excess_count > 0:
            evicted = self._turns[:excess_count]
            self._turns = self._turns[excess_count:]

            # Compress evicted turns into rolling summary
            summary_fragments = []
            for t in evicted:
                role_label = "User" if t.role == "user" else "Assistant"
                summary_fragments.append(f"{role_label}: {t.content[:150]}")

            addition = "; ".join(summary_fragments)
            if self._running_summary:
                self._running_summary = f"{self._running_summary} | {addition}"
            else:
                self._running_summary = addition

            # Bounded summary length: keep latest ~500 chars if it grows too large
            if len(self._running_summary) > 600:
                self._running_summary = self._running_summary[-600:]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory state to dictionary."""
        with self._lock:
            return {
                "session_id": self.session_id,
                "max_turns": self.max_turns,
                "max_tokens": self.max_tokens,
                "summary_threshold_turns": self.summary_threshold_turns,
                "running_summary": self._running_summary,
                "entities": self._entities,
                "turns": [t.model_dump() for t in self._turns],
                "created_at": self._created_at,
                "updated_at": self._updated_at
            }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShortTermMemory":
        """Deserialize memory state from dictionary."""
        stm = cls(
            session_id=data.get("session_id", "default_session"),
            max_turns=data.get("max_turns", 8),
            max_tokens=data.get("max_tokens", 3000),
            summary_threshold_turns=data.get("summary_threshold_turns", 6)
        )
        stm._running_summary = data.get("running_summary", "")
        stm._entities = data.get("entities", {})
        stm._created_at = data.get("created_at", time.time())
        stm._updated_at = data.get("updated_at", time.time())
        for turn_dict in data.get("turns", []):
            stm._turns.append(MemoryTurn(**turn_dict))
        return stm


class ShortTermMemoryManager:
    """
    Thread-safe registry and persistence coordinator for Short-Term Memories.
    Integrates with Redis/cache_service for fast session state recovery.
    """

    CACHE_PREFIX = "mass:memory:stm:"

    def __init__(self, ttl_seconds: int = 86400):
        self._lock = threading.RLock()
        self._memories: Dict[str, ShortTermMemory] = {}
        self.ttl_seconds = ttl_seconds

    def get_memory(
        self,
        session_id: str,
        max_turns: int = 8,
        max_tokens: int = 3000
    ) -> ShortTermMemory:
        """
        Retrieve existing short-term memory for a session or restore from Redis cache.
        """
        with self._lock:
            if session_id in self._memories:
                return self._memories[session_id]

            # Check persistent cache
            cache_key = f"{self.CACHE_PREFIX}{session_id}"
            cached_data = cache_service.get(cache_key)
            if cached_data and isinstance(cached_data, dict):
                try:
                    stm = ShortTermMemory.from_dict(cached_data)
                    self._memories[session_id] = stm
                    logfire.info(f"[ShortTermMemory] Restored session '{session_id}' from cache.")
                    return stm
                except Exception as e:
                    logfire.warning(f"[ShortTermMemory] Failed restoring '{session_id}' ({e}) — initializing new.")

            # Initialize fresh memory
            stm = ShortTermMemory(
                session_id=session_id,
                max_turns=max_turns,
                max_tokens=max_tokens
            )
            self._memories[session_id] = stm
            return stm

    def save_memory(self, session_id: str) -> bool:
        """Persist memory instance to cache."""
        with self._lock:
            stm = self._memories.get(session_id)
            if not stm:
                return False
            cache_key = f"{self.CACHE_PREFIX}{session_id}"
            cache_service.set(cache_key, stm.to_dict(), ttl_seconds=self.ttl_seconds)
            return True

    def clear_memory(self, session_id: str) -> bool:
        """Evict memory from local cache and remote persistence."""
        with self._lock:
            if session_id in self._memories:
                self._memories[session_id].clear()
                del self._memories[session_id]
            cache_key = f"{self.CACHE_PREFIX}{session_id}"
            cache_service.delete(cache_key)
            return True

    def list_active_sessions(self) -> List[str]:
        """List session IDs currently held in memory."""
        with self._lock:
            return list(self._memories.keys())


# Global Singleton Instances
short_term_memory_manager = ShortTermMemoryManager()
short_term_memory = short_term_memory_manager.get_memory("global_default")


def get_short_term_memory(session_id: str = "global_default") -> ShortTermMemory:
    """Convenience accessor to fetch or create a session's short-term memory."""
    return short_term_memory_manager.get_memory(session_id)
