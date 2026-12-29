"""
Long-Term Memory (LTM) Engine for MASS Enterprise Multi-Agent System.

Provides persistent, cross-session memory across three dimensions:
1. Episodic Memory: Historical resolutions, operational incident learnings, and operator notes.
2. Semantic / Equipment Memory: Accumulated engineering facts and history per equipment tag (e.g. CDU-101, PT-101).
3. User / Operator Profiles: Engineering roles, unit assignments, and technical preference profiles (e.g. barg vs psig).

Architecture:
- Vector Search: Primary indexing in Qdrant with automatic local fallback using cosine vector similarity.
- Multi-tier Cache: Redis synchronization with local thread-safe state and JSON snapshot persistence.
- Prompt Contextualizer: Formats retrieved long-term memories for injection into agent reasoning loops.
"""

import os
import json
import time
import math
import uuid
import threading
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import logfire

from app.config import settings
from app.services.cache import cache_service
from app.services.retrieval.embedding import embed_query, get_embedding_dim
from app.repositories.ltm_repository import ltm_repository


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class EpisodicMemoryRecord(BaseModel):
    """An episodic memory entry capturing an operational experience or troubleshooting procedure."""
    record_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = "system"
    title: str
    content: str
    category: str = "operational_learning"  # "operational_learning", "incident", "procedure", "preference"
    tags: List[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    last_accessed: float = Field(default_factory=time.time)
    access_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    vector: Optional[List[float]] = None


class UserProfile(BaseModel):
    """Operator / engineer profile capturing roles, unit assignments, and engineering preferences."""
    user_id: str
    username: str = "operator"
    role: str = "Process Engineer"  # e.g., "Process Engineer", "Control Room Operator", "Safety Inspector"
    assigned_units: List[str] = Field(default_factory=lambda: ["CDU-100"])
    preferred_units: Dict[str, str] = Field(default_factory=lambda: {
        "pressure": "psig",
        "temperature": "deg C",
        "flow": "gpm"
    })
    notes: Dict[str, Any] = Field(default_factory=dict)
    updated_at: float = Field(default_factory=time.time)


class LongTermMemory:
    """
    Thread-safe Long-Term Memory Engine backed by PostgreSQL.
    Coordinates episodic storage, semantic vector recall, and operator profiles.
    Persists data in PostgreSQL (massdb), with multi-tier Redis caching and local JSON snapshots.
    """

    SNAPSHOT_FILE = os.path.join("data", "memory", "long_term_memory.json")
    QDRANT_COLLECTION = "mass_long_term_memory"
    CACHE_KEY_PREFIX = "mass:memory:ltm:"

    def __init__(self, persistence_path: Optional[str] = None, sync_to_db: bool = True):
        self.persistence_path = persistence_path or self.SNAPSHOT_FILE
        self.sync_to_db = sync_to_db
        self._lock = threading.RLock()
        self._records: Dict[str, EpisodicMemoryRecord] = {}
        self._profiles: Dict[str, UserProfile] = {}
        self._qdrant_available = False
        self._qdrant_client = None

        self._init_qdrant()
        if self.sync_to_db:
            self._load_from_postgres()
        self._load_local_snapshot()
        if not self._records and self.sync_to_db:
            self._seed_default_refinery_memories()

    def _load_from_postgres(self) -> None:
        """Load persistent records and profiles from PostgreSQL database."""
        try:
            db_episodes = ltm_repository.get_all_episodes()
            for ep in db_episodes:
                record = EpisodicMemoryRecord(
                    record_id=ep["record_id"],
                    user_id=ep.get("user_id", "system"),
                    title=ep["title"],
                    content=ep["content"],
                    category=ep.get("category", "operational_learning"),
                    tags=ep.get("tags", []),
                    created_at=ep.get("created_at", time.time()),
                    last_accessed=ep.get("last_accessed", time.time()),
                    access_count=ep.get("access_count", 0),
                    metadata=ep.get("metadata", {}),
                    vector=ep.get("vector")
                )
                self._records[record.record_id] = record

            db_profiles = ltm_repository.get_all_profiles()
            for p in db_profiles:
                profile = UserProfile(
                    user_id=p["user_id"],
                    username=p.get("username", "operator"),
                    role=p.get("role", "Process Engineer"),
                    assigned_units=p.get("assigned_units", ["CDU-100"]),
                    preferred_units=p.get("preferred_units", {"pressure": "psig", "temperature": "deg C", "flow": "gpm"}),
                    notes=p.get("notes", {}),
                    updated_at=p.get("updated_at", time.time())
                )
                self._profiles[profile.user_id] = profile

            logfire.info(f"[LongTermMemory] Loaded {len(self._records)} episodes and {len(self._profiles)} profiles from PostgreSQL.")
        except Exception as e:
            logfire.warning(f"[LongTermMemory] PostgreSQL load failed ({e}) — relying on local snapshot.")

    def _seed_default_refinery_memories(self) -> None:
        """Seed default enterprise refinery operational memories and engineer profiles into PostgreSQL."""
        logfire.info("[LongTermMemory] Seeding default refinery episodic memories into PostgreSQL...")
        default_episodes = [
            {
                "title": "CDU-101 Column Overhead Temperature Excursion",
                "content": "Overhead temperature reached 135 deg C exceeding limit. TIC-101 output trimmed by 4% and reflux flow increased to restore naphtha cut specification.",
                "category": "operational_learning",
                "tags": ["CDU-101", "TIC-101", "REFLUX", "OPERATIONAL_LEARNING"],
                "user_id": "lead_engineer"
            },
            {
                "title": "P-101A Crude Charge Pump Mechanical Seal Leakage",
                "content": "Inboard seal flush detected hydrocarbon weeping. Switched over to standby pump P-101B immediately and isolated P-101A for seal replacement.",
                "category": "incident",
                "tags": ["P-101", "P-101A", "PUMP", "INCIDENT"],
                "user_id": "operator_chief"
            },
            {
                "title": "ESD-101 Emergency Shutdown Valve Stroke Test",
                "content": "Conducted quarterly partial stroke test (PST) on emergency shutdown valve ESD-101. Stroke time recorded at 1.8 seconds, within SIL-2 safety envelope.",
                "category": "procedure",
                "tags": ["ESD-101", "SAFETY", "PROCEDURE"],
                "user_id": "safety_inspector"
            },
            {
                "title": "Furnace F-101 Tube Skin High Temperature Advisory",
                "content": "Pass 2 tube skin thermowell TT-108 indicated 540 deg C. Optimized excess oxygen from 1.8% to 2.5% and adjusted burner air dampers.",
                "category": "operational_learning",
                "tags": ["F-101", "FURNACE", "OPERATIONAL_LEARNING"],
                "user_id": "lead_engineer"
            }
        ]

        for ep in default_episodes:
            self.add_episode(
                title=ep["title"],
                content=ep["content"],
                user_id=ep["user_id"],
                category=ep["category"],
                tags=ep["tags"],
                generate_embedding=False
            )

        # Seed default operator profiles
        self.get_or_create_user_profile(
            user_id="default_operator",
            username="danial_operator",
            role="Control Room Operator"
        )
        self.update_user_preferences(
            user_id="default_operator",
            assigned_units=["CDU-100", "VDU-200"],
            preferred_units={"pressure": "psig", "temperature": "deg C", "flow": "gpm"}
        )

    def _init_qdrant(self) -> None:
        """Initialize Qdrant client connection if credentials and endpoint are available."""
        if settings.QDRANT_URL and settings.QDRANT_API_KEY:
            try:
                from qdrant_client import QdrantClient
                self._qdrant_client = QdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY,
                    timeout=10.0
                )
                # Verify or create memory collection
                if not self._qdrant_client.collection_exists(self.QDRANT_COLLECTION):
                    from qdrant_client.http import models
                    self._qdrant_client.create_collection(
                        collection_name=self.QDRANT_COLLECTION,
                        vectors_config=models.VectorParams(
                            size=get_embedding_dim(),
                            distance=models.Distance.COSINE
                        )
                    )
                self._qdrant_available = True
                logfire.info(f"[LongTermMemory] Connected to Qdrant collection '{self.QDRANT_COLLECTION}'.")
            except Exception as e:
                logfire.warning(f"[LongTermMemory] Qdrant not available for LTM ({e}) — using local vector fallback.")
                self._qdrant_available = False

    # ─────────────────────────────────────────────────────────
    # Episodic Memory Management
    # ─────────────────────────────────────────────────────────

    def add_episode(
        self,
        title: str,
        content: str,
        user_id: str = "system",
        category: str = "operational_learning",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        generate_embedding: bool = True
    ) -> EpisodicMemoryRecord:
        """
        Record a new experience, incident finding, or procedural note in long-term memory.
        """
        with self._lock:
            tag_list = [t.upper() for t in (tags or [])]
            vec = None
            if generate_embedding:
                try:
                    embed_text = f"{title}\n{content}\nTags: {', '.join(tag_list)}"
                    vec = embed_query(embed_text)
                except Exception as e:
                    logfire.warning(f"[LongTermMemory] Failed embedding episode ({e}).")

            record = EpisodicMemoryRecord(
                user_id=user_id,
                title=title,
                content=content,
                category=category,
                tags=tag_list,
                metadata=metadata or {},
                vector=vec
            )

            self._records[record.record_id] = record

            # Upsert into PostgreSQL if enabled
            if self.sync_to_db:
                try:
                    ltm_repository.save_episode(
                        record_id=record.record_id,
                        title=record.title,
                        content=record.content,
                        category=record.category,
                        user_id=record.user_id,
                        tags=record.tags,
                        created_at=record.created_at,
                        metadata=record.metadata,
                        vector=record.vector
                    )
                except Exception as e:
                    logfire.warning(f"[LongTermMemory] PostgreSQL save episode failed ({e}).")

            # Upsert into Qdrant if available
            if self._qdrant_available and self._qdrant_client and vec:
                try:
                    from qdrant_client.http import models
                    self._qdrant_client.upsert(
                        collection_name=self.QDRANT_COLLECTION,
                        points=[
                            models.PointStruct(
                                id=record.record_id,
                                vector=vec,
                                payload={
                                    "title": record.title,
                                    "content": record.content,
                                    "user_id": record.user_id,
                                    "category": record.category,
                                    "tags": record.tags,
                                    "created_at": record.created_at
                                }
                            )
                        ]
                    )
                except Exception as e:
                    logfire.warning(f"[LongTermMemory] Qdrant upsert failed ({e}). Local copy retained.")

            self._persist_local_snapshot()
            return record

    def search_episodes(
        self,
        query: str,
        user_id: Optional[str] = None,
        category: Optional[str] = None,
        top_k: int = 5,
        min_similarity: float = 0.4
    ) -> List[Dict[str, Any]]:
        """
        Semantically retrieve relevant long-term episodic memories matching the query.
        Uses Qdrant when reachable, with automatic fallback to local cosine similarity.
        """
        with self._lock:
            if not query or not query.strip():
                return []

            results: List[Dict[str, Any]] = []

            # 1. Try Qdrant if available
            if self._qdrant_available and self._qdrant_client:
                try:
                    query_vec = embed_query(query)
                    from qdrant_client.http import models

                    must_filters = []
                    if user_id:
                        must_filters.append(models.FieldCondition(
                            key="user_id", match=models.MatchValue(value=user_id)
                        ))
                    if category:
                        must_filters.append(models.FieldCondition(
                            key="category", match=models.MatchValue(value=category)
                        ))

                    filter_obj = models.Filter(must=must_filters) if must_filters else None

                    qdrant_results = self._qdrant_client.query_points(
                        collection_name=self.QDRANT_COLLECTION,
                        query=query_vec,
                        query_filter=filter_obj,
                        limit=top_k,
                        with_payload=True
                    )

                    for pt in qdrant_results.points:
                        score = getattr(pt, "score", 0.0)
                        if score >= min_similarity:
                            payload = pt.payload or {}
                            results.append({
                                "record_id": str(pt.id),
                                "title": payload.get("title", ""),
                                "content": payload.get("content", ""),
                                "user_id": payload.get("user_id", ""),
                                "category": payload.get("category", ""),
                                "tags": payload.get("tags", []),
                                "similarity": float(score)
                            })
                    if results:
                        return results
                except Exception as e:
                    logfire.warning(f"[LongTermMemory] Qdrant search error ({e}) — falling back to local index.")

            # 2. Local fallback using cosine similarity
            try:
                query_vec = embed_query(query)
            except Exception:
                query_vec = None

            scored_candidates = []
            for r in self._records.values():
                if user_id and r.user_id != user_id and r.user_id != "system":
                    continue
                if category and r.category != category:
                    continue

                sim = 0.0
                if query_vec and r.vector:
                    sim = _cosine_similarity(query_vec, r.vector)
                else:
                    # Keyword overlap fallback if embedding model unavailable
                    q_words = set(query.lower().split())
                    content_words = set((r.title + " " + r.content).lower().split())
                    overlap = len(q_words & content_words)
                    sim = min(1.0, overlap / max(1, len(q_words)))

                if sim >= min_similarity:
                    scored_candidates.append((sim, r))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            for sim, r in scored_candidates[:top_k]:
                r.access_count += 1
                r.last_accessed = time.time()
                results.append({
                    "record_id": r.record_id,
                    "title": r.title,
                    "content": r.content,
                    "user_id": r.user_id,
                    "category": r.category,
                    "tags": r.tags,
                    "similarity": round(float(sim), 4)
                })

            return results

    def get_equipment_history(self, equipment_tag: str) -> List[Dict[str, Any]]:
        """Retrieve all historical memory records mentioning a specific equipment tag."""
        with self._lock:
            tag_upper = equipment_tag.strip().upper()

            # Try PostgreSQL first if enabled
            if self.sync_to_db:
                try:
                    db_records = ltm_repository.get_equipment_history(tag_upper)
                    if db_records:
                        return db_records
                except Exception as e:
                    logfire.warning(f"[LongTermMemory] Error reading equipment history from PostgreSQL ({e}).")

            matches = []
            for r in self._records.values():
                if tag_upper in r.tags or tag_upper in r.title.upper() or tag_upper in r.content.upper():
                    matches.append({
                        "record_id": r.record_id,
                        "title": r.title,
                        "content": r.content,
                        "category": r.category,
                        "created_at": r.created_at
                    })
            matches.sort(key=lambda x: x["created_at"], reverse=True)
            return matches

    def delete_episode(self, record_id: str) -> bool:
        """Remove an episode from memory."""
        with self._lock:
            if record_id in self._records:
                del self._records[record_id]
                if self.sync_to_db:
                    try:
                        ltm_repository.delete_episode(record_id)
                    except Exception as e:
                        logfire.warning(f"[LongTermMemory] PostgreSQL delete episode failed ({e}).")

                if self._qdrant_available and self._qdrant_client:
                    try:
                        self._qdrant_client.delete(
                            collection_name=self.QDRANT_COLLECTION,
                            points_selector=[record_id]
                        )
                    except Exception:
                        pass
                self._persist_local_snapshot()
                return True
            return False

    # ─────────────────────────────────────────────────────────
    # User Profile & Preference Management
    # ─────────────────────────────────────────────────────────

    def get_or_create_user_profile(
        self,
        user_id: str,
        username: str = "operator",
        role: str = "Process Engineer"
    ) -> UserProfile:
        """Fetch or create persistent operator profile."""
        with self._lock:
            if user_id in self._profiles:
                return self._profiles[user_id]

            # Check PostgreSQL first if enabled
            if self.sync_to_db:
                try:
                    db_p = ltm_repository.get_user_profile(user_id)
                    if db_p:
                        profile = UserProfile(
                            user_id=db_p["user_id"],
                            username=db_p.get("username", username),
                            role=db_p.get("role", role),
                            assigned_units=db_p.get("assigned_units", ["CDU-100"]),
                            preferred_units=db_p.get("preferred_units", {"pressure": "psig", "temperature": "deg C", "flow": "gpm"}),
                            notes=db_p.get("notes", {}),
                            updated_at=db_p.get("updated_at", time.time())
                        )
                        self._profiles[user_id] = profile
                        return profile
                except Exception as e:
                    logfire.warning(f"[LongTermMemory] PostgreSQL get profile failed ({e}).")

            # Check Redis cache
            cache_key = f"{self.CACHE_KEY_PREFIX}profile:{user_id}"
            cached = cache_service.get(cache_key)
            if cached and isinstance(cached, dict):
                try:
                    profile = UserProfile.model_validate(cached)
                    self._profiles[user_id] = profile
                    return profile
                except Exception:
                    pass

            # Create default profile
            profile = UserProfile(user_id=user_id, username=username, role=role)
            self._profiles[user_id] = profile
            self._save_profile(profile)
            return profile

    def update_user_preferences(
        self,
        user_id: str,
        preferred_units: Optional[Dict[str, str]] = None,
        assigned_units: Optional[List[str]] = None,
        notes: Optional[Dict[str, Any]] = None
    ) -> UserProfile:
        """Update engineer preferences and unit assignments."""
        with self._lock:
            profile = self.get_or_create_user_profile(user_id)
            if preferred_units:
                profile.preferred_units.update(preferred_units)
            if assigned_units is not None:
                profile.assigned_units = assigned_units
            if notes:
                profile.notes.update(notes)
            profile.updated_at = time.time()
            self._save_profile(profile)
            return profile

    def _save_profile(self, profile: UserProfile) -> None:
        """Save user profile to PostgreSQL, Redis cache, and snapshot."""
        if self.sync_to_db:
            try:
                ltm_repository.save_user_profile(
                    user_id=profile.user_id,
                    username=profile.username,
                    role=profile.role,
                    assigned_units=profile.assigned_units,
                    preferred_units=profile.preferred_units,
                    notes=profile.notes
                )
            except Exception as e:
                logfire.warning(f"[LongTermMemory] PostgreSQL save profile failed ({e}).")

        cache_key = f"{self.CACHE_KEY_PREFIX}profile:{profile.user_id}"
        cache_service.set(cache_key, profile.model_dump(), ttl_seconds=86400 * 30)
        self._persist_local_snapshot()

    # ─────────────────────────────────────────────────────────
    # Context Injection for Agent Reasoning
    # ─────────────────────────────────────────────────────────

    def format_ltm_context(
        self,
        query: str,
        user_id: Optional[str] = None,
        top_k: int = 3
    ) -> str:
        """
        Formats long-term memory (user profile preferences + relevant past episodes)
        into a clean markdown context block for LLM system prompt conditioning.
        """
        with self._lock:
            parts = []

            # 1. User Profile Context
            if user_id and user_id in self._profiles:
                p = self._profiles[user_id]
                units_str = ", ".join([f"{k}: {v}" for k, v in p.preferred_units.items()])
                assigned = ", ".join(p.assigned_units)
                parts.append(
                    f"OPERATOR CONTEXT:\n- Role: {p.role} ({p.username})\n"
                    f"- Assigned Plant Units: {assigned}\n"
                    f"- Preferred Engineering Units: {units_str}"
                )

            # 2. Episodic Recall
            episodes = self.search_episodes(query, user_id=user_id, top_k=top_k)
            if episodes:
                ep_lines = []
                for ep in episodes:
                    ep_lines.append(f"- [{ep['title']}]: {ep['content']} (tags: {', '.join(ep['tags'])})")
                parts.append("RELEVANT LONG-TERM EXPERIENCES & PAST RESOLUTIONS:\n" + "\n".join(ep_lines))

            return "\n\n".join(parts)

    # ─────────────────────────────────────────────────────────
    # Snapshot Persistence
    # ─────────────────────────────────────────────────────────

    def _persist_local_snapshot(self) -> None:
        """Persist state to local JSON file."""
        try:
            os.makedirs(os.path.dirname(self.persistence_path), exist_ok=True)
            data = {
                "records": [r.model_dump() for r in self._records.values()],
                "profiles": [p.model_dump() for p in self._profiles.values()]
            }
            with open(self.persistence_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logfire.warning(f"[LongTermMemory] Failed writing snapshot ({e}).")

    def _load_local_snapshot(self) -> None:
        """Load state from local JSON file if it exists."""
        if not os.path.exists(self.persistence_path):
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for r_data in data.get("records", []):
                r = EpisodicMemoryRecord(**r_data)
                self._records[r.record_id] = r
            for p_data in data.get("profiles", []):
                p = UserProfile(**p_data)
                self._profiles[p.user_id] = p
            logfire.info(f"[LongTermMemory] Loaded {len(self._records)} episodes and {len(self._profiles)} profiles from snapshot.")
        except Exception as e:
            logfire.warning(f"[LongTermMemory] Failed loading snapshot ({e}).")

    def clear(self) -> None:
        """Clear all in-memory and local long-term memory state."""
        with self._lock:
            self._records.clear()
            self._profiles.clear()
            if os.path.exists(self.persistence_path):
                try:
                    os.remove(self.persistence_path)
                except Exception:
                    pass


# Global Singleton Instances
long_term_memory = LongTermMemory()


def get_long_term_memory() -> LongTermMemory:
    """Convenience accessor to the global LongTermMemory singleton."""
    return long_term_memory
