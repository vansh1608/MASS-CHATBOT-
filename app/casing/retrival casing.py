"""
Enterprise Retrieval Casing & Retrieval Caching System for MASS RAG.
Provides:
1. Retrieval Query & Passage Casing Normalization (preserves industrial tags, cleans OCR artifacts).
2. Multi-tier Retrieval Candidate Caching (caches dense/BM25/RRF candidates to eliminate vector DB & FlashRank latency).
3. Decorator @cached_retrieval and cache telemetry.
"""

from typing import Optional, Dict, Any, List, Callable, Union
from functools import wraps
import hashlib
import json
import re
import time
import logfire

from app.services.cache import cache_service
from app.services.retrieval.models import RetrievalCandidate


# ============================================================
# 1. RETRIEVAL CASING & QUERY/PASSAGE NORMALIZATION
# ============================================================

class RetrievalCasingNormalizer:
    """
    Standardizes query casing and retrieved passage content:
    - Normalizes search query casing to maximize Dense & BM25 sparse keyword hits.
    - Preserves industrial equipment tags, standards, and instruments in uppercase (e.g., CDU-101, PT-101, P&ID).
    - Cleans broken OCR hyphenations and normalizes unicode punctuation in retrieved text chunks.
    """

    PRESERVED_TAG_PATTERNS = [
        r"\b(?:CDU|VDU|FCC|SOP|MOC|ESD|P&ID|PID|SIS|SIL|PSV|PRV|DCS|SCADA|HAZOP|LOPA)\b",
        r"\b(?:PT|TT|FT|LT|CV|FV|PV|XV|HV|AT)-\d+[A-Z0-9-]*\b",
        r"\b(?:API|ASME|ANSI|ISA|ISO|OSHA|EPA|ASTM)\s*(?:\d+[A-Z0-9-]*)?\b",
        r"\b(?:BAR|PSI|BARG|PSIG|KPA|MPA|GPM|BPD|MBD|PPM)\b"
    ]

    def __init__(self):
        self._tag_regex = re.compile(
            "|".join(self.PRESERVED_TAG_PATTERNS),
            re.IGNORECASE
        )

    def to_canonical_search_query(self, query: str) -> str:
        """
        Converts query to canonical search format:
        - Natural language terms -> lowercase
        - Industrial equipment, tags, and standards -> uppercase
        - Strips punctuation and excessive whitespace
        """
        if not query or not query.strip():
            return ""

        text = query.strip()
        tags = []
        def _save_tag(match):
            tags.append(match.group(0).upper())
            return f"__RTAG_{len(tags)-1}__"

        protected = self._tag_regex.sub(_save_tag, text)
        lower_q = protected.lower()

        # Restore preserved tags in uppercase
        for idx, tag in enumerate(tags):
            lower_q = lower_q.replace(f"__rtag_{idx}__", tag)

        # Normalize whitespace and strip trailing punctuation
        normalized = re.sub(r"\s+", " ", lower_q).strip()
        normalized = re.sub(r"[?!.,;:]+$", "", normalized).strip()
        return normalized

    def normalize_chunk_text(self, text: str) -> str:
        """
        Standardizes retrieved passage text:
        - Heals broken hyphenations across linebreaks (e.g. 'distil- \\n lation' -> 'distillation').
        - Normalizes curly quotes and unicode dashes.
        - Standardizes consecutive spaces while preserving table formatting.
        """
        if not text:
            return ""

        cleaned = text
        # Heal broken hyphenated words across linebreaks
        cleaned = re.sub(r"(\w+)-\s*[\r\n]+\s*(\w+)", r"\1\2", cleaned)

        # Normalize unicode quotes and dashes
        cleaned = re.sub(r"[\u2018\u2019\u201a]", "'", cleaned)
        cleaned = re.sub(r"[\u201c\u201d\u201e]", '"', cleaned)
        cleaned = re.sub(r"[\u2013\u2014]", "-", cleaned)

        # Clean excessive linebreaks (> 2 into 2)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()


# Singleton Retrieval Casing Normalizer
retrieval_normalizer = RetrievalCasingNormalizer()


# ============================================================
# 2. RETRIEVAL CACHING ENGINE
# ============================================================

class RetrievalCache:
    """
    High-performance Retrieval Candidate Cache:
    - Caches ranked lists of RetrievalCandidate objects / dictionaries.
    - Keyed by deterministic SHA-256 fingerprint: retrieval_cache:sha256(canonical_query + mode + top_k).
    - Multi-tier backend: Redis storage with automatic fallback to thread-safe In-Memory TTL cache.
    - Eliminates vector DB queries, embedding latency, and FlashRank re-ranking overhead.
    """

    def __init__(self, default_ttl_seconds: int = 7200):
        self.default_ttl = default_ttl_seconds
        self.normalizer = retrieval_normalizer
        self._hits = 0
        self._misses = 0

    def compute_cache_key(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "auto",
        prefix: str = "retrieval_cache"
    ) -> str:
        """
        Generates deterministic SHA-256 fingerprint for a retrieval query.
        """
        canonical_query = self.normalizer.to_canonical_search_query(query)
        payload = {
            "q": canonical_query,
            "k": top_k,
            "m": mode.lower()
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        return f"{prefix}:{digest}"

    def get(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "auto",
        as_candidates: bool = True
    ) -> Optional[List[Union[RetrievalCandidate, Dict[str, Any]]]]:
        """
        Lookup cached retrieval candidate list. Returns list of RetrievalCandidate (or dicts) if hit, else None.
        """
        key = self.compute_cache_key(query, top_k=top_k, mode=mode)
        cached = cache_service.get(key)
        if cached and isinstance(cached, list):
            self._hits += 1
            logfire.info(f"⚡ [RetrievalCache] Cache HIT ({len(cached)} candidates) for key: {key[:24]}...")
            if as_candidates:
                try:
                    return [RetrievalCandidate(**item) if isinstance(item, dict) else item for item in cached]
                except Exception as e:
                    logfire.warning(f"[RetrievalCache] Deserialization fallback: {e}")
                    return cached
            return cached

        self._misses += 1
        return None

    def set(
        self,
        query: str,
        candidates: List[Union[RetrievalCandidate, Dict[str, Any]]],
        top_k: int = 5,
        mode: str = "auto",
        ttl_seconds: Optional[int] = None
    ) -> str:
        """
        Stores list of retrieval candidates in cache.
        """
        key = self.compute_cache_key(query, top_k=top_k, mode=mode)
        ttl = ttl_seconds or self.default_ttl

        # Serialize candidates to dicts
        serializable = []
        for c in candidates:
            if hasattr(c, "model_dump"):
                serializable.append(c.model_dump())
            elif isinstance(c, dict):
                serializable.append(c)
            else:
                serializable.append(str(c))

        cache_service.set(key, serializable, ttl_seconds=ttl)
        logfire.info(f"💾 [RetrievalCache] Cached {len(serializable)} candidates under key: {key[:24]}... (ttl={ttl}s)")
        return key

    def get_metrics(self) -> Dict[str, Any]:
        """Returns cache telemetry and efficiency stats."""
        total = self._hits + self._misses
        hit_ratio = round((self._hits / total) * 100, 2) if total > 0 else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "total_queries": total,
            "hit_ratio_percent": hit_ratio
        }

    def clear(self) -> None:
        """Resets telemetry counters."""
        self._hits = 0
        self._misses = 0


# Singleton Retrieval Cache
retrieval_cache = RetrievalCache()


# ============================================================
# 3. RETRIEVAL CACHE DECORATOR
# ============================================================

def cached_retrieval(
    ttl_seconds: int = 7200,
    top_k_param: str = "top_k",
    mode_param: str = "mode"
):
    """
    Decorator for caching hybrid retrieval functions (e.g. retrieve()).
    """
    def decorator(fn: Callable):
        @wraps(fn)
        def wrapper(query: str, *args, **kwargs):
            top_k = kwargs.get(top_k_param, 5)
            mode = kwargs.get(mode_param, "auto")

            cached = retrieval_cache.get(query, top_k=top_k, mode=mode)
            if cached is not None:
                return cached

            candidates = fn(query, *args, **kwargs)
            retrieval_cache.set(
                query=query,
                candidates=candidates,
                top_k=top_k,
                mode=mode,
                ttl_seconds=ttl_seconds
            )
            return candidates
        return wrapper
    return decorator
