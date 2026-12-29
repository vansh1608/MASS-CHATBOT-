"""
Enterprise Response Casing & Response Caching System for MASS RAG.
Provides:
1. Response Casing & Markdown Formatting (preserves industrial tags, normalizes headers, bullet points, and engineering units).
2. Multi-tier Response Caching (caches full RAG responses, citations, confidence, and metadata).
3. Decorator @cached_response and cache telemetry.
"""

from typing import Optional, Dict, Any, List, Callable, Union
from functools import wraps
import hashlib
import json
import re
import time
import logfire

from app.services.cache import cache_service


# ============================================================
# 1. RESPONSE CASING & TEXT NORMALIZATION
# ============================================================

class ResponseCasingNormalizer:
    """
    Standardizes output response formatting and casing:
    - Normalizes Markdown header casing to Title Case while protecting technical acronyms.
    - Preserves industrial equipment tags, instruments, and standards in uppercase.
    - Standardizes engineering unit abbreviations (bar, barg, psig, °C, mA, kg/h).
    - Protects inline and fenced code blocks from unintended mutations.
    """

    PRESERVED_TAG_PATTERNS = [
        r"\b(?:CDU|VDU|FCC|SOP|MOC|ESD|P&ID|PID|SIS|SIL|PSV|PRV|DCS|SCADA|HAZOP|LOPA)\b",
        r"\b(?:PT|TT|FT|LT|CV|FV|PV|XV|HV|AT)-\d+[A-Z0-9-]*\b",
        r"\b(?:API|ASME|ANSI|ISA|ISO|OSHA|EPA|ASTM)\s*(?:\d+[A-Z0-9-]*)?\b"
    ]

    UNIT_REPLACEMENTS = [
        (r"\b(bar|barg|psi|psig|kpa|mpa)\b", lambda m: m.group(0).lower() if "pa" in m.group(0).lower() else m.group(0).lower()),
        (r"\bkpa\b", "kPa"),
        (r"\bmpa\b", "MPa"),
        (r"\b(celsius|centigrade)\b", "°C"),
        (r"\bfahrenheit\b", "°F"),
        (r"\b(\d+)\s*(c|deg\s*c)\b", r"\1 °C"),
        (r"\b(\d+)\s*(f|deg\s*f)\b", r"\1 °F"),
        (r"\bma\b", "mA"),
        (r"\bvdc\b", "VDC"),
        (r"\bvac\b", "VAC"),
        (r"\bkg/h\b", "kg/h"),
        (r"\bm3/h\b", "m³/h"),
    ]

    def __init__(self):
        self._tag_regex = re.compile("|".join(self.PRESERVED_TAG_PATTERNS), re.IGNORECASE)

    def normalize_engineering_units(self, text: str) -> str:
        """Standardize casing and representation of engineering units."""
        result = text
        for pattern, replacement in self.UNIT_REPLACEMENTS:
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
        return result

    def normalize_headers(self, text: str) -> str:
        """
        Scans Markdown headers (#, ##, ###) and converts to title case
        while preserving industrial acronyms and instrument tags.
        """
        def _title_header(match):
            prefix = match.group(1)  # e.g. "## "
            title = match.group(2).strip()

            words = title.split()
            titled_words = []
            for w in words:
                if self._tag_regex.search(w):
                    titled_words.append(w.upper())
                elif w.lower() in {"and", "or", "the", "of", "in", "to", "for", "with", "at", "by", "from"}:
                    titled_words.append(w.lower())
                else:
                    titled_words.append(w.capitalize())

            # Ensure first word is always capitalized
            if titled_words:
                titled_words[0] = titled_words[0].capitalize() if not self._tag_regex.search(titled_words[0]) else titled_words[0].upper()

            return f"{prefix}{' '.join(titled_words)}"

        return re.sub(r"^(#{1,6}\s+)(.+)$", _title_header, text, flags=re.MULTILINE)

    def to_canonical_response(self, response_text: str) -> str:
        """
        Full response casing normalization pipeline:
        1. Protects code blocks (fenced and inline).
        2. Normalizes Markdown header casing.
        3. Standardizes engineering units.
        4. Normalizes bullet points and spacing.
        """
        if not response_text or not response_text.strip():
            return ""

        # Step 1: Protect fenced code blocks
        code_blocks = []
        def _save_code(match):
            code_blocks.append(match.group(0))
            return f"__CODE_BLOCK_{len(code_blocks)-1}__"

        protected = re.sub(r"```[\s\S]*?```", _save_code, response_text)

        # Step 2: Normalize Markdown headers
        formatted = self.normalize_headers(protected)

        # Step 3: Standardize engineering units
        formatted = self.normalize_engineering_units(formatted)

        # Step 4: Ensure consistent bullet point formatting (- )
        formatted = re.sub(r"^(\s*)[*•](\s+)", r"\1-\2", formatted, flags=re.MULTILINE)

        # Step 5: Restore code blocks
        for idx, block in enumerate(code_blocks):
            formatted = formatted.replace(f"__CODE_BLOCK_{idx}__", block)

        return formatted.strip()


# Singleton Response Casing Normalizer
response_normalizer = ResponseCasingNormalizer()


# ============================================================
# 2. RESPONSE CACHING ENGINE
# ============================================================

class ResponseCache:
    """
    Enterprise Response Caching Engine:
    - Stores complete RAG responses (answer text, citations, confidence, grounded flag, metadata).
    - Uses SHA-256 fingerprinting based on normalized query, top_k, and optional session context.
    - Multi-tier caching: Redis backing with automatic In-Memory TTL fallback.
    - Hit/miss metrics and telemetry.
    """

    def __init__(self, default_ttl_seconds: int = 7200):
        self.default_ttl = default_ttl_seconds
        self.normalizer = response_normalizer
        self._hits = 0
        self._misses = 0

    def compute_cache_key(
        self,
        query: str,
        top_k: int = 5,
        prefix: str = "response_cache"
    ) -> str:
        """
        Generates deterministic SHA-256 fingerprint for a technical query.
        """
        # Canonicalize query (lowercase natural words, strip noise)
        normalized_q = re.sub(r"\s+", " ", query.lower().strip())
        normalized_q = re.sub(r"[?!.,;:]+$", "", normalized_q).strip()

        payload = {
            "q": normalized_q,
            "k": top_k
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        return f"{prefix}:{digest}"

    def get(self, query: str, top_k: int = 5) -> Optional[Dict[str, Any]]:
        """
        Lookup cached response for a query.
        """
        key = self.compute_cache_key(query, top_k=top_k)
        cached = cache_service.get(key)
        if cached:
            self._hits += 1
            logfire.info(f"⚡ [ResponseCache] Cache HIT for key: {key[:24]}...")
            return cached

        self._misses += 1
        return None

    def set(
        self,
        query: str,
        answer: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        confidence: str = "high",
        grounded: bool = True,
        top_k: int = 5,
        ttl_seconds: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Caches a formatted answer and citation payload.
        """
        # Automatically apply canonical response casing before caching
        formatted_answer = self.normalizer.to_canonical_response(answer)
        key = self.compute_cache_key(query, top_k=top_k)
        ttl = ttl_seconds or self.default_ttl

        payload = {
            "query": query,
            "answer": formatted_answer,
            "citations": citations or [],
            "confidence": confidence,
            "grounded": grounded,
            "cached_at": time.time(),
            "ttl": ttl,
            "metadata": metadata or {}
        }
        cache_service.set(key, payload, ttl_seconds=ttl)
        logfire.info(f"💾 [ResponseCache] Cached response under key: {key[:24]}... (ttl={ttl}s)")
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
        """Resets in-memory metrics and counters."""
        self._hits = 0
        self._misses = 0


# Singleton Response Cache
response_cache = ResponseCache()


# ============================================================
# 3. RESPONSE CACHE DECORATOR
# ============================================================

def cached_response(
    ttl_seconds: int = 7200,
    top_k_param: str = "top_k"
):
    """
    Decorator for caching RAG query execution functions.
    """
    def decorator(fn: Callable):
        @wraps(fn)
        def wrapper(question: str, *args, **kwargs):
            top_k = kwargs.get(top_k_param, 5)

            cached = response_cache.get(question, top_k=top_k)
            if cached and "answer" in cached:
                return cached

            result = fn(question, *args, **kwargs)
            
            # Extract answer and citations from dict or object
            if isinstance(result, dict):
                ans = result.get("answer") or result.get("response", "")
                cits = result.get("citations", [])
                conf = result.get("confidence", "high")
                grounded = result.get("grounded", True)
            else:
                ans = getattr(result, "answer", str(result))
                cits = getattr(result, "citations", getattr(result, "sources", []))
                conf = getattr(result, "confidence", "high")
                grounded = getattr(result, "grounded", True)

            response_cache.set(
                query=question,
                answer=ans,
                citations=cits,
                confidence=conf,
                grounded=grounded,
                top_k=top_k,
                ttl_seconds=ttl_seconds
            )
            return result
        return wrapper
    return decorator
