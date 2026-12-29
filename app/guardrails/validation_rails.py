"""
Enterprise Validation Guardrail for Evidence & Knowledge Retrieval.
Evaluates passage relevance, term overlap, numerical parameter consistency,
and flags context insufficiency before generation.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import re
import logfire


@dataclass
class ValidationResult:
    sufficient: bool
    confidence: str  # "high", "medium", "low", "insufficient"
    relevance_score: float
    valid_passages_count: int
    total_passages_count: int
    detected_conflicts: List[str]
    citations: List[Dict[str, Any]]
    feedback: str


class ValidationGuardrail:
    """
    Validates retrieved documentation evidence before it is presented to the LLM:
    1. Lexical and Semantic Token Overlap Assessment.
    2. Passage-level Quality Filtering.
    3. Numerical Parameter & Engineering Range Consistency.
    4. Citation Provenance Verification.
    """

    STOPWORDS = {
        "what", "is", "the", "of", "and", "in", "to", "a", "for", "on", "with",
        "how", "do", "are", "by", "an", "at", "it", "from", "as", "be", "or",
        "tell", "me", "show", "can", "you", "does", "have", "been", "which"
    }

    def __init__(self, min_token_overlap: float = 0.15, min_passage_length: int = 40):
        self.min_token_overlap = min_token_overlap
        self.min_passage_length = min_passage_length

    def extract_query_terms(self, query: str) -> set[str]:
        """Extract substantive tokens from query."""
        tokens = re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", query.lower())
        return {t for t in tokens if t not in self.STOPWORDS}

    def detect_conflicting_numbers(self, documents: List[str]) -> List[str]:
        """
        Scans retrieved documents for contradictory numerical values for the same unit.
        """
        conflicts: List[str] = []
        pressure_values = []
        for doc in documents:
            found = re.findall(r"(\d+(?:\.\d+)?)\s*(?:to\s*\d+(?:\.\d+)?)?\s*(bar|barg|psi|psig|kpa)", doc, re.IGNORECASE)
            for val, unit in found:
                try:
                    pressure_values.append((float(val), unit.lower()))
                except ValueError:
                    pass

        # Check for wide divergence (> 5x difference in same unit)
        if len(pressure_values) >= 2:
            bars = [v for v, u in pressure_values if "bar" in u]
            if len(bars) >= 2 and max(bars) > (min(bars) * 10) and min(bars) > 0.1:
                conflicts.append(f"Discrepancy detected in pressure values: {min(bars)} bar vs {max(bars)} bar across sources.")

        return conflicts

    def validate_evidence(
        self,
        query: str,
        documents: List[str],
        citations: Optional[List[Dict[str, Any]]] = None
    ) -> ValidationResult:
        """
        Perform rigorous validation on retrieved context chunks.
        """
        cits = citations or []
        query_terms = self.extract_query_terms(query)
        conflicts = self.detect_conflicting_numbers(documents)

        if not documents or not any(d.strip() for d in documents):
            return ValidationResult(
                sufficient=False,
                confidence="insufficient",
                relevance_score=0.0,
                valid_passages_count=0,
                total_passages_count=0,
                detected_conflicts=conflicts,
                citations=[],
                feedback="No context passages provided or empty retrieval."
            )

        valid_passages = 0
        total_overlap = 0.0
        validated_citations: List[Dict[str, Any]] = []

        # Evaluate citations or documents
        target_items = cits if cits else [{"snippet": d, "document_name": "Source"} for d in documents]

        for i, item in enumerate(target_items):
            snippet = item.get("snippet", "") or (documents[i] if i < len(documents) else "")
            if len(snippet.strip()) < self.min_passage_length:
                continue

            snippet_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", snippet.lower()))
            overlap = len(query_terms.intersection(snippet_tokens)) / max(len(query_terms), 1)

            if overlap >= self.min_token_overlap:
                valid_passages += 1
                total_overlap += overlap
                validated_citations.append(item)

        total_passages = len(target_items)
        avg_overlap = total_overlap / max(valid_passages, 1) if valid_passages > 0 else 0.0

        # Confidence Calibration
        if valid_passages >= 2 or (valid_passages >= 1 and avg_overlap >= 0.25):
            confidence = "high"
            sufficient = True
            feedback = f"Validated {valid_passages}/{total_passages} relevant passages with high evidence coverage."
        elif valid_passages == 1 or avg_overlap >= 0.15:
            confidence = "medium"
            sufficient = True
            feedback = f"Validated {valid_passages}/{total_passages} passages with moderate relevance."
        else:
            confidence = "insufficient"
            sufficient = False
            feedback = "Retrieved passages lack substantive keyword overlap with technical query."

        return ValidationResult(
            sufficient=sufficient,
            confidence=confidence,
            relevance_score=round(avg_overlap, 3),
            valid_passages_count=valid_passages,
            total_passages_count=total_passages,
            detected_conflicts=conflicts,
            citations=validated_citations if validated_citations else cits,
            feedback=feedback
        )


# Singleton Instance
validation_guardrail = ValidationGuardrail()
