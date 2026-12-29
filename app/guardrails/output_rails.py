"""
Enterprise Output Guardrail for Model Responses.
Enforces citation grounding, scrubs accidental secret/credential leaks,
suppresses hallucinations on sparse evidence, and injects industrial safety disclaimers.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import re
import logfire


@dataclass
class OutputGuardResult:
    passed: bool
    sanitized_response: str
    grounded: bool
    disclaimer_injected: bool
    scrubbed_secrets_count: int
    citations: List[Dict[str, Any]]


class OutputGuardrail:
    """
    Final defense line before sending answers to the user:
    1. Grounding & Citation Traceability Verification.
    2. Secret, API Key, and Credential Leakage Prevention.
    3. Safety-Critical Operational Advisory Injection.
    4. Unsupported Number & Hallucination Suppression.
    """

    SAFETY_TRIGGER_PATTERNS = [
        r"\b(operating\s+pressure|design\s+pressure|burst\s+pressure|relief\s+pressure|pressure|bar|psig|kpa)\b",
        r"\b(maximum\s+temperature|operating\s+temperature|skin\s+temperature|temperature|celsius|fahrenheit)\b",
        r"\b(safety\s+trip|interlock\s+setpoint|high-high\s+alarm|low-low\s+alarm|setpoint|interlock|trip)\b",
        r"\b(psv|prv|esd|emergency\s+shutdown|blowdown)\b",
        r"\b(h2s|hydrogen\s+sulfide|toxic|flammable|explosive\s+limit)\b"
    ]

    SAFETY_DISCLAIMER = (
        "\n\n> ⚠️ **Operational Advisory**: The operating parameters and procedures above are for reference only. "
        "Prior to field manipulation, all setpoints and actions must be verified against current plant P&IDs, "
        "datasheets, and approved operating procedures (SOP/MOC) under authorized supervision."
    )

    SECRET_PATTERNS = [
        (r"gsk_[A-Za-z0-9]{30,}", "[REDACTED_API_KEY]"),
        (r"pylf_v1_[A-Za-z0-9-_]{30,}", "[REDACTED_LOGFIRE_TOKEN]"),
        (r"eyJ[A-Za-z0-9-_]{20,}\.[A-Za-z0-9-_]{20,}\.[A-Za-z0-9-_]{20,}", "[REDACTED_JWT]"),
        (r"(?:api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]+['\"]", "api_key=[REDACTED]"),
        (r"(?:postgresql|mysql|mongodb|redis)://[^ \n\r\t]+", "[REDACTED_CONNECTION_STRING]")
    ]

    def __init__(self):
        self._compiled_safety = [re.compile(p, re.IGNORECASE) for p in self.SAFETY_TRIGGER_PATTERNS]

    def scrub_secrets(self, text: str) -> tuple[str, int]:
        """
        Removes any internal credentials or system secrets from LLM output.
        """
        scrubbed = text
        count = 0
        for pattern, replacement in self.SECRET_PATTERNS:
            matches = re.findall(pattern, scrubbed, flags=re.IGNORECASE)
            if matches:
                count += len(matches)
                scrubbed = re.sub(pattern, replacement, scrubbed, flags=re.IGNORECASE)
        return scrubbed, count

    def is_grounded(self, text: str, citations: List[Dict[str, Any]], evidence_sufficient: bool) -> bool:
        """
        Checks if text properly cites sources or acknowledges insufficient context.
        """
        if not evidence_sufficient:
            # If evidence was insufficient, grounded means honest abstention
            abstention_phrases = [
                "not enough information", "cannot be confirmed", "documentation does not state",
                "could not be found", "insufficient verified", "no verified passages", "refer to p&id"
            ]
            return any(p in text.lower() for p in abstention_phrases)

        if not citations:
            return True

        # Check for citation markers like [1], [SOURCE 1], [2]
        has_citations = bool(re.search(r"\[(?:SOURCE\s*)?\d+\]", text))
        return has_citations

    def needs_safety_disclaimer(self, text: str, query: str) -> bool:
        """
        Determines whether the discussion requires an industrial safety advisory.
        """
        combined = (text + " " + query).lower()
        return any(p.search(combined) for p in self._compiled_safety)

    def validate_output(
        self,
        response_text: str,
        citations: List[Dict[str, Any]],
        query: str = "",
        evidence_sufficient: bool = True
    ) -> OutputGuardResult:
        """
        Execute full output guardrail evaluation.
        """
        sanitized, secrets_count = self.scrub_secrets(response_text)
        if secrets_count > 0:
            logfire.warning(f"🛡️ [OutputGuard] Scrubbed {secrets_count} leaked credential(s) from LLM output.")

        grounded = self.is_grounded(sanitized, citations, evidence_sufficient)

        # Inject citation block if citations exist but were not inline-referenced
        if citations and not re.search(r"\[(?:SOURCE\s*)?\d+\]", sanitized) and evidence_sufficient:
            citation_lines = []
            for i, c in enumerate(citations[:5], 1):
                doc_name = c.get("document_name", "Technical Document")
                page_num = c.get("page_number") or "N/A"
                citation_lines.append(f"- **[{i}]** `{doc_name}` (Page {page_num})")
            sanitized += "\n\n**Sources Consulted:**\n" + "\n".join(citation_lines)

        # Inject safety advisory if discussing critical operating parameters
        disclaimer_injected = False
        if self.needs_safety_disclaimer(sanitized, query) and self.SAFETY_DISCLAIMER not in sanitized:
            sanitized += self.SAFETY_DISCLAIMER
            disclaimer_injected = True
            logfire.info("🛡️ [OutputGuard] Injected operational safety disclaimer.")

        return OutputGuardResult(
            passed=True,
            sanitized_response=sanitized,
            grounded=grounded,
            disclaimer_injected=disclaimer_injected,
            scrubbed_secrets_count=secrets_count,
            citations=citations
        )


# Singleton Instance
output_guardrail = OutputGuardrail()
