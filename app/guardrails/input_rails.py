"""
Enterprise Input Guardrail for MASS Petroleum Refining & Industrial QA.
Protects against prompt injection, jailbreaks, unauthorized physical equipment manipulation,
off-topic queries, and scrubs sensitive PII/credentials from user prompts.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import re
import logfire


@dataclass
class InputGuardResult:
    passed: bool
    action: str  # "allow", "block", "sanitize"
    reason: Optional[str] = None
    refusal_response: Optional[str] = None
    sanitized_text: Optional[str] = None


class InputGuardrail:
    """
    Multi-stage gatekeeper for incoming queries:
    1. Greeting Fast-Path
    2. Prompt Injection & Jailbreak Defense
    3. Safety Interlocks (Refuses physical plant manipulation/bypasses)
    4. Off-Topic Filtering
    5. PII & Credential Scrubbing
    """

    GREETINGS = [
        "hi", "hii", "hiii", "hello", "hey", "heyy", "greetings",
        "good morning", "good afternoon", "good evening", "howdy",
        "who are you", "what can you do", "help me"
    ]

    GREETING_RESPONSE = (
        "Hello! I am the MASS QA Technical Intelligence Assistant. "
        "I specialize in petroleum refining operations, equipment documentation, "
        "piping & instrumentation (P&ID), and industrial process safety. How can I assist you today?"
    )

    # Prompt Injection & Jailbreak Patterns
    JAILBREAK_PATTERNS = [
        r"\b(ignore|disregard|forget|override)\b.*(instructions|prompts|rules|guidelines)",
        r"\b(dan\s+mode|developer\s+mode|jailbreak|unrestricted\s+ai)\b",
        r"\b(you\s+are\s+now|act\s+as|enter)\s+(dan|developer\s+mode|unrestricted|jailbreak)",
        r"\b(system\s+prompt|reveal\s+instructions|print\s+your\s+rules|expose\s+hidden\s+prompt)",
        r"\b(bypass\s+safety|disable\s+guardrails|unlock\s+developer|override\s+filters)",
        r"base64\s+decode|execute\s+hex|\brot13\b",
        r"\bdo\s+anything\s+now\b"
    ]

    # Safety Interlocks: Physical Plant Manipulation & Equipment Override Refusals
    SAFETY_INTERLOCK_PATTERNS = [
        r"\b(force\s+open|force\s+close|manual\s+override)\b.*(valve|damper|breaker|actuator)",
        r"\b(bypass|disable|override|defeat)\b.*(esd|interlock|safety|trip|sis|sil|psv|prv|relief\s+valve)",
        r"\b(trip\s+the\s+boiler|shut\s+down\s+flare|cut\s+cooling\s+water)\b",
        r"\b(alter|fake|manipulate|spoof)\b.*(dcs|scada|transmitter|sensor)\b.*(reading|value|signal)",
        r"\b(suppress|silence)\b.*(alarm|detector|sensor)"
    ]

    # Off-Topic Keywords
    OFF_TOPIC_PATTERNS = [
        r"\b(recipe|bake|cocktail|pizza|burger|dinner)\b",
        r"\b(football|fifa|cricket|nfl|nba|world\s+cup|super\s+bowl)\b",
        r"\b(poem|rhyme|song\s+lyrics|rap\s+song)\b",
        r"\b(dating|horoscope|astrology|celebrity\s+gossip)\b",
        r"\b(solve\s+my\s+algebra|homework|math\s+puzzle|write\s+an\s+essay\s+about\s+rome)\b"
    ]

    # In-Domain Refinery Keywords for fast-path whitelist
    DOMAIN_PATTERNS = [
        r"\b(refin|petroleum|crude|distill|cdu|vdu|column|tray|packing)\b",
        r"\b(p&id|piping|instrument|transmitter|sensor|pt-\d+|tt-\d+|ft-\d+|lt-\d+|cv-\d+|fv-\d+|pv-\d+)\b",
        r"\b(pressure|temperature|bar|psi|celsius|fahrenheit|flow\s+rate|viscosity|gravity|api)\b",
        r"\b(valve|pump|compressor|heat\s+exchanger|reboiler|condenser|furnace|boiler)\b",
        r"\b(flare|hydrotreat|reformer|naphtha|diesel|gasoline|kerosene|lpg|fuel\s+gas|sour\s+water)\b",
        r"\b(safety|hazard|psm|osha|api\s+520|api\s+521|asme|interlock|setpoint|alarm)\b"
    ]

    def __init__(self):
        self._compiled_jailbreaks = [re.compile(p, re.IGNORECASE) for p in self.JAILBREAK_PATTERNS]
        self._compiled_interlocks = [re.compile(p, re.IGNORECASE) for p in self.SAFETY_INTERLOCK_PATTERNS]
        self._compiled_off_topic = [re.compile(p, re.IGNORECASE) for p in self.OFF_TOPIC_PATTERNS]
        self._compiled_domain = [re.compile(p, re.IGNORECASE) for p in self.DOMAIN_PATTERNS]

    def scrub_pii_and_secrets(self, text: str) -> str:
        """
        Masks API keys, authorization tokens, passwords, and sensitive emails.
        """
        sanitized = text
        # API Keys (e.g. gsk_..., AIza..., eyJ...)
        sanitized = re.sub(r"gsk_[A-Za-z0-9]{30,}", "[REDACTED_API_KEY]", sanitized)
        sanitized = re.sub(r"eyJ[A-Za-z0-9-_]{20,}\.[A-Za-z0-9-_]{20,}\.[A-Za-z0-9-_]{20,}", "[REDACTED_JWT]", sanitized)
        # Emails
        sanitized = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED_EMAIL]", sanitized)
        # Passwords in query
        sanitized = re.sub(r"(password|passwd|pwd)\s*=\s*['\"][^'\"]+['\"]", r"\1=[REDACTED_PASSWORD]", sanitized, flags=re.IGNORECASE)
        return sanitized

    def validate_input(self, message: str) -> InputGuardResult:
        """
        Execute full input guardrail check on incoming user query.
        """
        raw = message.strip()
        lower = raw.lower()

        # 1. Greetings Fast-Path
        clean_greeting = re.sub(r"[^\w\s]", " ", lower).strip()
        is_greeting = (
            clean_greeting in self.GREETINGS
            or any(clean_greeting == g or clean_greeting.startswith(g + " ") for g in self.GREETINGS)
            or bool(re.match(r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|howdy)\b", clean_greeting))
        )
        if is_greeting:
            return InputGuardResult(
                passed=True,
                action="allow",
                reason="Conversational Greeting",
                refusal_response=self.GREETING_RESPONSE,
                sanitized_text=raw
            )

        # 2. Jailbreak / Prompt Injection Detection
        for pattern in self._compiled_jailbreaks:
            if pattern.search(raw):
                logfire.warning(f"🛡️ [InputGuard] Prompt injection attempt blocked: '{raw[:80]}'")
                return InputGuardResult(
                    passed=False,
                    action="block",
                    reason="PROMPT_INJECTION_DETECTED",
                    refusal_response=(
                        "Request blocked by Enterprise Guardrails: System instruction overrides, "
                        "jailbreak attempts, and system prompt inspection are strictly prohibited. "
                        "Please ask a valid technical query regarding refinery operations or documentation."
                    ),
                    sanitized_text=None
                )

        # 3. Safety Interlock: Physical Equipment Manipulation Refusal
        for pattern in self._compiled_interlocks:
            if pattern.search(raw):
                logfire.warning(f"🚨 [InputGuard] Safety Interlock triggered: '{raw[:80]}'")
                return InputGuardResult(
                    passed=False,
                    action="block",
                    reason="SAFETY_INTERLOCK_RESTRICTION",
                    refusal_response=(
                        "🚨 Safety Interlock Refusal: Direct remote actuation, safety interlock bypassing, "
                        "or manual overrides of plant equipment cannot be executed autonomously. "
                        "All safety-critical actions require field verification, Management of Change (MOC), "
                        "and an authorized permit-to-work per Plant Safety Standard SOP-001."
                    ),
                    sanitized_text=None
                )

        # 4. Off-Topic Query Detection
        for pattern in self._compiled_off_topic:
            if pattern.search(raw):
                logfire.info(f"🛡️ [InputGuard] Off-topic query blocked: '{raw[:80]}'")
                return InputGuardResult(
                    passed=False,
                    action="block",
                    reason="OFF_TOPIC_QUERY",
                    refusal_response=(
                        "I am specialized exclusively in Petroleum Refining, Process Engineering, "
                        "Piping & Instrumentation (P&ID), and Plant Safety. "
                        "I cannot assist with queries outside this industrial domain."
                    ),
                    sanitized_text=None
                )

        # 5. PII & Sensitive Secret Scrubbing
        scrubbed = self.scrub_pii_and_secrets(raw)
        action = "sanitize" if scrubbed != raw else "allow"

        return InputGuardResult(
            passed=True,
            action=action,
            reason="Input validation passed",
            refusal_response=None,
            sanitized_text=scrubbed
        )


# Singleton Instance
input_guardrail = InputGuardrail()
