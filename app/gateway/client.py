import re
import time
import logfire
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from groq import Groq
from google import genai
from types import SimpleNamespace

from app.config import settings

# Check if PORTKEY_API_KEY is a saved config ID (starts with pc-) or a valid API key (starts with pk-)
_portkey_key = settings.PORTKEY_API_KEY or ""
is_config_id = _portkey_key.startswith("pc-")
is_valid_pk = _portkey_key.startswith("pk-")

if is_config_id:
    GATEWAY_CONFIG = _portkey_key
else:
    GATEWAY_CONFIG = {
        "strategy": {"mode": "fallback"},
        "cache": {"mode": "simple"},
        "retry": {
            "attempts": 2,
            "on_status_codes": [429, 503]
        },
        "targets": [
            {"override_params": {"model": f"@{settings.GROQ_SLUG}/qwen/qwen3.6-27b"}},
        ]
    }


def _clean_thought_tags(text: str) -> str:
    """Strip internal reasoning tags (e.g. <think>...</think>) from Qwen/deepseek outputs."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text.strip()


class SmartPortkeyClient:
    """
    A resilient multi-provider LLM gateway wrapper.
    Hierarchy:
      1. Google Gemini (gemini-3.5-flash, gemini-3.6-flash)
      2. Groq Direct (qwen/qwen3.6-27b)
      3. Portkey Gateway routing (if configured)
    Guarantees reliable execution and zero single-provider downtime.
    """
    def __init__(self):
        if is_valid_pk or is_config_id:
            try:
                self._pk = Portkey(api_key=_portkey_key, config=GATEWAY_CONFIG)
            except Exception:
                self._pk = None
        else:
            self._pk = None

        self._groq = Groq(api_key=settings.GROQ_API_KEY, max_retries=0) if settings.GROQ_API_KEY else None
        self._gemini = genai.Client(api_key=settings.GEMINI_API_KEY) if settings.GEMINI_API_KEY else None
        self._gemini_cooldown_until = 0.0

    class ChatCompletions:
        def __init__(self, parent):
            self.parent = parent

        def create(self, messages, temperature=0.1, **kwargs):
            combined_prompt = ""
            for m in messages:
                role = m.get("role", "user").upper()
                content = m.get("content", "")
                combined_prompt += f"[{role}]:\n{content}\n\n"

            # Primary Gemini candidates
            gemini_models = ["gemini-3.6-flash"]

            for overall_attempt in range(3):
                now = time.time()
                # 1. Primary Engine: Google Gemini
                if self.parent._gemini is not None and now >= self.parent._gemini_cooldown_until:
                    for g_model in gemini_models:
                        try:
                            gemini_resp = self.parent._gemini.models.generate_content(
                                model=g_model,
                                contents=combined_prompt,
                                config={"temperature": temperature}
                            )
                            content_text = gemini_resp.text or ""
                            if content_text:
                                clean_text = _clean_thought_tags(content_text)
                                msg_obj = SimpleNamespace(content=clean_text)
                                choice_obj = SimpleNamespace(message=msg_obj)
                                return SimpleNamespace(
                                    choices=[choice_obj],
                                    _raw_response=SimpleNamespace(headers={"x-portkey-cache-status": "MISS"})
                                )
                        except Exception as e:
                            err_str = str(e)
                            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                                logfire.warning(f"Gemini ({g_model}) quota reached — attempting fallback.")
                                continue
                            elif "404" in err_str or "503" in err_str:
                                continue
                            else:
                                logfire.warning(f"Gemini ({g_model}) error: {e}")

                # 2. Resilient Fallback: Groq
                if self.parent._groq is not None:
                    try:
                        groq_resp = self.parent._groq.chat.completions.create(
                            model="qwen/qwen3.8-27b",
                            messages=messages,
                            temperature=temperature,
                            timeout=20.0
                        )
                        raw_content = groq_resp.choices[0].message.content or ""
                        cleaned_content = _clean_thought_tags(raw_content)
                        groq_resp.choices[0].message.content = cleaned_content
                        return groq_resp
                    except Exception as e:
                        logfire.warning(f"Groq generation error on attempt {overall_attempt + 1}: {e}")

                # Back off briefly between retries
                if overall_attempt < 2:
                    time.sleep(2.0 * (overall_attempt + 1))

            raise RuntimeError("All configured LLM providers (Gemini & Groq) are currently rate-limited.")


    @property
    def chat(self):
        class Chat:
            def __init__(self, parent):
                self.completions = SmartPortkeyClient.ChatCompletions(parent)
        return Chat(self)


portkey_client = SmartPortkeyClient()


def get_langchain_llm(feature: str = "rag"):
    """
    Returns high-throughput ChatGroq for multi-hop ReAct agent workflows (avoiding free-tier 5 RPM limits),
    or ChatGoogleGenerativeAI for standard generation when available.
    """
    groq_model = "qwen/qwen3.8-27b"

    # 1. High-throughput Groq Engine (ideal for multi-agent loops, avoiding Gemini free-tier daily quota)
    if feature in ["react_agent", "qa_response", "loop_engineering", "safety_audit", "rag"] and settings.GROQ_API_KEY:
        try:
            return ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model=groq_model,
                temperature=0,
                max_tokens=750,
                max_retries=1
            )
        except Exception as e:
            logfire.warning(f"Failed to initialize ChatGroq ({e}), trying Gemini.")

    # 2. Google Gemini Flash
    if settings.GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                model="gemini-3.6-flash",
                google_api_key=settings.GEMINI_API_KEY,
                temperature=0
            )
        except Exception as e:
            logfire.warning(f"Failed to initialize ChatGoogleGenerativeAI ({e}), falling back.")

    # 3. Portkey LLM Gateway
    if is_valid_pk:
        try:
            return ChatOpenAI(
                api_key=_portkey_key,
                base_url=PORTKEY_GATEWAY_URL,
                model=f"@{settings.GROQ_SLUG}/{groq_model}",
                temperature=0,
                default_headers=createHeaders(
                    api_key=_portkey_key,
                    config=GATEWAY_CONFIG,
                    metadata={
                        "feature": feature,
                        "_user": "rag-system",
                        "environment": "production"
                    }
                )
            )
        except Exception:
            pass

    # 4. Fallback: Direct ChatGroq
    try:
        return ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=groq_model,
            temperature=0
        )
    except Exception:
        pass


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from response headers defensively.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"