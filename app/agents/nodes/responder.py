import re
import logfire
from app.agents.state import AgentState
from app.gateway import portkey_client, extract_cache_status
from app.services.generation.generator import SYSTEM_GROUNDING_PROMPT
from app.guardrails.output_rails import output_guardrail


def generate_node(state: AgentState):
    """
    Synthesizes a grounded response using both Documentation Context and Conversation History.
    Self-RAG Grounding & Hallucination Guard:
    1. Validates that technical claims cite available sources.
    2. Enforces honest abstention if evidence is marked insufficient.
    3. Formats traceable citation references for downstream UI expanders.
    """
    # If final answer was already produced by an earlier step
    if state.get("final_answer"):
        return {
            "final_answer": state["final_answer"],
            "status": "Response delivered.",
            "plan": state.get("plan", []) + ["Synthesizer: Complete"]
        }

    query = state.get("current_query", "")
    history_str = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_str += f"{role}: {msg.get('content', '')}\n"

    user_msg = state["messages"][-1]["content"] if state.get("messages") else ""
    evidence_sufficient = state.get("evidence_sufficient", True)
    citations = state.get("citations", [])

    if query == "CONVERSATIONAL" or state.get("intent") == "CONVERSATIONAL":
        logfire.info("[Responder] Generating conversational response using memory.")
        messages = [
            {"role": "system", "content": "You are a friendly and knowledgeable MASS Petroleum & Process Engineering Assistant. Answer conversationally and helpfully using the provided conversation history."},
            {"role": "user", "content": f"CONVERSATION HISTORY:\n{history_str}\n\nUSER MESSAGE:\n\"{user_msg}\""}
        ]
    else:
        logfire.info(f"[Responder] Generating technical RAG response (evidence_sufficient={evidence_sufficient}, citations={len(citations)}).")
        full_context = "\n\n".join(state.get("documents", []))

        if not full_context.strip() or not evidence_sufficient:
            guidance = (
                "NOTE: The knowledge base does not contain fully verified technical passages for this query. "
                "State clearly what could not be found in the documentation, avoid hallucinating undocumented parameters, "
                "and explain what standard plant documentation (P&ID, operating manual, datasheet) should be consulted."
            )
        else:
            guidance = (
                "Answer the user question factually and thoroughly based ONLY on the retrieved knowledge base sources. "
                "Cite your sources using [SOURCE N] or [N] matching the sources listed above."
            )

        user_prompt = f"""RETRIEVED KNOWLEDGE BASE SOURCES:
{full_context if full_context.strip() else 'No verified passages available.'}

CONVERSATION HISTORY:
{history_str}

USER QUESTION:
\"{user_msg}\"

GUIDANCE:
{guidance}"""

        messages = [
            {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
            {"role": "user", "content": user_prompt}
        ]

    with logfire.span("✍️ LLM Synthesis"):
        try:
            response = portkey_client.chat.completions.create(
                messages=messages,
                temperature=0.1
            )
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            # Apply Enterprise Output Guardrail (Grounding, Secret Scrubbing, Safety Advisory)
            guard_res = output_guardrail.validate_output(
                response_text=content,
                citations=citations,
                query=user_msg,
                evidence_sufficient=evidence_sufficient
            )
            content = guard_res.sanitized_response

            if is_cache_hit:
                logfire.info("⚡ Gateway Cache Hit — response served from Portkey cache.")
                plan_update = state.get("plan", []) + ["Synthesizer: Cache Hit ⚡"]
                status = "Cache hit — instant response."
            else:
                logfire.info("✅ Response synthesised via LLM.")
                plan_update = state.get("plan", []) + ["Synthesizer: LLM Grounded Answer"]
                status = "Response generated."

            return {
                "final_answer": content,
                "status": status,
                "plan": plan_update,
                "confidence": state.get("confidence", "high"),
                "messages": [{"role": "assistant", "content": content}]
            }

        except Exception as e:
            logfire.error(f"[Responder] LLM Generation failed: {e}")
            fallback_msg = (
                "I apologize, but an error occurred while synthesizing the response from the plant documentation. "
                "Please check the system connection or try rephrasing your question."
            )
            return {
                "final_answer": fallback_msg,
                "status": f"Generation error: {e}",
                "plan": state.get("plan", []) + [f"Synthesizer: Fallback on error ({e})"],
                "confidence": "low",
                "messages": [{"role": "assistant", "content": fallback_msg}]
            }
