"""
Dynamic Tool-Calling ReAct Agent Node & Execution Engine for MASS Enterprise Agentic RAG.

Replaces rigid linear/CRAG pipelines with an autonomous reasoning loop:
1. Agent Node: LLM reasons dynamically over query and prior tool observations, choosing which tools to invoke.
2. Tools Node: Safely executes requested plant tools and captures citations and episodic evidence.
3. Conditional Router (should_continue): Determines whether to continue tool-calling or finalize response.
4. Synthesizer Node: Produces grounded, citation-annotated technical response with output guardrails.
"""

import re
import time
from typing import List, Dict, Any
import logfire
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)

from app.config import settings
from app.agents.state import AgentState
from app.agents.tools import REACT_TOOLS, get_captured_citations
from app.gateway import get_langchain_llm
from app.guardrails.output_rails import output_guardrail


SYSTEM_AGENT_PROMPT = """You are the MASS Technical Intelligence & Process Engineering Agent.
Your role is to assist petroleum refinery console operators, field engineers, and supervisors with precise, grounded information regarding:
- Refinery units, equipment tags (e.g. CDU-101, VDU-102, P-101, ESD-101, PT-101), operating parameters, and setpoints.
- Standard Operating Procedures (SOPs), startup/shutdown sequences, and emergency response workflows.
- Instrumentation, control loops, P&IDs, and safety interlocks (SIS / SIL / HAZOP).
- Historical operational incident learnings and past operator shift notes.

You have access to the following operational tools:
1. `search_knowledge_base`: Search the official refinery technical documentation (manuals, SOPs, datasheets, P&IDs).
2. `lookup_equipment_history`: Retrieve historical incident logs, maintenance notes, and previous shift resolutions for a specific equipment tag.
3. `search_incident_learnings`: Search past troubleshooting findings and operational incident resolutions.
4. `get_operator_profile`: Check operator preferences (e.g. preferred units like barg vs psig) and assigned processing units.

Instructions:
1. For technical queries, always search the knowledge base or equipment history before answering.
2. If initial findings mention related equipment or referenced SOPs, you may perform follow-up tool calls to gather complete information (multi-hop reasoning).
3. Ground your final response STRICTLY on the facts returned by the tools.
4. Cite your sources using [SOURCE N] matching the retrieved documentation passages, or reference the equipment tag.
5. If the documentation does not contain the answer, explicitly state that it cannot be verified in the knowledge base. Never invent or hallucinate operating temperatures, pressures, or setpoints.
6. For simple conversational pleasantries (e.g. "hello", "who are you"), reply politely without calling tools.
7. Output Formatting: Use clean, professional standard Markdown only. NEVER use LaTeX math notation (do NOT use $, $$, \\text{}, \\circ, \\Delta, \\%, or similar). Write plain units and formulas directly: e.g., "100°C to 150°C", "< 0.5%", "H2S", "CO2", "NaCl", "ΔP", "15 to 35 kV", "10 to 12 psia".
8. Mandatory Structured Format: Always structure technical answers into clear, readable Markdown sections:
   - ### 1. Primary Function / Overview: Direct, clear answer to the user's inquiry.
   - ### 2. Key Mechanisms & Separation Principles: Bullet points with bold titles detailing mechanisms, operating conditions, or fractions produced.
   - ### 3. Process Integration & Context: Explaining where the unit or process fits within the overall refinery or processing plant flow.
"""

# Tool map by name for dynamic dispatch
_TOOLS_BY_NAME = {t.name: t for t in REACT_TOOLS}

# Initialize LLM with tool bindings
_llm = get_langchain_llm(feature="react_agent")
_llm_with_tools = _llm.bind_tools(REACT_TOOLS) if _llm and hasattr(_llm, "bind_tools") else _llm


def _convert_to_messages(raw_messages: List[Any]) -> List[BaseMessage]:
    """Convert state messages to LangChain BaseMessage objects."""
    converted: List[BaseMessage] = []
    for m in raw_messages:
        if isinstance(m, BaseMessage):
            converted.append(m)
        elif isinstance(m, dict):
            role = m.get("role", "user").lower()
            content = m.get("content", "")
            if role == "user":
                converted.append(HumanMessage(content=content))
            elif role == "assistant":
                tool_calls = m.get("tool_calls", [])
                converted.append(AIMessage(content=content, tool_calls=tool_calls))
            elif role == "system":
                converted.append(SystemMessage(content=content))
            elif role == "tool":
                converted.append(ToolMessage(
                    content=content,
                    tool_call_id=m.get("tool_call_id", "default_call_id"),
                    name=m.get("name", "tool")
                ))
    return converted


def _invoke_llm_with_fallback(messages_payload: List[BaseMessage]) -> AIMessage:
    """
    Invokes primary LLM with automatic fallback between Groq qwen3.8-27b and Gemini
    if either hits rate limits or temporary outages.
    """
    try:
        return _llm_with_tools.invoke(messages_payload)
    except Exception as e:
        logfire.warning(f"Primary reasoning LLM error ({e}) — attempting fallback provider.")
        # Try Gemini fallback
        if settings.GEMINI_API_KEY:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                gemini_llm = ChatGoogleGenerativeAI(
                    model="gemini-3.6-flash",
                    google_api_key=settings.GEMINI_API_KEY,
                    temperature=0
                ).bind_tools(REACT_TOOLS)
                return gemini_llm.invoke(messages_payload)
            except Exception as g_err:
                logfire.warning(f"Gemini fallback failed: {g_err}")

        # Try Groq fallback
        if settings.GROQ_API_KEY:
            try:
                from langchain_groq import ChatGroq
                groq_llm = ChatGroq(
                    model="qwen/qwen3.8-27b",
                    api_key=settings.GROQ_API_KEY,
                    temperature=0,
                    max_tokens=750
                ).bind_tools(REACT_TOOLS)
                return groq_llm.invoke(messages_payload)
            except Exception as fb_err:
                logfire.error(f"Groq fallback error: {fb_err}")
                raise fb_err
        raise e


def agent_node(state: AgentState) -> Dict[str, Any]:
    """
    Reasoning Node:
    Invokes the LLM with system instructions and bound tools to decide next action:
    either request one or more tool calls, or generate the final response.
    """
    raw_messages = state.get("messages", [])
    history_messages = _convert_to_messages(raw_messages)
    iterations = state.get("iterations", 0)

    # Check for fast-path conversational greetings on turn 0
    if iterations == 0 and len(history_messages) == 1:
        first_content = history_messages[0].content.strip().lower()
        if re.match(r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|howdy|who\s+are\s+you)\b", first_content):
            greeting_reply = (
                "Hello! I am the MASS Technical Intelligence & Process Engineering Agent. "
                "I can assist you with refinery operating procedures (SOPs), equipment specifications, "
                "P&ID instrumentation, setpoints, and incident history. How can I help with your unit operations today?"
            )
            return {
                "final_answer": greeting_reply,
                "status": "Answered conversational greeting.",
                "plan": state.get("plan", []) + ["Handled conversational greeting without tools."],
                "tool_calls": [],
                "confidence": "high",
                "citations": []
            }

    # Prepare message payload with system instruction
    messages_payload = [SystemMessage(content=SYSTEM_AGENT_PROMPT)] + history_messages

    with logfire.span("🧠 ReAct Agent Node", iteration=iterations):
        try:
            ai_msg = _invoke_llm_with_fallback(messages_payload)
            tool_calls = getattr(ai_msg, "tool_calls", []) or []
        except Exception as e:
            logfire.error(f"[agent_node] LLM invocation failed: {e}")
            ai_msg = AIMessage(content=f"An error occurred while communicating with the reasoning model: {e}")
            tool_calls = []

        new_plan_entry = []
        if tool_calls:
            for tc in tool_calls:
                new_plan_entry.append(f"Decided to call tool: {tc.get('name')} with args {tc.get('args')}")
            status_msg = f"Calling {len(tool_calls)} operational tool(s)..."
        else:
            new_plan_entry.append("Formulated response without further tool calls.")
            status_msg = "Formulating response from gathered evidence."

        return {
            "messages": [ai_msg],
            "tool_calls": tool_calls,
            "status": status_msg,
            "plan": state.get("plan", []) + new_plan_entry
        }


def tools_node(state: AgentState) -> Dict[str, Any]:
    """
    Tool Execution Node:
    Dispatches tool calls requested by the agent, executes them against refinery services,
    and returns observations as ToolMessages.
    """
    raw_messages = state.get("messages", [])
    last_msg = raw_messages[-1] if raw_messages else None
    tool_calls = getattr(last_msg, "tool_calls", []) if last_msg else []
    if not tool_calls:
        tool_calls = state.get("tool_calls", [])

    tool_obs_messages: List[ToolMessage] = []
    plan_updates: List[str] = []
    executed_documents: List[str] = state.get("documents", [])

    with logfire.span("🛠️ ReAct Tools Node", tool_count=len(tool_calls)):
        for tc in tool_calls:
            tool_name = tc.get("name")
            tool_args = tc.get("args", {})
            call_id = tc.get("id", str(time.time()))

            tool_fn = _TOOLS_BY_NAME.get(tool_name)
            if not tool_fn:
                obs = f"Error: Tool '{tool_name}' is not recognized. Available tools: {list(_TOOLS_BY_NAME.keys())}"
            else:
                try:
                    obs = tool_fn.invoke(tool_args)
                except Exception as ex:
                    logfire.error(f"[tools_node] Error running {tool_name}: {ex}")
                    obs = f"Error executing tool {tool_name}: {str(ex)}"

            obs_str = str(obs)
            if len(obs_str) > 4000:
                obs_str = obs_str[:4000] + "\n...[context truncated to fit token limits]"

            tool_obs_messages.append(ToolMessage(
                content=obs_str,
                tool_call_id=call_id,
                name=tool_name
            ))
            cache_tag = " [⚡ REDIS CACHE HIT]" if "[TOOL CACHE STATUS: HIT" in str(obs) else " [🔍 CACHE MISS]"
            plan_updates.append(f"Executed: {tool_name}({tool_args}){cache_tag}")
            if tool_name == "search_knowledge_base":
                executed_documents.append(obs_str)

    # Retrieve all accumulated citations from thread storage
    all_citations = get_captured_citations()

    return {
        "messages": tool_obs_messages,
        "citations": all_citations,
        "documents": executed_documents,
        "iterations": state.get("iterations", 0) + 1,
        "status": f"Completed execution of {len(tool_calls)} tool(s).",
        "plan": state.get("plan", []) + plan_updates
    }


def should_continue(state: AgentState) -> str:
    """
    Conditional Routing Edge:
    - If final_answer already populated -> route to 'synthesizer'
    - If the last message has tool calls and iterations < 5 -> route to 'tools'
    - Otherwise -> route to 'synthesizer'
    """
    if state.get("final_answer"):
        return "synthesizer"

    raw_messages = state.get("messages", [])
    last_msg = raw_messages[-1] if raw_messages else None
    tool_calls = getattr(last_msg, "tool_calls", []) if last_msg else []
    if not tool_calls:
        tool_calls = state.get("tool_calls", [])

    iterations = state.get("iterations", 0)
    MAX_ITERATIONS = 5

    if tool_calls and iterations < MAX_ITERATIONS:
        return "tools"
    return "synthesizer"


def _extract_text(content: Any) -> str:
    """Safely extracts text string from str, list of content blocks, or dicts."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(content).strip() if content is not None else ""


def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    """
    Synthesizer / Output Guard Node:
    Finalizes the answer, verifies grounding, scrubs leaked secrets,
    and returns a clean, structured AgentState payload.
    """
    final_ans = _extract_text(state.get("final_answer", ""))
    raw_messages = state.get("messages", [])
    citations = state.get("citations", []) or get_captured_citations()

    with logfire.span("🛡️ ReAct Synthesizer Node"):
        # If final answer not yet assigned, extract from last AI message
        if not final_ans and raw_messages:
            for m in reversed(raw_messages):
                if isinstance(m, AIMessage) and m.content and not getattr(m, "tool_calls", None):
                    final_ans = _extract_text(m.content)
                    break

        # If answer is still empty (e.g. stopped due to budget), synthesize from gathered context
        if not final_ans:
            raw_docs = state.get("documents", [])
            docs_summary = "\n\n".join(raw_docs)[:6000]
            user_query = state.get("current_query", "")
            synth_prompt = (
                f"You are the MASS Process Engineering Assistant. Based ONLY on the following tool observations, "
                f"provide a comprehensive, well-structured answer to the user's question:\n\n"
                f"USER QUESTION: {user_query}\n\n"
                f"TOOL OBSERVATIONS:\n{docs_summary if docs_summary else 'No observations recorded.'}\n\n"
                f"STRUCTURE GUIDELINES:\n"
                f"- ### 1. Primary Function / Overview: Concise, direct explanation.\n"
                f"- ### 2. Key Mechanisms & Separation Principles: Bullet points with bold titles describing how it functions and streams/fractions produced.\n"
                f"- ### 3. Process Integration & Workflow: Context within the overall plant/refinery flow.\n"
                f"Cite sources with [SOURCE N]. Never use LaTeX math syntax ($ or \\text)."
            )
            try:
                synth_res = _invoke_llm_with_fallback([HumanMessage(content=synth_prompt)])
                final_ans = _extract_text(synth_res.content) if synth_res else "Unable to formulate a response from tool observations."
            except Exception as e:
                final_ans = f"Operational documentation retrieved, but synthesis failed: {e}"

        # Apply Enterprise Output Guardrail
        guard_res = output_guardrail.validate_output(
            response_text=final_ans,
            citations=citations,
            query=state.get("current_query", ""),
            evidence_sufficient=bool(citations or not state.get("documents"))
        )
        sanitized_ans = guard_res.sanitized_response

        confidence = "high" if citations else "medium"
        if not citations and state.get("documents"):
            confidence = "low"

        return {
            "final_answer": sanitized_ans,
            "citations": citations,
            "confidence": confidence,
            "status": "Dynamic ReAct workflow completed successfully.",
            "plan": state.get("plan", []) + ["Synthesized grounded answer with citations & output guardrails."]
        }
