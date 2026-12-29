"""
LangGraph State Graph definition for MASS Enterprise Dynamic ReAct Agentic RAG.
Implements an autonomous reasoning loop:
  agent (LLM with bound tools) <---> tools (tool execution) ---> synthesizer ---> END
Supports state checkpointing via MemorySaver for time-travel inspection and rollback.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.state import AgentState
from app.agents.nodes.react_agent import (
    agent_node,
    tools_node,
    should_continue,
    synthesizer_node
)


# 1. Initialize State Graph with AgentState contract
workflow = StateGraph(AgentState)

# 2. Add ReAct Graph Nodes
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tools_node)
workflow.add_node("synthesizer", synthesizer_node)

# 3. Connect Graph Edges
workflow.set_entry_point("agent")

# Conditional Edge from Agent: Route to tools if tool_calls present, else synthesizer
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "synthesizer": "synthesizer"
    }
)

# Cyclic Edge: Tools observations loop back to Agent for multi-hop reasoning
workflow.add_edge("tools", "agent")

# Synthesizer completes execution
workflow.add_edge("synthesizer", END)


# 4. Checkpointer & Compilation
checkpointer = MemorySaver()
rag_agent = workflow.compile(checkpointer=checkpointer)
