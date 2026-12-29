"""
LangGraph State Checkpoint & Time-Travel Manager.
Provides inspection, history tracking, rollbacks, and resumption of graph execution states.
"""

from typing import Optional, List, Dict, Any
import logfire

from app.agents.graph import rag_agent


class CheckpointManager:
    """
    Manages LangGraph execution checkpoints and state inspection.
    Enables:
    1. Inspecting the latest or specific historical state of a thread.
    2. Listing chronological checkpoint transitions (time-travel history).
    3. Reverting/branching execution states to previous checkpoints.
    4. Resuming execution from interrupted nodes or past states.
    """

    def __init__(self, agent=None):
        self._agent = agent or rag_agent

    def get_state(self, thread_id: str, checkpoint_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get the state snapshot of a thread.
        If checkpoint_id is provided, fetches that specific historical snapshot.
        """
        config: Dict[str, Any] = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        if checkpoint_id:
            config["configurable"]["checkpoint_id"] = checkpoint_id

        try:
            snapshot = self._agent.get_state(config)
            if not snapshot or not snapshot.values:
                return None

            snap_config = snapshot.config.get("configurable", {})
            parent_config = (snapshot.parent_config or {}).get("configurable", {})

            return {
                "thread_id": thread_id,
                "checkpoint_id": snap_config.get("checkpoint_id"),
                "parent_checkpoint_id": parent_config.get("checkpoint_id"),
                "next_nodes": list(snapshot.next),
                "is_completed": len(snapshot.next) == 0,
                "created_at": getattr(snapshot, "created_at", None),
                "metadata": getattr(snapshot, "metadata", {}),
                "values": {
                    "messages": snapshot.values.get("messages", []),
                    "current_query": snapshot.values.get("current_query", ""),
                    "intent": snapshot.values.get("intent"),
                    "plan": snapshot.values.get("plan", []),
                    "status": snapshot.values.get("status", ""),
                    "evidence_sufficient": snapshot.values.get("evidence_sufficient", True),
                    "retry_count": snapshot.values.get("retry_count", 0),
                    "confidence": snapshot.values.get("confidence", "high"),
                    "final_answer": snapshot.values.get("final_answer", ""),
                    "citations_count": len(snapshot.values.get("citations", [])),
                    "citations": snapshot.values.get("citations", []),
                    "tool_calls": snapshot.values.get("tool_calls", []),
                    "iterations": snapshot.values.get("iterations", 0)
                }
            }
        except Exception as e:
            logfire.error(f"[CheckpointManager] Failed to get state for thread '{thread_id}': {e}")
            return None

    def get_history(self, thread_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Retrieve chronological history of state snapshots for a thread.
        """
        config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        history: List[Dict[str, Any]] = []

        try:
            for snap in self._agent.get_state_history(config):
                if not snap.values and not snap.next:
                    continue

                snap_config = snap.config.get("configurable", {})
                parent_config = (snap.parent_config or {}).get("configurable", {})
                metadata = getattr(snap, "metadata", {}) or {}

                item = {
                    "checkpoint_id": snap_config.get("checkpoint_id"),
                    "parent_checkpoint_id": parent_config.get("checkpoint_id"),
                    "step": metadata.get("step", 0),
                    "source": metadata.get("source", "loop"),
                    "next_nodes": list(snap.next),
                    "created_at": getattr(snap, "created_at", None),
                    "summary": {
                        "intent": snap.values.get("intent"),
                        "current_query": snap.values.get("current_query"),
                        "status": snap.values.get("status"),
                        "plan_steps": len(snap.values.get("plan", [])),
                        "retry_count": snap.values.get("retry_count", 0),
                        "has_answer": bool(snap.values.get("final_answer")),
                        "message_count": len(snap.values.get("messages", [])),
                        "tool_calls_count": len(snap.values.get("tool_calls", [])),
                        "iterations": snap.values.get("iterations", 0)
                    }
                }
                history.append(item)
                if len(history) >= limit:
                    break

            return history
        except Exception as e:
            logfire.error(f"[CheckpointManager] Failed to get history for thread '{thread_id}': {e}")
            return []

    def rollback_state(
        self,
        thread_id: str,
        checkpoint_id: str,
        new_values: Optional[Dict[str, Any]] = None,
        as_node: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Reverts the state to a specific historical checkpoint.
        Optionally updates values at that checkpoint (forking the state).
        """
        config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
                "checkpoint_ns": ""
            }
        }

        with logfire.span("⏪ Rollback State Checkpoint", thread_id=thread_id, checkpoint_id=checkpoint_id):
            # Verify target checkpoint exists
            target_snap = self.get_state(thread_id, checkpoint_id=checkpoint_id)
            if not target_snap:
                raise ValueError(f"Checkpoint '{checkpoint_id}' not found for thread '{thread_id}'")

            update_dict = new_values or {}
            update_kwargs: Dict[str, Any] = {}
            if as_node:
                update_kwargs["as_node"] = as_node

            updated_config = self._agent.update_state(config, update_dict, **update_kwargs)
            new_checkpoint_id = updated_config.get("configurable", {}).get("checkpoint_id")

            logfire.info(f"[CheckpointManager] Rolled back thread '{thread_id}' to '{checkpoint_id}'. New checkpoint: '{new_checkpoint_id}'")

            return {
                "thread_id": thread_id,
                "source_checkpoint_id": checkpoint_id,
                "new_checkpoint_id": new_checkpoint_id,
                "status": "State reverted successfully.",
                "current_state": self.get_state(thread_id)
            }

    def resume_execution(
        self,
        thread_id: str,
        checkpoint_id: Optional[str] = None,
        input_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Resumes graph execution from the specified checkpoint (or latest).
        If input_message is provided, appends it as a new user message before running.
        """
        config: Dict[str, Any] = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        if checkpoint_id:
            config["configurable"]["checkpoint_id"] = checkpoint_id

        input_payload = None
        if input_message:
            input_payload = {
                "messages": [{"role": "user", "content": input_message}],
                "current_query": input_message
            }

        with logfire.span("▶️ Resume Execution", thread_id=thread_id, checkpoint_id=checkpoint_id):
            result = self._agent.invoke(input_payload, config=config)
            current_snap = self.get_state(thread_id)

            return {
                "thread_id": thread_id,
                "status": "Resumed execution complete.",
                "final_answer": result.get("final_answer", ""),
                "confidence": result.get("confidence", "high"),
                "citations": result.get("citations", []),
                "plan": result.get("plan", []),
                "checkpoint": current_snap
            }


# Singleton Instance
checkpoint_manager = CheckpointManager()
