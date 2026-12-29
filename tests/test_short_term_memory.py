import pytest
from app.memory import (
    ShortTermMemory,
    ShortTermMemoryManager,
    MemoryTurn,
    get_short_term_memory,
    short_term_memory_manager
)


def test_short_term_memory_add_turns_and_entity_extraction():
    """Verify turns are added and industrial equipment entities/setpoints are auto-extracted."""
    stm = ShortTermMemory(session_id="test_session_1", max_turns=5, max_tokens=1000)

    # Turn 1: User mentions CDU-101 and pressure
    turn1 = stm.add_turn("user", "What is the operating pressure for CDU-101? Is it 150 psig?")
    assert turn1.role == "user"
    assert "CDU-101" in turn1.equipment_tags
    assert stm.turn_count == 1

    # Verify entity was remembered
    cdu_entity = stm.recall_entity("CDU-101")
    assert cdu_entity is not None
    assert cdu_entity["last_role"] == "user"

    param_entity = stm.recall_entity("150_psig")
    assert param_entity is not None
    assert param_entity["value"] == 150.0
    assert param_entity["unit"] == "psig"

    # Turn 2: Assistant responds
    turn2 = stm.add_turn("assistant", "The operating pressure for CDU-101 is nominal at 150 psig.")
    assert turn2.role == "assistant"
    assert stm.turn_count == 2


def test_short_term_memory_sliding_window_and_running_summary():
    """Verify that exceeding max_turns folds older turns into running_summary."""
    stm = ShortTermMemory(session_id="test_sliding", max_turns=3, max_tokens=2000)

    stm.add_turn("user", "Step 1: Check feed valve FV-202.")
    stm.add_turn("assistant", "FV-202 is open.")
    stm.add_turn("user", "Step 2: Check pump P-101.")
    assert stm.turn_count == 3
    assert stm.running_summary == ""

    # 4th turn causes pruning of turn 1
    stm.add_turn("assistant", "P-101 is running at 1800 rpm.")
    assert stm.turn_count == 3  # bounded to max_turns
    assert "FV-202" in stm.running_summary

    # Check messages export
    msgs = stm.get_messages(include_summary=True)
    # First message should be system context summary
    assert msgs[0]["role"] == "system"
    assert "Previous Conversation Context Summary" in msgs[0]["content"]
    assert len(msgs) == 4  # 1 system summary + 3 recent turns


def test_short_term_memory_context_window_formatting():
    """Verify get_context_window generates well-structured prompt context."""
    stm = ShortTermMemory(session_id="test_context", max_turns=4)
    stm.add_turn("user", "Inspect transmitter PT-101 at 350 deg C.")
    stm.add_turn("assistant", "Transmitter PT-101 inspected and operating normally.")

    ctx = stm.get_context_window(token_budget=1000, include_entities=True)
    assert "WORKING ENTITY STATE" in ctx
    assert "PT-101" in ctx
    assert "RECENT DIALOGUE" in ctx
    assert "User: Inspect transmitter PT-101" in ctx
    assert "Assistant: Transmitter PT-101" in ctx


def test_short_term_memory_entity_crud():
    """Verify explicit entity remember, recall, filter, and forget."""
    stm = ShortTermMemory(session_id="test_crud")
    stm.remember_entity("OPERATOR_ROLE", "Lead Chemical Engineer", category="user_meta")
    stm.remember_entity("PERMIT_ID", "PTW-9902", category="safety")

    assert stm.recall_entity("OPERATOR_ROLE") == "Lead Chemical Engineer"
    assert stm.recall_entity("NON_EXISTENT") is None

    safety_entities = stm.get_active_entities(category="safety")
    assert "PERMIT_ID" in safety_entities
    assert "OPERATOR_ROLE" not in safety_entities

    assert stm.forget_entity("PERMIT_ID") is True
    assert stm.recall_entity("PERMIT_ID") is None


def test_short_term_memory_serialization():
    """Verify state serialization to dict and reconstruction from dict."""
    stm = ShortTermMemory(session_id="test_serde", max_turns=5)
    stm.add_turn("user", "Check emergency shutdown ESD-101.")
    stm.add_turn("assistant", "ESD-101 is armed and ready.")
    stm.remember_entity("UNIT_STATE", "RUNNING")

    data = stm.to_dict()
    assert data["session_id"] == "test_serde"
    assert len(data["turns"]) == 2
    assert "ESD-101" in data["entities"]

    # Reconstruct
    stm2 = ShortTermMemory.from_dict(data)
    assert stm2.session_id == "test_serde"
    assert stm2.turn_count == 2
    assert stm2.recall_entity("UNIT_STATE") == "RUNNING"
    msgs = stm2.get_messages(include_summary=False)
    assert len(msgs) == 2
    assert msgs[0]["content"] == "Check emergency shutdown ESD-101."


def test_short_term_memory_manager_lifecycle():
    """Verify manager handles multiple sessions and cache operations."""
    mgr = ShortTermMemoryManager(ttl_seconds=300)
    stm_a = mgr.get_memory("session_alpha")
    stm_b = mgr.get_memory("session_beta")

    assert stm_a.session_id == "session_alpha"
    assert stm_b.session_id == "session_beta"
    assert "session_alpha" in mgr.list_active_sessions()
    assert "session_beta" in mgr.list_active_sessions()

    stm_a.add_turn("user", "Hello from alpha")
    mgr.save_memory("session_alpha")

    mgr.clear_memory("session_alpha")
    assert "session_alpha" not in mgr.list_active_sessions()

    # Re-fetching restores or initializes
    stm_a_restored = mgr.get_memory("session_alpha")
    assert stm_a_restored.session_id == "session_alpha"
