"""
Integration tests for PostgreSQL Long-Term Memory (LTM).
Verifies database connection, table schemas, transactional repository operations,
and live integration with the LongTermMemory engine and agent tools.
"""

import pytest
from app.config import settings
from app.db.session import engine, SessionLocal, init_db
from app.repositories.ltm_repository import ltm_repository
from app.memory import LongTermMemory
from app.agents.tools import lookup_equipment_history


def test_postgres_connection_and_tables():
    """Verify engine connects to PostgreSQL and creates the required LTM tables."""
    assert engine is not None
    init_db()

    from sqlalchemy import inspect
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    assert "ltm_episodic_memories" in tables
    assert "ltm_user_profiles" in tables
    assert "ltm_equipment_history" in tables


def test_repository_save_and_retrieve_episode():
    """Verify saving an episode in PostgreSQL and auto-indexing equipment tags."""
    test_id = "test-ep-pg-001"
    ok = ltm_repository.save_episode(
        record_id=test_id,
        title="CDU-101 Desalter Level Control Valve Sticking",
        content="LV-102 stuck at 45% position during crude switchover. Switched to manual override.",
        category="incident",
        user_id="operator_test",
        tags=["CDU-101", "LV-102", "DESALTER"]
    )
    assert ok is True

    # Fetch equipment history
    cdu_hist = ltm_repository.get_equipment_history("CDU-101")
    assert len(cdu_hist) >= 1
    found = any(h["record_id"] == test_id for h in cdu_hist)
    assert found is True

    # Clean up test episode
    ltm_repository.delete_episode(test_id)


def test_repository_user_profile():
    """Verify operator profile CRUD in PostgreSQL."""
    user_id = "test_engineer_pg"
    ok = ltm_repository.save_user_profile(
        user_id=user_id,
        username="tariq_engineer",
        role="Lead Automation Engineer",
        assigned_units=["CDU-100", "VDU-200"],
        preferred_units={"pressure": "barg", "temperature": "deg C"}
    )
    assert ok is True

    profile = ltm_repository.get_user_profile(user_id)
    assert profile is not None
    assert profile["username"] == "tariq_engineer"
    assert profile["role"] == "Lead Automation Engineer"
    assert profile["preferred_units"]["pressure"] == "barg"


def test_long_term_memory_postgres_integration():
    """Verify LongTermMemory loads seeded records and interacts with PostgreSQL."""
    ltm = LongTermMemory(sync_to_db=True)
    
    # Must have records seeded or loaded
    assert len(ltm._records) >= 1

    # Verify equipment history retrieval fetches from PostgreSQL
    cdu_records = ltm.get_equipment_history("CDU-101")
    assert len(cdu_records) >= 1

    # Verify tool lookup works
    tool_output = lookup_equipment_history.invoke({"equipment_tag": "CDU-101"})
    assert "CDU-101" in tool_output
    assert "HISTORICAL INCIDENT & MAINTENANCE LOGS FOR CDU-101" in tool_output
