import os
import pytest
from app.memory import (
    LongTermMemory,
    EpisodicMemoryRecord,
    UserProfile,
    get_long_term_memory
)


@pytest.fixture
def temp_ltm(tmp_path):
    """Create an isolated LongTermMemory instance backed by a temporary JSON file."""
    snapshot_path = str(tmp_path / "test_ltm.json")
    ltm = LongTermMemory(persistence_path=snapshot_path, sync_to_db=False)
    # Ensure local mode for tests
    ltm._qdrant_available = False
    return ltm


def test_add_and_search_episodes(temp_ltm):
    """Verify adding episodic memories and retrieving them semantically / by keyword."""
    ep1 = temp_ltm.add_episode(
        title="CDU-101 Crude Overhead Condenser Fouling",
        content="Overhead condenser E-102 showed elevated differential pressure of 18 psig. Backwashed cooling water side.",
        user_id="operator_john",
        category="incident",
        tags=["CDU-101", "E-102", "CONDENSER", "PRESSURE"]
    )
    assert ep1.record_id is not None
    assert "CDU-101" in ep1.tags

    ep2 = temp_ltm.add_episode(
        title="Pump P-101 Mechanical Seal Replacement",
        content="Vibration levels exceeded 4.5 mm/s on pump P-101 inboard bearing. Replaced mechanical seal assembly.",
        user_id="maintenance_team",
        category="maintenance",
        tags=["P-101", "PUMP", "SEAL"]
    )
    assert ep2.record_id is not None

    # Search for condenser issue
    results = temp_ltm.search_episodes("condenser differential pressure high", top_k=2)
    assert len(results) >= 1
    top_hit = results[0]
    assert "Condenser" in top_hit["title"]
    assert "CDU-101" in top_hit["tags"]


def test_get_equipment_history(temp_ltm):
    """Verify retrieval of historical records tagged with a specific equipment identifier."""
    temp_ltm.add_episode(
        title="CDU-101 Startup Sequence Checklist",
        content="Pre-start purge completed. Desalter level stabilized at 65%.",
        tags=["CDU-101", "STARTUP"]
    )
    temp_ltm.add_episode(
        title="CDU-101 Reflux Ratio Optimization",
        content="Increased internal reflux ratio to 1.8 to improve naphtha cut separation.",
        tags=["CDU-101", "OPTIMIZATION"]
    )
    temp_ltm.add_episode(
        title="Furnace F-101 Burner Inspection",
        content="Burner tips cleaned during turn-around.",
        tags=["F-101", "FURNACE"]
    )

    history = temp_ltm.get_equipment_history("CDU-101")
    assert len(history) == 2
    for item in history:
        assert "CDU-101" in item["title"]

    f101_history = temp_ltm.get_equipment_history("F-101")
    assert len(f101_history) == 1
    assert "Furnace" in f101_history[0]["title"]


def test_user_profile_and_preferences(temp_ltm):
    """Verify operator profile creation, unit assignment, and preference persistence."""
    profile = temp_ltm.get_or_create_user_profile(
        user_id="eng_ahmed",
        username="ahmed_hassan",
        role="Senior Lead Chemical Engineer"
    )
    assert profile.user_id == "eng_ahmed"
    assert profile.role == "Senior Lead Chemical Engineer"
    assert profile.preferred_units["pressure"] == "psig"

    # Update preferences to metric (barg, deg C)
    updated = temp_ltm.update_user_preferences(
        user_id="eng_ahmed",
        preferred_units={"pressure": "barg", "temperature": "°C"},
        assigned_units=["Unit-100 Crude", "Unit-200 Hydrotreater"]
    )
    assert updated.preferred_units["pressure"] == "barg"
    assert len(updated.assigned_units) == 2

    # Fetch again to verify in-memory update
    re_fetched = temp_ltm.get_or_create_user_profile("eng_ahmed")
    assert re_fetched.preferred_units["pressure"] == "barg"


def test_format_ltm_context(temp_ltm):
    """Verify prompt context injection formatting for agent nodes."""
    temp_ltm.get_or_create_user_profile(
        user_id="tech_01",
        username="sarah_control",
        role="Control Room Operator"
    )
    temp_ltm.update_user_preferences(
        user_id="tech_01",
        assigned_units=["CDU-101"],
        preferred_units={"pressure": "barg"}
    )
    temp_ltm.add_episode(
        title="CDU-101 High Pressure Relief Valve Tripping",
        content="PSV-101 popped at 15.2 barg due to reflux pump trip.",
        tags=["CDU-101", "PSV-101"]
    )

    context = temp_ltm.format_ltm_context(
        query="What happened with PSV-101 on CDU-101?",
        user_id="tech_01",
        top_k=2
    )
    assert "OPERATOR CONTEXT:" in context
    assert "Control Room Operator" in context
    assert "preferred engineering units: pressure: barg" in context.lower()
    assert "RELEVANT LONG-TERM EXPERIENCES" in context
    assert "PSV-101 popped" in context


def test_snapshot_persistence_and_reload(tmp_path):
    """Verify state persists to JSON and successfully reloads on next instantiation."""
    snap_path = str(tmp_path / "persistent_ltm.json")

    # Instance 1: write
    ltm1 = LongTermMemory(persistence_path=snap_path, sync_to_db=False)
    ltm1._qdrant_available = False
    ltm1.add_episode(
        title="Desalter Emulsion Layer",
        content="Heavy rag layer formed due to demulsifier dosing pump failure.",
        tags=["DESALTER", "CDU-101"]
    )
    ltm1.get_or_create_user_profile(user_id="usr_02", role="Field Operator")

    assert os.path.exists(snap_path)

    # Instance 2: reload from disk
    ltm2 = LongTermMemory(persistence_path=snap_path, sync_to_db=False)
    ltm2._qdrant_available = False
    assert len(ltm2._records) == 1
    assert len(ltm2._profiles) == 1

    records = list(ltm2._records.values())
    assert records[0].title == "Desalter Emulsion Layer"
    assert ltm2.get_or_create_user_profile("usr_02").role == "Field Operator"


def test_delete_episode(temp_ltm):
    """Verify episode deletion from memory."""
    ep = temp_ltm.add_episode(title="Temporary Observation", content="Minor flange leak resolved.")
    assert ep.record_id in temp_ltm._records

    deleted = temp_ltm.delete_episode(ep.record_id)
    assert deleted is True
    assert ep.record_id not in temp_ltm._records

    # Deleting non-existent returns False
    assert temp_ltm.delete_episode("unknown_id") is False
