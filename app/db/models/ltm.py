"""
SQLAlchemy PostgreSQL Models for Long-Term Memory (LTM).
Stores episodic operational memories, equipment maintenance history, and operator profiles.
"""

import time
from sqlalchemy import Column, String, Text, Float, Integer, ForeignKey, JSON
from sqlalchemy.orm import relationship

from app.db.session import Base


class EpisodicMemoryModel(Base):
    """
    PostgreSQL Table: ltm_episodic_memories
    Captures operational learnings, incident notes, and troubleshooting resolutions.
    """
    __tablename__ = "ltm_episodic_memories"

    record_id = Column(String(64), primary_key=True, index=True)
    user_id = Column(String(64), nullable=False, default="system", index=True)
    title = Column(String(255), nullable=False)
    content = Column(Text, nullable=False)
    category = Column(String(64), nullable=False, default="operational_learning", index=True)
    tags = Column(JSON, nullable=False, default=list)
    created_at = Column(Float, nullable=False, default=time.time)
    last_accessed = Column(Float, nullable=False, default=time.time)
    access_count = Column(Integer, nullable=False, default=0)
    extra_metadata = Column("metadata", JSON, nullable=False, default=dict)
    vector = Column(JSON, nullable=True)

    # Relationships
    equipment_records = relationship(
        "EquipmentHistoryModel",
        back_populates="episodic_record",
        cascade="all, delete-orphan",
        passive_deletes=True
    )


class UserProfileModel(Base):
    """
    PostgreSQL Table: ltm_user_profiles
    Captures operator roles, assigned unit areas, and preferred engineering units.
    """
    __tablename__ = "ltm_user_profiles"

    user_id = Column(String(64), primary_key=True, index=True)
    username = Column(String(128), nullable=False, default="operator")
    role = Column(String(128), nullable=False, default="Process Engineer")
    assigned_units = Column(JSON, nullable=False, default=lambda: ["CDU-100"])
    preferred_units = Column(JSON, nullable=False, default=lambda: {
        "pressure": "psig",
        "temperature": "deg C",
        "flow": "gpm"
    })
    notes = Column(JSON, nullable=False, default=dict)
    updated_at = Column(Float, nullable=False, default=time.time)


class EquipmentHistoryModel(Base):
    """
    PostgreSQL Table: ltm_equipment_history
    Stores equipment-specific operational logs, tag maintenance, and trip histories.
    """
    __tablename__ = "ltm_equipment_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    equipment_tag = Column(String(64), nullable=False, index=True)
    record_id = Column(
        String(64),
        ForeignKey("ltm_episodic_memories.record_id", ondelete="CASCADE"),
        nullable=True,
        index=True
    )
    title = Column(String(255), nullable=False)
    category = Column(String(64), nullable=False, index=True)
    content = Column(Text, nullable=False)
    created_at = Column(Float, nullable=False, default=time.time, index=True)

    # Relationships
    episodic_record = relationship("EpisodicMemoryModel", back_populates="equipment_records")
