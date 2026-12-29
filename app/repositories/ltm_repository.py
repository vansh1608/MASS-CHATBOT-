"""
PostgreSQL Repository for Long-Term Memory (LTM).
Provides thread-safe transactional persistence for episodic memories, operator profiles, and equipment history.
"""

from typing import List, Dict, Any, Optional
import time
import logfire
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.db.session import SessionLocal, init_db
from app.db.models.ltm import EpisodicMemoryModel, UserProfileModel, EquipmentHistoryModel


class LTMRepository:
    """
    PostgreSQL Persistence Layer for Long-Term Memory.
    Interacts with massdb tables:
      - ltm_episodic_memories
      - ltm_user_profiles
      - ltm_equipment_history
    """

    def __init__(self):
        # Ensure database tables exist
        try:
            init_db()
        except Exception as e:
            logfire.warning(f"[LTMRepository] Table initialization warning: {e}")

    def save_episode(
        self,
        record_id: str,
        title: str,
        content: str,
        category: str = "operational_learning",
        user_id: str = "system",
        tags: Optional[List[str]] = None,
        created_at: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        vector: Optional[List[float]] = None
    ) -> bool:
        """Insert or update an episodic memory in PostgreSQL."""
        if SessionLocal is None:
            return False

        db: Session = SessionLocal()
        try:
            now = time.time()
            tags_list = tags or []
            meta = metadata or {}

            existing = db.query(EpisodicMemoryModel).filter(EpisodicMemoryModel.record_id == record_id).first()
            if existing:
                existing.title = title
                existing.content = content
                existing.category = category
                existing.tags = tags_list
                existing.last_accessed = now
                existing.extra_metadata = meta
                if vector:
                    existing.vector = vector
            else:
                new_record = EpisodicMemoryModel(
                    record_id=record_id,
                    user_id=user_id,
                    title=title,
                    content=content,
                    category=category,
                    tags=tags_list,
                    created_at=created_at or now,
                    last_accessed=now,
                    access_count=0,
                    extra_metadata=meta,
                    vector=vector
                )
                db.add(new_record)

            # Extract any equipment tags mentioned in tags or content and index into ltm_equipment_history
            for tag in tags_list:
                if any(tag.upper().startswith(p) for p in ["CDU", "VDU", "P-", "ESD-", "PT-", "TT-", "FT-", "TIC-", "PIC-"]):
                    tag_clean = tag.upper().strip()
                    # Check if already present
                    eq_exists = db.query(EquipmentHistoryModel).filter(
                        EquipmentHistoryModel.record_id == record_id,
                        EquipmentHistoryModel.equipment_tag == tag_clean
                    ).first()
                    if not eq_exists:
                        db.add(EquipmentHistoryModel(
                            equipment_tag=tag_clean,
                            record_id=record_id,
                            title=title,
                            category=category,
                            content=content,
                            created_at=created_at or now
                        ))

            db.commit()
            return True
        except Exception as e:
            db.rollback()
            logfire.error(f"[LTMRepository] Failed to save episode '{record_id}' in PostgreSQL: {e}")
            return False
        finally:
            db.close()

    def get_all_episodes(self) -> List[Dict[str, Any]]:
        """Retrieve all episodic records from PostgreSQL."""
        if SessionLocal is None:
            return []

        db: Session = SessionLocal()
        try:
            rows = db.query(EpisodicMemoryModel).all()
            results = []
            for r in rows:
                results.append({
                    "record_id": r.record_id,
                    "user_id": r.user_id,
                    "title": r.title,
                    "content": r.content,
                    "category": r.category,
                    "tags": r.tags or [],
                    "created_at": r.created_at,
                    "last_accessed": r.last_accessed,
                    "access_count": r.access_count,
                    "metadata": r.extra_metadata or {},
                    "vector": r.vector
                })
            return results
        except Exception as e:
            logfire.error(f"[LTMRepository] Failed to fetch episodes: {e}")
            return []
        finally:
            db.close()

    def get_equipment_history(self, equipment_tag: str) -> List[Dict[str, Any]]:
        """Retrieve equipment maintenance and operational logs by tag."""
        if SessionLocal is None:
            return []

        db: Session = SessionLocal()
        try:
            clean_tag = equipment_tag.strip().upper()
            rows = db.query(EquipmentHistoryModel).filter(
                EquipmentHistoryModel.equipment_tag == clean_tag
            ).order_by(EquipmentHistoryModel.created_at.desc()).limit(15).all()

            results = []
            for r in rows:
                results.append({
                    "record_id": r.record_id,
                    "equipment_tag": r.equipment_tag,
                    "title": r.title,
                    "category": r.category,
                    "content": r.content,
                    "created_at": r.created_at
                })
            return results
        except Exception as e:
            logfire.error(f"[LTMRepository] Failed to fetch equipment history for '{equipment_tag}': {e}")
            return []
        finally:
            db.close()

    def delete_episode(self, record_id: str) -> bool:
        """Delete an episodic memory and associated equipment history."""
        if SessionLocal is None:
            return False

        db: Session = SessionLocal()
        try:
            row = db.query(EpisodicMemoryModel).filter(EpisodicMemoryModel.record_id == record_id).first()
            if row:
                db.delete(row)
                db.commit()
                return True
            return False
        except Exception as e:
            db.rollback()
            logfire.error(f"[LTMRepository] Failed to delete episode '{record_id}': {e}")
            return False
        finally:
            db.close()

    def save_user_profile(
        self,
        user_id: str,
        username: str = "operator",
        role: str = "Process Engineer",
        assigned_units: Optional[List[str]] = None,
        preferred_units: Optional[Dict[str, str]] = None,
        notes: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Insert or update an operator profile in PostgreSQL."""
        if SessionLocal is None:
            return False

        db: Session = SessionLocal()
        try:
            now = time.time()
            existing = db.query(UserProfileModel).filter(UserProfileModel.user_id == user_id).first()
            if existing:
                existing.username = username
                existing.role = role
                if assigned_units is not None:
                    existing.assigned_units = assigned_units
                if preferred_units is not None:
                    existing.preferred_units = preferred_units
                if notes is not None:
                    existing.notes = notes
                existing.updated_at = now
            else:
                new_profile = UserProfileModel(
                    user_id=user_id,
                    username=username,
                    role=role,
                    assigned_units=assigned_units or ["CDU-100"],
                    preferred_units=preferred_units or {"pressure": "psig", "temperature": "deg C", "flow": "gpm"},
                    notes=notes or {},
                    updated_at=now
                )
                db.add(new_profile)

            db.commit()
            return True
        except Exception as e:
            db.rollback()
            logfire.error(f"[LTMRepository] Failed to save profile '{user_id}': {e}")
            return False
        finally:
            db.close()

    def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve an operator profile by user_id."""
        if SessionLocal is None:
            return None

        db: Session = SessionLocal()
        try:
            row = db.query(UserProfileModel).filter(UserProfileModel.user_id == user_id).first()
            if not row:
                return None
            return {
                "user_id": row.user_id,
                "username": row.username,
                "role": row.role,
                "assigned_units": row.assigned_units or ["CDU-100"],
                "preferred_units": row.preferred_units or {"pressure": "psig", "temperature": "deg C", "flow": "gpm"},
                "notes": row.notes or {},
                "updated_at": row.updated_at
            }
        except Exception as e:
            logfire.error(f"[LTMRepository] Failed to get profile for '{user_id}': {e}")
            return None
        finally:
            db.close()

    def get_all_profiles(self) -> List[Dict[str, Any]]:
        """Retrieve all operator profiles."""
        if SessionLocal is None:
            return []

        db: Session = SessionLocal()
        try:
            rows = db.query(UserProfileModel).all()
            return [
                {
                    "user_id": r.user_id,
                    "username": r.username,
                    "role": r.role,
                    "assigned_units": r.assigned_units or [],
                    "preferred_units": r.preferred_units or {},
                    "notes": r.notes or {},
                    "updated_at": r.updated_at
                }
                for r in rows
            ]
        except Exception as e:
            logfire.error(f"[LTMRepository] Failed to list profiles: {e}")
            return []
        finally:
            db.close()


# Global Repository Singleton
ltm_repository = LTMRepository()
