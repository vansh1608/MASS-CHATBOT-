"""
PostgreSQL Database Session & Connection Management for MASS Enterprise Platform.
Configured dynamically using credentials from .env via app.config.settings.
"""

from typing import Generator
import logfire
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from app.config import settings

# Base class for all declarative SQLAlchemy models
Base = declarative_base()

# Construct SQLAlchemy database URL
_db_url = settings.DATABASE_URL

# Create engine with connection pooling and pre-ping liveness checks
try:
    engine = create_engine(
        _db_url,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,
        pool_recycle=1800,
        echo=False
    )
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logfire.info(f"PostgreSQL Engine initialized for database '{settings.POSTGRES_DB}' on {settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}")
except Exception as e:
    logfire.error(f"Failed to initialize PostgreSQL engine: {e}")
    engine = None
    SessionLocal = None


def get_db() -> Generator[Session, None, None]:
    """Dependency / generator providing a transactional SQLAlchemy database session."""
    if SessionLocal is None:
        raise RuntimeError("PostgreSQL SessionLocal is not initialized. Check database credentials in .env.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db_health() -> bool:
    """Validate active PostgreSQL database connectivity."""
    if engine is None:
        return False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logfire.warning(f"PostgreSQL health check failed: {e}")
        return False


def init_db() -> None:
    """Create all registered database tables in PostgreSQL if they do not exist."""
    if engine is not None:
        try:
            # Import models to ensure they are registered with Base.metadata
            import app.db.models.ltm  # noqa: F401
            Base.metadata.create_all(bind=engine)
            logfire.info("PostgreSQL database tables verified/created successfully in massdb.")
        except Exception as e:
            logfire.error(f"Error creating PostgreSQL database tables: {e}")
            raise e
