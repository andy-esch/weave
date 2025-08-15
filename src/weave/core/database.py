"""Database infrastructure for the weave RAG system."""

import os
from functools import lru_cache
from sqlalchemy import create_engine, Engine
from weave.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache()
def get_database_engine() -> Engine:
    """Get or create the database engine singleton."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable must be set")

    engine = create_engine(database_url)
    logger.info("Database engine created for URL: %s", database_url.split("@")[-1])
    return engine
