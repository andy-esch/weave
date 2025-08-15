"""FastAPI dependencies for dependency injection."""

from functools import lru_cache

from weave.embedding import EmbeddingService
from weave.vector import VectorService
from weave.query import QueryService
from weave.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache()
def get_embedding_service() -> EmbeddingService:
    """Get or create the embedding service singleton."""
    return EmbeddingService()


@lru_cache()
def get_vector_service() -> VectorService:
    """Get or create the vector service singleton."""
    return VectorService()


@lru_cache()
def get_query_service() -> QueryService:
    """Get or create the query service singleton."""
    return QueryService(
        embedding_service=get_embedding_service(),
        vector_service=get_vector_service(),
    )
