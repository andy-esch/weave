"""Embedding domain for text-to-vector conversion."""

from weave.embedding.service import EmbeddingService
from weave.embedding.exceptions import (
    EmbeddingError,
    EmbeddingAuthenticationError,
    EmbeddingRateLimitError,
    EmbeddingConnectionError,
)

__all__ = [
    "EmbeddingService",
    "EmbeddingError",
    "EmbeddingAuthenticationError",
    "EmbeddingRateLimitError",
    "EmbeddingConnectionError",
]
