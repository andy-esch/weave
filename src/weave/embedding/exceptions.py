"""Domain-specific exceptions for the embedding service."""


class EmbeddingError(Exception):
    """Base exception for embedding service errors."""

    pass


class EmbeddingAuthenticationError(EmbeddingError):
    """Raised when embedding service authentication fails."""

    pass


class EmbeddingRateLimitError(EmbeddingError):
    """Raised when embedding service rate limit is exceeded."""

    pass


class EmbeddingConnectionError(EmbeddingError):
    """Raised when embedding service connection fails."""

    pass
