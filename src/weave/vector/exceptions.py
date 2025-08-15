"""Domain-specific exceptions for the vector service."""


class VectorError(Exception):
    """Base exception for vector service errors."""

    pass


class VectorConnectionError(VectorError):
    """Raised when vector database connection fails."""

    pass


class VectorDataError(VectorError):
    """Raised when vector data is invalid or corrupted."""

    pass


class VectorIntegrityError(VectorError):
    """Raised when vector database integrity constraints are violated."""

    pass
