"""Vector domain for vector storage and similarity search."""

from weave.vector.service import VectorService
from weave.vector.exceptions import (
    VectorError,
    VectorConnectionError,
    VectorDataError,
    VectorIntegrityError,
)

__all__ = [
    "VectorService",
    "VectorError",
    "VectorConnectionError",
    "VectorDataError",
    "VectorIntegrityError",
]
