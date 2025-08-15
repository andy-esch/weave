"""Domain-specific exceptions for the query service."""


class QueryError(Exception):
    """Base exception for query service errors."""

    pass


class QueryNoResultsError(QueryError):
    """Raised when no relevant results are found for a query."""

    pass


class QueryGenerationError(QueryError):
    """Raised when answer generation fails."""

    pass
