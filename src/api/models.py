"""Pydantic models for API requests and responses."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for codebase queries."""

    question: str = Field(
        ..., description="The question to ask about the codebase", min_length=1
    )
    limit: int = Field(
        5, description="Maximum number of code chunks to retrieve", ge=1, le=20
    )


class CodeChunk(BaseModel):
    """Model representing a code chunk in search results."""

    content: str
    file_path: str
    chunk_type: str
    start_line: int | None = None
    end_line: int | None = None
    function_name: str | None = None
    class_name: str | None = None
    distance: float


class QueryResponse(BaseModel):
    """Response model for codebase queries."""

    answer: str = Field(
        ..., description="Claude's answer based on the retrieved code context"
    )
    sources: list[str] = Field(
        ..., description="List of file paths that were used as context"
    )
    chunks: list[CodeChunk] = Field(
        ..., description="The retrieved code chunks with metadata"
    )
    processing_time_ms: float = Field(
        ..., description="Time taken to process the query in milliseconds"
    )


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str = Field(..., description="Service health status")
    database_connected: bool = Field(
        ..., description="Whether database connection is healthy"
    )
    services_initialized: bool = Field(
        ..., description="Whether all services are properly initialized"
    )


class StatsResponse(BaseModel):
    """Database statistics response model."""

    total_chunks: int
    unique_files: int
    function_chunks: int
    class_chunks: int
    file_chunks: int
