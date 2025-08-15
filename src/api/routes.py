"""API routes for the codebase RAG system."""

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.exc import SQLAlchemyError

from .models import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    StatsResponse,
    CodeChunk,
)
from .dependencies import get_query_service, get_vector_service
from weave.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query_codebase(
    request: QueryRequest, query_service=Depends(get_query_service)
) -> QueryResponse:
    """
    Query the codebase using natural language.

    Takes a question about the codebase and returns an AI-generated answer
    based on relevant code chunks found through vector similarity search.
    """
    try:
        result = query_service.query_codebase(request.question, request.limit)

        # Convert chunks to CodeChunk objects
        chunks = [CodeChunk(**chunk) for chunk in result["chunks"]]

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            chunks=chunks,
            processing_time_ms=result["processing_time_ms"],
        )

    except ValueError as e:
        # Handle business logic errors (e.g., no results found)
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("Error processing query: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/health", response_model=HealthResponse)
async def health_check(vector_service=Depends(get_vector_service)) -> HealthResponse:
    """
    Check the health of the API and its dependencies.

    Returns the status of the database connection and service initialization.
    """
    try:
        # Test database connection by getting stats
        _ = vector_service.get_stats()
        database_connected = True

        return HealthResponse(
            status="healthy",
            database_connected=database_connected,
            services_initialized=True,
        )

    except SQLAlchemyError as e:
        logger.error("Database health check failed: %s", str(e))
        return HealthResponse(
            status="unhealthy", database_connected=False, services_initialized=True
        )
    except Exception as e:
        logger.error("Health check failed: %s", str(e))
        return HealthResponse(
            status="unhealthy", database_connected=False, services_initialized=False
        )


@router.get("/stats", response_model=StatsResponse)
async def get_stats(vector_service=Depends(get_vector_service)) -> StatsResponse:
    """
    Get statistics about the ingested codebase.

    Returns information about the number of chunks, files, and chunk types.
    """
    try:
        stats = vector_service.get_stats()

        return StatsResponse(
            total_chunks=stats["total_chunks"],
            unique_files=stats["unique_files"],
            function_chunks=stats["function_chunks"],
            class_chunks=stats["class_chunks"],
            file_chunks=stats["file_chunks"],
        )

    except Exception as e:
        logger.error("Error getting stats: %s", str(e))
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve statistics: {str(e)}"
        )
