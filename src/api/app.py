"""FastAPI application for the codebase RAG system."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import router
from .dependencies import get_vector_service
from weave.core.logging import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting up codebase RAG API...")

    # Initialize services to check they work
    try:
        vector_service = get_vector_service()
        logger.info("Services initialized successfully")

        # Test database connection
        stats = vector_service.get_stats()
        logger.info(
            "Database connection verified. Total chunks: %d", stats["total_chunks"]
        )

    except Exception as e:
        logger.error("Failed to initialize services: %s", str(e))
        raise  # Prevent startup if services can't initialize

    yield

    # Shutdown
    logger.info("Shutting down codebase RAG API...")


# Create FastAPI app
app = FastAPI(
    title="Codebase RAG API",
    description=(
        "A RAG system for querying codebases using Claude and OpenAI embeddings"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware
allowed_origins = os.getenv(
    "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api/v1")

# Root endpoint


@app.get("/")
async def root():
    """Root endpoint with basic API information."""
    return {
        "name": "Codebase RAG API",
        "version": "0.1.0",
        "description": "Query your codebase using natural language",
        "docs_url": "/docs",
        "health_url": "/api/v1/health",
        "query_url": "/api/v1/query",
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")

    logger.info("Starting server on %s:%d", host, port)
    uvicorn.run(
        "api.app:app",
        host=host,
        port=port,
        reload=os.getenv("ENVIRONMENT") == "development",
    )
