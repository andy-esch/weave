"""CLI for ingesting codebases into the RAG system."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Set up logging early
from weave.core.logging import setup_logging, get_logger

setup_logging(format_type="standard")
logger = get_logger(__name__)

# Load environment variables from .env file
# Look for .env in the project root (three levels up from this file)
env_path = Path(__file__).parent.parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
    logger.info("Loaded environment variables from %s", env_path)
else:
    logger.warning(
        "No .env file found at %s, using system environment variables", env_path
    )


def main():
    """Main CLI entry point for codebase ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest a codebase into the RAG system"
    )
    parser.add_argument("repo_path", help="Path to the repository to ingest")
    parser.add_argument(
        "--chunk-size", type=int, default=1000, help="Chunk size for code splitting"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=200, help="Overlap between chunks"
    )

    args = parser.parse_args()

    # Check required environment variables
    required_env_vars = ["DATABASE_URL", "OPENAI_API_KEY", "OPENAI_PROJECT_ID"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]

    if missing_vars:
        logger.error(
            "Missing required environment variables: %s", ", ".join(missing_vars)
        )
        logger.error("Please set these in your .env file or environment.")
        sys.exit(1)

    # Validate repository path
    repo_path = Path(args.repo_path)
    if not repo_path.exists():
        logger.error("Repository path does not exist: %s", repo_path)
        sys.exit(1)

    if not repo_path.is_dir():
        logger.error("Repository path is not a directory: %s", repo_path)
        sys.exit(1)

    logger.info("Starting ingestion of repository: %s", repo_path)

    # Import and initialize ingestion service
    from weave.ingestion.service import IngestionConfig, IngestionService

    # Create configuration
    config = IngestionConfig(
        chunk_size_limit=args.chunk_size,
        # Note: chunk_overlap not directly used by current implementation
        # but could be added to IngestionConfig if needed
    )

    service = IngestionService(config)

    try:
        # Run the ingestion
        result = service.ingest_repository(repo_path)

        logger.info("Ingestion completed successfully!")
        logger.info("Files processed: %d", result["processed_files"])
        logger.info("Total chunks: %d", result["total_chunks"])
        logger.info("Skipped files: %d", result["skipped_files"])
        logger.info("Duration: %.2f seconds", result["duration_seconds"])

        if "database_stats" in result:
            stats = result["database_stats"]
            logger.info(
                "Database stats - Total chunks: %d, Unique files: %d",
                stats["total_chunks"],
                stats["unique_files"],
            )

    except Exception as e:
        logger.error("Ingestion failed: %s", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
