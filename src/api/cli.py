"""CLI for running the API server."""

import os
import sys
import argparse
import uvicorn
from pathlib import Path
from dotenv import load_dotenv

# Set up logging early
from weave.core.logging import setup_logging, get_logger

setup_logging(format_type="structured")
logger = get_logger(__name__)

# Load environment variables from .env file
# Look for .env in the project root (two levels up from this file)
env_path = Path(__file__).parent.parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
    logger.info("Loaded environment variables from %s", env_path)
else:
    logger.warning(
        "No .env file found at %s, using system environment variables", env_path
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Run the Codebase RAG API server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--log-level", default="info", help="Log level")

    args = parser.parse_args()

    # Check required environment variables
    required_env_vars = ["DATABASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]

    if missing_vars:
        logger.error(
            "Missing required environment variables: %s", ", ".join(missing_vars)
        )
        logger.error("Please set these in your .env file or environment.")
        sys.exit(1)

    logger.info("Starting Codebase RAG API server on %s:%s", args.host, args.port)
    logger.info("Documentation available at: http://%s:%s/docs", args.host, args.port)

    uvicorn.run(
        "api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
