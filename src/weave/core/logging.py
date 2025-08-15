"""Logging configuration utilities for the weave package."""

import logging
import sys


def setup_logging(level: int = logging.INFO, format_type: str = "standard") -> None:
    """Set up logging configuration for applications.

    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG)
        format_type: "standard" for CLI apps, "structured" for APIs
    """
    if format_type == "structured":
        # More structured format suitable for APIs with request context
        format_str = (
            "%(asctime)s - "
            "%(name)s - "
            "%(levelname)s - "
            "%(funcName)s:%(lineno)d - "
            "%(message)s"
        )
    else:
        # Standard format for CLI applications
        format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    logging.basicConfig(
        level=level,
        format=format_str,
        stream=sys.stdout,
        force=True,  # Override any existing configuration
    )

    # Set third-party loggers to WARNING to reduce noise
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a logger for the given name.

    This is just a wrapper around logging.getLogger() for consistency,
    but applications should call setup_logging() first.
    """
    return logging.getLogger(name)
