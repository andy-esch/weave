"""AI client infrastructure for the weave RAG system."""

import os
from functools import lru_cache

import anthropic
from openai import OpenAI
from weave.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache()
def get_openai_client() -> OpenAI:
    """Get or create the OpenAI client singleton."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable must be set")

    project_id = os.getenv("OPENAI_PROJECT_ID")
    if not project_id:
        raise ValueError("OPENAI_PROJECT_ID environment variable must be set")

    logger.info("OpenAI client configuration loaded")
    client = OpenAI(api_key=api_key, project=project_id, timeout=30.0, max_retries=2)
    logger.info("OpenAI client initialized")
    return client


@lru_cache()
def get_anthropic_client() -> anthropic.Anthropic:
    """Get or create the Anthropic client singleton."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable must be set")

    client = anthropic.Anthropic(api_key=api_key, timeout=30.0, max_retries=2)
    logger.info("Anthropic client initialized")
    return client
