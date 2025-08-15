"""Embedding service for text-to-vector conversion."""

import numpy as np
import tiktoken
from openai import APIConnectionError, AuthenticationError, OpenAIError, RateLimitError

from weave.core.clients import get_openai_client
from weave.core.logging import get_logger
from .exceptions import (
    EmbeddingAuthenticationError,
    EmbeddingConnectionError,
    EmbeddingRateLimitError,
    EmbeddingError,
)

logger = get_logger(__name__)


class EmbeddingService:
    """Service for converting text to embeddings using OpenAI."""

    def __init__(self, model: str = "text-embedding-3-small"):
        self.client = get_openai_client()
        self.model = model
        self.encoding = tiktoken.encoding_for_model(model)
        self._api_key_validated = False

    def get_embedding(self, text: str, model: str | None = None) -> list[float]:
        """Generate embedding for a single text."""
        # Use class default model if none provided
        embedding_model = model or self.model
        encoding = (
            self.encoding
            if embedding_model == self.model
            else tiktoken.encoding_for_model(embedding_model)
        )

        try:
            token_count = len(encoding.encode(text))
            logger.info(
                "Processing %s tokens for embedding with model %s",
                token_count,
                embedding_model,
            )
            response = self.client.embeddings.create(input=text, model=embedding_model)

            # Mark API key as validated after first successful call
            if not self._api_key_validated:
                logger.info("OpenAI API key validated successfully")
                self._api_key_validated = True

            return response.data[0].embedding
        except AuthenticationError as e:
            # If this is the first call, provide clear error about invalid key
            if not self._api_key_validated:
                logger.error(
                    "OpenAI API key validation failed on first embedding request: %s",
                    str(e),
                )
                raise EmbeddingAuthenticationError(f"Authentication failed: {e}") from e
            else:
                logger.error("OpenAI authentication failed: %s", str(e))
                raise EmbeddingAuthenticationError(f"Authentication failed: {e}") from e
        except RateLimitError as e:
            logger.error("OpenAI rate limit exceeded: %s", str(e))
            raise EmbeddingRateLimitError(f"Rate limit exceeded: {e}") from e
        except APIConnectionError as e:
            logger.error("OpenAI API connection failed: %s", str(e))
            raise EmbeddingConnectionError(f"Connection failed: {e}") from e
        except OpenAIError as e:
            logger.error("OpenAI API error: %s", str(e))
            raise EmbeddingError(f"Embedding service error: {e}") from e
        except Exception as e:
            logger.error("Unexpected error getting embedding: %s", str(e))
            raise EmbeddingError(f"Unexpected embedding error: {e}") from e

    def get_embeddings_batch(
        self, texts: list[str], model: str | None = None
    ) -> list[list[float]]:
        """Generate embeddings for a batch of texts."""
        # Use class default model if none provided
        embedding_model = model or self.model
        encoding = (
            self.encoding
            if embedding_model == self.model
            else tiktoken.encoding_for_model(embedding_model)
        )

        try:
            total_tokens = sum(len(encoding.encode(text)) for text in texts)
            logger.info(
                "Processing batch of %s texts with %s total tokens for "
                "embedding with model %s",
                len(texts),
                total_tokens,
                embedding_model,
            )
            response = self.client.embeddings.create(input=texts, model=embedding_model)
            return [data.embedding for data in response.data]
        except AuthenticationError as e:
            logger.error("OpenAI authentication failed: %s", str(e))
            raise EmbeddingAuthenticationError(f"Authentication failed: {e}") from e
        except RateLimitError as e:
            logger.error("OpenAI rate limit exceeded: %s", str(e))
            raise EmbeddingRateLimitError(f"Rate limit exceeded: {e}") from e
        except APIConnectionError as e:
            logger.error("OpenAI API connection failed: %s", str(e))
            raise EmbeddingConnectionError(f"Connection failed: {e}") from e
        except OpenAIError as e:
            logger.error("OpenAI API error: %s", str(e))
            raise EmbeddingError(f"Embedding service error: {e}") from e
        except Exception as e:
            logger.error("Unexpected error getting batch embeddings: %s", str(e))
            raise EmbeddingError(f"Unexpected embedding error: {e}") from e

    def cosine_similarity(
        self, embedding1: list[float], embedding2: list[float]
    ) -> float:
        """Calculate cosine similarity between two embeddings."""
        a = np.array(embedding1)
        b = np.array(embedding2)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
