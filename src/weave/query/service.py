"""Query service for RAG orchestration and response generation."""

import time
from typing import Any

import anthropic

from weave.core.clients import get_anthropic_client
from weave.core.logging import get_logger
from weave.embedding import EmbeddingService
from weave.vector import VectorService
from .exceptions import QueryNoResultsError, QueryGenerationError, QueryError

logger = get_logger(__name__)


class QueryService:
    """Service for handling codebase queries using RAG."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_service: VectorService,
    ):
        self.embedding_service = embedding_service
        self.vector_service = vector_service
        self.anthropic_client = get_anthropic_client()

    def query_codebase(self, question: str, limit: int = 5) -> dict[str, Any]:
        """
        Process a codebase query using RAG.

        Args:
            question: The user's question about the codebase
            limit: Maximum number of code chunks to retrieve

        Returns:
            Dictionary containing answer, sources, chunks, and processing time
        """
        start_time = time.time()

        # 1. Generate embedding for the question
        logger.info("Generating embedding for question: %s", question[:100])
        question_embedding = self.embedding_service.get_embedding(question)

        # 2. Search for similar code chunks
        logger.info("Searching for %d similar code chunks", limit)
        similar_chunks = self.vector_service.search_similar(question_embedding, limit)

        if not similar_chunks:
            raise QueryNoResultsError("No relevant code found for your question")

        # 3. Build context and response data
        context = self._build_context(similar_chunks)
        chunks_data = self._build_chunk_responses(similar_chunks)

        # 4. Query Claude
        logger.info(
            "Querying Claude with context from %d code chunks", len(similar_chunks)
        )
        answer = self._generate_answer(question, context)

        # 5. Build response
        processing_time = (time.time() - start_time) * 1000

        return {
            "answer": answer,
            "sources": list(set(chunk["file_path"] for chunk in similar_chunks)),
            "chunks": chunks_data,
            "processing_time_ms": processing_time,
        }

    def _build_context(self, chunks: list[dict[str, Any]]) -> str:
        """Build formatted context string from code chunks."""
        context_parts = []

        for chunk_data in chunks:
            context_part = (
                f"File: {chunk_data['file_path']}\nType: {chunk_data['chunk_type']}"
            )

            if chunk_data.get("function_name"):
                context_part += f"\nFunction: {chunk_data['function_name']}"
            if chunk_data.get("class_name"):
                context_part += f"\nClass: {chunk_data['class_name']}"
            if chunk_data.get("start_line") and chunk_data.get("end_line"):
                context_part += (
                    f"\nLines: {chunk_data['start_line']}-{chunk_data['end_line']}"
                )

            context_part += f"\n\n{chunk_data['content']}"
            context_parts.append(context_part)

        return "\n\n" + ("=" * 50 + "\n\n").join(context_parts)

    def _build_chunk_responses(
        self, chunks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Build response chunk data from database chunks."""
        return [
            {
                "content": chunk_data["content"],
                "file_path": chunk_data["file_path"],
                "chunk_type": chunk_data["chunk_type"],
                "start_line": chunk_data.get("start_line"),
                "end_line": chunk_data.get("end_line"),
                "function_name": chunk_data.get("function_name"),
                "class_name": chunk_data.get("class_name"),
                "distance": chunk_data["distance"],
            }
            for chunk_data in chunks
        ]

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate answer using Claude based on context."""
        try:
            response = self.anthropic_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=2000,
                messages=[
                    {
                        "role": "user",
                        "content": f"""Based on this codebase context:

{context}

Please answer this question: {question}

Provide a clear, helpful explanation that references the relevant code when appropriate.
If you reference specific functions or classes, mention the file they're in.
Format your response in a readable way with proper structure.""",
                    }
                ],
            )

            # Extract text from the first TextBlock
            for block in response.content:
                if isinstance(block, anthropic.types.TextBlock):
                    return block.text

            # Fallback in case no TextBlock is found
            raise QueryGenerationError("No text content found in response")

        except anthropic.AuthenticationError as e:
            logger.error("Anthropic authentication failed: %s", str(e))
            raise QueryError(f"Authentication failed: {e}") from e
        except anthropic.RateLimitError as e:
            logger.error("Anthropic rate limit exceeded: %s", str(e))
            raise QueryError(f"Rate limit exceeded: {e}") from e
        except anthropic.APIConnectionError as e:
            logger.error("Anthropic API connection failed: %s", str(e))
            raise QueryError(f"Connection failed: {e}") from e
        except anthropic.AnthropicError as e:
            logger.error("Anthropic API error: %s", str(e))
            raise QueryGenerationError(f"Answer generation failed: {e}") from e
        except Exception as e:
            logger.error("Unexpected error generating answer: %s", str(e))
            raise QueryError(f"Unexpected error: {e}") from e
