"""Simple unit tests for the embedding service."""

import pytest
from unittest.mock import Mock, patch
from openai import AuthenticationError, RateLimitError

from weave.embedding.service import EmbeddingService
from weave.embedding.exceptions import (
    EmbeddingAuthenticationError,
    EmbeddingRateLimitError,
)


class TestEmbeddingService:
    """Test cases for EmbeddingService."""

    @patch("weave.embedding.service.get_openai_client")
    @patch("weave.embedding.service.tiktoken.encoding_for_model")
    def test_init_creates_service_with_default_model(self, mock_encoding, mock_client):
        """Test that service initializes with default model."""
        mock_encoding.return_value = Mock()
        mock_client.return_value = Mock()
        
        service = EmbeddingService()
        
        assert service.model == "text-embedding-3-small"
        assert service._api_key_validated is False
        mock_encoding.assert_called_once_with("text-embedding-3-small")

    @patch("weave.embedding.service.get_openai_client")
    @patch("weave.embedding.service.tiktoken.encoding_for_model")
    def test_init_creates_service_with_custom_model(self, mock_encoding, mock_client):
        """Test that service initializes with custom model."""
        mock_encoding.return_value = Mock()
        mock_client.return_value = Mock()
        
        service = EmbeddingService("text-embedding-ada-002")
        
        assert service.model == "text-embedding-ada-002"
        mock_encoding.assert_called_once_with("text-embedding-ada-002")

    @patch("weave.embedding.service.get_openai_client")
    @patch("weave.embedding.service.tiktoken.encoding_for_model")
    def test_get_embedding_success(self, mock_encoding, mock_client):
        """Test successful embedding generation."""
        # Setup mocks
        mock_encoding.return_value.encode.return_value = [1, 2, 3]  # 3 tokens
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3])]
        mock_client.return_value.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.get_embedding("test text")
        
        assert result == [0.1, 0.2, 0.3]
        assert service._api_key_validated is True

    @patch("weave.embedding.service.get_openai_client")
    @patch("weave.embedding.service.tiktoken.encoding_for_model")
    def test_get_embedding_authentication_error(self, mock_encoding, mock_client):
        """Test authentication error handling."""
        mock_encoding.return_value.encode.return_value = [1, 2, 3]
        mock_client.return_value.embeddings.create.side_effect = AuthenticationError(
            "Invalid API key", response=Mock(), body={}
        )
        
        service = EmbeddingService()
        
        with pytest.raises(EmbeddingAuthenticationError) as exc_info:
            service.get_embedding("test text")
            
        assert "Authentication failed" in str(exc_info.value)
        assert service._api_key_validated is False

    @patch("weave.embedding.service.get_openai_client")
    @patch("weave.embedding.service.tiktoken.encoding_for_model")
    def test_get_embedding_rate_limit_error(self, mock_encoding, mock_client):
        """Test rate limit error handling."""
        mock_encoding.return_value.encode.return_value = [1, 2, 3]
        mock_client.return_value.embeddings.create.side_effect = RateLimitError(
            "Rate limit exceeded", response=Mock(), body={}
        )
        
        service = EmbeddingService()
        
        with pytest.raises(EmbeddingRateLimitError) as exc_info:
            service.get_embedding("test text")
            
        assert "Rate limit exceeded" in str(exc_info.value)

    @patch("weave.embedding.service.get_openai_client")
    @patch("weave.embedding.service.tiktoken.encoding_for_model")
    def test_get_embeddings_batch_success(self, mock_encoding, mock_client):
        """Test successful batch embedding generation."""
        mock_encoding.return_value.encode.return_value = [1, 2, 3]
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1, 0.2, 0.3]),
            Mock(embedding=[0.4, 0.5, 0.6])
        ]
        mock_client.return_value.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.get_embeddings_batch(["text1", "text2"])
        
        assert result == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    def test_cosine_similarity(self):
        """Test cosine similarity calculation."""
        service = EmbeddingService.__new__(EmbeddingService)  # Skip __init__
        
        # Test identical vectors
        similarity = service.cosine_similarity([1, 0, 0], [1, 0, 0])
        assert similarity == pytest.approx(1.0)
        
        # Test orthogonal vectors
        similarity = service.cosine_similarity([1, 0, 0], [0, 1, 0])
        assert similarity == pytest.approx(0.0)
        
        # Test opposite vectors
        similarity = service.cosine_similarity([1, 0, 0], [-1, 0, 0])
        assert similarity == pytest.approx(-1.0)