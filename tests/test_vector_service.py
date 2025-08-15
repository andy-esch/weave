"""Unit tests for the vector service."""

from unittest.mock import MagicMock, Mock, patch

import pytest
from sqlalchemy.exc import DataError, IntegrityError, OperationalError, SQLAlchemyError

from weave.vector.exceptions import (
    VectorConnectionError,
    VectorDataError,
    VectorError,
    VectorIntegrityError,
)
from weave.vector.service import VectorService


class TestVectorService:
    """Test cases for VectorService."""

    def _setup_mock_engine_with_connection(self, mock_connection):
        """Helper to properly mock the database engine with context manager."""
        mock_engine = MagicMock()
        mock_engine.connect.return_value.__enter__.return_value = mock_connection
        return mock_engine

    @patch("weave.vector.service.get_database_engine")
    def test_init_creates_service_with_table_definition(self, mock_get_engine):
        """Test that service initializes with proper table definition."""
        mock_engine = MagicMock()
        mock_get_engine.return_value = mock_engine

        service = VectorService()

        assert service.engine == mock_engine
        assert service.code_chunks is not None
        assert service.code_chunks.name == "code_chunks"

    @patch("weave.vector.service.get_database_engine")
    def test_insert_chunks_success(self, mock_get_engine):
        """Test successful chunk insertion."""
        mock_connection = Mock()
        mock_result = Mock()
        mock_result.rowcount = 2
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        chunks = [
            {"content": "test1", "file_path": "file1.py"},
            {"content": "test2", "file_path": "file2.py"},
        ]

        result = service.insert_chunks(chunks)

        assert result == 2
        mock_connection.execute.assert_called_once()
        mock_connection.commit.assert_called_once()

    @patch("weave.vector.service.get_database_engine")
    def test_insert_chunks_empty_list(self, mock_get_engine):
        """Test inserting empty chunk list returns 0."""
        service = VectorService()
        result = service.insert_chunks([])
        assert result == 0

    @patch("weave.vector.service.get_database_engine")
    def test_insert_chunks_integrity_error(self, mock_get_engine):
        """Test integrity error handling during insertion."""
        mock_connection = Mock()
        mock_connection.execute.side_effect = IntegrityError(
            "constraint violation", None, None
        )
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        chunks = [{"content": "test", "file_path": "file.py"}]

        with pytest.raises(VectorIntegrityError) as exc_info:
            service.insert_chunks(chunks)

        assert "Data integrity constraint violated" in str(exc_info.value), (
            "Should raise VectorIntegrityError when database constraint "
            "(like unique key) is violated"
        )

    @patch("weave.vector.service.get_database_engine")
    def test_insert_chunks_data_error(self, mock_get_engine):
        """Test data error handling during insertion."""
        mock_connection = Mock()
        mock_connection.execute.side_effect = DataError("invalid data", None, None)
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        chunks = [{"content": "test", "file_path": "file.py"}]

        with pytest.raises(VectorDataError) as exc_info:
            service.insert_chunks(chunks)

        assert "Invalid data format" in str(exc_info.value), (
            "Should raise VectorDataError when data format is invalid "
            "(e.g., wrong vector dimensions)"
        )

    @patch("weave.vector.service.get_database_engine")
    def test_upsert_chunks_success(self, mock_get_engine):
        """Test successful chunk upsertion."""
        mock_connection = Mock()
        mock_result = Mock()
        mock_result.rowcount = 3
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        chunks = [{"content": "test", "chunk_hash": "hash123"}]

        result = service.upsert_chunks(chunks)

        assert result == 3
        mock_connection.execute.assert_called_once()
        mock_connection.commit.assert_called_once()

    @patch("weave.vector.service.get_database_engine")
    def test_delete_by_file_path_success(self, mock_get_engine):
        """Test successful deletion by file path."""
        mock_connection = Mock()
        mock_result = Mock()
        mock_result.rowcount = 5
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        result = service.delete_by_file_path("test_file.py")

        assert result == 5
        mock_connection.execute.assert_called_once()
        mock_connection.commit.assert_called_once()

    @patch("weave.vector.service.get_database_engine")
    def test_delete_by_file_hash_success(self, mock_get_engine):
        """Test successful deletion by file hash."""
        mock_connection = Mock()
        mock_result = Mock()
        mock_result.rowcount = 3
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        result = service.delete_by_file_hash("hash123")

        assert result == 3
        mock_connection.execute.assert_called_once()
        mock_connection.commit.assert_called_once()

    @patch("weave.vector.service.get_database_engine")
    def test_search_similar_success(self, mock_get_engine):
        """Test successful similarity search."""
        mock_row = Mock()
        mock_row.id = 1
        mock_row.content = "test content"
        mock_row.file_path = "test.py"
        mock_row.chunk_type = "function"
        mock_row.start_line = 10
        mock_row.end_line = 20
        mock_row.function_name = "test_func"
        mock_row.class_name = None
        mock_row.distance = 0.15

        mock_result = Mock()
        mock_result.fetchall.return_value = [mock_row]
        mock_connection = Mock()
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        query_embedding = [0.1, 0.2, 0.3]

        result = service.search_similar(query_embedding, limit=5)

        assert len(result) == 1
        assert result[0]["id"] == 1
        assert result[0]["content"] == "test content"
        assert result[0]["file_path"] == "test.py"
        assert result[0]["distance"] == 0.15

    @patch("weave.vector.service.get_database_engine")
    def test_search_similar_data_error(self, mock_get_engine):
        """Test data error handling during similarity search."""
        mock_connection = Mock()
        mock_connection.execute.side_effect = DataError("invalid embedding", None, None)
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()

        with pytest.raises(VectorDataError) as exc_info:
            service.search_similar([0.1, 0.2])

        assert "Invalid embedding data" in str(exc_info.value), (
            "Should raise VectorDataError when embedding format is invalid for similarity search"
        )

    @patch("weave.vector.service.get_database_engine")
    def test_get_stats_success(self, mock_get_engine):
        """Test successful stats retrieval."""
        mock_row = Mock()
        mock_row.total_chunks = 100
        mock_row.unique_files = 25
        mock_row.function_chunks = 60
        mock_row.class_chunks = 20
        mock_row.file_chunks = 20

        mock_result = Mock()
        mock_result.fetchone.return_value = mock_row
        mock_connection = Mock()
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        result = service.get_stats()

        expected = {
            "total_chunks": 100,
            "unique_files": 25,
            "function_chunks": 60,
            "class_chunks": 20,
            "file_chunks": 20,
        }
        assert result == expected

    @patch("weave.vector.service.get_database_engine")
    def test_clear_all_success(self, mock_get_engine):
        """Test successful database clearing."""
        mock_connection = Mock()
        mock_result = Mock()
        mock_result.rowcount = 150
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        result = service.clear_all()

        assert result == 150
        mock_connection.execute.assert_called_once()
        mock_connection.commit.assert_called_once()

    @patch("weave.vector.service.get_database_engine")
    def test_file_exists_true(self, mock_get_engine):
        """Test file existence check returns True."""
        mock_result = Mock()
        mock_result.scalar.return_value = True
        mock_connection = Mock()
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        result = service.file_exists("hash123")

        assert result is True

    @patch("weave.vector.service.get_database_engine")
    def test_file_exists_false(self, mock_get_engine):
        """Test file existence check returns False."""
        mock_result = Mock()
        mock_result.scalar.return_value = False
        mock_connection = Mock()
        mock_connection.execute.return_value = mock_result
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        result = service.file_exists("nonexistent_hash")

        assert result is False

    @patch("weave.vector.service.get_database_engine")
    def test_connection_error_handling(self, mock_get_engine):
        """Test connection error handling."""
        mock_connection = Mock()
        mock_connection.execute.side_effect = OperationalError(
            "connection failed", None, None
        )
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()
        chunks = [{"content": "test", "file_path": "file.py"}]

        with pytest.raises(VectorConnectionError) as exc_info:
            service.insert_chunks(chunks)

        assert "Database connection failed" in str(exc_info.value), (
            "Should raise VectorConnectionError when database connection is lost or unavailable"
        )

    @patch("weave.vector.service.get_database_engine")
    def test_generic_sqlalchemy_error_handling(self, mock_get_engine):
        """Test generic SQLAlchemy error handling."""
        mock_connection = Mock()
        mock_connection.execute.side_effect = SQLAlchemyError("generic error")
        mock_engine = self._setup_mock_engine_with_connection(mock_connection)
        mock_get_engine.return_value = mock_engine

        service = VectorService()

        with pytest.raises(VectorError) as exc_info:
            service.get_stats()

        assert "Failed to get stats" in str(exc_info.value), (
            "Should raise VectorError for any other unexpected database errors"
        )
