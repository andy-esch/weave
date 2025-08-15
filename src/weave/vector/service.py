"""Vector service for vector storage and similarity search."""

# Use pgvector's Vector type and operators for similarity search
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    Table,
    Text,
    case,
    exists,
    func,
    select,
    text,
)
from sqlalchemy.exc import DataError, IntegrityError, OperationalError, SQLAlchemyError

from weave.core.database import get_database_engine
from weave.core.logging import get_logger
from .exceptions import (
    VectorConnectionError,
    VectorDataError,
    VectorIntegrityError,
    VectorError,
)

logger = get_logger(__name__)


class VectorService:
    """Service for vector storage and similarity search operations."""

    def __init__(self):
        self.engine = get_database_engine()
        self.metadata = MetaData()

        # Define the code_chunks table using SQLAlchemy
        self.code_chunks = Table(
            "code_chunks",
            self.metadata,
            Column("id", Integer, primary_key=True),
            Column("content", Text, nullable=False),
            Column("embedding", Vector(1536)),
            Column("file_path", Text, nullable=False),
            Column("chunk_type", Text, nullable=False),
            Column("start_line", Integer),
            Column("end_line", Integer),
            Column("function_name", Text),
            Column("class_name", Text),
            Column("file_hash", Text),
            Column("chunk_hash", Text),
            Column("created_at", DateTime, server_default=func.now()),
            Column("updated_at", DateTime, server_default=func.now()),
        )

    def insert_chunks(self, chunks: list[dict]) -> int:
        """Insert code chunks with embeddings into the database"""
        if not chunks:
            return 0

        try:
            with self.engine.connect() as conn:
                result = conn.execute(self.code_chunks.insert(), chunks)
                conn.commit()
                rows_inserted = result.rowcount
                logger.info("Inserted %d code chunks", rows_inserted)
                return rows_inserted
        except IntegrityError as e:
            logger.error("Data integrity error inserting chunks: %s", str(e))
            raise VectorIntegrityError(
                f"Data integrity constraint violated: {e}"
            ) from e
        except DataError as e:
            logger.error("Data format error inserting chunks: %s", str(e))
            raise VectorDataError(f"Invalid data format: {e}") from e
        except OperationalError as e:
            logger.error("Database connection error inserting chunks: %s", str(e))
            raise VectorConnectionError(f"Database connection failed: {e}") from e
        except SQLAlchemyError as e:
            logger.error("Database error inserting chunks: %s", str(e))
            raise VectorError(f"Database operation failed: {e}") from e

    def upsert_chunks(self, chunks: list[dict]) -> int:
        """Upsert code chunks - update if exists (by chunk_hash), insert if new"""
        if not chunks:
            return 0

        upsert_sql = text("""
            INSERT INTO code_chunks (
                content,
                embedding,
                file_path,
                chunk_type,
                start_line,
                end_line,
                function_name,
                class_name,
                file_hash,
                chunk_hash
            )
            VALUES (
                :content,
                :embedding,
                :file_path,
                :chunk_type,
                :start_line,
                :end_line,
                :function_name,
                :class_name,
                :file_hash,
                :chunk_hash
            )
            ON CONFLICT (chunk_hash) DO UPDATE SET
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                file_path = EXCLUDED.file_path,
                chunk_type = EXCLUDED.chunk_type,
                start_line = EXCLUDED.start_line,
                end_line = EXCLUDED.end_line,
                function_name = EXCLUDED.function_name,
                class_name = EXCLUDED.class_name,
                file_hash = EXCLUDED.file_hash,
                updated_at = NOW()
        """)

        try:
            with self.engine.connect() as conn:
                result = conn.execute(upsert_sql, chunks)
                conn.commit()
                rows_affected = result.rowcount
                logger.info("Upserted %d code chunks", rows_affected)
                return rows_affected
        except IntegrityError as e:
            logger.error("Data integrity error upserting chunks: %s", str(e))
            raise VectorIntegrityError(
                f"Data integrity constraint violated: {e}"
            ) from e
        except DataError as e:
            logger.error("Data format error upserting chunks: %s", str(e))
            raise VectorDataError(f"Invalid data format: {e}") from e
        except OperationalError as e:
            logger.error("Database connection error upserting chunks: %s", str(e))
            raise VectorConnectionError(f"Database connection failed: {e}") from e
        except SQLAlchemyError as e:
            logger.error("Database error upserting chunks: %s", str(e))
            raise VectorError(f"Database operation failed: {e}") from e

    def delete_by_file_path(self, file_path: str) -> int:
        """Delete all chunks for a specific file"""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    self.code_chunks.delete().where(
                        self.code_chunks.c.file_path == file_path
                    )
                )
                conn.commit()
                rows_deleted = result.rowcount
                logger.info("Deleted %d chunks for file %s", rows_deleted, file_path)
                return rows_deleted
        except SQLAlchemyError as e:
            logger.error("Failed to delete chunks for file %s: %s", file_path, str(e))
            raise VectorError(
                f"Failed to delete chunks for file {file_path}: {e}"
            ) from e

    def delete_by_file_hash(self, file_hash: str) -> int:
        """Delete all chunks for a specific file hash"""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    self.code_chunks.delete().where(
                        self.code_chunks.c.file_hash == file_hash
                    )
                )
                conn.commit()
                rows_deleted = result.rowcount
                logger.info(
                    "Deleted %d chunks for file hash %s", rows_deleted, file_hash
                )
                return rows_deleted
        except SQLAlchemyError as e:
            logger.error(
                "Failed to delete chunks for file hash %s: %s", file_hash, str(e)
            )
            raise VectorError(
                f"Failed to delete chunks for file hash {file_hash}: {e}"
            ) from e

    def search_similar(
        self, query_embedding: list[float], limit: int = 5
    ) -> list[dict]:
        """Search for similar code chunks using vector similarity"""
        try:
            with self.engine.connect() as conn:
                # Use pgvector's <-> operator for cosine distance
                query = (
                    select(
                        self.code_chunks.c.id,
                        self.code_chunks.c.content,
                        self.code_chunks.c.file_path,
                        self.code_chunks.c.chunk_type,
                        self.code_chunks.c.start_line,
                        self.code_chunks.c.end_line,
                        self.code_chunks.c.function_name,
                        self.code_chunks.c.class_name,
                        (
                            self.code_chunks.c.embedding.cosine_distance(
                                query_embedding
                            )
                        ).label("distance"),
                    )
                    .order_by(
                        self.code_chunks.c.embedding.cosine_distance(query_embedding)
                    )
                    .limit(limit)
                )

                result = conn.execute(query)
                rows = result.fetchall()

                chunks = []
                for row in rows:
                    chunks.append(
                        {
                            "id": row.id,
                            "content": row.content,
                            "file_path": row.file_path,
                            "chunk_type": row.chunk_type,
                            "start_line": row.start_line,
                            "end_line": row.end_line,
                            "function_name": row.function_name,
                            "class_name": row.class_name,
                            "distance": float(row.distance),
                        }
                    )

                logger.info("Found %d similar chunks", len(chunks))
                return chunks
        except DataError as e:
            logger.error("Invalid query embedding format: %s", str(e))
            raise VectorDataError(f"Invalid embedding data: {e}") from e
        except OperationalError as e:
            logger.error("Database connection error during search: %s", str(e))
            raise VectorConnectionError(f"Database connection failed: {e}") from e
        except SQLAlchemyError as e:
            logger.error("Database error during similarity search: %s", str(e))
            raise VectorError(f"Similarity search failed: {e}") from e

    def get_stats(self) -> dict[str, int]:
        """Get statistics about the code chunks in the database"""
        try:
            with self.engine.connect() as conn:
                query = select(
                    func.count().label("total_chunks"),
                    func.count(func.distinct(self.code_chunks.c.file_path)).label(
                        "unique_files"
                    ),
                    func.count(
                        case((self.code_chunks.c.chunk_type == "function", 1))
                    ).label("function_chunks"),
                    func.count(
                        case((self.code_chunks.c.chunk_type == "class", 1))
                    ).label("class_chunks"),
                    func.count(
                        case((self.code_chunks.c.chunk_type == "file", 1))
                    ).label("file_chunks"),
                ).select_from(self.code_chunks)

                result = conn.execute(query)
                row = result.fetchone()

                stats = {
                    "total_chunks": row.total_chunks,
                    "unique_files": row.unique_files,
                    "function_chunks": row.function_chunks,
                    "class_chunks": row.class_chunks,
                    "file_chunks": row.file_chunks,
                }

                logger.info("Database stats: %s", stats)
                return stats
        except SQLAlchemyError as e:
            logger.error("Failed to get stats: %s", str(e))
            raise VectorError(f"Failed to get stats: {e}") from e

    def clear_all(self) -> int:
        """Clear all code chunks from the database"""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(self.code_chunks.delete())
                conn.commit()
                rows_deleted = result.rowcount
                logger.info("Cleared %d chunks from database", rows_deleted)
                return rows_deleted
        except SQLAlchemyError as e:
            logger.error("Failed to clear database: %s", str(e))
            raise VectorError(f"Failed to clear database: {e}") from e

    def file_exists(self, file_hash: str) -> bool:
        """Check if a file with the given hash already exists in the database"""
        try:
            with self.engine.connect() as conn:
                query = select(
                    exists().where(self.code_chunks.c.file_hash == file_hash)
                )
                result = conn.execute(query)
                exists_result = result.scalar()
                logger.debug("File hash %s exists: %s", file_hash, exists_result)
                return exists_result
        except SQLAlchemyError as e:
            logger.error("Failed to check file existence: %s", str(e))
            raise VectorError(f"Failed to check file existence: {e}") from e
