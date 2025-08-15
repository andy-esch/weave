import ast
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from weave.core.logging import get_logger
from weave.embedding import EmbeddingService
from weave.embedding.exceptions import EmbeddingAuthenticationError
from weave.ingestion.config import (
    CLASS_BASED_EXTENSIONS,
    EXCLUDED_PATTERNS,
    FUNCTION_BASED_EXTENSIONS,
    JAVASCRIPT_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
)
from weave.vector import VectorService

logger = get_logger(__name__)


@dataclass
class IngestionConfig:
    """Configuration for the ingestion process"""

    batch_size: int = 50
    max_workers: int = 4
    chunk_size_limit: int = 8000  # Max characters per chunk
    supported_extensions: set[str] | None = None
    excluded_patterns: set[str] | None = None
    force_reindex: bool = False

    def __post_init__(self):
        if self.supported_extensions is None:
            self.supported_extensions = SUPPORTED_EXTENSIONS.copy()

        if self.excluded_patterns is None:
            self.excluded_patterns = EXCLUDED_PATTERNS.copy()


@dataclass
class FileMetadata:
    """Metadata for a file being processed"""

    path: Path
    relative_path: str
    size: int
    modified_time: float
    file_hash: str
    extension: str


@dataclass
class CodeChunk:
    """Represents a chunk of code with metadata"""

    content: str
    file_path: str
    chunk_type: str
    start_line: int
    end_line: int
    function_name: str | None = None
    class_name: str | None = None
    file_hash: str | None = None
    chunk_hash: str | None = None
    embedding: list[float] | None = None


class AdvancedCodeChunker:
    """Advanced code chunker that handles multiple languages"""

    def __init__(self, config: IngestionConfig):
        self.config = config

    def chunk_file(self, file_metadata: FileMetadata) -> list[CodeChunk]:
        """Chunk a file based on its extension"""
        try:
            with open(file_metadata.path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception as e:
            logger.warning("Failed to read file %s: %s", file_metadata.path, str(e))
            return []

        if len(content.strip()) == 0:
            logger.debug("Skipping empty file: %s", file_metadata.path)
            return []

        # Choose chunking strategy based on file extension
        if file_metadata.extension == ".py":
            return self._chunk_python(content, file_metadata)
        elif file_metadata.extension in JAVASCRIPT_EXTENSIONS:
            return self._chunk_javascript(content, file_metadata)
        elif file_metadata.extension in CLASS_BASED_EXTENSIONS:
            return self._chunk_class_based(content, file_metadata)
        elif file_metadata.extension in FUNCTION_BASED_EXTENSIONS:
            return self._chunk_function_based(content, file_metadata)
        else:
            return self._chunk_generic(content, file_metadata)

    def _chunk_python(
        self, content: str, file_metadata: FileMetadata
    ) -> list[CodeChunk]:
        """Chunk Python files using AST parsing"""

        chunks = []
        lines = content.split("\n")

        try:
            tree = ast.parse(content)

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    chunk_content = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                    if len(chunk_content) <= self.config.chunk_size_limit:
                        chunk = CodeChunk(
                            content=chunk_content,
                            file_path=file_metadata.relative_path,
                            chunk_type="function",
                            start_line=node.lineno,
                            end_line=node.end_lineno,
                            function_name=node.name,
                            file_hash=file_metadata.file_hash,
                        )
                        chunk.chunk_hash = self._generate_chunk_hash(chunk)
                        chunks.append(chunk)

                elif isinstance(node, ast.ClassDef):
                    chunk_content = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                    if len(chunk_content) <= self.config.chunk_size_limit:
                        chunk = CodeChunk(
                            content=chunk_content,
                            file_path=file_metadata.relative_path,
                            chunk_type="class",
                            start_line=node.lineno,
                            end_line=node.end_lineno,
                            class_name=node.name,
                            file_hash=file_metadata.file_hash,
                        )
                        chunk.chunk_hash = self._generate_chunk_hash(chunk)
                        chunks.append(chunk)

        except SyntaxError:
            logger.warning("Syntax error in Python file: %s", file_metadata.path)
            return self._chunk_generic(content, file_metadata)

        # If no functions/classes found or file is too large, chunk generically
        if not chunks or len(content) > self.config.chunk_size_limit:
            chunks.extend(self._chunk_generic(content, file_metadata))

        return chunks

    def _chunk_javascript(
        self, content: str, file_metadata: FileMetadata
    ) -> list[CodeChunk]:
        """Chunk JavaScript/TypeScript files using regex patterns"""
        import re

        chunks = []
        lines = content.split("\n")

        # Patterns for functions and classes
        function_pattern = (
            r"(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?"
            r"(?:function|\([^)]*\)\s*=>)|(\w+)\s*:\s*(?:async\s+)?"
            r"(?:function|\([^)]*\)\s*=>))"
        )
        class_pattern = r"class\s+(\w+)"

        # Find functions
        for match in re.finditer(function_pattern, content, re.MULTILINE):
            func_name = match.group(1) or match.group(2) or match.group(3)
            start_line = content[: match.start()].count("\n") + 1

            # Simple heuristic to find function end
            brace_count = 0
            end_line = start_line
            for i, line in enumerate(lines[start_line - 1 :], start_line):
                brace_count += line.count("{") - line.count("}")
                if brace_count == 0 and "{" in lines[start_line - 1]:
                    end_line = i
                    break
                if i - start_line > 100:  # Limit search
                    break

            chunk_content = "\n".join(lines[start_line - 1 : end_line])
            if len(chunk_content) <= self.config.chunk_size_limit:
                chunk = CodeChunk(
                    content=chunk_content,
                    file_path=file_metadata.relative_path,
                    chunk_type="function",
                    start_line=start_line,
                    end_line=end_line,
                    function_name=func_name,
                    file_hash=file_metadata.file_hash,
                )
                chunk.chunk_hash = self._generate_chunk_hash(chunk)
                chunks.append(chunk)

        # Find classes
        for match in re.finditer(class_pattern, content, re.MULTILINE):
            class_name = match.group(1)
            start_line = content[: match.start()].count("\n") + 1

            # Simple heuristic to find class end
            brace_count = 0
            end_line = start_line
            for i, line in enumerate(lines[start_line - 1 :], start_line):
                brace_count += line.count("{") - line.count("}")
                if brace_count == 0 and "{" in lines[start_line - 1]:
                    end_line = i
                    break
                if i - start_line > 200:  # Limit search
                    break

            chunk_content = "\n".join(lines[start_line - 1 : end_line])
            if len(chunk_content) <= self.config.chunk_size_limit:
                chunk = CodeChunk(
                    content=chunk_content,
                    file_path=file_metadata.relative_path,
                    chunk_type="class",
                    start_line=start_line,
                    end_line=end_line,
                    class_name=class_name,
                    file_hash=file_metadata.file_hash,
                )
                chunk.chunk_hash = self._generate_chunk_hash(chunk)
                chunks.append(chunk)

        # If no functions/classes found, chunk generically
        if not chunks:
            chunks.extend(self._chunk_generic(content, file_metadata))

        return chunks

    def _chunk_class_based(
        self, content: str, file_metadata: FileMetadata
    ) -> list[CodeChunk]:
        """Chunk class-based languages (Java, C#, Kotlin, etc.)"""
        # Simplified implementation - in practice, you'd use language-specific parsers
        return self._chunk_generic(content, file_metadata)

    def _chunk_function_based(
        self, content: str, file_metadata: FileMetadata
    ) -> list[CodeChunk]:
        """Chunk function-based languages (C, C++, Go, Rust)"""
        # Simplified implementation - in practice, you'd use language-specific parsers
        return self._chunk_generic(content, file_metadata)

    def _chunk_generic(
        self, content: str, file_metadata: FileMetadata
    ) -> list[CodeChunk]:
        """Generic chunking by lines for unsupported file types"""
        lines = content.split("\n")
        chunks = []

        # Determine chunk size based on file size
        target_lines = min(100, max(20, self.config.chunk_size_limit // 50))

        for i in range(0, len(lines), target_lines):
            chunk_lines = lines[i : i + target_lines]
            chunk_content = "\n".join(chunk_lines)

            if chunk_content.strip():
                chunk = CodeChunk(
                    content=chunk_content,
                    file_path=file_metadata.relative_path,
                    chunk_type="file",
                    start_line=i + 1,
                    end_line=min(i + target_lines, len(lines)),
                    file_hash=file_metadata.file_hash,
                )
                chunk.chunk_hash = self._generate_chunk_hash(chunk)
                chunks.append(chunk)

        return chunks

    def _generate_chunk_hash(self, chunk: CodeChunk) -> str:
        """Generate a hash for a code chunk"""
        content_to_hash = ":".join(
            [
                chunk.file_path,
                chunk.chunk_type,
                str(chunk.start_line),
                str(chunk.end_line),
                chunk.content,
            ]
        )
        return hashlib.sha256(content_to_hash.encode()).hexdigest()


class IngestionService:
    """Advanced ingestion service for code repositories"""

    def __init__(self, config: IngestionConfig | None = None):
        self.config = config or IngestionConfig()
        self.embedding_service = EmbeddingService()
        self.vector_service = VectorService()
        self.chunker = AdvancedCodeChunker(self.config)

    def ingest_repository(
        self, repo_path: Path, *, force_reindex: bool | None = None
    ) -> dict[str, int]:
        """Ingest an entire repository"""
        if force_reindex is not None:
            self.config.force_reindex = force_reindex

        logger.info("Starting repository ingestion: %s", repo_path)
        start_time = time.time()

        # Discover files
        files = self._discover_files(repo_path)
        logger.info("Discovered %d files for processing", len(files))

        # Filter files that need processing
        files_to_process = self._filter_files_for_processing(files)
        logger.info("Files requiring processing: %d", len(files_to_process))

        if not files_to_process:
            logger.info("No files need processing")
            return {
                "processed_files": 0,
                "total_chunks": 0,
                "skipped_files": len(files),
            }

        # Process files in parallel
        results = self._process_files_parallel(files_to_process)

        # Aggregate results
        total_chunks = sum(result["chunks_inserted"] for result in results)
        processed_files = len([r for r in results if r["chunks_inserted"] > 0])

        end_time = time.time()
        duration = end_time - start_time

        logger.info(
            "Ingestion completed in %.2f seconds. Processed %d files, "
            "inserted %d chunks",
            duration,
            processed_files,
            total_chunks,
        )

        # Get final stats
        stats = self.vector_service.get_stats()

        return {
            "processed_files": processed_files,
            "total_chunks": total_chunks,
            "skipped_files": len(files) - len(files_to_process),
            "duration_seconds": duration,
            "database_stats": stats,
        }

    def _discover_files(self, repo_path: Path) -> list[FileMetadata]:
        """Discover all relevant files in the repository"""
        files = []

        for file_path in repo_path.rglob("*"):
            if not file_path.is_file():
                continue

            # Skip excluded patterns
            if any(
                pattern in str(file_path) for pattern in self.config.excluded_patterns
            ):
                continue

            # Check file extension
            if file_path.suffix.lower() not in self.config.supported_extensions:
                continue

            try:
                stat = file_path.stat()
                relative_path = str(file_path.relative_to(repo_path))

                # Generate file hash
                file_hash = self._generate_file_hash(file_path)

                file_metadata = FileMetadata(
                    path=file_path,
                    relative_path=relative_path,
                    size=stat.st_size,
                    modified_time=stat.st_mtime,
                    file_hash=file_hash,
                    extension=file_path.suffix.lower(),
                )
                files.append(file_metadata)

            except (OSError, PermissionError) as e:
                logger.warning("Failed to process file %s: %s", file_path, str(e))
                continue

        return files

    def _filter_files_for_processing(
        self, files: list[FileMetadata]
    ) -> list[FileMetadata]:
        """Filter files that need processing based on hashes"""
        if self.config.force_reindex:
            return files

        files_to_process = []
        for file_metadata in files:
            if not self.vector_service.file_exists(file_metadata.file_hash):
                files_to_process.append(file_metadata)
            else:
                logger.debug("Skipping unchanged file: %s", file_metadata.relative_path)

        return files_to_process

    def _process_files_parallel(self, files: list[FileMetadata]) -> list[dict]:
        """Process files in parallel using ThreadPoolExecutor"""
        results = []

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            # Submit all file processing tasks
            future_to_file = {
                executor.submit(self._process_single_file, file_metadata): file_metadata
                for file_metadata in files
            }

            # Collect results as they complete
            for future in as_completed(future_to_file):
                file_metadata = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)

                    if result["chunks_inserted"] > 0:
                        logger.info(
                            "Processed %s: %d chunks",
                            file_metadata.relative_path,
                            result["chunks_inserted"],
                        )
                except EmbeddingAuthenticationError as e:
                    logger.error(
                        "Embedding authentication error detected - stopping ingestion: %s",
                        str(e),
                    )
                    # Cancel remaining futures and re-raise to fail fast
                    for remaining_future in future_to_file:
                        if not remaining_future.done():
                            remaining_future.cancel()
                    raise e
                except Exception as e:
                    logger.error(
                        "Failed to process file %s: %s",
                        file_metadata.relative_path,
                        str(e),
                    )
                    results.append({"chunks_inserted": 0, "error": str(e)})

        return results

    def _process_single_file(self, file_metadata: FileMetadata) -> dict:
        """Process a single file: chunk, embed, and store"""
        try:
            # Chunk the file
            chunks = self.chunker.chunk_file(file_metadata)
            if not chunks:
                return {"chunks_inserted": 0}

            # Process chunks in batches
            total_inserted = 0
            for i in range(0, len(chunks), self.config.batch_size):
                batch = chunks[i : i + self.config.batch_size]

                # Generate embeddings
                texts = [chunk.content for chunk in batch]
                embeddings = self.embedding_service.get_embeddings_batch(texts)

                # Prepare data for database insertion
                db_chunks = []
                for chunk, embedding in zip(batch, embeddings):
                    chunk.embedding = embedding
                    db_chunks.append(
                        {
                            "content": chunk.content,
                            "embedding": embedding,
                            "file_path": chunk.file_path,
                            "chunk_type": chunk.chunk_type,
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                            "function_name": chunk.function_name,
                            "class_name": chunk.class_name,
                            "file_hash": chunk.file_hash,
                            "chunk_hash": chunk.chunk_hash,
                        }
                    )

                # Insert into database
                inserted = self.vector_service.insert_chunks(db_chunks)
                total_inserted += inserted

            return {"chunks_inserted": total_inserted}

        except Exception as e:
            logger.error(
                "Error processing file %s: %s", file_metadata.relative_path, str(e)
            )
            raise

    def _generate_file_hash(self, file_path: Path) -> str:
        """Generate SHA256 hash of file content"""
        hash_sha256 = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
        except Exception as e:
            logger.warning("Failed to hash file %s: %s", file_path, str(e))
            # Use file path and mtime as fallback
            fallback_content = f"{file_path}:{file_path.stat().st_mtime}"
            hash_sha256.update(fallback_content.encode())

        return hash_sha256.hexdigest()

    def clear_repository_data(self) -> int:
        """Clear all data from the vector database"""
        logger.info("Clearing all repository data")
        return self.vector_service.clear_all()

    def get_ingestion_stats(self) -> dict:
        """Get current ingestion statistics"""
        return self.vector_service.get_stats()
