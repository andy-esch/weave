CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE code_chunks (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(1536),
    file_path TEXT NOT NULL,
    chunk_type TEXT NOT NULL,
    start_line INTEGER,
    end_line INTEGER,
    function_name TEXT,
    class_name TEXT,
    file_hash TEXT,
    chunk_hash TEXT,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX ON code_chunks USING ivfflat (embedding vector_cosine_ops);
