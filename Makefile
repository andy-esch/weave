.PHONY: start stop build logs clean lint format typecheck db-local migrate db-clean test

start:
	@echo "🚀 Starting services..."
	docker compose up -d

stop:
	@echo "🛑 Stopping services..."
	docker compose down

build:
	@echo "🔨 Building containers..."
	docker compose build

logs:
	@echo "📋 Following logs..."
	docker compose logs -f

clean:
	@echo "🧹 Cleaning up containers and volumes..."
	docker compose down -v
	docker system prune -f

lint:
	@echo "🔍 Linting code..."
	uv run ruff check src/

format:
	@echo "✨ Formatting code..."
	uv run ruff format src/

typecheck:
	@echo "🔧 Type checking..."
	uv run mypy src/

db-local:  # DATABASE_URL loaded from .env file
	@echo "🐘 Connecting to database..."
	psql "$$DATABASE_URL"

migrate:
	@echo "📦 Running database migrations..."
	docker compose run --rm flyway migrate

db-clean:
	@echo "🗑️ Cleaning database..."
	docker compose run --rm flyway clean

test:
	@echo "🧪 Running tests in container..."
	docker compose run --rm test

test-local:
	@echo "🧪 Running tests locally with coverage..."
	uv run pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html
