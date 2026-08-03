.PHONY: up down migrate test ingest serve

# Assumes the project venv is activated (or `python`/`pytest` on PATH resolve to it).

up:
	docker compose up -d

down:
	docker compose down

migrate:
	python -m src.db

test:
	pytest -q

ingest:
	python -m src.ingestion.run

serve:
	python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
