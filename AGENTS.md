# Repository Guidelines

## Project Structure & Module Organization

- `app/api.py` serves the FastAPI endpoints and the web UI in `app/static/`.
- `app/ingest.py` loads, chunks, and embeds documents. `app/rag.py` retrieves context and generates answers. `app/utils.py` configures the models and vector store.
- `data/` holds source documents. Place documents under the appropriate category directory, such as `data/policies/`, because ingestion uses the folder name as metadata.
- `init-db/init.sql` initializes PostgreSQL with pgvector. `seed/qna_test.json` contains evaluation cases for `app/eval_ragas.py`. The root PNGs are README screenshots.

## Build, Test, and Development Commands

Run Docker Compose from the repository root. Start the LM Studio server on port 1234 with the chat and embedding models listed in the README. Set `DATABASE_URL=postgresql+psycopg://postgres:postgres@postgres:5432/postgres` in `.env` to reach the bundled database over the Compose network.

- `docker compose up -d --build` builds the Python 3.11 app and starts it with PostgreSQL. Open `http://localhost:8000` to use the UI.
- `docker compose logs -f app` follows application logs during startup, ingestion, and queries.
- `curl -fsS -X POST http://localhost:8000/ingest` starts ingestion. Poll `curl -fsS http://localhost:8000/ingest/status` until it succeeds.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` for functions and modules, `PascalCase` for classes, and uppercase names for constants. Prefix private helpers with an underscore. Follow existing async patterns for model and database calls. The repository has no configured formatter or linter.

## Testing Guidelines

The repository has no automated test suite, test naming convention, or coverage threshold. After ingestion succeeds, submit a question from `seed/qna_test.json` through the UI or `POST /ask` and verify the answer and source references. Try an out-of-scope question to check the fallback behavior. The RAGAS evaluator is unfinished. Keep `.env` and credentials out of Git.

## Commit & Pull Request Guidelines

Git history uses short, plain-language summaries. Use a specific subject such as `Skip empty documents during ingestion`. In pull requests, describe the behavior change and verification steps, link an issue when available, and include screenshots for visible UI changes.
