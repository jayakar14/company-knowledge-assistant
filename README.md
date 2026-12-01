# Srisai Knowledge Assistant

A retrieval-augmented generation (RAG) app that answers employee questions from internal company documents such as handbooks, guides and FAQs. Answers are based only on the retrieved documents and list their sources. If the answer is not in the documents, the assistant replies "I don't know."

The chat model and the embedding model are both called through [OpenRouter](https://openrouter.ai), so document text and questions are sent to OpenRouter.

![Web UI](image.png)

## How it works

1. **Ingest**: files under `data/` (`.pdf`, `.docx`, `.md`, `.txt`) are loaded, split into chunks, embedded, and stored in Postgres with pgvector. The top-level folder name (for example `faqs`) is saved as the chunk's category.
2. **Ask**: the question is embedded, the closest chunks are retrieved, and the chat model answers using only that context.

## Tech stack

| Part | Technology |
| --- | --- |
| API and web UI | FastAPI, static HTML page |
| Orchestration | LangChain |
| Vector store | Postgres 17 + pgvector (HNSW index, cosine distance) |
| Chat model | `openai/gpt-4o-mini` via OpenRouter |
| Embeddings | `openai/text-embedding-3-small` via OpenRouter (1024 dimensions) |
| Optional | Cohere reranking, Redis semantic cache, LangSmith tracing |

## Running it

Prerequisites: Docker and an OpenRouter API key.

1. Create a `.env` file in this folder:

   ```env
   DATABASE_URL=postgresql+asyncpg://postgres:postgres@postgres:5432/postgres
   OPENROUTER_API_KEY=your-key
   ```

   Check the `DATABASE_URL` driver prefix against the one your installed `langchain-postgres` version expects.

2. Start the database and the app:

   ```bash
   docker compose up -d --build
   ```

3. Open http://localhost:8000, start the ingest, and ask a question.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /ingest` | Start ingesting everything under `data/` (runs in the background) |
| `GET /ingest/status` | Status and stats of the last ingest |
| `POST /ask` | Body `{"question": "..."}`; returns `answer` and `sources` |

## Configuration

Set in `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | none (required) | Postgres connection string |
| `OPENROUTER_API_KEY` | none (required) | OpenRouter key for chat and embeddings |
| `OPENROUTER_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint |
| `LLM_MODEL` | `openai/gpt-4o-mini` | Chat model |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `1024` | Embedding size |
| `DATA_DIR` | `data` | Folder to ingest |
| `RETRIEVAL_K` | `5` | Chunks retrieved per question |
| `CO_API_KEY` | none | Enables Cohere reranking of retrieved chunks |
| `REDIS_URL` | none | Enables the semantic answer cache |

`EMBEDDING_DIMENSIONS` must match the `vector(1024)` column in `init-db/init.sql`. That script only runs on a fresh database volume, so an existing table has to be altered or recreated by hand.

## Project layout

```
app/
  api.py         FastAPI endpoints
  ingest.py      Load, chunk, embed and store documents
  rag.py         Retrieval chain and prompt
  utils.py       Embeddings, vector store and model settings
  eval_ragas.py  RAGAS evaluation against seed/qna_test.json (unfinished)
  static/        Web UI
data/            Source documents, grouped by category
init-db/         Database schema
seed/            Evaluation questions
```

![SKA Portal](image-2.png)