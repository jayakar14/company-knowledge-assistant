# Company Knowledge Assistant

A retrieval-augmented generation (RAG) app that answers employee questions from internal company documents: policies, handbooks, guides, FAQs and announcements. Answers are grounded in the retrieved documents and list their sources; if the answer is not in the documents, the assistant says "I don't know."

Both the chat model and the embedding model run locally in [LM Studio](https://lmstudio.ai), so no document content leaves your machine by default.

## How it works

1. **Ingest** – files under `data/` (`.pdf`, `.docx`, `.md`, `.txt`) are loaded, split into chunks, embedded, and stored in Postgres with pgvector. The top-level folder name (e.g. `policies`) is saved as the chunk's category.
2. **Ask** – the question is embedded, the closest chunks are retrieved, and the LLM answers using only that context.

## Tech stack

| Part | Technology |
| --- | --- |
| API and web UI | FastAPI, static HTML page |
| Orchestration | LangChain |
| Vector store | Postgres 17 + pgvector (HNSW index, cosine distance) |
| Chat model | `qwen3-8b` via LM Studio |
| Embeddings | `text-embedding-qwen3-embedding-0.6b` via LM Studio (1024 dimensions) |
| Optional | Cohere reranking, Redis semantic cache, LangSmith tracing |

## Running it

Prerequisites: Docker, and LM Studio with both models loaded and its local server started on port 1234.

```bash
docker compose up -d --build
```

Then open http://localhost:8000, click ingest to load the documents, and ask a question.

If host port 8000 is in use, set `APP_PORT=8001` in `.env` and open http://localhost:8001 after starting Compose.

Run `docker compose` from this folder. Another copy of the project with the same folder name shares the container names and database volume, and will replace these containers.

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
| `DATABASE_URL` | – (required) | Postgres connection string |
| `DATA_DIR` | `data` | Folder to ingest |
| `RETRIEVAL_K` | `5` | Chunks retrieved per question |
| `LM_STUDIO_URL` | `http://host.docker.internal:1234/v1` | LM Studio server |
| `LLM_MODEL` | `qwen3-8b` | Chat model |
| `EMBEDDING_MODEL` | `text-embedding-qwen3-embedding-0.6b` | Embedding model |
| `CO_API_KEY` | – | Enables Cohere reranking of retrieved chunks |
| `REDIS_URL` | – | Enables the semantic answer cache |

If you change the embedding model, its output size must match the `vector(1024)` column in `init-db/init.sql`. That script only runs on a fresh database volume, so an existing table has to be altered or recreated by hand.

## Project layout

```
app/
  api.py         FastAPI endpoints
  ingest.py      Load, chunk, embed and store documents
  rag.py         Retrieval chain and prompt
  utils.py       Embeddings, vector store and model settings
  eval_ragas.py  RAGAS evaluation against seed/qna_test.json (uses OpenAI gpt-4o-mini as judge)
  static/        Web UI
data/            Source documents, grouped by category
init-db/         Database schema
seed/            Evaluation questions
```


![CKA Portal](image.png)

![LM Studio](image-1.png)
