import os
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings
from langchain_postgres.v2.engine import PGEngine
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore

PG_CONN_STR = os.getenv("DATABASE_URL")

PG_ENGINE = PGEngine.from_connection_string(PG_CONN_STR)

# The chat model is still served locally by LM Studio through its OpenAI-compatible API.
# host.docker.internal lets the app container reach LM Studio running on the Mac.
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://host.docker.internal:1234/v1")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")  # LM Studio ignores the value
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

# Embeddings come from OpenRouter (OpenAI-compatible API). The key is read from .env.
OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
# Output size must match the vector(...) column in init-db/init.sql.
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))

# --- Previous Qwen embedding setup (LM Studio), replaced by OpenRouter ---
# from typing import List
#
# EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-qwen3-embedding-0.6b")
#
# # Qwen3 embeddings expect an instruction prefix on queries, not on documents.
# QUERY_PREFIX = (
#     "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
#     "Query: "
# )
#
#
# class QwenEmbeddings(OpenAIEmbeddings):
#     def embed_query(self, text: str, **kwargs) -> List[float]:
#         return super().embed_query(QUERY_PREFIX + text, **kwargs)
#
#     async def aembed_query(self, text: str, **kwargs) -> List[float]:
#         return await super().aembed_query(QUERY_PREFIX + text, **kwargs)
#
#
# @lru_cache(maxsize=1)
# def get_embeddings() -> OpenAIEmbeddings:
#     return QwenEmbeddings(
#         model=EMBEDDING_MODEL,
#         base_url=LM_STUDIO_URL,
#         api_key=LM_STUDIO_API_KEY,
#         # send plain text; the OpenAI token-id format is not understood by LM Studio
#         check_embedding_ctx_length=False,
#     )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set (add it to .env)")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OPENROUTER_URL,
        api_key=OPENROUTER_API_KEY,
        dimensions=EMBEDDING_DIMENSIONS,
        # send plain text rather than OpenAI token ids, which other providers may reject
        check_embedding_ctx_length=False,
    )


async def get_vector_store()->AsyncPGVectorStore:
    return await AsyncPGVectorStore.create(
        engine=PG_ENGINE,
        embedding_service=get_embeddings(),
        table_name="langchain_pg_embedding_or"
    )
