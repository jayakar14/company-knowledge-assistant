import os
from functools import lru_cache
from typing import List

from langchain_openai import OpenAIEmbeddings
from langchain_postgres.v2.engine import PGEngine
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore

PG_CONN_STR = os.getenv("DATABASE_URL")

PG_ENGINE = PGEngine.from_connection_string(PG_CONN_STR)

# Both models are served locally by LM Studio through its OpenAI-compatible API.
# host.docker.internal lets the app container reach LM Studio running on the Mac.
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://host.docker.internal:1234/v1")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")  # LM Studio ignores the value

# Output size (1024) must match the vector(...) column in init-db/init.sql.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-qwen3-embedding-0.6b")
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemma-4-e4b")

# Qwen3 embeddings expect an instruction prefix on queries, not on documents.
QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: "
)


class QwenEmbeddings(OpenAIEmbeddings):
    def embed_query(self, text: str, **kwargs) -> List[float]:
        return super().embed_query(QUERY_PREFIX + text, **kwargs)

    async def aembed_query(self, text: str, **kwargs) -> List[float]:
        return await super().aembed_query(QUERY_PREFIX + text, **kwargs)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return QwenEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=LM_STUDIO_URL,
        api_key=LM_STUDIO_API_KEY,
        # send plain text; the OpenAI token-id format is not understood by LM Studio
        check_embedding_ctx_length=False,
    )


async def get_vector_store()->AsyncPGVectorStore:
    return await AsyncPGVectorStore.create(
        engine=PG_ENGINE,
        embedding_service=get_embeddings(),
        table_name="langchain_pg_embedding"
    )
