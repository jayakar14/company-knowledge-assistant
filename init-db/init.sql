CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS langchain_pg_embedding_or (
    langchain_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    content text,                                       
    embedding vector(1024),  -- openai/text-embedding-3-small via OpenRouter (dimensions=1024)
    langchain_metadata jsonb                     
);