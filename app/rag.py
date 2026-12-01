from typing import List, Tuple
import os, re

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.docstore.document import Document

from langchain_core .globals import set_llm_cache
from langchain_redis import RedisSemanticCache

from .utils import get_embeddings, get_vector_store, OPENROUTER_URL, OPENROUTER_API_KEY, LLM_MODEL

from langchain_cohere import CohereRerank
from langchain_classic.retrievers import ContextualCompressionRetriever




SYSTEM = """You are a grounded company knowledge assistant.
Always base answers strictly on the provided context.
If the answer isn't present, reply with "I don't know."
Respond concisely and clearly.
/no_think"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("user",
     "Question:\n{input}\n\n"
     "Context:\n{context}\n\n"
     "Rule: Prefer the most recent policy by effective date.")
])

REDIS_URL = os.getenv("REDIS_URL")
_chain = None


async def _build_chain():
    store = await get_vector_store()
    retriever = store.as_retriever(search_kwargs={"k": int(os.getenv("RETRIEVAL_K", "5"))})

    # optional: rerank the retrieved chunks with Cohere when a key is configured
    if os.getenv("CO_API_KEY") or os.getenv("COHERE_API_KEY"):
        retriever = ContextualCompressionRetriever(
            base_retriever=retriever,
            base_compressor=CohereRerank(top_n=3, model="rerank-multilingual-v3.0"),
        )

    # optional: semantic cache of LLM answers when Redis is configured
    if REDIS_URL:
        set_llm_cache(RedisSemanticCache(redis_url=REDIS_URL, embeddings=get_embeddings(), distance_threshold=0.02))

    llm = ChatOpenAI(model=LLM_MODEL, base_url=OPENROUTER_URL, api_key=OPENROUTER_API_KEY, temperature=0)
    doc_chain = create_stuff_documents_chain(llm, PROMPT)
    return create_retrieval_chain(retriever, doc_chain)


async def answer_with_docs_async(question: str) -> Tuple[str, List[str]]:
    global _chain
    if _chain is None:
        _chain = await _build_chain()

    result = await _chain.ainvoke({"input": question})

    # Qwen3 is a reasoning model: drop any <think>...</think> block from the answer
    answer = re.sub(r"<think>.*?</think>", "", result["answer"], flags=re.DOTALL).strip()

    docs: List[Document] = result["context"]
    sources = sorted({d.metadata.get("source") for d in docs if d.metadata.get("source")})
    return answer, sources
