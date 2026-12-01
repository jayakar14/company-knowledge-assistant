from __future__ import annotations
import os, glob, uuid, asyncio, traceback
from typing import Iterable, List, Dict, Any
from pathlib import Path

from langchain_classic.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredMarkdownLoader, PyMuPDFLoader, UnstructuredWordDocumentLoader,TextLoader

from .utils import get_vector_store
from langchain_postgres.v2.indexes import HNSWIndex, DistanceStrategy

DATA_DIR = os.getenv("DATA_DIR", "data")

def _load_docs(base: str = DATA_DIR) -> List[Document]:
    docs: List[Document] = []

    # recurse through all files under base
    for path in glob.glob(os.path.join(base, "**", "*"), recursive=True):
        if os.path.isdir(path) or os.path.basename(path).startswith("."):
            continue
        ext = os.path.splitext(path)[1].lower()

        # top-level folder under data/ (policies, faqs, ...) becomes the category
        relative_path = os.path.relpath(path, base)
        category = relative_path.split(os.sep)[0] if os.sep in relative_path else "general"

        try:
            if ext == ".md":
                loaded_docs = UnstructuredMarkdownLoader(path).load()
            elif ext == ".pdf":
                loaded_docs = PyMuPDFLoader(path).load()
            elif ext == ".docx":
                loaded_docs = UnstructuredWordDocumentLoader(path).load()
            elif ext == ".txt":
                loaded_docs = TextLoader(path).load()
            else:
                continue

            for d in loaded_docs:
                d.metadata["source"] = relative_path
                d.metadata["category"] = category
                docs.append(d)
        except Exception:
            print(f"INGEST ERROR: failed to load {path}")
            traceback.print_exc()

    return docs
        

def _chunk(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 900,
        chunk_overlap = 120
    )
    try:
        return splitter.split_documents(docs)
    except Exception:
        print(f"INGEST ERROR: chunking failed")
        traceback.print_exc()
        raise


INDEX_NAME = "hnsw_idx_or"  # index names are unique per schema; hnsw_idx belongs to the old table


def _chunk_ids(chunks: List[Document]) -> List[str]:
    """Stable ids (source + position), so re-ingesting updates rows instead of duplicating them."""
    return [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.metadata.get('source', '')}#{i}"))
        for i, c in enumerate(chunks)
    ]


async def _create_index(store) -> None:
    if await store.is_valid_index(INDEX_NAME):
        return
    index = HNSWIndex(
        name=INDEX_NAME,
        distance_strategy=DistanceStrategy.COSINE_DISTANCE,
        m=16,
        ef_construction=64,
    )
    await store.aapply_vector_index(index, concurrently=True)
    print("INGEST: vector index created")


async def run_ingest_async() -> dict:
    # loading/parsing files is blocking work, keep it off the event loop
    docs = await asyncio.to_thread(_load_docs)
    if not docs:
        raise RuntimeError(f"No documents found under '{DATA_DIR}'")
    chunks = _chunk(docs)

    store = await get_vector_store()
    await store.aadd_documents(chunks, ids=_chunk_ids(chunks))
    print(f"INGEST: {len(docs)} docs, {len(chunks)} chunks")
    await _create_index(store)

    return {"documents": len(docs), "chunks": len(chunks)}
