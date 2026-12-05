from vectorsearch import VectorStore
from indexsearch import IndexSearch
from db import get_client, DEFAULT_DB, DEFAULT_COLLECTION
from ingestion import DocumentChunk
from typing import List
from pathlib import Path
import os
import httpx
from dotenv import load_dotenv
load_dotenv()

BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "")
DEFAULT_RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b:free"


def rerank_documents(
    query: str,
    documents: List[str],
    top_n: int | None = None,
) -> List[int]:
    """Rerank candidate document texts via OpenRouter and return ordered indices."""
    if not documents:
        return []

    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise ValueError("LLM_API_KEY is not set in environment")

    base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    model = os.getenv("RERANK_MODEL", DEFAULT_RERANK_MODEL)

    payload: dict = {
        "model": model,
        "query": query,
        "documents": documents,
    }
    if top_n is not None:
        payload["top_n"] = top_n

    response = httpx.post(
        f"{base_url}/rerank",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=30.0,
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    return [item["index"] for item in results if 0 <= item.get("index", -1) < len(documents)]


def search(query: str, k: int = 10, use_rerank: bool = True) -> List[DocumentChunk]:
    vectorstore = VectorStore()

    collection_name = os.environ.get(
        "DEFAULT_COLLECTION",
        "test"
    )

    # Vector search
    results = vectorstore.search(
        collection_name=collection_name,
        query=query,
        k=k
    )

    ids = results["ids"][0]

    if not ids:
        return []

    # MongoDB
    with get_client() as client:
        db = client[DEFAULT_DB]
        collection = db[DEFAULT_COLLECTION]

        mongo_docs = collection.find({
            "_id": {
                "$in": ids
            }
        })

        docs = [
            DocumentChunk.model_validate(doc)
            for doc in mongo_docs
        ]

    docs_by_id = {
        doc.id: doc
        for doc in docs
    }

    ordered_docs = [
        docs_by_id[chunk_id]
        for chunk_id in ids
        if chunk_id in docs_by_id
    ]

    if not ordered_docs:
        return []

    # Lexical BM25 reranking
    texts = [
        doc.content
        for doc in ordered_docs
    ]

    index_path = Path(BM25_INDEX_PATH) if BM25_INDEX_PATH else None
    if index_path and index_path.exists():
        indexsearch = IndexSearch.load(str(index_path))
    else:
        indexsearch = IndexSearch()
        indexsearch.index(texts)
        if index_path:
            indexsearch.save(str(index_path))

    index_ids = indexsearch.search(query, k=min(k, len(ordered_docs)))

    bm25_docs = [
        ordered_docs[i]
        for i in index_ids.documents[0]
    ]

    # Neural rerank via OpenRouter (nvidia/nemotron-3.5-rerank-8b:free)
    if use_rerank and os.getenv("LLM_API_KEY"):
        try:
            rerank_indices = rerank_documents(
                query=query,
                documents=[doc.content for doc in bm25_docs],
                top_n=min(k, len(bm25_docs)),
            )
            if rerank_indices:
                return [bm25_docs[i] for i in rerank_indices]
        except Exception as exc:
            print(f"OpenRouter rerank failed, falling back to BM25 order: {exc}")

    return bm25_docs