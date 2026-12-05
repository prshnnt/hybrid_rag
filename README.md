# Hybrid RAG

Hybrid Retrieval-Augmented Generation over local PDFs with Laya decision routing, OpenRouter embeddings and reranking, MongoDB + ChromaDB storage, BM25 lexical ranking, OpenRouter summarization, and a Tkinter desktop UI.

## Stack

- **Decision Routing**: `laya` (`Router(preload=True)`) in `decision.py` — classifies query intent (`factual_lookup`, `summarization`, `comparison`, `general_chat`) and routes retrieval/reranking.
- **PDF Parsing & Chunking**: `OpenDataLoaderPDFLoader` (`document_parser.py`, `ingestion.py`) — extracts markdown pages with metadata (`filename`, `file_uri`, `page`, `start_line`, `start_char`, `chunk_length`, `chunk_id`).
- **Embeddings**: OpenRouter `nvidia/nemotron-3.5-embed-1b:free` via `OpenAIEmbeddings(..., check_embedding_ctx_length=False)` (`vectorsearch.py`).
- **Vector Store & Document Store**: ChromaDB (`./chroma/`, cosine HNSW) for vectors/metadata and MongoDB (`rag_db.document_chunks`) for chunk content and source metadata (`db.py`, `ingestion.py`).
- **Hybrid Reranking**: `bm25s` lexical ranking (`indexsearch.py`) followed by OpenRouter `nvidia/nemotron-3.5-rerank-8b:free` (`/api/v1/rerank`) with automatic fallback to BM25 (`reranker.py`).
- **Summarization & Citations**: OpenRouter `openrouter/free` (`summarizer.py`) with inline `[n]` text citations and clickable `file://` links (`#page=<page>`).
- **UI**: Tkinter dialog (`main.py`) for prompting, routing status, answers, and clickable citations.

## Prerequisites

- Python 3.14+ and [`uv`](https://docs.astral.sh/uv/)
- MongoDB running locally (default `mongodb://localhost:27017/`)
- OpenRouter API key

## Environment Variables (`.env`)

```env
CHROMA_PATH=./chroma/
DEFAULT_COLLECTION=test
MONGO_URI=mongodb://localhost:27017/
# Optional: persist BM25 index between queries (empty = rebuild per query)
# BM25_INDEX_PATH=./bm25_index.pkl

LLM_API_KEY=your_openrouter_api_key
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openrouter/free
EMBED_MODEL_BASE_URL=https://openrouter.ai/api/v1
EMBED_MODEL=nvidia/nemotron-3.5-embed-1b:free
RERANK_MODEL=nvidia/nemotron-3.5-rerank-8b:free
```

## Setup & Usage

1. **Install dependencies**
   ```bash
   uv sync
   ```

2. **Ingest PDFs** (place PDFs in `./docs/pdfs/`):
   ```bash
   uv run python ingestion.py
   ```
   By default (`replace=True`), re-ingesting a file deletes all previous chunks for that file from both MongoDB and ChromaDB before inserting the new chunks. With `replace=False`, already-ingested files are skipped.

3. **Run the Tkinter Assistant**
   ```bash
   uv run main.py
   ```

4. **Programmatic Search / Query**
   ```python
   from main import ask
   from reranker import search

   chunks = search("What does Article 14 guarantee?", k=10)
   result = ask("Summarize Article 14")
   print(result["answer"])
   ```

## Project Structure

- `main.py` — `ask()` pipeline entrypoint and `HybridRAGDialog` Tkinter UI
- `decision.py` — Laya `Router(preload=True)` intent and retrieval/rerank routing
- `ingestion.py` — PDF ingestion, chunk metadata extraction, MongoDB + ChromaDB persistence
- `document_parser.py` — `OpenDataLoaderPDFLoader` PDF-to-markdown wrapper
- `vectorsearch.py` — ChromaDB `VectorStore` with OpenRouter embeddings and `delete_by_source()`
- `indexsearch.py` — `bm25s` lexical search wrapper
- `reranker.py` — Hybrid retrieval (`search()`) with BM25 + OpenRouter `/rerank`
- `summarizer.py` — `openrouter/free` summarization and citation formatting
- `db.py` — MongoDB client and collection helpers
