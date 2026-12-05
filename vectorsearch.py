import chromadb
import os
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from typing import List
import uuid
import array
from dotenv import load_dotenv
load_dotenv()

def _chroma(path: str | Path | None = None):
        db_path = path or os.getenv("CHROMA_PATH", "./chroma")
        return chromadb.PersistentClient(path=str(db_path))

def _embeddings():
    base = os.getenv("EMBED_MODEL_BASE_URL", "https://openrouter.ai/api/v1")
    model = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b:free")
    api_key = os.getenv("LLM_API_KEY")
    # check_embedding_ctx_length=False sends raw strings instead of token IDs,
    # which OpenRouter / Nvidia Nemotron embeddings require.
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base,
        check_embedding_ctx_length=False,
    )

class VectorStore:
    def __init__(self,path: str | Path | None = None):
            self.client = _chroma(path)
            self.embedding_model = _embeddings()

    def get_collection(self,collection_name)-> chromadb.Collection:
        return self.client.get_or_create_collection(collection_name,metadata={"hnsw:space": "cosine"})
          
    def search(self,collection_name,query,k=5):
        vec = self.embedding_model.embed_query(query)
        collection = self.get_collection(collection_name)
        result = collection.query(
              query_embeddings=[vec],
              n_results=k
        )
        return result
    
    def ingest(
            self,
            collection_name,
            ids:List[str],
            content:List[str],
            metadatas:List[dict]
            ):
        collection = self.get_collection(collection_name)
        embeddings = self.embedding_model.embed_documents(content)

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas
            )

    def delete_by_source(self, collection_name: str, filenames: List[str]):
        """Remove all existing vectors for the given source filenames."""
        if not filenames:
            return
        collection = self.get_collection(collection_name)
        if collection.count() == 0:
            return
        for filename in filenames:
            collection.delete(where={"source": filename})