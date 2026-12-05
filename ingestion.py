from document_parser import Convert, document_to_lists
from db import get_client, DEFAULT_DB, DEFAULT_COLLECTION
from vectorsearch import VectorStore

import os
from pathlib import Path
from dotenv import load_dotenv

from datetime import datetime, timezone
from pymongo.errors import BulkWriteError
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()


class Source(BaseModel):
    filename: str
    path: str
    file_uri: str = ""
    page: int
    start_line: int = 1
    start_char: int = 0
    chunk_length: int = 0


class DocumentChunk(BaseModel):
    id: str = Field(alias="_id")
    document_id: str
    content: str
    source: Source
    chunk_id: int
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    model_config = ConfigDict(
        populate_by_name=True
    )


def ingest_pdfs(docs_path: str, replace: bool = True):

    print("Loading VectorStore....")
    vector_store = VectorStore()
    print("Loaded VectorStore.")

    collection_name = os.environ.get(
        "DEFAULT_COLLECTION",
        "test"
    )

    print("Loading Documents....")
    docs = Convert.langchain_load_pdf(
        path=docs_path,
        format="markdown"
    )
    print("Loaded Documents.")

    base_path = Path(docs_path).resolve()

    ids = []
    # MongoDB documents for ingestion
    mongo_documents = []
    source_paths = set()
    filtered_docs = []

    char_cursor: dict[str, int] = {}
    line_cursor: dict[str, int] = {}
    page_chunk_counter: dict[tuple[str, int], int] = {}

    # Check already-ingested files if replace=False
    existing_sources: set[str] = set()
    if not replace:
        candidate_sources = {str(doc.metadata["source"]) for doc in docs}
        if candidate_sources:
            with get_client() as client:
                col = client[DEFAULT_DB][DEFAULT_COLLECTION]
                existing_sources = set(
                    col.distinct(
                        "source.filename",
                        {"source.filename": {"$in": list(candidate_sources)}},
                    )
                )

    for doc in docs:
        source = str(doc.metadata["source"])
        filename = Path(source).name
        if not replace and source in existing_sources:
            continue

        page = int(doc.metadata.get("page", 1))
        if "chunk_id" in doc.metadata:
            chunk_id = int(doc.metadata["chunk_id"])
        else:
            chunk_id = page_chunk_counter.get((source, page), 0)
            page_chunk_counter[(source, page)] = chunk_id + 1

        start_char = char_cursor.get(source, 0)
        start_line = line_cursor.get(source, 1)
        chunk_length = len(doc.page_content)

        char_cursor[source] = start_char + chunk_length
        line_cursor[source] = start_line + doc.page_content.count("\n") + 1

        file_path = base_path if base_path.is_file() else (base_path / filename)
        file_uri = file_path.as_uri()

        # Enrich metadata stored in ChromaDB
        doc.metadata.update({
            "filename": filename,
            "file_uri": file_uri,
            "page": page,
            "start_line": start_line,
            "start_char": start_char,
            "chunk_length": chunk_length,
            "chunk_id": chunk_id,
        })

        # ID format is load-bearing for dedup + external references.
        # Do not change without coordinating a full reindex.
        doc_id = (
            f"{source}"
            f"_page{page}"
            f"_chunk_{chunk_id}"
        )

        ids.append(doc_id)
        source_paths.add(source)
        filtered_docs.append(doc)

        document_chunk = DocumentChunk(
            id=doc_id,
            document_id=source,
            content=doc.page_content,
            source=Source(
                filename=filename,
                path=str(file_path),
                file_uri=file_uri,
                page=page,
                start_line=start_line,
                start_char=start_char,
                chunk_length=chunk_length,
            ),
            chunk_id=chunk_id,
        )

        # Convert Pydantic model -> MongoDB document
        mongo_documents.append(
            document_chunk.model_dump(
                by_alias=True
            )
        )

    if not filtered_docs:
        print("No new documents to ingest.")
        return

    content, metadatas = document_to_lists(filtered_docs)

    print("Saving Documents to MongoDB....")
    with get_client() as client:
        db = client[DEFAULT_DB]
        collection = db[DEFAULT_COLLECTION]

        if replace and source_paths:
            deleted = collection.delete_many(
                {"source.filename": {"$in": list(source_paths)}}
            )
            print(f"Deleted {deleted.deleted_count} existing chunks from MongoDB for re-ingest.")

        if mongo_documents:
            try:
                collection.insert_many(
                    mongo_documents,
                    ordered=False
                )
            except BulkWriteError as e:
                # Only reachable when replace=False and a duplicate _id appears.
                skipped = len(e.details.get("writeErrors", []))
                print(f"insert_many: {skipped} duplicates skipped.")

    print("Saved Documents to MongoDB.")

    print("Ingesting Documents into VectorStore....")
    if replace and source_paths:
        vector_store.delete_by_source(collection_name, list(source_paths))
    vector_store.ingest(
        collection_name=collection_name,
        ids=ids,
        content=content,
        metadatas=metadatas
    )
    print("Ingested Documents.")


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    ingest_pdfs("./docs/pdfs/")