import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ingestion import DocumentChunk

load_dotenv()

DEFAULT_LLM_MODEL = "openrouter/free"
DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    """Create a ChatOpenAI client configured for OpenRouter."""
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise ValueError("LLM_API_KEY is not set in environment")

    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
        temperature=temperature,
    )


def _chunk_file_link(chunk: DocumentChunk) -> str:
    uri = chunk.source.file_uri or Path(chunk.source.path).resolve().as_uri()
    return f"{uri}#page={chunk.source.page}"


def _format_context(chunks: List[DocumentChunk]) -> str:
    sections = []
    for idx, chunk in enumerate(chunks, start=1):
        src = chunk.source
        length = src.chunk_length or len(chunk.content)
        link = _chunk_file_link(chunk)
        sections.append(
            f"[{idx}] File: {src.filename} | Page: {src.page} | "
            f"Line: {src.start_line} | Char: {src.start_char} | Length: {length} | "
            f"Link: {link}\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(sections)


def format_citations(chunks: List[DocumentChunk]) -> str:
    """Format retrieved chunks as a clean citation list with text excerpts and file links."""
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        src = chunk.source
        length = src.chunk_length or len(chunk.content)
        link = _chunk_file_link(chunk)
        excerpt = " ".join(chunk.content.strip().split())
        if len(excerpt) > 160:
            excerpt = excerpt[:157] + "..."
        lines.append(
            f"[{idx}] [{src.filename}]({link}) "
            f"(page {src.page}, line {src.start_line}, char {src.start_char}, len {length})\n"
            f"    \"{excerpt}\""
        )
    return "\n".join(lines)


def summarize(query: str, chunks: List[DocumentChunk], intent: str = "summarization") -> str:
    """Summarize retrieved document chunks into a grounded answer with inline text citations."""
    if not chunks:
        return "No relevant documents were found in the knowledge base."

    llm = get_llm()
    context = _format_context(chunks)
    messages = [
        SystemMessage(
            content=(
                "You are a concise, accurate RAG assistant. Answer and summarize using only "
                "the provided context excerpts. For every factual claim, cite the source inline "
                "using [number] and quote a brief exact phrase from the source text in quotation "
                "marks. Include a final 'Sources' section only if helpful, or keep inline citations "
                "clear. If the context does not contain the answer, say so clearly."
            )
        ),
        HumanMessage(
            content=(
                f"Query intent: {intent}\n"
                f"Question: {query}\n\n"
                f"Retrieved context:\n{context}"
            )
        ),
    ]
    response = llm.invoke(messages)
    return str(response.content)


def answer_direct(query: str) -> str:
    """Respond directly via openrouter/free when Laya routes the query as general chat."""
    llm = get_llm()
    response = llm.invoke([HumanMessage(content=query)])
    return str(response.content)
