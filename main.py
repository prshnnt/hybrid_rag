from pathlib import Path
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
from typing import Any, Dict
import webbrowser

from decision import decide, get_router
from reranker import search
from summarizer import answer_direct, format_citations, summarize


def ask(query: str, k: int = 10, preload_router: bool = True) -> Dict[str, Any]:
    """Route a query with Laya, retrieve & rerank if needed, and summarize with OpenRouter."""
    routing = decide(query, preload=preload_router)

    if not routing["needs_retrieval"]:
        return {
            "query": query,
            "routing": routing,
            "chunks": [],
            "citations": "",
            "answer": answer_direct(query),
        }

    chunks = search(query=query, k=k, use_rerank=routing["needs_rerank"])
    answer = summarize(query=query, chunks=chunks, intent=routing["query_intent"])
    citations = format_citations(chunks)
    return {
        "query": query,
        "routing": routing,
        "chunks": chunks,
        "citations": citations,
        "answer": answer,
    }


class HybridRAGDialog:
    """Tkinter dialog for prompting, routing, and viewing cited RAG answers."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Hybrid RAG Assistant")
        self.root.geometry("860x660")
        self.root.minsize(640, 480)
        self._link_counter = 0

        self._build_ui()
        self._preload_router_async()

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        # Header & status
        header = ttk.Frame(container)
        header.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(
            header,
            text="Hybrid RAG (Laya Router + Nemotron + OpenRouter)",
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Loading Laya router...")
        ttk.Label(
            header,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        # Prompt input row
        input_frame = ttk.Frame(container)
        input_frame.pack(fill=tk.X, pady=(0, 10))

        self.query_entry = ttk.Entry(input_frame, font=("Segoe UI", 10))
        self.query_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.query_entry.bind("<Return>", self._on_submit)
        self.query_entry.focus_set()

        self.ask_btn = ttk.Button(input_frame, text="Ask", command=self._on_submit)
        self.ask_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(input_frame, text="Clear", command=self._clear_output).pack(side=tk.LEFT)

        # Output area
        self.output = scrolledtext.ScrolledText(
            container,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            padx=10,
            pady=10,
            state=tk.DISABLED,
        )
        self.output.pack(fill=tk.BOTH, expand=True)

        self.output.tag_configure("heading", font=("Segoe UI", 10, "bold"), foreground="#1f4e79")
        self.output.tag_configure("route", font=("Consolas", 9), foreground="#555555")
        self.output.tag_configure("error", font=("Segoe UI", 10), foreground="#b00020")
        self.output.tag_configure("quote", font=("Segoe UI", 9, "italic"), foreground="#333333")

    def _preload_router_async(self):
        def worker():
            try:
                get_router(preload=True)
                self.root.after(0, lambda: self.status_var.set("Ready"))
            except Exception as exc:
                self.root.after(0, lambda: self.status_var.set(f"Router load error: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _clear_output(self):
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.configure(state=tk.DISABLED)

    def _append_text(self, text: str, tag: str | None = None):
        self.output.configure(state=tk.NORMAL)
        if tag:
            self.output.insert(tk.END, text, tag)
        else:
            self.output.insert(tk.END, text)
        self.output.see(tk.END)
        self.output.configure(state=tk.DISABLED)

    def _append_link(self, label: str, uri: str):
        self._link_counter += 1
        tag = f"link_{self._link_counter}"
        self.output.configure(state=tk.NORMAL)
        self.output.tag_configure(tag, foreground="#0b57d0", underline=True)
        self.output.tag_bind(tag, "<Button-1>", lambda _e, target=uri: webbrowser.open(target))
        self.output.tag_bind(tag, "<Enter>", lambda _e: self.output.configure(cursor="hand2"))
        self.output.tag_bind(tag, "<Leave>", lambda _e: self.output.configure(cursor=""))
        self.output.insert(tk.END, label, tag)
        self.output.configure(state=tk.DISABLED)

    def _on_submit(self, _event=None):
        query = self.query_entry.get().strip()
        if not query:
            return

        self.query_entry.delete(0, tk.END)
        self.ask_btn.configure(state=tk.DISABLED)
        self.status_var.set("Thinking...")
        self._append_text(f"Q: {query}\n", "heading")

        def worker():
            try:
                result = ask(query)
                self.root.after(0, lambda: self._render_result(result))
            except Exception as exc:
                self.root.after(0, lambda: self._render_error(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _render_result(self, result: Dict[str, Any]):
        routing = result["routing"]
        self._append_text(
            f"[Route] intent={routing['query_intent']} "
            f"(conf={routing['intent_confidence']:.2f}) | "
            f"retrieve={routing['needs_retrieval']} | "
            f"rerank={routing['needs_rerank']}\n\n",
            "route",
        )
        self._append_text("Answer:\n", "heading")
        self._append_text(f"{result['answer']}\n\n")

        chunks = result.get("chunks", [])
        if chunks:
            self._append_text("Citations:\n", "heading")
            for idx, chunk in enumerate(chunks, start=1):
                src = chunk.source
                length = src.chunk_length or len(chunk.content)
                uri = src.file_uri or Path(src.path).resolve().as_uri()
                link = f"{uri}#page={src.page}"
                excerpt = " ".join(chunk.content.strip().split())
                if len(excerpt) > 180:
                    excerpt = excerpt[:177] + "..."

                self._append_text(f"[{idx}] ")
                self._append_link(src.filename, link)
                self._append_text(
                    f" (page {src.page}, line {src.start_line}, "
                    f"char {src.start_char}, len {length})\n"
                )
                self._append_text(f'    "{excerpt}"\n', "quote")
            self._append_text("\n")

        self._append_text("-" * 72 + "\n\n", "route")
        self.status_var.set("Ready")
        self.ask_btn.configure(state=tk.NORMAL)

    def _render_error(self, exc: Exception):
        self._append_text(f"Error: {exc}\n\n", "error")
        self.status_var.set("Error")
        self.ask_btn.configure(state=tk.NORMAL)


def main():
    root = tk.Tk()
    HybridRAGDialog(root)
    root.mainloop()


if __name__ == "__main__":
    main()
