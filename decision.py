import os
import warnings
from typing import Any, Dict

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings(
    "ignore",
    message=r"laya: this checkpoint ships invalid temperatures.*",
    category=RuntimeWarning,
)

from laya import Router

_router: Router | None = None

RAG_DECISION_QUESTIONS: Dict[str, Any] = {
    "needs_retrieval": {
        "type": "noul",
        "instructions": "Does this user query require searching the local PDF knowledge base for specific facts or document content?",
    },
    "needs_rerank": {
        "type": "noul",
        "instructions": "Is this query specific or multi-part enough that neural reranking of retrieved chunks will improve accuracy?",
    },
    "query_intent": {
        "type": "choice",
        "instructions": "What is the primary intent of this user query?",
        "criteria": {
            "factual_lookup": "asks for a specific fact, rule, section, or definition",
            "summarization": "asks for an overview, summary, or explanation of a topic",
            "comparison": "asks to compare, contrast, or evaluate multiple items",
            "general_chat": "greeting, small talk, or non-document conversational prompt",
        },
    },
}


def get_router(preload: bool = True) -> Router:
    """Return a cached Laya Router instance, preloading checkpoints by default."""
    global _router
    if _router is None:
        _router = Router(preload=preload)
    return _router


def decide(query: str, preload: bool = True, threshold: float = 0.5) -> Dict[str, Any]:
    """Run Laya System-1 decision routing on a user query."""
    router = get_router(preload=preload)
    result = router.predict({"query": query}, RAG_DECISION_QUESTIONS)
    answers = result.get("answers", {})

    retrieval_prob = float(answers.get("needs_retrieval", {}).get("noul", 1.0))
    rerank_prob = float(answers.get("needs_rerank", {}).get("noul", 1.0))
    intent_info = answers.get("query_intent", {})
    intent = intent_info.get("choice", "factual_lookup")

    return {
        "needs_retrieval": intent != "general_chat" or retrieval_prob >= threshold,
        "retrieval_score": retrieval_prob,
        "needs_rerank": intent in {"factual_lookup", "summarization", "comparison"} or rerank_prob >= threshold,
        "rerank_score": rerank_prob,
        "query_intent": intent,
        "intent_confidence": float(intent_info.get("confidence", 0.0)),
        "raw": result,
    }
