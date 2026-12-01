"""Construction partagée du pipeline RAG (site et API)."""
from __future__ import annotations

from app.config import Settings
from app.observability import QueryLog
from app.rag.pipeline import RagPipeline
from app.rag.qa_cache import QaCache
from app.rag.store import VectorStore


def build_pipeline(settings: Settings, store: VectorStore,
                   qa_cache: QaCache, query_log: QueryLog) -> RagPipeline:
    """Pipeline RAG par défaut, créé paresseusement (clé API requise)."""
    from app.mistral_client import MistralClient

    return RagPipeline(store, MistralClient(settings), settings,
                       qa_cache=qa_cache, query_log=query_log)
