"""Base vectorielle ChromaDB : persistance et recherche des chunks."""
from __future__ import annotations

from dataclasses import dataclass

import chromadb

from app.config import Settings


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict
    distance: float


class VectorStore:
    """Collection Chroma persistante contenant les chunks de la thèse."""

    def __init__(self, settings: Settings):
        self._settings = settings
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Vide la collection (les embeddings seront recalculés)."""
        client = chromadb.PersistentClient(path=str(self._settings.chroma_dir))
        try:
            client.delete_collection(self._settings.collection_name)
        except Exception:
            pass
        self._collection = client.get_or_create_collection(
            name=self._settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids: list[str], texts: list[str],
               embeddings: list[list[float]], metadatas: list[dict]) -> None:
        self._collection.upsert(
            ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
        )

    def query(self, embedding: list[float], top_k: int,
              where: dict | None = None) -> list[RetrievedChunk]:
        result = self._collection.query(
            query_embeddings=[embedding], n_results=top_k, where=where
        )
        chunks = []
        for doc_id, text, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            meta = {**(meta or {}), "id": doc_id}
            chunks.append(RetrievedChunk(text=text, metadata=meta, distance=dist))
        return chunks

    def query_type(self, embedding: list[float], top_k: int,
                   doc_type: str) -> list[RetrievedChunk]:
        """Recherche restreinte à un type de document (chunk, resume_...)."""
        return self.query(embedding, top_k, where={"doc_type": doc_type})

    def get_by_type(self, doc_type: str) -> list[RetrievedChunk]:
        """Tous les documents d'un type (ex. resume_global), sans requête."""
        result = self._collection.get(where={"doc_type": doc_type})
        chunks = []
        for text, meta in zip(result["documents"], result["metadatas"]):
            chunks.append(RetrievedChunk(text=text, metadata=meta, distance=0.0))
        return chunks

    def count_type(self, doc_type: str) -> int:
        return len(self._collection.get(where={"doc_type": doc_type})["ids"])
