"""Cache local question-réponse en SQLite.

Avant tout appel LLM, la question (normalisée, ou par similarité cosinus >
seuil sur son embedding) est cherchée dans ce cache : si elle est présente,
la réponse stockée est renvoyée sans appeler l'API. Chaque nouvelle paire
question-réponse y est enregistrée.
"""
from __future__ import annotations

import re
import sqlite3
import struct
import threading
import time
import unicodedata
from pathlib import Path


def normalize_question(question: str) -> str:
    """Normalisation pour la comparaison exacte : casse, accents, ponctuation."""
    q = unicodedata.normalize("NFKD", question)
    q = "".join(c for c in q if not unicodedata.combining(c))
    q = q.lower()
    q = re.sub(r"[^\w\s]", " ", q, flags=re.UNICODE)
    return re.sub(r"\s+", " ", q).strip()


def embedding_to_blob(embedding: list[float]) -> bytes:
    return struct.pack(f"{len(embedding)}f", *embedding)


def blob_to_embedding(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class QaCache:
    """Cache persistant des questions déjà posées et de leurs réponses."""

    def __init__(self, db_path: Path):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False : endpoints FastAPI sync dans un threadpool.
        self._db = sqlite3.connect(str(self._path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            # Le cache est jetable : on recrée la table si l'ancien schéma
            # (avec colonne "sources") est présent.
            cols = [r[1] for r in self._db.execute("PRAGMA table_info(qa_cache)")]
            if cols and "sources" in cols:
                self._db.execute("DROP TABLE qa_cache")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS qa_cache (
                    question_norm TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    answer TEXT NOT NULL,
                    level TEXT NOT NULL,
                    created_at REAL NOT NULL
                )"""
            )
            self._db.commit()

    def lookup_exact(self, question: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT question, answer, level FROM qa_cache "
                "WHERE question_norm = ?",
                (normalize_question(question),),
            ).fetchone()
        if not row:
            return None
        return {"question": row[0], "answer": row[1], "level": row[2]}

    def lookup_similar(self, question: str, embedding: list[float],
                       threshold: float) -> dict | None:
        """Cherche une question sémantiquement très proche (cosinus >= seuil)."""
        best: tuple[float, dict] | None = None
        with self._lock:
            rows = self._db.execute(
                "SELECT question_norm, question, embedding, answer, level "
                "FROM qa_cache"
            ).fetchall()
        for norm, q, blob, answer, level in rows:
            sim = cosine(embedding, blob_to_embedding(blob))
            if sim >= threshold and (best is None or sim > best[0]):
                best = (sim, {"question": q, "answer": answer, "level": level})
        return best[1] if best else None

    def lookup(self, question: str, embedding: list[float],
               threshold: float) -> dict | None:
        """Exact d'abord, puis similarité sémantique."""
        hit = self.lookup_exact(question)
        if hit is None:
            hit = self.lookup_similar(question, embedding, threshold)
        return hit

    def store(self, question: str, embedding: list[float], answer: str,
              level: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO qa_cache "
                "(question_norm, question, embedding, answer, level, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (normalize_question(question), question, embedding_to_blob(embedding),
                 answer, level, time.time()),
            )
            self._db.commit()

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM qa_cache").fetchone()[0]

    def close(self) -> None:
        self._db.close()
