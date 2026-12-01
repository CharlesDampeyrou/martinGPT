"""Observabilité : log SQLite des requêtes et totaux du jour.

Chaque requête est loggée avec : niveau utilisé (1 / 2 / cache), modèle,
usage (prompt_tokens, cached_tokens, completion_tokens), coût estimé en EUR
et la reformulation éventuelle de la question. ``today_stats()`` agrège les
totaux du jour courant (UTC), affiché par l'endpoint /stats et scripts/stats.py.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import estimate_cost_eur

_SCHEMA = """CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    day TEXT NOT NULL,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    reformulated TEXT,
    level TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_eur REAL NOT NULL DEFAULT 0.0
)"""


class QueryLog:
    def __init__(self, db_path: Path):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False : les endpoints FastAPI sync tournent dans un
        # threadpool ; un verrou sérialise les écritures.
        self._db = sqlite3.connect(str(self._path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(_SCHEMA)
            self._db.commit()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def log(self, *, session_id: str, question: str, reformulated: str | None,
            level: str, calls: list[dict] | None = None) -> None:
        """Logge une requête utilisateur.

        ``calls`` = appels LLM effectués pour cette requête, chacun
        ``{"model", "prompt_tokens", "cached_tokens", "completion_tokens"}``
        (reformulation + niveau 1 + éventuel niveau 2). Les totaux et le coût
        estimé sont agrégés sur une seule ligne.
        """
        calls = calls or []
        prompt = sum(c.get("prompt_tokens", 0) for c in calls)
        cached = sum(c.get("cached_tokens", 0) for c in calls)
        completion = sum(c.get("completion_tokens", 0) for c in calls)
        cost = sum(
            estimate_cost_eur(c.get("model", ""), c.get("prompt_tokens", 0),
                              c.get("cached_tokens", 0),
                              c.get("completion_tokens", 0))
            for c in calls
        )
        models = ",".join(sorted({c.get("model", "") for c in calls}))
        with self._lock:
            self._db.execute(
                "INSERT INTO query_log (ts, day, session_id, question, reformulated, "
                "level, model, prompt_tokens, cached_tokens, completion_tokens, cost_eur) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), self._today(), session_id, question, reformulated,
                 level, models, prompt, cached, completion, cost),
            )
            self._db.commit()

    def today_stats(self, day: str | None = None) -> dict:
        day = day or self._today()
        with self._lock:
            rows = self._db.execute(
                "SELECT level, COUNT(*), SUM(prompt_tokens), SUM(cached_tokens), "
                "SUM(completion_tokens), SUM(cost_eur) FROM query_log WHERE day = ? "
                "GROUP BY level ORDER BY level",
                (day,),
            ).fetchall()
            by_level = {
                level: {"requests": n, "prompt_tokens": pt, "cached_tokens": ct,
                        "completion_tokens": out, "cost_eur": cost}
                for level, n, pt, ct, out, cost in rows
            }
            total = self._db.execute(
                "SELECT COUNT(*), SUM(prompt_tokens), SUM(cached_tokens), "
                "SUM(completion_tokens), SUM(cost_eur) FROM query_log WHERE day = ?",
                (day,),
            ).fetchone()
        return {
            "day": day,
            "requests": total[0],
            "prompt_tokens": total[1] or 0,
            "cached_tokens": total[2] or 0,
            "completion_tokens": total[3] or 0,
            "cost_eur": round(total[4] or 0.0, 6),
            "by_level": by_level,
        }

    def close(self) -> None:
        self._db.close()
