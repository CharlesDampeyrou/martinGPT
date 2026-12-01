"""Mémoire de conversation en mémoire, cléée par identifiant de session.

Limité en taille (borné en sessions et en tours) : suffisant pour un site
perso, et facile à remplacer par Redis plus tard.
"""
from __future__ import annotations

from collections import OrderedDict


class ChatHistory:
    """Stocke les tours de dialogue {question, réponse, niveau}."""

    def __init__(self, max_turns: int, max_sessions: int = 500):
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, list[dict]] = OrderedDict()

    def get_turns(self, session_id: str) -> list[dict]:
        """Tours de la session, du plus ancien au plus récent (affichage)."""
        return list(self._sessions.get(session_id, []))

    def get_messages(self, session_id: str) -> list[dict[str, str]]:
        """Historique au format messages du LLM (sans le tour en cours)."""
        turns = self._sessions.get(session_id, [])
        messages = []
        for turn in turns:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})
        return messages

    def clear(self, session_id: str) -> None:
        """Oublie la conversation d'une session (bouton « Nouvelle conversation »)."""
        self._sessions.pop(session_id, None)

    def add(self, session_id: str, question: str, answer: str,
            level: str = "1") -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = []
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)  # évince la plus ancienne
        turns = self._sessions[session_id]
        turns.append({"question": question, "answer": answer, "level": level})
        del turns[: len(turns) - self._max_turns]
