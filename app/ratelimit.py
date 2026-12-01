"""Anti-abus minimal : fenêtre glissante en mémoire, par IP.

Conçu pour un déploiement mono-serveur (VPS OVH). Suffisant pour protéger
l'API Mistral des abus occasionnels ; à remplacer par Redis si le site
grandit en plusieurs instances.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self._max = max_requests
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        """Retourne True si la requête est autorisée."""
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self._max:
            return False
        hits.append(now)
        return True
