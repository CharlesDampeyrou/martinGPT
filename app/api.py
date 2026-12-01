"""API JSON du chatbot, déployable seule sur un serveur cloud.

Entrée indépendante du site : aucune page HTML, aucun cookie de session.
Le site client (ex. le site perso) gère lui-même la conversation et envoie
l'historique des messages à chaque requête.

Lancement local : `uvicorn app.api:app --reload`
Déploiement cloud : profil docker `api` (voir docker-compose.yml).
Documentation : section « API publique » du README.
"""
from __future__ import annotations

import secrets
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.config import get_settings
from app.deps import build_pipeline
from app.observability import QueryLog
from app.rag.pipeline import RagPipeline
from app.rag.qa_cache import QaCache
from app.rag.store import VectorStore
from app.ratelimit import SlidingWindowRateLimiter


class ChatMessage(BaseModel):
    """Un tour d'historique envoyé par le client."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Corps de POST /api/chat."""

    question: str
    # Historique de la conversation, géré côté client. Le dernier échange
    # n'en fait pas partie : c'est `question`.
    history: list[ChatMessage] = Field(default_factory=list)
    # Identifiant de conversation choisi par le client (stable par fil de
    # discussion) : il sert de prompt_cache_key. Vide = session anonyme
    # générée à la volée.
    session_id: str = ""

    @field_validator("question")
    @classmethod
    def question_non_vide(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question vide")
        return v

    @field_validator("session_id")
    @classmethod
    def session_id_bornee(cls, v: str) -> str:
        return v.strip()[:64]


class ChatResponse(BaseModel):
    """Réponse de POST /api/chat."""

    answer: str
    level: str  # "1", "2" ou "cache"
    reformulated: str | None = None
    sources: list[str] = []  # sections de la thèse utilisées (niveau 1)


def create_api(pipeline: RagPipeline | None = None,
               api_token: str | None = None,
               allowed_origins: str | None = None,
               rate_limit_max: int | None = None,
               rate_limit_window_s: int | None = None) -> FastAPI:
    """Fabrique l'application API.

    `pipeline` permet d'injecter un pipeline simulé (tests) ; sinon il est
    construit paresseusement à la première requête, comme pour le site.
    """
    settings = get_settings()
    token = settings.api_token if api_token is None else api_token
    origins = settings.api_allowed_origins if allowed_origins is None else allowed_origins

    app = FastAPI(title="martinGPT API", docs_url="/docs", redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    store = VectorStore(settings)
    limiter = SlidingWindowRateLimiter(
        settings.rate_limit_max if rate_limit_max is None else rate_limit_max,
        settings.rate_limit_window_s if rate_limit_window_s is None else rate_limit_window_s,
    )
    qa_cache = QaCache(settings.cache_db)
    query_log = QueryLog(settings.cache_db)
    state = {"pipeline": pipeline}

    def get_pipeline() -> RagPipeline:
        if state["pipeline"] is None:
            state["pipeline"] = build_pipeline(settings, store, qa_cache, query_log)
        return state["pipeline"]

    def check_token(authorization: str | None = Header(default=None)) -> None:
        """Si API_TOKEN est renseigné, exige `Authorization: Bearer <token>`."""
        if token and authorization != f"Bearer {token}":
            raise HTTPException(
                status_code=401, detail="Jeton API absent ou invalide."
            )

    def client_ip(request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for")
        return fwd.split(",")[0].strip() if fwd else request.client.host

    @app.get("/health")
    def health() -> dict:
        """Sonde de disponibilité (publique) : statut + index construit ?"""
        return {"status": "ok", "indexed_chunks": store.count()}

    @app.get("/api/stats", dependencies=[Depends(check_token)])
    def stats(day: str | None = None) -> dict:
        """Totaux du jour (UTC) : requêtes par niveau, tokens, coût estimé."""
        return query_log.today_stats(day)

    @app.post("/api/chat", response_model=ChatResponse,
              dependencies=[Depends(check_token)])
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        if not limiter.allow(client_ip(request)):
            raise HTTPException(
                status_code=429,
                detail="Trop de questions à la suite, réessayez dans une minute.",
            )
        history = [m.model_dump() for m in body.history]
        session_id = body.session_id or secrets.token_urlsafe(8)
        try:
            exchange = get_pipeline().answer(
                body.question, history, session_id=session_id
            )
        except RuntimeError as exc:
            # Clé API absente ou problème de configuration.
            raise HTTPException(status_code=500, detail=str(exc))
        except Exception:
            raise HTTPException(
                status_code=502,
                detail="Erreur lors de l'appel au modèle, réessayez.",
            )
        return ChatResponse(
            answer=exchange.answer,
            level=exchange.level,
            reformulated=exchange.reformulated,
            sources=exchange.sources,
        )

    return app


app = create_api()
