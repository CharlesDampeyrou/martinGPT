"""Application FastAPI : pages du site + endpoint du chatbot.

Interface volontairement sans JavaScript : formulaire HTML classique,
rechargement complet de la page, contexte de conversation porté par un
cookie HttpOnly.

Lancement local : `uvicorn app.main:app --reload`
"""
from __future__ import annotations

import secrets

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.chat_history import ChatHistory
from app.config import BASE_DIR, get_settings
from app.deps import build_pipeline
from app.observability import QueryLog
from app.rag.pipeline import RagPipeline
from app.rag.qa_cache import QaCache
from app.rag.store import VectorStore
from app.ratelimit import SlidingWindowRateLimiter

SESSION_COOKIE = "martingpt_session"


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="martinGPT")

    templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
    app.mount(
        "/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static"
    )

    # Le pipeline est créé paresseusement : les pages doivent rester
    # accessibles même sans clé API ou index construit.
    store = VectorStore(settings)
    pipeline: RagPipeline | None = None
    limiter = SlidingWindowRateLimiter(
        settings.rate_limit_max, settings.rate_limit_window_s
    )
    history = ChatHistory(max_turns=settings.max_history_turns)
    qa_cache = QaCache(settings.cache_db)
    query_log = QueryLog(settings.cache_db)

    def get_pipeline() -> RagPipeline:
        nonlocal pipeline
        if pipeline is None:
            pipeline = build_pipeline(settings, store, qa_cache, query_log)
        return pipeline

    def client_ip(request: Request) -> str:
        return request.headers.get("x-forwarded-for", request.client.host)

    def chat_page(request: Request, session_id: str, error: str | None = None,
                  status: int = 200) -> HTMLResponse:
        response = templates.TemplateResponse(
            request,
            "chatbot.html",
            {
                "indexed_chunks": store.count(),
                "turns": history.get_turns(session_id),
                "error": error,
            },
            status_code=status,
        )
        response.set_cookie(
            SESSION_COOKIE, session_id, httponly=True, samesite="lax"
        )
        return response

    def session_of(request: Request) -> str:
        return request.cookies.get(SESSION_COOKIE) or secrets.token_urlsafe(16)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return templates.TemplateResponse(request, "index.html")

    @app.get("/stats")
    def stats(day: str | None = None):
        """Totaux du jour (UTC) : requêtes par niveau, tokens, coût estimé."""
        return query_log.today_stats(day)

    @app.get("/chatbot", response_class=HTMLResponse)
    def chatbot_page(request: Request):
        return chat_page(request, session_of(request))

    @app.post("/chat", response_class=HTMLResponse)
    def chat(request: Request, question: str = Form(...)):
        session_id = session_of(request)

        if not limiter.allow(client_ip(request)):
            return chat_page(
                request, session_id,
                error="Trop de questions à la suite, réessayez dans une minute.",
                status=429,
            )
        question = question.strip()
        if not question:
            return chat_page(request, session_id, error="Question vide.", status=400)

        try:
            exchange = get_pipeline().answer(
                question, history.get_messages(session_id), session_id=session_id
            )
        except RuntimeError as exc:
            # Clé API absente ou problème de configuration.
            return chat_page(request, session_id, error=str(exc), status=500)
        except Exception:
            return chat_page(
                request, session_id,
                error="Erreur lors de l'appel au modèle, réessayez.",
                status=502,
            )

        history.add(session_id, question, exchange.answer, level=exchange.level)
        return chat_page(request, session_id)

    @app.post("/new-conversation", response_class=HTMLResponse)
    def new_conversation(request: Request):
        """Nouvelle conversation : historique vidé + nouvel id de session.

        Un nouvel id de session signifie aussi une nouvelle prompt_cache_key :
        l'ancien préfixe de conversation ne polluera pas le nouveau fil.
        """
        history.clear(session_of(request))
        return chat_page(request, secrets.token_urlsafe(16))

    return app


app = create_app()
