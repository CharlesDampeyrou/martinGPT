"""Tests des routes FastAPI (sans appel à l'API Mistral)."""
import re

from fastapi.testclient import TestClient

from app.main import SESSION_COOKIE, create_app


def test_new_conversation_renouvelle_la_session_et_vide_lhistorique():
    app = create_app()
    client = TestClient(app)

    r = client.post("/new-conversation",
                    cookies={SESSION_COOKIE: "vieille-session"})
    assert r.status_code == 200
    nouveau = r.cookies.get(SESSION_COOKIE)
    assert nouveau and nouveau != "vieille-session"
    # La page affichée ne contient plus les anciens tours.
    assert "message user" not in r.text
    # Le bouton est présent sur la page chatbot.
    page = client.get("/chatbot")
    assert page.status_code == 200
    assert 'action="/new-conversation"' in page.text
    assert "Nouvelle conversation" in page.text


def test_pages_publiques_repondent():
    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    assert client.get("/chatbot").status_code == 200
    stats = client.get("/stats")
    assert stats.status_code == 200
    assert "requests" in stats.json()
