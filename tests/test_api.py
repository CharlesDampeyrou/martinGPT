"""Tests de l'API JSON seule (app/api.py), sans appel à l'API Mistral."""
from fastapi.testclient import TestClient

from app.api import create_api
from app.rag.pipeline import ChatExchange


class StubPipeline:
    def __init__(self):
        self.calls = []

    def answer(self, question, history=None, session_id="api"):
        self.calls.append({"question": question, "history": history,
                           "session_id": session_id})
        return ChatExchange(
            answer="Réponse stub.",
            level="1",
            sources=["Chapitre 3 > Détection par reconstruction"],
        )


def test_health_est_publique():
    client = TestClient(create_api(pipeline=StubPipeline()))
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "indexed_chunks" in r.json()


def test_chat_repond_en_json_et_transmet_history_et_session():
    stub = StubPipeline()
    client = TestClient(create_api(pipeline=stub))
    history = [{"role": "user", "content": "Q1"},
               {"role": "assistant", "content": "R1"}]
    r = client.post("/api/chat", json={
        "question": "  Quelle méthode pour le givrage ?  ",
        "history": history,
        "session_id": "visiteur-42",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Réponse stub."
    assert body["level"] == "1"
    assert body["sources"] == ["Chapitre 3 > Détection par reconstruction"]
    call = stub.calls[0]
    assert call["question"] == "Quelle méthode pour le givrage ?"
    assert call["history"] == history
    assert call["session_id"] == "visiteur-42"


def test_chat_session_generee_si_absente():
    stub = StubPipeline()
    client = TestClient(create_api(pipeline=stub))
    r = client.post("/api/chat", json={"question": "Bonjour"})
    assert r.status_code == 200
    assert stub.calls[0]["session_id"]


def test_chat_question_vide_rejetee():
    client = TestClient(create_api(pipeline=StubPipeline()))
    assert client.post("/api/chat", json={"question": "   "}).status_code == 422
    assert client.post("/api/chat", json={}).status_code == 422


def test_chat_rate_limite_par_ip():
    client = TestClient(create_api(pipeline=StubPipeline(),
                                   rate_limit_max=2, rate_limit_window_s=60))
    assert client.post("/api/chat", json={"question": "q1"}).status_code == 200
    assert client.post("/api/chat", json={"question": "q2"}).status_code == 200
    assert client.post("/api/chat", json={"question": "q3"}).status_code == 429


def test_api_token_exige_quand_configure():
    client = TestClient(create_api(pipeline=StubPipeline(), api_token="secret"))
    assert client.post("/api/chat", json={"question": "q"}).status_code == 401
    assert client.get("/api/stats").status_code == 401
    r = client.post("/api/chat", json={"question": "q"},
                    headers={"Authorization": "Bearer secret"})
    assert r.status_code == 200
    # /health reste public
    assert client.get("/health").status_code == 200


def test_stats_repondent():
    client = TestClient(create_api(pipeline=StubPipeline()))
    r = client.get("/api/stats")
    assert r.status_code == 200
    assert "requests" in r.json()


def test_erreur_pipeline_renvoie_502():
    class Boom:
        def answer(self, *args, **kwargs):
            raise Exception("panne API Mistral")

    client = TestClient(create_api(pipeline=Boom()))
    r = client.post("/api/chat", json={"question": "q"})
    assert r.status_code == 502


def test_erreur_config_renvoie_500():
    class ConfigError:
        def answer(self, *args, **kwargs):
            raise RuntimeError("MISTRAL_API_KEY manquante")

    client = TestClient(create_api(pipeline=ConfigError()))
    r = client.post("/api/chat", json={"question": "q"})
    assert r.status_code == 500
    assert "MISTRAL_API_KEY" in r.json()["detail"]
