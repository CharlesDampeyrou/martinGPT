"""Tests du pipeline hiérarchique à deux niveaux (clients et store simulés)."""
import json
from pathlib import Path

import pytest

from app.config import Settings
from app.observability import QueryLog
from app.rag.pipeline import (
    SYSTEM_PROMPT, RagPipeline, _clean_answer, _parse_confidence,
)
from app.rag.qa_cache import QaCache
from app.rag.store import RetrievedChunk


class FakeMistral:
    """Simule MistralClient : embeddings factices, réponses scriptées."""

    def __init__(self, script: list[str]):
        self.script = list(script)  # réponses chat, dans l'ordre des appels
        self.calls: list[dict] = []

    def embed_texts(self, texts):
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def chat(self, messages, *, model=None, max_tokens=None, temperature=None,
             prompt_cache_key=None):
        from types import SimpleNamespace as NS
        self.calls.append({"messages": messages, "model": model,
                           "prompt_cache_key": prompt_cache_key})
        content = self.script.pop(0) if self.script else "Réponse."
        return NS(
            model=model,
            choices=[NS(message=NS(content=content))],
            usage=NS(prompt_tokens=100, completion_tokens=10,
                     prompt_tokens_details=NS(cached_tokens=40)),
        )

    def chat_text(self, messages, **kwargs):
        return self.chat(messages, **kwargs).choices[0].message.content


class FakeStore:
    def __init__(self):
        self.chunks = [
            RetrievedChunk(
                text=f"Chapitre A > Section S{i}\n\nContenu du chunk {i}.",
                metadata={"id": f"c{i}", "doc_type": "chunk", "chapter": "Chapitre A",
                          "section": f"S{i}", "heading_path": f"Chapitre A > Section S{i}",
                          "position": i, "source_file": "these.md"},
                distance=0.1 * i,
            )
            for i in range(6)
        ]
        self.summaries = [
            RetrievedChunk(text="Résumé du chapitre A.",
                           metadata={"doc_type": "resume_chapitre",
                                     "chapter": "Chapitre A"}, distance=0.05),
        ]
        self.global_summary = [RetrievedChunk(
            text="Résumé global de la thèse.",
            metadata={"doc_type": "resume_global"}, distance=0.01)]

    def count(self):
        return len(self.chunks)

    def query_type(self, embedding, top_k, doc_type):
        if doc_type == "chunk":
            return self.chunks[:top_k]
        if doc_type == "resume_chapitre":
            return self.summaries[:top_k]
        if doc_type == "resume_global":
            return self.global_summary[:top_k]
        return []

    def query(self, embedding, top_k, where=None):
        return self.chunks[:top_k]

    def get_by_type(self, doc_type):
        if doc_type == "resume_global":
            return self.global_summary
        return []


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "these.md").write_text("# Chapitre A\n\nTexte intégral de la thèse.\n",
                                       encoding="utf-8")
    (tmp_path / "toc.md").write_text("# Table des matières\n\n- Chapitre A\n",
                                     encoding="utf-8")
    (tmp_path / "resumes.json").write_text(json.dumps(
        {"global": {"text": "Résumé global.", "tokens": 3},
         "chapitres": [{"chapter": "Chapitre A", "resume": "Résumé A.", "tokens": 3}]}),
        encoding="utf-8")
    chunks = [{"id": f"c{i}", "text": f"Chapitre A > Section S{i}\n\nContenu {i}.",
               "chapter": "Chapitre A", "section": f"S{i}",
               "heading_path": f"Chapitre A > Section S{i}", "title": f"S{i}",
               "position": i, "token_count": 10, "doc_type": "chunk"}
              for i in range(6)]
    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    settings = Settings(_env_file=None, mistral_api_key="test",
                        these_md=tmp_path / "these.md", toc_md=tmp_path / "toc.md",
                        resumes_json=tmp_path / "resumes.json",
                        chunks_json=tmp_path / "chunks.json",
                        cache_db=tmp_path / "cache.sqlite3",
                        chat_model="small-test", large_model="large-test")
    return settings, tmp_path


def make_pipeline(settings, tmp_path, script):
    store = FakeStore()
    mistral = FakeMistral(script)
    cache = QaCache(tmp_path / "cache.sqlite3")
    log = QueryLog(tmp_path / "cache.sqlite3")
    pipe = RagPipeline(store, mistral, settings, qa_cache=cache, query_log=log)
    return pipe, mistral, cache, log


def test_parse_and_strip_confidence():
    assert _parse_confidence("Bla bla.\nCONFIDENCE: SUFFISANT") == "SUFFISANT"
    assert _parse_confidence("CONFIDENCE: CONTEXTE_INSUFFISANT") == "CONTEXTE_INSUFFISANT"
    assert _parse_confidence("pas de champ") is None
    assert "CONFIDENCE" not in _clean_answer("Réponse.\nCONFIDENCE: SUFFISANT")
    assert _clean_answer("Réponse.") == "Réponse."


def test_aucune_source_inline_dans_la_reponse():
    brut = ("Le givrage est détecté par IFIDEKF (Source : Détection de givrage par "
            "estimation d'état > Résultats).\nCONFIDENCE: SUFFISANT")
    nettoye = _clean_answer(brut)
    assert "(Source" not in nettoye and "CONFIDENCE" not in nettoye
    assert "IFIDEKF" in nettoye
    # Le prompt ne doit plus demander de citations inline (« sous la forme
    # «(Source : ...)» » a été retiré).
    assert "sous la forme" not in SYSTEM_PROMPT
    assert "utilise-le pour citer" not in SYSTEM_PROMPT


def test_niveau1_questionsimple(workspace):
    settings, tmp_path = workspace
    pipe, mistral, cache, log = make_pipeline(
        settings, tmp_path, ["Voici la réponse. (Source : Chapitre A > S0)\nCONFIDENCE: SUFFISANT"])
    ex = pipe.answer("Que dit le chapitre A ?", session_id="s1")
    assert ex.level == "1"
    assert "CONFIDENCE" not in ex.answer
    assert "Voici la réponse." in ex.answer
    assert "(Source" not in ex.answer  # citation inline retirée de la réponse
    # prompt_cache_key stable par session, modèle niveau 1
    call = mistral.calls[0]
    assert call["prompt_cache_key"] == "these-s1"
    assert call["model"] == "small-test"
    # question en dernier message utilisateur, après le contexte
    user_msg = call["messages"][-1]["content"]
    assert user_msg.rstrip().endswith("Question : Que dit le chapitre A ?")
    assert "RÉSUMÉ GLOBAL" in user_msg or "RÉSUMÉ GLOBAL" in call["messages"][0]["content"]
    assert "TABLE DES MATIÈRES" in call["messages"][0]["content"]
    assert "EXTRAITS DE LA THÈSE" in user_msg
    # cache alimenté + log écrit
    assert cache.lookup_exact("Que dit le chapitre A ?") is not None
    stats = log.today_stats()
    assert stats["requests"] == 1 and stats["by_level"]["1"]["cached_tokens"] == 40


def test_escalade_niveau2_si_contexte_insuffisant(workspace):
    settings, tmp_path = workspace
    pipe, mistral, cache, log = make_pipeline(
        settings, tmp_path,
        ["Je ne sais pas. CONFIDENCE: CONTEXTE_INSUFFISANT",
         "Réponse complète sur la thèse. CONFIDENCE: SUFFISANT"])
    ex = pipe.answer("Explique la thèse en termes simples", session_id="s2")
    assert ex.level == "2"
    assert "CONFIDENCE" not in ex.answer
    assert "Réponse complète" in ex.answer
    assert len(mistral.calls) == 2
    l2 = mistral.calls[1]
    assert l2["model"] == "large-test"
    assert l2["prompt_cache_key"] == "these-s2"  # même clé : préfixe caché
    # thèse complète dans le premier message user, question en dernier
    assert "Texte intégral de la thèse." in l2["messages"][1]["content"]
    assert l2["messages"][-1]["content"].startswith("Question :")
    stats = log.today_stats()
    assert stats["by_level"]["2"]["requests"] == 1


def test_niveau2_en_panne_retombe_niveau1(workspace):
    settings, tmp_path = workspace
    pipe, mistral, cache, log = make_pipeline(
        settings, tmp_path, ["Réponse N1. CONFIDENCE: CONTEXTE_INSUFFISANT"])
    # Le 2e appel (niveau 2) lève une erreur.
    original_chat = mistral.chat
    def failing_chat(messages, **kw):
        if len(mistral.calls) == 1:
            raise RuntimeError("API down")
        return original_chat(messages, **kw)
    mistral.chat = failing_chat
    ex = pipe.answer("Question globale ?", session_id="s3")
    assert ex.level == "1"
    assert "Réponse N1." in ex.answer and "CONFIDENCE" not in ex.answer


def test_cache_local_evite_lappel_llm(workspace):
    settings, tmp_path = workspace
    pipe, mistral, cache, log = make_pipeline(
        settings, tmp_path, ["Réponse. CONFIDENCE: SUFFISANT"])
    pipe.answer("Quelle est la problématique ?", session_id="s4")
    n_calls = len(mistral.calls)
    mistral.script = []  # plus de réponse scriptée
    ex = pipe.answer("quelle est la problématique ?", session_id="s4")
    assert ex.level == "cache"
    assert ex.answer == "Réponse."
    assert len(mistral.calls) == n_calls  # aucun appel LLM
    stats = log.today_stats()
    assert stats["by_level"]["cache"]["requests"] == 1


def test_reformulation_avec_historique(workspace):
    settings, tmp_path = workspace
    pipe, mistral, cache, log = make_pipeline(
        settings, tmp_path,
        ["Quelle méthode détecte le givrage ?",  # reformulation
         "IFIDEKF. CONFIDENCE: SUFFISANT"])      # réponse niveau 1
    history = [{"role": "user", "content": "Parle-moi des méthodes."},
               {"role": "assistant", "content": "Il y en a trois."}]
    ex = pipe.answer("Et pour le givrage ?", history=history, session_id="s5")
    assert ex.level == "1"
    assert ex.reformulated == "Quelle méthode détecte le givrage ?"
    # la requête reformulée a servi au retrieval (dernier user contient la question)
    assert mistral.calls[0]["messages"][-1]["content"].startswith("Tu reformules")
    assert mistral.calls[1]["messages"][-1]["content"].rstrip().endswith(
        "Question : Quelle méthode détecte le givrage ?")
    stats = log.today_stats()
    assert "1" in stats["by_level"]


def test_echec_niveau1_repli_classique_sans_crash(workspace):
    settings, tmp_path = workspace
    pipe, mistral, cache, log = make_pipeline(settings, tmp_path, [])
    def always_fail(messages, **kw):
        raise RuntimeError("boom")
    mistral.chat = always_fail
    # _answer_classic passe par chat_text -> chat ; on simule un succès au 2e essai
    calls = {"n": 0}
    def fail_once(messages, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return FakeMistral(["Réponse classique."]).chat(messages, **kw)
    mistral.chat = fail_once
    ex = pipe.answer("Question ?", session_id="s6")
    assert ex.level == "1"
    assert "Réponse classique" in ex.answer
