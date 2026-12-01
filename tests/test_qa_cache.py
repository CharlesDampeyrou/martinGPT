"""Tests du cache Q/R local (SQLite) : normalisation, exact, similarité."""
import math

from app.rag.qa_cache import QaCache, cosine, normalize_question


def test_normalize_question():
    assert normalize_question("  Qu'est-ce que l'EKF ?  ") == "qu est ce que l ekf"
    assert normalize_question("Givrage !!!") == normalize_question("givrage")


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert 0.99 < cosine([1, 0.01], [1, 0]) < 1.0


def test_lookup_exact_apres_normalisation(tmp_path):
    cache = QaCache(tmp_path / "c.sqlite3")
    cache.store("Qu'est-ce que l'EKF ?", [1.0, 0.0], "Réponse EKF.", "1")
    hit = cache.lookup("qu est ce que l ekf", [0.0, 1.0], threshold=0.95)
    assert hit is not None
    assert hit["answer"] == "Réponse EKF."
    assert hit["level"] == "1"
    cache.close()


def test_lookup_similar(tmp_path):
    cache = QaCache(tmp_path / "c.sqlite3")
    emb = [1.0] + [0.0] * 99
    cache.store("Comment détecte-t-on le givrage ?", emb, "Par EKF.", "2")
    proche = [1.0] + [0.001] * 99  # cosinus > 0.999
    eloigne = [0.0, 1.0] + [0.0] * 98  # cosinus ~ 0
    assert cache.lookup("givrage détecté comment", proche, 0.95)["answer"] == "Par EKF."
    assert cache.lookup("givrage détecté comment", eloigne, 0.95) is None
    cache.close()


def test_store_remplace_la_meme_question(tmp_path):
    cache = QaCache(tmp_path / "c.sqlite3")
    cache.store("Question ?", [1.0], "v1", "1")
    cache.store("question ?", [1.0], "v2", "1")
    assert cache.count() == 1
    assert cache.lookup_exact("QUESTION ?")["answer"] == "v2"
    cache.close()
