"""Tests de l'extraction LaTeX (aucune dépendance externe requise).

Lancés depuis la racine du projet :
    .venv/bin/python -m pytest tests/
"""
import re
from pathlib import Path

import pytest

from app.rag.latex_extract import extract_document

REPO_ROOT = Path(__file__).resolve().parent.parent
LATEX_ROOT = REPO_ROOT / "latex_src"

# Commandes qui ne doivent plus apparaître dans le texte extrait.
_LEFTOVER_RE = re.compile(r"\\(begin|end|cite|section|ref|input|textbf|label)\b")


@pytest.fixture(scope="module")
def chunks():
    if not LATEX_ROOT.is_dir():
        pytest.skip("sources LaTeX absentes")
    return extract_document(LATEX_ROOT)


def test_extrait_un_document_substantiel(chunks):
    assert len(chunks) > 100


def test_tous_les_chapitres_presents(chunks):
    chapters = {c.chapter for c in chunks}
    attendus = {
        "Résumé",
        "Introduction",
        "Séries temporelles et détection d'anomalies",
        "Mécanique du vol et génération de données synthétiques",
        "Détection d'anomalies par reconstruction",
        "Détection d'anomalies à l'aide d'un modèle hybride",
        "Détection de givrage par estimation d'état",
        "Conclusion et perspectives",
        "Annexes",
    }
    manquants = attendus - chapters
    assert not manquants, f"chapitres manquants : {manquants}"


def test_aucun_reste_de_commandes_latex(chunks):
    fautifs = [c.id for c in chunks if _LEFTOVER_RE.search(c.text)]
    assert not fautifs, f"{len(fautifs)} chunks contiennent des commandes LaTeX"


def test_metadonnees_completes(chunks):
    for c in chunks:
        assert c.chapter
        assert c.heading_path
        assert c.source_file.endswith(".tex")
        assert c.id
        assert len(c.text) > 100


def test_ids_uniques(chunks):
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chapitre_commence_par_son_titre(chunks):
    for c in chunks:
        assert c.text.startswith(c.heading_path)


def test_resume_de_chapitre_indexe(chunks):
    paths = {c.heading_path for c in chunks}
    assert "Séries temporelles et détection d'anomalies > Résumé du chapitre" in paths


def test_contenu_lisible_d_un_chunk_connu(chunks):
    # Le résumé global de la thèse mentionne le modèle VAE-LSTM-KL.
    resumes = [c for c in chunks if c.chapter == "Résumé"]
    joined = "\n".join(c.text for c in resumes)
    assert "VAE-LSTM-KL" in joined
