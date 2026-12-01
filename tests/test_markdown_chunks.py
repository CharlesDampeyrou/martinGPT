"""Tests du découpage Markdown (these.md -> chunks) et de la ToC."""
from pathlib import Path

import pytest

from app.rag.markdown_chunks import (
    chunk_markdown, count_tokens, extract_toc, parse_sections,
)

MD = """\
Avant le premier titre, le résumé.

# Chapitre A

## Section A1

Texte de la section A1.

## Section A2

Texte de la section A2.

# Chapitre B

### Sous-section B1

Texte B1.
"""


def test_parse_sections_chemin_titres():
    sections = parse_sections(MD)
    by_title = {s.title: s for s in sections}
    assert by_title["Section A1"].heading_path == "Chapitre A > Section A1"
    assert by_title["Section A1"].chapter == "Chapitre A"
    assert by_title["Sous-section B1"].heading_path == "Chapitre B > Sous-section B1"
    # Contenu avant le premier titre : section "Résumé".
    assert sections[0].title == "Résumé"
    assert "résumé" in sections[0].body


def test_extract_toc_hierarchie():
    toc = extract_toc(MD)
    assert "- Chapitre A" in toc
    assert "  - Section A1" in toc
    assert "    - Sous-section B1" in toc


def test_chunk_markdown_bornes_et_metadonnees():
    # Un long texte pour forcer plusieurs chunks.
    para = " ".join(f"Phrase numéro {i} sur les anomalies et les vols." for i in range(400))
    md = f"# Chapitre A\n\n## Section A1\n\n{para}\n"
    chunks = chunk_markdown(md, min_tokens=128, max_tokens=256, overlap_ratio=0.15)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.token_count <= 256
        assert c.token_count == count_tokens(c.text)
        assert c.chapter == "Chapitre A"
        assert c.heading_path.startswith("Chapitre A")
        assert c.text.startswith(c.heading_path)
    positions = [c.position for c in chunks]
    assert positions == list(range(len(chunks)))
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_markdown_fusion_petites_sections():
    md = ("# Chapitre A\n\n## S1\n\nCourt.\n\n## S2\n\nUn peu plus long mais "
          "toujours court.\n\n## S3\n\nEncore un court.\n")
    chunks = chunk_markdown(md, min_tokens=128, max_tokens=256, overlap_ratio=0.15)
    # Les trois petites sections tiennent en un seul chunk fusionné.
    assert len(chunks) == 1
    assert "Court." in chunks[0].text and "Encore un court." in chunks[0].text


def test_chunk_markdown_chevauchement():
    para = " ".join(f"Phrase {i} unique avec du contenu." for i in range(300))
    md = f"# C\n\n## S\n\n{para}\n"
    chunks = chunk_markdown(md, min_tokens=100, max_tokens=200, overlap_ratio=0.5)
    assert len(chunks) >= 2
    # Le début du chunk suivant reprend la fin du précédent (chevauchement).
    tail = chunks[0].text.split()[-8:]
    assert any(" ".join(tail)[:20] in chunks[1].text for _ in [0])


def test_count_tokens_sans_fichier_reseau():
    assert count_tokens("bonjour le monde") >= 3
