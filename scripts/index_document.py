"""Obsolète : lance scripts/build_corpus.py (corpus hiérarchique complet).

Conservé pour compatibilité avec la documentation / le déploiement :
    .venv/bin/python scripts/index_document.py [-- --force ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_corpus import main as build_corpus_main

if __name__ == "__main__":
    print("index_document.py est remplacé par build_corpus.py "
          "(these.md + résumés + index hiérarchique).")
    raise SystemExit(build_corpus_main())
