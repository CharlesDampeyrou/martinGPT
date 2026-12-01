"""Pré-traitement hors ligne du corpus de la thèse (à exécuter une seule fois).

Pipeline :
  1. latex_src/ -> these.md   (pandoc, --wrap=none, préambule/figures nettoyés)
  2. these.md   -> chunks.json + toc.md  (512-1024 tokens, chevauchement 15 %)
  3. résumés (global ~800 tokens + par chapitre ~300-400 tokens) via l'API
     Batch de Mistral (-50 %) -> resumes.json
  4. indexation ChromaDB : chunks (doc_type="chunk"), résumés de chapitres
     (doc_type="resume_chapitre"), résumé global (doc_type="resume_global")

Usage :
    .venv/bin/python scripts/build_corpus.py [--force] [--skip-summaries]
                                            [--skip-index] [--no-print]

these.md et resumes.json sont immuables après génération (prompt caching) :
sans --force, un artefact existant n'est pas régénéré.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.rag.latex_flatten import latex_to_markdown
from app.rag.markdown_chunks import (
    chunk_markdown, count_tokens, extract_toc, parse_sections,
)

SYSTEM_SUMMARY = (
    "Tu es un chercheur qui sait vulgariser. Tu rédiges en français, de façon "
    "claire et structurée, sans jargon inutile."
)
PROMPT_GLOBAL = """Voici le texte intégral d'une thèse de doctorat (détection
d'anomalies dans des séries temporelles multivariées de données de vol).

Rédige un résumé global de la thèse en environ 800 tokens, en termes simples,
pour un lecteur non spécialiste. Structure : problématique et contexte,
approche générale, ce que fait chaque chapitre, principaux résultats et
apports, limites et perspectives. N'invente rien : appuie-toi uniquement sur
le texte fourni.

TEXTE DE LA THÈSE :
"""
PROMPT_CHAPTER = """Voici un chapitre d'une thèse de doctorat (détection
d'anomalies dans des séries temporelles multivariées de données de vol).

Rédige un résumé de ce chapitre en 300 à 400 tokens, en termes simples :
objectif du chapitre, méthodes présentées, résultats principaux. N'invente
rien : appuie-toi uniquement sur le texte fourni.

CHAPITRE « {title} » :
"""

PROMPT_ANNEXES = """Voici les annexes d'une thèse de doctorat (détection
d'anomalies dans des séries temporelles multivariées de données de vol).

Décris en 300 à 400 tokens, en termes simples, le contenu technique de ces
annexes : quelles variables, quels paramètres ou quelles notes méthodologiques
y sont documentés, et à quoi ils servent pour comprendre la thèse. N'invente
rien : appuie-toi uniquement sur le texte fourni.

ANNEXES :
"""

# Sections de tête/pied de document qui ne sont pas des chapitres de contenu :
# elles ne donnent pas lieu à un résumé de chapitre (elles figurent dans le
# résumé global et dans les chunks).
_NON_CHAPTER_TITLES = {"Résumé", "Remerciements"}


def step_markdown(settings, force: bool) -> Path:
    these = Path(settings.these_md)
    if these.is_file() and not force:
        print(f"[1/4] {these} existe déjà (utilisé tel quel ; --force pour régénérer).")
        return these
    print(f"[1/4] Conversion LaTeX -> Markdown (pandoc) -> {these} ...")
    latex_to_markdown(settings.latex_dir, these)
    text = these.read_text(encoding="utf-8")
    print(f"      {len(text):,} caractères, ~{count_tokens(text):,} tokens.")
    return these


def step_chunks(settings, these: Path, force: bool) -> tuple[Path, Path, list]:
    chunks_json = Path(settings.chunks_json)
    toc_md = Path(settings.toc_md)
    md_text = these.read_text(encoding="utf-8")

    if toc_md.is_file() and not force:
        print(f"[2/4] {toc_md} existe déjà (utilisé tel quel).")
    else:
        toc_md.write_text(extract_toc(md_text), encoding="utf-8")
        n = toc_md.read_text(encoding="utf-8").count("\n- ")
        print(f"[2/4] ToC écrite dans {toc_md} ({n} titres).")

    if chunks_json.is_file() and not force:
        from app.rag.markdown_chunks import load_chunks_json
        chunks = load_chunks_json(chunks_json)
        print(f"[2/4] {chunks_json} existe déjà ({len(chunks)} chunks, utilisé tel quel).")
        return chunks_json, toc_md, chunks

    print(f"[2/4] Découpage en chunks ({settings.chunk_min_tokens}-"
          f"{settings.chunk_max_tokens} tokens, chevauchement "
          f"{settings.chunk_overlap_ratio:.0%}) ...")
    from app.rag.markdown_chunks import chunks_to_json
    chunks = chunk_markdown(
        md_text, settings.chunk_min_tokens, settings.chunk_max_tokens,
        settings.chunk_overlap_ratio,
    )
    chunks_json.write_text(chunks_to_json(chunks), encoding="utf-8")
    sizes = [c.token_count for c in chunks]
    print(f"      {len(chunks)} chunks, tokens min/med/max = "
          f"{min(sizes)}/{sorted(sizes)[len(sizes)//2]}/{max(sizes)}.")
    return chunks_json, toc_md, chunks


def _chapter_texts(md_text: str) -> list[tuple[str, str]]:
    """(titre du chapitre, texte du chapitre) pour chaque titre de niveau 1."""
    chapters: list[tuple[str, str]] = []
    current_title = ""
    current_parts: list[str] = []
    for section in parse_sections(md_text):
        if section.level == 1:
            if current_title:
                chapters.append((current_title, "\n\n".join(current_parts)))
            current_title = section.title
            current_parts = [f"# {section.title}"]
            if section.body.strip():
                current_parts.append(section.body.strip())
        elif current_title:
            current_parts.append(f"{'#' * section.level} {section.title}\n\n"
                                 f"{section.body.strip()}")
    if current_title:
        chapters.append((current_title, "\n\n".join(current_parts)))
    return chapters


def step_summaries(settings, these: Path, force: bool, no_print: bool) -> dict:
    resumes_path = Path(settings.resumes_json)
    if resumes_path.is_file() and not force:
        print(f"[3/4] {resumes_path} existe déjà (utilisé tel quel ; "
              f"--force pour régénérer via l'API Batch).")
        return json.loads(resumes_path.read_text(encoding="utf-8"))

    from app.mistral_client import MistralClient

    md_text = these.read_text(encoding="utf-8")
    total_tokens = count_tokens(md_text)
    print(f"[3/4] Génération des résumés via l'API Batch ({settings.summary_model})...")
    print(f"      thèse : ~{total_tokens:,} tokens ; "
          f"contexte modèle supposé suffisant : {total_tokens < 200_000}.")

    requests = [{
        "custom_id": "resume_global",
        "body": {
            "model": settings.summary_model,
            "messages": [
                {"role": "system", "content": SYSTEM_SUMMARY},
                {"role": "user", "content": PROMPT_GLOBAL + md_text},
            ],
            "max_tokens": 60000,
            "temperature": 0.3,
            "reasoning_effort": "low",
        },
    }]
    chapters = [(t, x) for t, x in _chapter_texts(md_text)
                if t not in _NON_CHAPTER_TITLES]
    for i, (title, text) in enumerate(chapters):
        prompt = PROMPT_ANNEXES if title == "Annexes" else PROMPT_CHAPTER.format(
            title=title)
        requests.append({
            "custom_id": f"resume_chapitre_{i}",
            "body": {
                "model": settings.summary_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_SUMMARY},
                    {"role": "user", "content": prompt + text},
                ],
                "max_tokens": 6000,
                "temperature": 0.3,
                "reasoning_effort": "low",
            },
        })

    client = MistralClient(settings)
    t0 = time.monotonic()
    partial_path = Path(settings.data_dir) / ".summaries_partial.json"
    try:
        print(f"      job Batch : {len(requests)} requêtes, attente de la complétion...")
        results = client.run_batch(requests, model=settings.summary_model,
                                   poll_s=20.0, timeout_s=3600.0)
        print(f"      job Batch terminé en {time.monotonic() - t0:.0f}s.")
        errors = {k: v for k, v in results.items() if "error" in v}
        if errors:
            raise RuntimeError(f"échec de requêtes Batch : {errors}")
    except Exception as exc:
        # Repli : API Batch non activée (HTTP 402) ou job en échec -> appels
        # chat séquentiels, avec sauvegarde incrémentale (interruptible).
        print(f"      API Batch indisponible ({type(exc).__name__}) : repli sur "
              f"appels chat séquentiels (plein tarif), sauvegarde incrémentale "
              f"dans {partial_path.name}.")
        results = {}
        if partial_path.is_file():
            results = json.loads(partial_path.read_text(encoding="utf-8"))
            print(f"      {len(results)}/{len(requests)} résumés déjà en cache partiel.")
        for r in requests:
            cid = r["custom_id"]
            if cid in results and results[cid].get("content"):
                continue
            print(f"      requête {cid} ...", flush=True)
            results[cid] = client.run_chat_request(r["body"], settings.summary_model)
            partial_path.write_text(
                json.dumps(results, ensure_ascii=False), encoding="utf-8"
            )
        print(f"      terminé en {time.monotonic() - t0:.0f}s.")
    partial_path.unlink(missing_ok=True)

    resumes = {
        "model": settings.summary_model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "global": {
            "text": results["resume_global"]["content"].strip(),
            "tokens": count_tokens(results["resume_global"]["content"]),
        },
        "chapitres": [
            {
                "chapter": title,
                "resume": results[f"resume_chapitre_{i}"]["content"].strip(),
                "tokens": count_tokens(results[f"resume_chapitre_{i}"]["content"]),
            }
            for i, (title, _) in enumerate(chapters)
        ],
    }
    resumes_path.write_text(
        json.dumps(resumes, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"      résumés écrits dans {resumes_path} "
          f"(global : {resumes['global']['tokens']} tokens, "
          f"{len(resumes['chapitres'])} chapitres).")

    if not no_print:
        print("\n" + "=" * 70 + "\nRÉSUMÉ GLOBAL\n" + "=" * 70)
        print(resumes["global"]["text"])
        for c in resumes["chapitres"]:
            print("\n" + "-" * 70 + f"\nRÉSUMÉ CHAPITRE : {c['chapter']}"
                  f" ({c['tokens']} tokens)\n" + "-" * 70)
            print(c["resume"])
    return resumes


def step_index(settings, chunks, resumes) -> None:
    from app.mistral_client import MistralClient
    from app.rag.store import VectorStore

    print(f"[4/4] Indexation ChromaDB ({settings.chroma_dir}) ...")
    store = VectorStore(settings)
    store.reset()

    docs: list[tuple[str, str, dict]] = []  # (id, texte, métadonnées)
    for c in chunks:
        docs.append((c.id, c.text, c.as_metadata()))
    for i, ch in enumerate(resumes["chapitres"]):
        docs.append((
            f"resume_chapitre_{i}",
            f"{ch['chapter']}\n\n{ch['resume']}",
            {"doc_type": "resume_chapitre", "chapter": ch["chapter"],
             "section": "", "heading_path": ch["chapter"], "title": ch["chapter"],
             "position": -1, "token_count": ch["tokens"], "source_file": "resumes.json"},
        ))
    docs.append((
        "resume_global",
        f"Résumé global de la thèse\n\n{resumes['global']['text']}",
        {"doc_type": "resume_global", "chapter": "", "section": "",
         "heading_path": "Résumé global de la thèse", "title": "Résumé global",
         "position": -1, "token_count": resumes["global"]["tokens"],
         "source_file": "resumes.json"},
    ))

    client = MistralClient(settings)
    batch_size = 64
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        embeddings = client.embed_texts([d[1] for d in batch])
        store.upsert(
            ids=[d[0] for d in batch],
            texts=[d[1] for d in batch],
            embeddings=embeddings,
            metadatas=[d[2] for d in batch],
        )
        print(f"      {min(start + batch_size, len(docs))}/{len(docs)} documents indexés.")
    print(f"      total : {store.count()} documents "
          f"({store.count_type('chunk')} chunks, "
          f"{store.count_type('resume_chapitre')} résumés de chapitres, "
          f"{store.count_type('resume_global')} résumé global).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="régénère même les artefacts existants (casse le cache)")
    parser.add_argument("--skip-summaries", action="store_true",
                        help="ne régénère pas les résumés (réutilise resumes.json)")
    parser.add_argument("--skip-index", action="store_true",
                        help="n'indexe pas dans ChromaDB")
    parser.add_argument("--no-print", action="store_true",
                        help="n'affiche pas les résumés en fin de script")
    parser.add_argument("--only", choices=["markdown", "chunks", "summaries", "index"],
                        help="n'exécute qu'une étape (les autres artefacts sont lus "
                             "s'ils existent déjà)")
    args = parser.parse_args()

    settings = get_settings()
    these = step_markdown(settings, args.force)
    if args.only == "markdown":
        return 0
    _, _, chunks = step_chunks(settings, these, args.force)
    if args.only == "chunks":
        return 0
    if args.skip_summaries and Path(settings.resumes_json).is_file():
        resumes = json.loads(Path(settings.resumes_json).read_text(encoding="utf-8"))
        print("[3/4] résumés existants réutilisés (--skip-summaries).")
    else:
        resumes = step_summaries(settings, these, args.force, args.no_print)
    if args.only == "summaries":
        return 0
    if not args.skip_index:
        step_index(settings, chunks, resumes)
    print("Corpus prêt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
