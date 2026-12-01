"""Pipeline RAG hiérarchique à deux niveaux avec escalade de contexte.

Niveau 1 (par défaut, contexte ~10-15k tokens) : reformulation
conversationnelle, retrieval hybride (résumés + chunks), contexte assemblé
(résumé global + ToC + résumés de chapitres + chunks, question en dernier),
envoi à mistral-small avec ``prompt_cache_key`` stable par session, et champ
d'auto-évaluation CONFIDENCE demandé au modèle.

Niveau 2 (escalade si CONTEXTE_INSUFFISANT) : [résumé global + ToC] + thèse
complète (these.md) + question sur mistral-large, même prompt_cache_key.

Fallback : toute erreur de classification ou d'API retombe sur le niveau 1
classique (retrieval chunks), jamais de crash. Un cache local Q/R (SQLite)
répond sans appel API quand la question a déjà été posée.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.mistral_client import MistralClient, extract_text
from app.observability import QueryLog
from app.rag.markdown_chunks import count_tokens, load_chunks_json
from app.rag.qa_cache import QaCache
from app.rag.store import RetrievedChunk, VectorStore

CONFIDENCE_RE = re.compile(
    r"CONFIDENCE\s*:\s*(SUFFISANT|CONTEXTE_INSUFFISANT)", re.IGNORECASE
)
# Nettoyage de sécurité : supprime toute citation inline « (Source : ...) ».
INLINE_SOURCE_RE = re.compile(r"\s*\(Source\s*:[^)]*\)", re.IGNORECASE)

SYSTEM_PROMPT = (
    "Tu es un assistant spécialisé qui répond aux questions sur une thèse de "
    "doctorat consacrée à la détection d'anomalies sur des séries temporelles "
    "en aéronautique. Réponds dans la langue de la question.\n"
    "Tu ne t'appuies QUE sur les extraits de la thèse fournis dans le message. "
    "Chaque extrait commence par son chemin de titres (chapitre > section).\n"
    "Ne mets AUCUNE référence de source dans le texte de ta réponse : pas de "
    "« (Source : ...) », pas de note entre parenthèses — les extraits utilisés "
    "sont déjà affichés séparément sous la réponse.\n"
    "Si les extraits ne permettent pas de répondre, dis-le clairement et ne "
    "devine rien. Sois précis et concis : quelques phrases suffisent en "
    "général, structure en paragraphes courts si nécessaire.\n"
    "Termine TOUJOURS ta réponse par une ligne d'auto-évaluation exactement "
    "sous cette forme :\n"
    "CONFIDENCE: SUFFISANT si le contexte fourni contient la réponse, "
    "CONFIDENCE: CONTEXTE_INSUFFISANT sinon. CONTEXTE_INSUFFISANT signifie "
    "« l'information n'est probablement pas dans les extraits fournis », "
    "PAS « la thèse ne contient pas la réponse »."
)

REFORMULATION_PROMPT = (
    "Tu reformules des questions en requêtes autonomes. Voici l'historique "
    "récent d'une conversation sur une thèse, puis la nouvelle question de "
    "l'utilisateur, qui peut contenir des références implicites (il, elle, "
    "cela, cette méthode...). Réécris la question pour qu'elle soit "
    "compréhensible seule, dans la langue de la question, en une seule phrase. Ne "
    "réponds pas à la question, reformule-la uniquement.\n\n"
    "HISTORIQUE :\n{history}\n\nQUESTION : {question}\n\nQUESTION AUTONOME :"
)


@dataclass
class ChatExchange:
    answer: str = ""
    level: str = "1"  # "1", "2" ou "cache"
    reformulated: str | None = None
    # Sections de la thèse utilisées comme sources (chemins de titres),
    # remplie au niveau 1 ; vide depuis le cache ou le niveau 2.
    sources: list[str] = field(default_factory=list)


def _usage_dict(response) -> dict:
    """Extrait {model, prompt_tokens, cached_tokens, completion_tokens}."""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    return {
        "model": getattr(response, "model", "") or "",
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "cached_tokens": getattr(details, "cached_tokens", 0) if details else 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
    }


def _strip_confidence(answer: str) -> str:
    """Retire le champ CONFIDENCE de la réponse avant affichage."""
    cleaned = CONFIDENCE_RE.sub("", answer)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _clean_answer(answer: str) -> str:
    """Forme finale affichée : sans champ CONFIDENCE, sans « (Source : ...) »."""
    return _strip_confidence(INLINE_SOURCE_RE.sub("", answer))


def _parse_confidence(answer: str) -> str | None:
    """Dernière occurrence du champ CONFIDENCE ; None si absent (→ niveau 1)."""
    matches = CONFIDENCE_RE.findall(answer)
    return matches[-1].upper() if matches else None


class RagPipeline:
    def __init__(
        self,
        store: VectorStore,
        mistral: MistralClient,
        settings: Settings,
        qa_cache: QaCache | None = None,
        query_log: QueryLog | None = None,
    ):
        self._store = store
        self._mistral = mistral
        self._settings = settings
        self._qa_cache = qa_cache
        self._query_log = query_log
        self._chunks_by_position: dict[int, dict] | None = None
        self._fixed_prefix: str | None = None  # résumé global + ToC (immuables)
        self._these_text: str | None = None

    # ------------------------------------------------------------------
    # Ressources immuables (mises en cache mémoire ; le disque ne change pas)
    # ------------------------------------------------------------------

    def _load_chunks_index(self) -> dict[int, dict]:
        if self._chunks_by_position is None:
            path = Path(self._settings.chunks_json)
            self._chunks_by_position = (
                {
                    c.position: {
                        "id": c.id,
                        "text": c.text,
                        "heading_path": c.heading_path,
                        "chapter": c.chapter,
                    }
                    for c in load_chunks_json(path)
                }
                if path.is_file()
                else {}
            )
        return self._chunks_by_position

    def _global_summary_and_toc(self) -> str:
        """Résumé global (index, sinon resumes.json) + table des matières."""
        if self._fixed_prefix is None:
            parts = []
            summaries = self._store.get_by_type("resume_global")
            if summaries:
                parts.append("# RÉSUMÉ GLOBAL DE LA THÈSE\n\n" + summaries[0].text)
            else:
                rp = Path(self._settings.resumes_json)
                if rp.is_file():
                    resumes = json.loads(rp.read_text(encoding="utf-8"))
                    parts.append(
                        "# RÉSUMÉ GLOBAL DE LA THÈSE\n\n" + resumes["global"]["text"]
                    )
            toc_path = Path(self._settings.toc_md)
            if toc_path.is_file():
                parts.append(
                    "# TABLE DES MATIÈRES\n\n"
                    + toc_path.read_text(encoding="utf-8").strip()
                )
            self._fixed_prefix = "\n\n".join(parts)
        return self._fixed_prefix

    def _full_these(self) -> str:
        if self._these_text is None:
            path = Path(self._settings.these_md)
            self._these_text = (
                path.read_text(encoding="utf-8") if path.is_file() else ""
            )
        return self._these_text

    # ------------------------------------------------------------------
    # Entrée principale
    # ------------------------------------------------------------------

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "anon",
    ) -> ChatExchange:
        calls: list[dict] = []
        embedding = self._mistral.embed_texts([question])[0]

        # Étape 3 : cache local avant tout appel LLM.
        if self._qa_cache is not None:
            hit = self._qa_cache.lookup(
                question, embedding, self._settings.cache_similarity_threshold
            )
            if hit is not None:
                self._log(session_id, question, None, "cache", calls)
                return ChatExchange(answer=hit["answer"], level="cache")

        # Niveau 1, étape 1 : reformulation conversationnelle.
        reformulated = question
        if history:
            try:
                resp = self._mistral.chat(
                    [
                        {
                            "role": "user",
                            "content": REFORMULATION_PROMPT.format(
                                history="\n".join(
                                    f"{m['role']}: {m['content']}" for m in history[-6:]
                                ),
                                question=question,
                            ),
                        }
                    ],
                    max_tokens=120,
                    temperature=0.0,
                )
                calls.append(_usage_dict(resp))
                text = extract_text(resp.choices[0].message.content).strip()
                if text:
                    reformulated = text
            except Exception:
                reformulated = question  # fallback : question brute
            # Le cache peut aussi contenir la requête reformulée.
            if self._qa_cache is not None and reformulated != question:
                try:
                    q_emb = self._mistral.embed_texts([reformulated])[0]
                    hit = self._qa_cache.lookup(
                        reformulated, q_emb, self._settings.cache_similarity_threshold
                    )
                    if hit is not None:
                        self._log(session_id, question, reformulated, "cache", calls)
                        return ChatExchange(
                            answer=hit["answer"],
                            level="cache",
                            reformulated=reformulated,
                        )
                except Exception:
                    pass

        query_embedding = (
            embedding
            if reformulated == question
            else self._mistral.embed_texts([reformulated])[0]
        )

        try:
            exchange, level_calls = self._answer_level1(
                question, reformulated, query_embedding, history, session_id
            )
            calls.extend(level_calls)
        except Exception:
            # Fallback absolu : niveau 1 classique (retrieval chunks), jamais
            # de crash.
            exchange = self._answer_classic(question, query_embedding)
            self._log(session_id, question, reformulated, "1", calls)
            return exchange

        confidence = _parse_confidence(exchange.answer)
        if confidence == "CONTEXTE_INSUFFISANT":
            try:
                exchange2, l2_calls = self._answer_level2(question, history, session_id)
                calls.extend(l2_calls)
                exchange = exchange2
                exchange.level = "2"
            except Exception:
                # Niveau 2 en échec : on garde la réponse du niveau 1.
                exchange.level = "1"
        exchange.answer = _clean_answer(exchange.answer)
        exchange.reformulated = reformulated if reformulated != question else None

        if self._qa_cache is not None:
            try:
                self._qa_cache.store(
                    question, embedding, exchange.answer, exchange.level
                )
                if reformulated != question:
                    self._qa_cache.store(
                        reformulated, query_embedding, exchange.answer, exchange.level
                    )
            except Exception:
                pass
        self._log(session_id, question, exchange.reformulated, exchange.level, calls)
        return exchange

    # ------------------------------------------------------------------
    # Niveau 1 : retrieval hybride + contexte hiérarchique
    # ------------------------------------------------------------------

    def _retrieve(
        self, query_embedding: list[float]
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Résumés de chapitres + pool de chunks les plus pertinents."""
        s = self._settings
        chapters = self._store.query_type(
            query_embedding, s.top_chapter_summaries, "resume_chapitre"
        )
        pool = self._store.query_type(query_embedding, s.retrieval_pool, "chunk")
        return chapters, pool

    def _select_chunks_with_parent_window(
        self, pool: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Top chunks en privilégiant leurs sections parentes (fenêtre parent)."""
        s = self._settings
        by_position = self._load_chunks_index()
        # Sections (heading_path) classées par meilleure distance.
        best_by_section: dict[str, float] = {}
        for c in pool:
            path = c.metadata.get("heading_path", "")
            best_by_section[path] = min(best_by_section.get(path, 9.9), c.distance)
        top_sections = set(
            sorted(best_by_section, key=lambda p: best_by_section[p])[: s.top_chunks]
        )

        selected: list[RetrievedChunk] = []
        seen: set[str] = set()
        ordered = sorted(pool, key=lambda c: c.distance)
        # D'abord tous les chunks du pool appartenant aux sections retenues.
        for c in ordered:
            if (
                c.metadata.get("heading_path", "") in top_sections
                and c.metadata.get("id", "") not in seen
            ):
                seen.add(c.metadata.get("id", ""))
                selected.append(c)
        # Compléter avec les meilleurs chunks restants.
        for c in ordered:
            if len(selected) >= max(s.top_chunks, len(top_sections)):
                break
            if c.metadata.get("id", "") not in seen:
                seen.add(c.metadata.get("id", ""))
                selected.append(c)

        # Fenêtre parent : chunks adjacents (position ±1, ±2) de la même section.
        for c in list(selected):
            pos = c.metadata.get("position")
            if not isinstance(pos, int):
                continue
            for delta in (1, -1, 2, -2):
                neighbor = by_position.get(pos + delta)
                if not neighbor or neighbor["heading_path"] != c.metadata.get(
                    "heading_path"
                ):
                    continue
                if neighbor["id"] in seen:
                    continue
                seen.add(neighbor["id"])
                selected.append(
                    RetrievedChunk(
                        text=neighbor["text"],
                        metadata={
                            "id": neighbor["id"],
                            "heading_path": neighbor["heading_path"],
                            "chapter": neighbor["chapter"],
                            "section": neighbor["heading_path"],
                            "position": pos + delta,
                            "source_file": "these.md",
                        },
                        distance=c.distance,
                    )
                )
        selected.sort(key=lambda c: c.distance)
        return selected

    def _assemble_context(
        self,
        chapters: list[RetrievedChunk],
        chunks: list[RetrievedChunk],
        question: str,
    ) -> str:
        """Contexte : résumé global + ToC + résumés de chapitres + extraits.

        La question est toujours en dernier. Les extraits remplissent le
        budget restant (context_max_tokens) par ordre de pertinence.
        """
        s = self._settings
        fixed = self._global_summary_and_toc()
        chapters_block = ""
        if chapters:
            chapters_block = (
                "# RÉSUMÉS DES CHAPITRES LES PLUS PERTINENTS\n\n"
                + "\n\n".join(
                    f"## {c.metadata.get('chapter', '')}\n\n{c.text}" for c in chapters
                )
            )
        question_line = f"Question : {question}"
        reserved = (
            count_tokens(fixed)
            + count_tokens(chapters_block)
            + count_tokens(question_line)
            + 300
        )
        budget = max(1000, s.context_max_tokens - reserved)

        extraits: list[str] = []
        used = 0
        for i, c in enumerate(sorted(chunks, key=lambda c: c.distance)):
            cost = count_tokens(c.text)
            if extraits and used + cost > budget:
                continue
            used += cost
            extraits.append(
                f"[Extrait {len(extraits) + 1} — {c.metadata.get('heading_path', '')}]\n{c.text}"
            )
        parts = [fixed]
        if chapters_block:
            parts.append(chapters_block)
        if extraits:
            parts.append("# EXTRAITS DE LA THÈSE\n\n" + "\n\n".join(extraits))
        parts.append(question_line)
        return "\n\n".join(parts)

    def _answer_level1(
        self,
        question: str,
        reformulated: str,
        query_embedding: list[float],
        history: list[dict[str, str]] | None,
        session_id: str,
    ) -> tuple[ChatExchange, list[dict]]:
        s = self._settings
        chapters, pool = self._retrieve(query_embedding)
        if not pool:
            return (
                ChatExchange(
                    answer=(
                        "L'index de la thèse est vide. Lancez "
                        "`python scripts/build_corpus.py` pour le construire."
                    )
                ),
                [],
            )
        chunks = self._select_chunks_with_parent_window(pool)
        context = self._assemble_context(chapters, chunks, reformulated)

        cache_key = f"these-{session_id}"
        messages: list[dict[str, str]] = [
            # Préfixe fixe (prompt + résumé global + ToC) : beneficie du cache.
            {
                "role": "system",
                "content": SYSTEM_PROMPT + "\n\n" + self._global_summary_and_toc(),
            },
        ]
        messages.extend(history or [])
        messages.append({"role": "user", "content": context})
        resp = self._mistral.chat(
            messages, model=s.chat_model, prompt_cache_key=cache_key
        )
        calls = [_usage_dict(resp)]
        answer = extract_text(resp.choices[0].message.content)
        sources = sorted(
            {
                c.metadata.get("heading_path", "")
                for c in chunks
                if c.metadata.get("heading_path")
            }
        )
        return ChatExchange(answer=answer, sources=sources), calls

    # ------------------------------------------------------------------
    # Niveau 2 : escalade sur la thèse complète
    # ------------------------------------------------------------------

    def _answer_level2(
        self, question: str, history: list[dict[str, str]] | None, session_id: str
    ) -> tuple[ChatExchange, list[dict]]:
        s = self._settings
        these = self._full_these()
        if not these:
            raise RuntimeError("these.md absent : lancez scripts/build_corpus.py")
        cache_key = f"these-{session_id}"  # même clé : le préfixe thèse est caché
        thesis_block = (
            self._global_summary_and_toc()
            + "\n\n# THÈSE COMPLÈTE (texte intégral)\n\n"
            + these
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": thesis_block},
        ]
        messages.extend(history or [])
        messages.append({"role": "user", "content": f"Question : {question}"})
        resp = self._mistral.chat(
            messages, model=s.large_model, prompt_cache_key=cache_key
        )
        calls = [_usage_dict(resp)]
        answer = extract_text(resp.choices[0].message.content)
        return ChatExchange(answer=answer, sources=["these.md (texte intégral)"]), calls

    # ------------------------------------------------------------------
    # Fallback : niveau 1 classique (retrieval chunks, prompt simple)
    # ------------------------------------------------------------------

    def _answer_classic(
        self, question: str, query_embedding: list[float]
    ) -> ChatExchange:
        s = self._settings
        retrieved = self._store.query_type(
            query_embedding, s.top_k, "chunk"
        ) or self._store.query(query_embedding, s.top_k)
        if not retrieved:
            return ChatExchange(
                answer=(
                    "L'index de la thèse est vide. Lancez "
                    "`python scripts/build_corpus.py` pour le construire."
                )
            )
        context = "\n\n".join(
            f"[Extrait {i + 1}]\n{chunk.text}" for i, chunk in enumerate(retrieved)
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Extraits de la thèse :\n\n{context}\n\nQuestion : {question}",
            },
        ]
        answer = self._mistral.chat_text(messages, model=s.chat_model)
        sources = sorted(
            {
                c.metadata.get("heading_path", "")
                for c in retrieved
                if c.metadata.get("heading_path")
            }
        )
        return ChatExchange(answer=_clean_answer(answer), level="1",
                            sources=sources)

    # ------------------------------------------------------------------

    def _log(
        self,
        session_id: str,
        question: str,
        reformulated: str | None,
        level: str,
        calls: list[dict],
    ) -> None:
        if self._query_log is not None:
            try:
                self._query_log.log(
                    session_id=session_id,
                    question=question,
                    reformulated=reformulated,
                    level=level,
                    calls=calls,
                )
            except Exception:
                pass
