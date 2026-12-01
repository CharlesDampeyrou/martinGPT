"""Configuration centralisée, lue depuis l'environnement ou un fichier .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Réglages de l'application, surchargés par l'environnement ou .env."""

    # API Mistral (https://console.mistral.ai/)
    mistral_api_key: str = ""
    chat_model: str = "mistral-small-latest"  # niveau 1 (rapide, par défaut)
    large_model: str = "mistral-large-4"  # niveau 2 (escalade) + résumés
    summary_model: str = "mistral-large-4"  # résumés hors ligne (Batch API)
    embed_model: str = "mistral-embed"

    # Document et index
    latex_dir: Path = BASE_DIR / "latex_src"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    collection_name: str = "thesis"

    # Corpus prétraité (généré une fois par scripts/build_corpus.py).
    # these.md / resumes.json / toc.md sont immuables après génération :
    # toute modification casse le prompt caching de Mistral.
    data_dir: Path = BASE_DIR / "data"
    these_md: Path = BASE_DIR / "data" / "these.md"
    resumes_json: Path = BASE_DIR / "data" / "resumes.json"
    toc_md: Path = BASE_DIR / "data" / "toc.md"
    chunks_json: Path = BASE_DIR / "data" / "chunks.json"
    cache_db: Path = BASE_DIR / "data" / "martingpt.sqlite3"

    # RAG
    top_k: int = 6
    temperature: float = 0.2
    # Nombre de tours de dialogue (question + réponse) conservés en mémoire.
    max_history_turns: int = 4

    # Découpage du corpus (tokens, approximation tiktoken cl100k_base)
    chunk_min_tokens: int = 512
    chunk_max_tokens: int = 1024
    chunk_overlap_ratio: float = 0.15

    # RAG hiérarchique à deux niveaux
    top_chunks: int = 5  # meilleurs chunks de niveau 1
    retrieval_pool: int = 12  # candidats chunks avant fenêtre parent
    top_chapter_summaries: int = 3
    context_max_tokens: int = 14_000  # budget contexte niveau 1 (~10-15k)

    # Cache question-réponse local (similarité cosinus sur l'embedding)
    cache_similarity_threshold: float = 0.95

    # Anti-abus : requêtes /chat autorisées par IP et par fenêtre (secondes).
    rate_limit_max: int = 12
    rate_limit_window_s: int = 60

    # API publique (app/api.py), déployée seule sur le serveur cloud.
    # Origines CORS autorisées, séparées par des virgules ("*" = toutes).
    api_allowed_origins: str = "*"
    # Jeton Bearer optionnel : si renseigné, les routes /api/* exigent
    # `Authorization: Bearer <API_TOKEN>` (401 sinon).
    api_token: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# Coût estimé en EUR par million de tokens (à ajuster selon la grille Mistral :
# https://mistral.ai/technology#pricing). "cached" = tokens lus en cache
# (prompt caching, ~90 % de remise), "batch" = remise -50 % de l'API Batch.
PRICING_EUR_PER_MTOK: dict[str, dict[str, float]] = {
    "mistral-large-4": {"input": 2.0, "output": 6.0, "cached": 0.2},
    "mistral-large-latest": {"input": 2.0, "output": 6.0, "cached": 0.2},
    "mistral-small-latest": {"input": 0.2, "output": 0.6, "cached": 0.02},
    "mistral-medium-latest": {"input": 0.4, "output": 2.0, "cached": 0.04},
    "mistral-embed": {"input": 0.1, "output": 0.0, "cached": 0.01},
}
PRICING_DEFAULT = {"input": 1.0, "output": 3.0, "cached": 0.1}
BATCH_DISCOUNT = 0.5


def estimate_cost_eur(model: str, prompt_tokens: int, cached_tokens: int,
                      completion_tokens: int, batch: bool = False) -> float:
    """Coût estimé d'un appel, en EUR (tokens non cachés + cachés + sortie)."""
    p = PRICING_EUR_PER_MTOK.get(model, PRICING_DEFAULT)
    factor = BATCH_DISCOUNT if batch else 1.0
    uncached = max(0, prompt_tokens - cached_tokens)
    cost = (
        uncached * p["input"]
        + cached_tokens * p["cached"]
        + completion_tokens * p["output"]
    ) / 1_000_000 * factor
    return cost


@lru_cache
def get_settings() -> Settings:
    return Settings()
