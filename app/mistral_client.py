"""Client Mistral minimal : embeddings, complétion de chat et API Batch.

Cible le SDK officiel mistralai >= 3 (import depuis mistralai.client).
"""
from __future__ import annotations

import json
import time
from typing import Any

from mistralai.client import Mistral

from app.config import Settings

# L'API accepte 96 entrées max par requête d'embeddings ; on marge à 64.
_EMBED_BATCH_SIZE = 64

# Endpoint des requêtes inline de l'API Batch.
BATCH_CHAT_ENDPOINT = "/v1/chat/completions"


def extract_text(content: Any) -> str:
    """Normalise le contenu d'un message : str, ou liste de chunks (texte)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for chunk in content:
        text = getattr(chunk, "text", None)
        if text:
            parts.append(text)
        elif isinstance(chunk, dict) and chunk.get("type") == "text":
            parts.append(chunk.get("text", ""))
    return "".join(parts)


class MistralClient:
    """Enveloppe fine autour du SDK officiel mistralai."""

    def __init__(self, settings: Settings):
        if not settings.mistral_api_key:
            raise RuntimeError(
                "MISTRAL_API_KEY est absente : définissez-la dans le fichier .env "
                "ou dans l'environnement."
            )
        self._settings = settings
        self._client = Mistral(api_key=settings.mistral_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Retourne un embedding par texte, dans l'ordre d'entrée."""
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[start : start + _EMBED_BATCH_SIZE]
            response = self._client.embeddings.create(
                model=self._settings.embed_model, inputs=batch
            )
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def chat(self, messages: list[dict[str, str]], *,
             model: str | None = None, max_tokens: int | None = None,
             temperature: float | None = None,
             prompt_cache_key: str | None = None,
             reasoning_effort: str | None = None) -> Any:
        """Complétion de chat non streamée : retourne la réponse complète.

        ``prompt_cache_key`` (stable par session) active le prompt caching :
        le préfixe commun des messages est relu en cache entre requêtes.
        ``reasoning_effort="none"`` désactive la réflexion (utile pour les
        résumés : le budget max_tokens est alors consacré au texte).
        """
        kwargs: dict[str, Any] = {
            "model": model or self._settings.chat_model,
            "messages": messages,
            "temperature": (
                temperature if temperature is not None else self._settings.temperature
            ),
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if prompt_cache_key is not None:
            kwargs["prompt_cache_key"] = prompt_cache_key
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        return self._client.chat.complete(**kwargs)

    def chat_text(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Complétion de chat : uniquement le contenu texte de la réponse."""
        response = self.chat(messages, **kwargs)
        return extract_text(response.choices[0].message.content)

    # ------------------------------------------------------------------
    # API Batch (remise -50 %) : jobs inline, sans fichier .jsonl à uploader.
    # ------------------------------------------------------------------

    def create_batch(self, requests: list[dict[str, Any]], model: str,
                     timeout_hours: int = 24) -> str:
        """Crée un job Batch à partir de requêtes inline ; retourne son id."""
        job = self._client.batch.jobs.create(
            endpoint=BATCH_CHAT_ENDPOINT,
            requests=[{"custom_id": r["custom_id"], "body": r["body"]}
                      for r in requests],
            model=model,
            timeout_hours=timeout_hours,
        )
        return job.id

    def wait_batch(self, job_id: str, poll_s: float = 20.0,
                   timeout_s: float = 3600.0) -> Any:
        """Attend la fin d'un job Batch (SUCCESS / FAILED / CANCELLED...)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            job = self._client.batch.jobs.get(job_id=job_id)
            status = str(job.status)
            if status.upper() in ("SUCCESS", "FAILED", "CANCELLED", "TIMEOUT"):
                return job
            time.sleep(poll_s)
        raise TimeoutError(f"job Batch {job_id} toujours en cours après {timeout_s}s")

    def batch_results(self, job: Any) -> dict[str, dict[str, Any]]:
        """Télécharge le fichier de sortie et retourne {custom_id: résultat}.

        Chaque résultat contient ``content`` (texte de la réponse) et
        ``usage`` si présent ; les entrées en erreur ont ``error``.
        """
        if not getattr(job, "output_file", None):
            raise RuntimeError(f"job Batch {job.id} sans fichier de sortie")
        response = self._client.files.download(file_id=job.output_file)
        payload = response.content.decode("utf-8")
        results: dict[str, dict[str, Any]] = {}
        for line in payload.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            custom_id = row.get("custom_id", "")
            if row.get("error"):
                results[custom_id] = {"error": row["error"]}
                continue
            body = row.get("response", {}).get("body", {})
            choices = body.get("choices") or []
            content = ""
            if choices:
                content = extract_text(choices[0].get("message", {}).get("content"))
            results[custom_id] = {
                "content": content,
                "usage": body.get("usage", {}),
            }
        return results

    def run_batch(self, requests: list[dict[str, Any]], model: str, **wait_kwargs
                  ) -> dict[str, dict[str, Any]]:
        """Crée, attend et récupère un job Batch en une fois."""
        job_id = self.create_batch(requests, model)
        job = self.wait_batch(job_id, **wait_kwargs)
        status = str(job.status).upper()
        if status != "SUCCESS":
            raise RuntimeError(f"job Batch {job_id} : statut {status}")
        return self.batch_results(job)

    def run_chat_request(self, body: dict[str, Any], model: str) -> dict[str, Any]:
        """Rejoue une requête (format Batch) via l'API chat classique.

        Utilisé comme repli quand l'API Batch n'est pas activée sur le
        compte : même contenu, plein tarif.
        """
        resp = self.chat(
            body["messages"],
            model=body.get("model", model),
            max_tokens=body.get("max_tokens"),
            temperature=body.get("temperature", 0.0),
            reasoning_effort=body.get("reasoning_effort"),
        )
        usage = getattr(resp, "usage", None)
        return {
            "content": extract_text(resp.choices[0].message.content),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
            } if usage else {},
        }
