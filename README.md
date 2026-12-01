# martinGPT

Site web regroupant des mini-projets IA. Premier projet : un chatbot qui
répond aux questions sur une thèse de doctorat (détection d'anomalies sur
séries temporelles en aéronautique), avec les sections sources citées.

## Stack

```
latex_src (sources LaTeX)          # document de référence
  └── pandoc                       # LaTeX -> these.md (--wrap=none)
  └── app/rag/markdown_chunks.py   # découpage 512-1024 tokens, overlap 15 %
  └── mistral-embed                # embeddings via API Mistral
  └── ChromaDB (data/chroma)       # index vectoriel persistant
                                     # (chunks + résumés de chapitres + global)
  └── mistral-small-latest         # niveau 1 : réponse + citations
  └── mistral-large-4              # niveau 2 (escalade) + résumés (Batch -50 %)
app/ (FastAPI + Jinja2)            # site web, zéro JavaScript (dev local)
app/api.py                         # API JSON seule (serveur cloud, site perso)
Docker Compose + Caddy             # docker-compose.yml (site) +
                                   # docker-compose.api.yml (API seule)
Docker image                       # embarque le corpus (data/) ; entrée par
                                   # défaut = API (APP_MODULE=api), utilisable
                                   # telle quelle sur OVH AI Deploy
```

L'interface ne contient aucun JavaScript : formulaire HTML classique,
rechargement de page, contexte de conversation porté par un cookie HttpOnly.

## Architecture RAG hiérarchique à deux niveaux

Prétraitement hors ligne (une seule fois, `scripts/build_corpus.py`) :
`latex_src/` → `data/these.md` (pandoc, préambule et figures nettoyés, légendes
conservées) → chunks avec métadonnées (chapitre, section, position) +
`data/toc.md` + résumés (global ~800 tokens, par chapitre ~300-400 tokens) via
l'API Batch de Mistral (`data/resumes.json`) → index ChromaDB avec trois types
de documents (`chunk`, `resume_chapitre`, `resume_global`).
`these.md` et `resumes.json` sont immuables après génération (prompt caching).

Requête (`app/rag/pipeline.py`) :
1. **Cache local** (SQLite, `data/martingpt.sqlite3`) : question normalisée ou
   similarité > 0.95 sur l'embedding → réponse stockée, zéro appel API.
2. **Niveau 1** (~10-15k tokens de contexte) : reformulation conversationnelle
   si historique, retrieval hybride (résumés + chunks), contexte assemblé
   (résumé global + ToC + 2-3 résumés de chapitres + 5 meilleurs chunks avec
   fenêtre parent, question en dernier), appel à `CHAT_MODEL` avec
   `prompt_cache_key` stable par session. Le modèle termine par
   `CONFIDENCE: SUFFISANT` ou `CONFIDENCE: CONTEXTE_INSUFFISANT` (champ retiré
   avant affichage).
3. **Niveau 2** (escalade si `CONTEXTE_INSUFFISANT`) : [résumé global + ToC] +
   thèse complète (`these.md`) + question sur `LARGE_MODEL`, même
   `prompt_cache_key` pour bénéficier du prompt caching sur le préfixe thèse.

En cas d'erreur de classification ou d'API, le fallback est toujours le niveau 1
classique (retrieval chunks) — jamais de crash. Chaque requête est loggée
(niveau, tokens, dont cachés, coût estimé, reformulation) : voir
`GET /stats` ou `python scripts/stats.py`.

## API publique (intégration sur un autre site)

Une seconde entrée, `app/api.py`, expose le chatbot en JSON sans aucune page
HTML : c'est celle déployée seule sur le serveur cloud et consommée par le
site perso. Lancement local : `uvicorn app.api:app --reload` — la
documentation Swagger générée est sur http://localhost:8000/docs.

| Méthode | Route        | Auth   | Description |
|---------|--------------|--------|-------------|
| GET     | `/health`    | non    | Sonde : `{"status": "ok", "indexed_chunks": N}` |
| POST    | `/api/chat`  | Bearer | Réponse du chatbot à une question |
| GET     | `/api/stats` | Bearer | Totaux du jour (UTC) : requêtes, tokens, coût estimé |

Auth : si `API_TOKEN` est renseigné dans `.env`, les routes `/api/*` exigent
l'en-tête `Authorization: Bearer <API_TOKEN>` (sinon 401) ; `/health` reste
public. Laissez `API_TOKEN` vide pour un accès public — le rate limiting par
IP s'applique de toute façon (`RATE_LIMIT_MAX` requêtes par
`RATE_LIMIT_WINDOW_S` secondes, 429 au-delà).

CORS : `API_ALLOWED_ORIGINS` liste les origines du navigateur autorisées,
séparées par des virgules (ex. `https://charles-dampeyrou.fr`) ; `*` autorise
tout.

### `POST /api/chat`

Requête :

```json
{
  "question": "Comment le givrage est-il détecté ?",
  "history": [
    {"role": "user", "content": "question précédente"},
    {"role": "assistant", "content": "réponse précédente"}
  ],
  "session_id": "visiteur-42"
}
```

- `question` (obligatoire, non vide) : la question posée.
- `history` (optionnel) : échanges précédents de la conversation, gérés côté
  client. Sert à la reformulation (« et pour le compresseur ? »).
- `session_id` (optionnel) : identifiant de conversation choisi par le client,
  à garder stable par fil de discussion — il sert de `prompt_cache_key`
  Mistral (tokens du préfixe moins facturés). Vide = session anonyme générée
  à la volée.

Réponse 200 :

```json
{
  "answer": "…",
  "level": "1",
  "reformulated": null,
  "sources": ["Chapitre 4 > Modèle hybride"]
}
```

- `level` : `"1"` (contexte ciblé), `"2"` (escalade sur la thèse complète) ou
  `"cache"` (réponse servie depuis le cache local, zéro appel API).
- `reformulated` : la question réécrite de façon autonome, si l'historique
  en contenait une (`null` sinon).
- `sources` : sections de la thèse utilisées comme extraits (niveau 1) ;
  vide si `level` vaut `"2"` (thèse complète) ou `"cache"`.

Codes d'erreur : `422` question manquante ou vide, `401` jeton absent ou
invalide, `429` rate limit dépassé, `500` mauvaise configuration (clé API
manquante), `502` erreur transitoire du modèle.

Exemples :

```bash
curl -X POST https://api.martin-gpt.fr/api/chat \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Comment le givrage est-il détecté ?", "session_id": "visiteur-42"}'
```

```js
const r = await fetch("https://api.martin-gpt.fr/api/chat", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": `Bearer ${API_TOKEN}`,  // seulement si API_TOKEN est renseigné
  },
  body: JSON.stringify({ question, history, session_id }),
});
const { answer, level, sources } = await r.json();
```

## Démarrage local

```bash
# Environnement conda dédié au projet
conda create -y -p .venv python=3.12
.venv/bin/pip install -r requirements-dev.txt

# pandoc (conversion LaTeX -> Markdown) : apt install pandoc, ou binaire
# statique dans ~/.local/bin/pandoc, ou variable d'env PANDOC=/chemin/pandoc

cp .env.example .env                # renseigner MISTRAL_API_KEY

# Construire le corpus (these.md, résumés, index) — une seule fois
.venv/bin/python scripts/build_corpus.py

# Lancer le site
.venv/bin/uvicorn app.main:app --reload   # http://localhost:8000

# Lancer seulement l'API (comme sur le serveur cloud)
.venv/bin/uvicorn app.api:app --reload    # http://localhost:8000/docs
```

## Tests

```bash
.venv/bin/python -m pytest tests/
```

Les tests couvrent l'extraction LaTeX, le découpage Markdown, le cache Q/R et
le pipeline hiérarchique (avec clients simulés) — aucune clé API requise.

## Déploiement

Le corpus (`data/` : `these.md`, chunks, résumés, index Chroma, cache SQLite)
est **embarqué dans l'image** par le Dockerfile (`COPY data/ data/`) : le
construire localement **avant** chaque `docker build` avec
`python scripts/build_corpus.py` (il reste hors git via `.gitignore`, mais
fait partie du contexte de build via `.dockerignore`).

L'entrée par défaut de l'image est **l'API** (`ENV APP_MODULE=api`) : un
`docker run` de l'image ne lance que `app/api.py`, sans site. Le site complet
se lance en surchargeant `APP_MODULE=main` (c'est ce que fait le service `app`
de `docker-compose.yml`).

Trois cibles de déploiement :

| Cible | Comment | Entrée lancée |
|---|---|---|
| OVH AI Deploy (recommandé pour l'API) | pousser l'image sur GHCR, la déployer telle quelle | API (défaut de l'image) |
| VPS perso, API seule + HTTPS | `docker compose -f docker-compose.api.yml up -d --build` | API (`APP_MODULE=api`) |
| Local / VPS perso, site complet | `docker compose up -d --build` | site (`APP_MODULE=main`) |

### OVH AI Deploy (API seule)

1. Construire le corpus localement : `python scripts/build_corpus.py`
2. `docker build -t ghcr.io/<user>/mon-chatbot:latest .` puis `docker push ...`
   (package public, ou credentials de registre privés configurés côté OVH)
3. Sur AI Deploy, créer une app depuis l'image poussée : **aucune commande
   personnalisée nécessaire** (le défaut de l'image lance l'API), régler le
   port HTTP sur `8000`.
4. Variables d'environnement de l'app : `MISTRAL_API_KEY` (secret),
   `API_ALLOWED_ORIGINS=https://<site-perso>` (CORS), `API_TOKEN` si tu veux
   exiger `Authorization: Bearer <token>`. Aucun volume requis (le corpus est
   dans l'image) ; monter un volume sur `/app/data` uniquement si tu veux
   persister le cache Q/R et les logs entre les redémarrages.

> **Dépannage** : si les logs AI Deploy montrent
> `PermissionError: [Errno 13] Permission denied: '/app/app/api.py'` au
> démarrage (et un `NetworkError` côté site), c'est que la plateforme lance le
> conteneur avec un UID arbitraire non-root et que les fichiers copiés (mode
> 600 côté dépôt) ne lui sont pas lisibles. Corrigé dans le Dockerfile par
> `chmod -R a+rX /app` (+ `a+rwX` sur `/app/data` pour ChromaDB/SQLite) :
> reconstruire et repousser l'image. Si le conteneur tourne en lecture seule
> (erreur « Read-only file system »), monter impérativement un volume sur
> `/app/data`.

### Site complet (local / VPS perso)

1. `cp .env.example .env`, renseigner `MISTRAL_API_KEY` et `DOMAIN`.
2. `python scripts/build_corpus.py` (le corpus sera embarqué dans l'image).
3. `docker compose up -d --build` (Caddy obtient le certificat HTTPS
   automatiquement, en pointant le domaine vers l'IP du serveur).

### API seule sur VPS perso (avec Caddy)

1. `cp .env.example .env`, renseigner `MISTRAL_API_KEY` et `API_DOMAIN`
   (ex. `api.martin-gpt.fr`, DNS A/AAAA vers l'IP du serveur), ainsi que
   `API_ALLOWED_ORIGINS` et éventuellement `API_TOKEN`.
2. `python scripts/build_corpus.py`, puis
   `docker compose -f docker-compose.api.yml up -d --build` — Caddy obtient
   le certificat HTTPS automatiquement pour `API_DOMAIN`.

Dans les deux cas compose, `./data` est monté sur `/app/data` (emplacement du
corpus dans l'image) pour garder les données live en développement.

## Structure

```
app/
  main.py            # site : routes FastAPI, cookie de session, rate limiting, /stats
  api.py             # API JSON seule (déploiement cloud) : /api/chat, /health, /api/stats
  deps.py            # construction partagée du pipeline RAG (site + API)
  config.py          # réglages (.env) + estimation des coûts
  mistral_client.py  # SDK mistralai v3 (embeddings, chat, API Batch)
  chat_history.py    # mémoire de conversation en RAM (site uniquement)
  ratelimit.py       # fenêtre glissante par IP
  observability.py   # log SQLite des requêtes + totaux du jour
  rag/
    latex_extract.py   # extraction LaTeX historique (utilisée par le flatten)
    latex_flatten.py   # aplatissement LaTeX -> .tex unique pour pandoc
    markdown_chunks.py # these.md -> chunks (tokens, overlap, métadonnées) + ToC
    qa_cache.py        # cache Q/R local SQLite (normalisé + similarité)
    store.py           # ChromaDB (filtré par doc_type)
    pipeline.py        # RAG hiérarchique 2 niveaux + escalade + fallback
scripts/
  build_corpus.py    # prétraitement hors ligne complet (--only, --force)
  index_document.py  # alias obsolète -> build_corpus.py
  stats.py           # totaux du jour en CLI
templates/           # Jinja2 (base, accueil, chatbot, partials) — site uniquement
static/css/          # feuille de style unique — site uniquement
tests/               # pytest (extraction, chunks, cache, pipeline, routes site + API)
docker-compose.yml     # site complet (dev local / VPS perso)
docker-compose.api.yml # API seule (serveur cloud)
deploy/Caddyfile     # reverse proxy + HTTPS (UPSTREAM paramétrable)
```

## Évolutions possibles

- Réponses streamées (SSE) — la structure de `pipeline.py` s'y prête.
- Historique en Redis pour un déploiement multi-instances.
- Ajout de la bibliographie (biblio.bib) dans l'index.
- Un mini-projet = une route + un template + une carte sur l'accueil.
