FROM python:3.12-slim

# pandoc : conversion LaTeX -> Markdown (scripts/build_corpus.py)
RUN apt-get update && apt-get install -y --no-install-recommends pandoc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY templates/ templates/
COPY static/ static/
COPY scripts/ scripts/
COPY latex_src/ latex_src/

# Corpus prétraité embarqué dans l'image (these.md, chunks.json, résumés,
# index Chroma, cache SQLite) : construire data/ AVANT le build avec
#   python scripts/build_corpus.py
# data/ fait donc partie du contexte de build (pas dans .dockerignore).
COPY data/ data/

RUN useradd --create-home web && chown -R web:web /app \
    # Les plateformes managées (OVH AI Deploy, Kubernetes...) peuvent lancer
    # le conteneur avec un UID arbitraire non-root : rendre tout le code lisible
    # par tous, et le corpus (ChromaDB, cache SQLite : écrits à l'exécution)
    # lisible/inscriptible par tous, quel que soit l'UID effectif.
    && chmod -R a+rX /app \
    && chmod -R a+rwX /app/data
USER web

# Entrée lancée par défaut : l'API JSON seule (app/api.py), pour un déploiement
# direct sur OVH AI Deploy sans commande personnalisée.
# Le site complet (app/main.py) se lance en surchargeant APP_MODULE=main,
# comme le fait le service `app` de docker-compose.yml en local.
ENV APP_MODULE=api

EXPOSE 8000
CMD uvicorn "app.${APP_MODULE}:app" --host 0.0.0.0 --port 8000
