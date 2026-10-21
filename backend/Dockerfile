# Build context is the repository root (see compose.yaml), because this
# image needs both backend/ and a slice of ml/ (the graph model class and
# config loader the API imports at runtime for inference).
FROM python:3.11-slim

WORKDIR /srv

COPY backend/pyproject.toml backend/pyproject.toml
COPY backend/app backend/app
# Editable install: app/core/config.py and app/services/model_service.py
# locate the repo root via __file__, which only resolves correctly if the
# package keeps living at this path rather than being copied into
# site-packages by a regular install.
RUN pip install --no-cache-dir -e ./backend

# Only the pure-Python inference-time modules from ml/ -- not the training
# dependencies (rdkit, scikit-learn, matplotlib) that the backend never
# imports.
COPY ml/preprocessing ml/preprocessing
COPY ml/graphs ml/graphs
COPY ml/models ml/models
COPY ml/configs ml/configs

ENV NEXUSDDI_HOST=0.0.0.0 \
    NEXUSDDI_PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

WORKDIR /srv/backend
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
