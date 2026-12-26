FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# git: only used when the configuration comes from a repository (ETCHMEM_CONFIG_REPO).
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first (better layer caching).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Local embedding backend (fastembed / ONNX — no PyTorch). Required when
# EMBEDDING_PROVIDER=local (Kimchi has no embeddings API). Model weights
# download on first use into ETCHMEM_DATA_DIR/fastembed (PVC).
COPY requirements-local.txt .
RUN pip install --no-cache-dir -r requirements-local.txt

COPY app ./app

# Configuration (vocabulary, collections, agents) is NOT part of the image:
# mount a folder at /config, or set ETCHMEM_CONFIG_REPO to pull it from Git.
# It is re-read when it changes; see config.example/.
ENV ETCHMEM_CONFIG_DIR=/config

# Fallback for deployments from before 0.6 that have no /config: the example
# vocabulary baked into the image, as it was.
COPY ext ./ext
ENV ETCHMEM_EXT_DIR=/srv/ext

# Data dir: DuckDB files (when ETCHMEM_DATABASE_URL is unset), exports and the
# local embedding model cache. Mount a volume here.
ENV ETCHMEM_DATA_DIR=/data
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
