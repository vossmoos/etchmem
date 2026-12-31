"""
Pluggable embedding providers.

The rest of the app talks only to the EmbeddingProvider ABC, never to a
specific SDK. Three built-in backends:

  - OpenAIEmbedding  (default)  — text-embedding-3-small, 1536 dims.
  - MistralEmbedding            — mistral-embed, 1024 dims.
  - LocalEmbedding              — fastembed / ONNX, fully offline after
                                  the model weights are cached.

A `FakeEmbedding` is provided for tests / offline CI (deterministic hash).

Select via settings.embedding_provider ("openai" | "mistral" | "local"). To add
a new backend, subclass EmbeddingProvider and register it in `build_embedder`.

The vector size belongs to the model and is stored in the database, so a
database is tied to the embedding model it was built with (see
Db.check_vector_dim).
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from pathlib import Path

from app.config import settings


class EmbeddingProvider(ABC):
    """Single-purpose interface: turn text into fixed-size float vectors."""

    name: str = "base"

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of the produced vectors (fixed)."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns one vector per input."""

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


# ── OpenAI ───────────────────────────────────────────────────────────────────

_OPENAI_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedding(EmbeddingProvider):
    name = "openai"

    def __init__(self, model: str, api_key: str | None) -> None:
        self._model = model
        self._dim = _OPENAI_DIMS.get(model, 1536)
        self._api_key = api_key
        self._client = None

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._ensure_client()
        # OpenAI rejects empty strings; substitute a single space.
        clean = [t if t.strip() else " " for t in texts]
        resp = client.embeddings.create(model=self._model, input=clean)
        return [d.embedding for d in resp.data]


# ── Mistral ──────────────────────────────────────────────────────────────────

_MISTRAL_DIMS = {
    "mistral-embed": 1024,
    "codestral-embed": 1536,
}


class MistralEmbedding(EmbeddingProvider):
    """Mistral's embeddings endpoint over plain HTTP, so it does not depend on the
    layout of the `mistralai` SDK (which changed between major versions)."""

    name = "mistral"
    # Texts per request. Mistral also caps the tokens of one request; a batch it
    # refuses for size is halved and sent again, so the cap need not be known here.
    batch_size = 32
    max_retries = 4

    def __init__(self, model: str, api_key: str | None,
                 base_url: str = "https://api.mistral.ai", client=None) -> None:
        self._model = model
        self._dim = _MISTRAL_DIMS.get(model, 1024)
        self._api_key = (api_key or "").strip()
        self._url = base_url.rstrip("/") + "/v1/embeddings"
        self._client = client

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_client(self):
        if not self._api_key:
            raise RuntimeError(
                "MISTRAL_API_KEY is not set: EMBEDDING_PROVIDER=mistral needs it.")
        if self._client is None:
            import httpx2

            self._client = httpx2.Client(timeout=httpx2.Timeout(60.0, connect=5.0))
        return self._client

    def _post(self, batch: list[str]):
        client = self._ensure_client()
        for attempt in range(self.max_retries + 1):
            resp = client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": batch},
            )
            # Rate limit or a server error: wait and send the same batch again.
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                try:
                    wait = float(resp.headers.get("retry-after", ""))
                except ValueError:
                    wait = 0.5 * 2 ** attempt
                time.sleep(min(wait, 30.0))
                continue
            return resp
        return resp

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        resp = self._post(batch)
        if resp.status_code == 400 and len(batch) > 1:
            # Most often "too many tokens in this request": two smaller requests.
            half = len(batch) // 2
            return self._embed_batch(batch[:half]) + self._embed_batch(batch[half:])
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Mistral embeddings request failed ({resp.status_code}): {resp.text[:300]}")
        data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
        vectors = [d["embedding"] for d in data]
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Mistral returned {len(vectors)} embeddings for {len(batch)} texts.")
        if vectors and len(vectors[0]) != self._dim:
            raise RuntimeError(
                f"Mistral model {self._model!r} returned {len(vectors[0])}-dimension "
                f"embeddings, expected {self._dim}.")
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Empty strings are rejected; substitute a single space.
        clean = [t if t.strip() else " " for t in texts]
        out: list[list[float]] = []
        for start in range(0, len(clean), self.batch_size):
            out.extend(self._embed_batch(clean[start:start + self.batch_size]))
        return out


# ── Local (fastembed / ONNX — no PyTorch) ────────────────────────────────────

class LocalEmbedding(EmbeddingProvider):
    name = "local"

    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        self._model_name = model
        self._cache_dir = cache_dir
        self._model = None
        self._dim_cached: int | None = None

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            kwargs: dict = {"model_name": self._model_name}
            if self._cache_dir:
                Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = self._cache_dir
            self._model = TextEmbedding(**kwargs)
            self._dim_cached = int(self._model.embedding_size)
        return self._model

    @property
    def dim(self) -> int:
        if self._dim_cached is None:
            self._ensure_model()
        return int(self._dim_cached)  # type: ignore[arg-type]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        # Empty strings can confuse tokenizers; keep a single space.
        clean = [t if t.strip() else " " for t in texts]
        return [vec.tolist() for vec in model.embed(clean)]


# ── Fake (deterministic, offline; tests/CI) ──────────────────────────────────

class FakeEmbedding(EmbeddingProvider):
    """Deterministic hash embedding — no network, for tests only."""

    name = "fake"

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for token in text.lower().split():
                h = int(hashlib.sha256(token.encode()).hexdigest(), 16)
                vec[h % self._dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


# ── Factory ──────────────────────────────────────────────────────────────────

def build_embedder() -> EmbeddingProvider:
    provider = settings.embedding_provider.lower()
    if provider == "openai":
        return OpenAIEmbedding(settings.openai_embedding_model, settings.openai_api_key)
    if provider == "mistral":
        return MistralEmbedding(settings.mistral_embedding_model, settings.mistral_api_key)
    if provider == "local":
        cache = str(Path(settings.data_dir) / "fastembed")
        return LocalEmbedding(settings.local_embedding_model, cache_dir=cache)
    if provider == "fake":
        return FakeEmbedding()
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider!r}")
