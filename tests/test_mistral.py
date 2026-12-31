"""Mistral as an option: mistral-embed (1024 dimensions) for embeddings, and `mistral:` chat
models with one connection pool per event loop, as etchmem calls models from several threads."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx2
import pytest

from app import embeddings
from app.config import settings
from app.embeddings import MistralEmbedding, build_embedder


def _embedder(handler, **kwargs) -> MistralEmbedding:
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    return MistralEmbedding("mistral-embed", "key", client=client, **kwargs)


def _reply(request: httpx2.Request, dim: int = 1024) -> httpx2.Response:
    texts = json.loads(request.content)["input"]
    # Out of order on purpose: the reply's `index` decides, not its position.
    data = [{"object": "embedding", "index": i, "embedding": [float(len(t))] * dim}
            for i, t in reversed(list(enumerate(texts)))]
    return httpx2.Response(200, json={"object": "list", "model": "mistral-embed", "data": data})


def test_mistral_embed_gives_1024_dimensions_in_input_order():
    seen: list[httpx2.Request] = []

    def handler(request):
        seen.append(request)
        return _reply(request)

    embedder = _embedder(handler)
    vectors = embedder.embed(["a", "bbb", ""])
    assert embedder.dim == 1024 and [len(v) for v in vectors] == [1024] * 3
    assert [v[0] for v in vectors] == [1.0, 3.0, 1.0]          # "" was sent as " "
    request = seen[0]
    assert str(request.url) == "https://api.mistral.ai/v1/embeddings"
    assert request.headers["authorization"] == "Bearer key"
    assert json.loads(request.content) == {"model": "mistral-embed", "input": ["a", "bbb", " "]}
    assert embedder.embed([]) == [] and len(seen) == 1


def test_many_texts_go_out_in_batches_and_a_refused_batch_is_halved():
    sizes: list[int] = []

    def handler(request):
        texts = json.loads(request.content)["input"]
        sizes.append(len(texts))
        if len(texts) > 8:
            return httpx2.Response(400, json={"message": "Too many tokens in batch"})
        return _reply(request)

    texts = [f"text {i}" for i in range(40)]
    vectors = _embedder(handler).embed(texts)
    assert [v[0] for v in vectors] == [float(len(t)) for t in texts]
    assert sizes[0] == 32 and max(s for s in sizes if s <= 8) == 8 and sum(s <= 8 for s in sizes) == 5


def test_a_rate_limit_is_retried_and_other_errors_are_reported(monkeypatch):
    monkeypatch.setattr(embeddings.time, "sleep", lambda seconds: None)
    calls = {"n": 0}

    def limited(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx2.Response(429, headers={"retry-after": "0"}, json={"message": "slow down"})
        return _reply(request)

    assert len(_embedder(limited).embed(["a"])) == 1 and calls["n"] == 3

    with pytest.raises(RuntimeError, match="401"):
        _embedder(lambda request: httpx2.Response(401, json={"message": "Unauthorized"})).embed(["a"])
    with pytest.raises(RuntimeError, match="expected 1024"):
        _embedder(lambda request: _reply(request, dim=256)).embed(["a"])


def test_the_provider_is_chosen_by_configuration_and_needs_a_key(monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "mistral")
    monkeypatch.setattr(settings, "mistral_api_key", "")
    embedder = build_embedder()
    assert isinstance(embedder, MistralEmbedding) and embedder.name == "mistral"
    assert embedder.dim == 1024                                 # known without a request
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        embedder.embed(["a"])


def test_a_database_built_for_another_embedding_size_is_refused(tmp_path):
    from app.db import DuckDb

    db = DuckDb(str(tmp_path / "x.duckdb"), 1536)
    db.execute("CREATE TABLE signals (id VARCHAR, embedding {VECTOR})")
    db.close()
    db = DuckDb(str(tmp_path / "x.duckdb"), 1024)
    with pytest.raises(RuntimeError, match="1536-dimension"):
        db.check_vector_dim("signals", "embedding")
    db.close()


def test_the_pipeline_runs_on_1024_dimension_embeddings(tmp_path, monkeypatch):
    """Deposit, consolidate and recall with mistral-embed sized vectors in the database."""
    from app.agents import (
        ClaimExtractor,
        ConflictResolution,
        ConflictResolver,
        ExtractedClaim,
        ExtractionResult,
    )
    from app.embeddings import FakeEmbedding
    from app.service import MemoryService

    class Scripted(ClaimExtractor):
        def extract(self, text, known_entities=None, known_labels=None):
            return ExtractionResult(claims=[ExtractedClaim(
                entity_name="Acme Corp", entity_type="company",
                property="contract_status", value="signed")])

        def extract_batch(self, texts, known_entities=None, known_labels=None):
            return [self.extract(t) for t in texts]

    class Res(ConflictResolver):
        def resolve(self, e, p, c):
            return ConflictResolution(current_value=c[-1].value, status="settled",
                                      narrative="n", confidence=0.9)

    words = FakeEmbedding(dim=1024)

    def handler(request):
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": v} for i, v in enumerate(words.embed(texts))]
        return httpx2.Response(200, json={"data": data})

    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "ext_dir", str(tmp_path / "no-ext"))
    monkeypatch.setattr(settings, "extract_min_batch", 1)
    svc = MemoryService(embedder=_embedder(handler), extractor=Scripted(), resolver=Res())
    assert svc.stores.dim == 1024
    svc.remember("Acme Corp signed the contract on Monday", "crm", "sales")
    svc.remember("The weather in Lisbon is mild", "notes", "sales")
    svc.sleep()
    found = svc.recall("Acme Corp contract", scope="sales", top_k=5)
    assert found and "Acme Corp" in " ".join(item.model_dump_json() for item in found)


# ── `mistral:` chat models ───────────────────────────────────────────────────

_MODELS_SEEN: set[str] = set()


class _Chat(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # keep the connection open, so a shared pool would reuse it

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _MODELS_SEEN.add(body["model"])
        out = json.dumps({
            "id": "c1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "pong", "tool_calls": None}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_a_mistral_model_is_called_from_several_threads(monkeypatch):
    pytest.importorskip("pydantic_ai")
    pytest.importorskip("mistralai")
    from pydantic_ai import Agent
    from pydantic_ai.models.mistral import MistralModel

    from app.llm import LoopLocalTransport, model_for

    monkeypatch.setattr(settings, "mistral_api_key", "test")
    model = model_for("mistral:mistral-5-nano")
    assert isinstance(model, MistralModel) and model.model_name == "mistral-5-nano"
    assert isinstance(model.client.sdk_configuration.async_client._transport, LoopLocalTransport)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model.client.sdk_configuration.server_url = f"http://127.0.0.1:{server.server_address[1]}"
        agent = Agent(model, model_settings={"timeout": 20.0})
        with ThreadPoolExecutor(4) as pool:      # run_sync: one event loop per thread
            replies = list(pool.map(lambda i: agent.run_sync(f"ping {i}").output, range(12)))
    finally:
        server.shutdown()
    assert replies == ["pong"] * 12 and _MODELS_SEEN == {"mistral-5-nano"}


def test_a_missing_mistral_key_does_not_stop_startup(monkeypatch):
    pytest.importorskip("pydantic_ai")
    pytest.importorskip("mistralai")
    from app.llm import model_for

    monkeypatch.setattr(settings, "mistral_api_key", None)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    assert model_for("mistral:mistral-5-nano").model_name == "mistral-5-nano"
