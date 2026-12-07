"""recall(include_etches=False): raw signals only, so beliefs of the same scope cannot
crowd the deposited texts out of top_k (e.g. stored templates matched against a contact).

Offline: fake embeddings and a scripted extractor.
"""
from __future__ import annotations

import os

os.environ["EMBEDDING_PROVIDER"] = "fake"

import pytest                                          # noqa: E402

from app import config as _cfg                         # noqa: E402
from app.agents import (                               # noqa: E402
    ClaimExtractor, ConflictResolution, ConflictResolver, ExtractedClaim, ExtractionResult,
)
from app.embeddings import FakeEmbedding               # noqa: E402
from app.service import MemoryService                  # noqa: E402

SCOPE = "draftwriter/kimchi"
TEMPLATE_SOURCE = "writer_api.universal_template"
TEMPLATES = [f"fits: for a platform lead in fintech, variant {n}\nmessage: hello {n}" for n in range(4)]


class Scripted(ClaimExtractor):
    """Every signal files one short belief about its own template, as the real ones do."""

    def extract(self, text, known_entities=None, known_labels=None):
        name = "TPL-" + str(abs(hash(text)) % 10_000)
        return ExtractionResult(claims=[ExtractedClaim(
            entity_name=name, entity_type="template", property="template_status", value="active")])

    def extract_batch(self, texts, known_entities=None, known_labels=None):
        return [self.extract(t) for t in texts]


class Res(ConflictResolver):
    def resolve(self, e, p, c):
        return ConflictResolution(current_value=c[-1].value, status="settled",
                                  narrative="n", confidence=0.9)


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr(_cfg.settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(_cfg.settings, "ext_dir", str(tmp_path / "no-ext"))
    monkeypatch.setattr(_cfg.settings, "extract_min_batch", 1)
    s = MemoryService(embedder=FakeEmbedding(), extractor=Scripted(), resolver=Res())
    for text in TEMPLATES:
        s.remember(text, TEMPLATE_SOURCE, SCOPE)
    s.remember("a verdict on a template", "writer_api.template", SCOPE)
    s.remember("a template of another tenant", TEMPLATE_SOURCE, "draftwriter/other")
    s.sleep()
    return s


QUERY = "for a platform lead in fintech"


def test_by_default_beliefs_and_signals_are_blended(svc):
    origins = {h.origin for h in svc.recall(QUERY, scope=SCOPE, top_k=50)}
    assert origins == {"etch", "signal"}


def test_signals_only_returns_no_belief(svc):
    hits = svc.recall(QUERY, scope=SCOPE, top_k=50, include_etches=False)
    assert hits and {h.origin for h in hits} == {"signal"}
    assert {h.scope for h in hits} == {SCOPE}


def test_signals_only_with_source_returns_exactly_that_writers_texts(svc):
    hits = svc.recall(QUERY, scope=SCOPE, source=TEMPLATE_SOURCE, top_k=50, include_etches=False)
    assert sorted(h.content for h in hits) == sorted(TEMPLATES)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_beliefs_no_longer_take_places_in_top_k(svc):
    k = len(TEMPLATES)
    blended = svc.recall(QUERY, scope=SCOPE, source=TEMPLATE_SOURCE, top_k=k)
    only = svc.recall(QUERY, scope=SCOPE, source=TEMPLATE_SOURCE, top_k=k, include_etches=False)
    assert len(only) == k and {h.origin for h in only} == {"signal"}
    assert sum(h.origin == "signal" for h in blended) <= len(only)


def test_signals_only_is_empty_without_signals_or_when_time_travelling(svc):
    assert svc.recall(QUERY, scope=SCOPE, include_etches=False, include_signals=False) == []
    assert svc.recall(QUERY, scope=SCOPE, include_etches=False,
                      as_of="2030-01-01T00:00:00Z") == []


def test_signals_only_reaches_rest_and_mcp(svc, monkeypatch):
    from fastapi.testclient import TestClient

    from app import main, mcp_server
    monkeypatch.setattr(main, "get_service", lambda: svc)
    monkeypatch.setattr(mcp_server, "_svc", lambda: svc)
    client = TestClient(main.app)

    body = {"query": QUERY, "scope": SCOPE, "source": TEMPLATE_SOURCE, "top_k": 50}
    blended = client.post("/v1/recall", json=body).json()["results"]
    only = client.post("/v1/recall", json={**body, "include_etches": False}).json()["results"]
    assert {h["origin"] for h in blended} == {"etch", "signal"}
    assert {h["origin"] for h in only} == {"signal"} and len(only) == len(TEMPLATES)

    hits = mcp_server.recall(query=QUERY, scope=SCOPE, source=TEMPLATE_SOURCE, top_k=50,
                             include_etches=False)
    assert {h["origin"] for h in hits} == {"signal"} and len(hits) == len(TEMPLATES)
