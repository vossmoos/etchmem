"""
Tests for the MCP interface: tools registered, mounted at /mcp, and the tool
functions drive the same service layer as REST. No network, no LLM key.
"""
from __future__ import annotations

import asyncio
import os
import tempfile

os.environ["EMBEDDING_PROVIDER"] = "fake"

from app import config as _config                      # noqa: E402
from app import main as app_main                       # noqa: E402
from app import mcp_server                             # noqa: E402
from app.agents import (                               # noqa: E402
    ClaimExtractor, ConflictResolver, ConflictResolution, ExtractedClaim,
    ExtractionResult,
)
from app.embeddings import FakeEmbedding               # noqa: E402
from app.service import MemoryService                  # noqa: E402

AGENT_TOOLS = {"brief", "recall", "know", "associate", "remember", "record", "report_usage",
               "etches", "values", "search", "catalogue", "changes", "whoami"}
EXPECTED_TOOLS = AGENT_TOOLS | mcp_server.ADMIN_TOOLS


class StubExtractor(ClaimExtractor):
    def extract(self, signal_text: str, known_entities=None) -> ExtractionResult:
        if "acme" not in signal_text.lower():
            return ExtractionResult(claims=[])
        return ExtractionResult(claims=[ExtractedClaim(
            entity_name="Acme Corp", entity_type="company",
            property="contract_status", value="signed", confidence=0.8)])


class StubResolver(ConflictResolver):
    def resolve(self, entity_name, prop, claims) -> ConflictResolution:
        return ConflictResolution(current_value=claims[0].value, status="contested",
                                  narrative="disputed", confidence=0.4)


def _install_service() -> MemoryService:
    _config.settings.data_dir = tempfile.mkdtemp(prefix="etchmem-mcp-")
    svc = MemoryService(embedder=FakeEmbedding(), extractor=StubExtractor(),
                        resolver=StubResolver())
    app_main._service = svc
    return svc


# ── tests ────────────────────────────────────────────────────────────────────

def test_all_tools_registered():
    names = {t.name for t in mcp_server.mcp._tool_manager.list_tools()}
    # Exactly these: every read, and nothing that changes what is published
    # or runs an operation. Those are REST-only.
    assert names == EXPECTED_TOOLS
    assert len(mcp_server.ADMIN_TOOLS) == 14 and not (AGENT_TOOLS & mcp_server.ADMIN_TOOLS)
    for forbidden in ("review", "publish", "retire", "train", "restore", "forget", "sleep",
                      "export", "consolidate"):
        assert forbidden not in names


def test_mcp_mounted_on_fastapi_app():
    assert any(getattr(r, "path", None) == "/mcp" for r in app_main.app.routes)


def test_tools_share_service_with_rest():
    svc = _install_service()

    out = mcp_server.remember(data="Acme Corp signed the contract",
                              source="agent-1", scope="sales")
    assert out["stored"] is True and out["status"] == "new"

    assert svc.sleep()["etches_formed"] == 1

    hits = mcp_server.recall(query="acme contract", top_k=5)
    assert any(h["origin"] == "etch" and h["value"] == "signed" for h in hits)
    assert next(h for h in hits if h["origin"] == "etch")["kind"] == "fact"

    facts = mcp_server.know("Acme Corp")
    assert [e["current_value"] for e in facts["etches"]] == ["signed"]
    assert "error" in mcp_server.know("nobody at all")

    out = mcp_server.remember(data="epoch as a number", source="agent-1", scope="sales",
                              occurred_at=1_792_000_000.0)
    assert out["occurred_at_declared"] is True

    # Without an agent key there is nothing to pin a deposit to: say so.
    assert mcp_server.remember(data="no scope given")["status"] == "refused"
