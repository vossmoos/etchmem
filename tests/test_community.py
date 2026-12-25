"""
1.0 Community Edition: the configuration stream, agent keys and collections,
review of proposed knowledge, training, the brief, and the MCP tool set.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import textwrap

os.environ.setdefault("ETCHMEM_WORKER_ENABLED", "false")

import pytest                                           # noqa: E402
from fastapi.testclient import TestClient              # noqa: E402

from app import access                                  # noqa: E402
from app import config as _config                      # noqa: E402
from app import main as app_main                       # noqa: E402
from app.agents import (                               # noqa: E402
    ClaimExtractor, ConflictResolver, ConflictResolution, ExtractedClaim, ExtractionResult,
)
from app.configstream import read_folder, stream        # noqa: E402
from app.embeddings import FakeEmbedding               # noqa: E402
from app.service import MemoryService                  # noqa: E402

EXT = """
domain: ebdr
properties:
  - name: messaging_rule
    kind: instruction
    description: How outreach messages must be written.
  - name: outreach_lesson
    kind: experience
    description: What worked or failed in outreach.
  - name: list_price
    description: Catalogue price of a product.
  - name: ticket_note
    description: A note from a support ticket.
"""
COLLECTIONS = """
collections:
  ebdr-playbook:
    description: How the eBDR agent writes.
    scopes: [ebdr]
    kinds: [instruction, experience]
  products:
    scopes: [products]
  support:
    scopes: ["support*"]
"""
AGENTS = """
agents:
  ebdr:
    description: Writes outreach messages.
    reads: [ebdr-playbook, products]
    writes: {scope: ebdr, source: ebdr-agent}
  general:
    reads: [all]
    writes: {scope: general}
  reader:
    reads: [support]
"""

# signal text → (subject, type, property, value, detail)
FACTS = {
    "price": ("MSM-0808", "product", "list_price", "4200 EUR", None),
    "ticket": ("Acme", "company", "ticket_note", "pump leaks", None),
    "rule-short": ("Cold outreach", "topic", "messaging_rule", "keep it short",
                   "Keep the first message under 60 words."),
    "rule-emoji": ("Cold outreach", "topic", "messaging_rule", "use many emojis",
                   "Use many emojis in every message."),
    "lesson": ("Cold outreach", "topic", "outreach_lesson", "question openers work",
               "Opening with a question got more replies."),
    "ebdr-price": ("MSM-0808", "product", "list_price", "9999 EUR", None),
}


class Scripted(ClaimExtractor):
    def extract(self, signal_text: str, known_entities=None) -> ExtractionResult:
        key = signal_text.strip().split(" #")[0]
        if key not in FACTS:
            return ExtractionResult(claims=[])
        name, etype, prop, value, detail = FACTS[key]
        return ExtractionResult(claims=[ExtractedClaim(
            entity_name=name, entity_type=etype, property=prop, value=value, detail=detail,
            confidence=0.9)])


class Res(ConflictResolver):
    def resolve(self, entity_name, prop, claims) -> ConflictResolution:
        return ConflictResolution(current_value=claims[0].value, status="settled",
                                  narrative="n", confidence=0.9)


def _write(folder: str, ext=EXT, collections=COLLECTIONS, agents=AGENTS) -> None:
    os.makedirs(os.path.join(folder, "ext"), exist_ok=True)
    for name, body in (("ext/ebdr.yaml", ext), ("collections.yaml", collections),
                       ("agents.yaml", agents)):
        with open(os.path.join(folder, name), "w") as f:
            f.write(textwrap.dedent(body))


@pytest.fixture
def cfg(monkeypatch):
    s = _config.settings
    folder = tempfile.mkdtemp(prefix="etchmem-config-")
    _write(folder)
    monkeypatch.setattr(s, "config_dir", folder)
    monkeypatch.setattr(s, "config_repo", "")
    monkeypatch.setattr(s, "extract_min_batch", 1)
    monkeypatch.setattr(s, "data_dir", tempfile.mkdtemp(prefix="etchmem-ce-"))
    monkeypatch.setenv("ETCHMEM_AGENT__EBDR__KEY", "k-ebdr")
    monkeypatch.setenv("ETCHMEM_AGENT__GENERAL__KEY", "k-general")
    monkeypatch.setenv("ETCHMEM_AGENT__READER__KEY", "k-reader")
    monkeypatch.setenv("ETCHMEM_UI_TOKEN__ANNA", "t-anna")
    monkeypatch.setattr(s, "api_key", "k-admin")
    stream.reload()
    yield folder
    monkeypatch.undo()
    stream.reload()


@pytest.fixture
def svc(cfg):
    svc = MemoryService(embedder=FakeEmbedding(), extractor=Scripted(), resolver=Res())
    app_main._service = svc
    return svc


def _client(key: str | None = "k-admin", **headers) -> TestClient:
    h = dict(headers)
    if key:
        h["Authorization"] = f"Bearer {key}"
    return TestClient(app_main.app, headers=h)


def _seed(svc) -> None:
    svc.remember(data="price", source="pim", scope="products", extract_mode="immediate")
    svc.remember(data="ticket", source="zendesk", scope="support-eu", extract_mode="immediate")
    svc.train(scope="ebdr", by="anna", subject="Cold outreach", property="messaging_rule",
              value="keep it short", text="Keep the first message under 60 words.")
    svc.sleep()


# ── configuration stream ─────────────────────────────────────────────────────

def test_folder_is_read_with_kinds_collections_and_agents(cfg):
    snap = stream.current()
    assert snap.mode == "folder" and snap.version not in ("none", "invalid")
    assert snap.registry.kind_of("messaging_rule") == "instruction"
    assert snap.registry.kind_of("outreach_lesson") == "experience"
    assert snap.registry.kind_of("list_price") == "fact"
    assert snap.registry.kind_of("never declared") == "fact"
    assert snap.registry.review_policy("messaging_rule").mode == "required"
    assert snap.registry.review_policy("outreach_lesson").mode == "auto"
    assert set(snap.collections) == {"ebdr-playbook", "products", "support"}
    assert snap.agent("ebdr").reads == ("ebdr-playbook", "products")


def test_a_change_is_picked_up_without_restart(cfg):
    before = stream.current().version
    _write(cfg, collections=COLLECTIONS + "  extra:\n    scopes: [x]\n")
    snap = stream.current()
    assert "extra" in snap.collections and snap.version != before


def test_an_invalid_change_is_refused_and_the_last_good_one_stays(cfg):
    good = stream.current().version
    _write(cfg, agents=AGENTS + "  rogue:\n    reads: [no-such-collection]\n")
    snap = stream.current()
    assert snap.version == good and "rogue" not in snap.agents
    assert any("no-such-collection" in p for p in stream.error)
    _write(cfg)                                   # repaired
    assert stream.current().version == good and stream.error == []


def test_keys_are_refused_in_the_configuration_folder(cfg):
    _write(cfg, agents="agents:\n  ebdr:\n    reads: [all]\n    key: secret\n")
    _, problems = read_folder(cfg, os.path.join(cfg, "ext"))
    assert any("keys do not belong" in p for p in problems)


def test_validate_command(cfg):
    from app.cli import main as cli
    assert cli(["validate", cfg]) == 0
    _write(cfg, collections="collections:\n  bad:\n    kinds: [rumour]\n")
    assert cli(["validate", cfg]) == 1


def test_without_a_config_folder_the_old_ext_folder_still_works(monkeypatch):
    monkeypatch.setattr(_config.settings, "config_dir", "/nonexistent/config")
    monkeypatch.setattr(_config.settings, "ext_dir", "./ext")
    snap = stream.reload()
    assert snap.mode == "ext-only" and "sales_intent" in snap.registry.by_name
    assert snap.agents == {} and snap.collections == {}


def test_git_repository_as_the_source(cfg, monkeypatch):
    repo = tempfile.mkdtemp(prefix="etchmem-repo-")
    _write(repo)

    def git(*args):
        subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)
    git("init", "-b", "main")
    git("add", ".")
    git("commit", "-m", "config")
    monkeypatch.setattr(_config.settings, "config_dir", "/nonexistent/config")
    monkeypatch.setattr(_config.settings, "config_repo", repo)
    monkeypatch.setattr(_config.settings, "config_ref", "main")
    stream.sync_git()
    snap = stream.current()
    assert snap.mode == "git" and len(snap.version) >= 7 and "ebdr" in snap.agents
    first = snap.version

    _write(repo, collections=COLLECTIONS + "  later:\n    scopes: [y]\n")
    git("commit", "-am", "more")
    assert stream.sync_git() is True
    snap = stream.current()
    assert "later" in snap.collections and snap.version != first

    # A broken commit is pulled but not applied.
    _write(repo, collections="collections:\n  bad:\n    kinds: [rumour]\n")
    git("commit", "-am", "broken")
    stream.sync_git()
    assert "later" in stream.current().collections and stream.error


# ── keys ─────────────────────────────────────────────────────────────────────

def test_keys_identify_admin_operator_and_agent(svc):
    assert _client(None).get("/v1/whoami").status_code == 401
    assert _client("wrong").get("/v1/whoami").status_code == 401
    assert _client(None).get("/v1/health").status_code == 200
    assert _client("k-admin").get("/v1/whoami").json()["kind"] == "admin"
    who = _client("t-anna").get("/v1/whoami").json()
    assert (who["kind"], who["name"]) == ("operator", "anna")
    who = _client("k-ebdr").get("/v1/whoami").json()
    assert who["kind"] == "agent" and who["reads"] == ["ebdr-playbook", "products"]
    assert who["writes"]["scope"] == "ebdr"


def test_a_key_for_an_agent_the_configuration_does_not_know_is_refused(svc, monkeypatch):
    monkeypatch.setenv("ETCHMEM_AGENT__GHOST__KEY", "k-ghost")
    assert _client("k-ghost").get("/v1/whoami").status_code == 401


def test_an_agent_cannot_use_operations_or_erasure(svc):
    c = _client("k-ebdr")
    for method, path in (("post", "/v1/sleep"), ("post", "/v1/export"), ("get", "/v1/stats"),
                         ("get", "/v1/inbox"), ("get", "/v1/config"), ("get", "/v1/activity"),
                         ("get", "/v1/erasures"), ("post", "/v1/config/reload")):
        assert getattr(c, method)(path).status_code == 403, path
    assert c.post("/v1/forget", json={"entity": "Acme"}).status_code == 403
    assert c.post("/v1/train", json={"scope": "ebdr", "mode": "text", "text": "x"}
                  ).status_code == 403
    assert c.post("/v1/review/abc", json={"decision": "approve"}).status_code == 403
    assert c.get("/v1/etches", params={"include_deprecated": "true"}).status_code == 403


def test_with_no_keys_at_all_etchmem_is_open(svc, monkeypatch):
    monkeypatch.setattr(_config.settings, "api_key", "")
    for name in ("EBDR", "GENERAL", "READER"):
        monkeypatch.delenv(f"ETCHMEM_AGENT__{name}__KEY")
    monkeypatch.delenv("ETCHMEM_UI_TOKEN__ANNA")
    assert _client(None).get("/v1/stats").status_code == 200


# ── collections: what an agent reads ─────────────────────────────────────────

def test_a_special_purpose_agent_reads_only_its_collections(svc):
    _seed(svc)
    c = _client("k-ebdr")
    got = c.get("/v1/etches").json()
    assert {e["property"] for e in got["etches"]} == {"list_price", "messaging_rule"}
    assert got["total"] == 2

    # Nothing from support, by any route.
    assert c.get("/v1/etches", params={"scope": "support-eu"}).json()["total"] == 0
    assert c.get("/v1/entity/Acme/etches").status_code == 404
    hits = c.post("/v1/recall", json={"query": "pump leaks ticket", "top_k": 20}).json()
    assert all(h.get("property") != "ticket_note" for h in hits["results"])
    assert all("pump" not in (h.get("content") or "") for h in hits["results"])
    graph = c.post("/v1/associate", json={"query": "Acme pump leaks", "min_score": 0}).json()
    assert all(n["entity"]["name"] != "Acme" for n in graph["nodes"])
    assert c.get("/v1/values").json()["count"] <= 1
    cat = c.get("/v1/catalogue").json()
    assert {x["name"] for x in cat["collections"]} == {"ebdr-playbook", "products"}
    assert cat["total"] == 2 and {s["scope"] for s in cat["scopes"]} == {"ebdr", "products"}

    # It may narrow to a collection it holds, never widen to one it does not.
    assert c.get("/v1/etches", params={"collection": "products"}).json()["total"] == 1
    assert c.get("/v1/etches", params={"collection": "support"}).json()["total"] == 0
    assert c.get("/v1/etches", params={"collection": "all"}).json()["total"] == 0


def test_a_general_purpose_agent_reads_everything_and_a_reader_one_scope_family(svc):
    _seed(svc)
    assert _client("k-general").get("/v1/etches").json()["total"] == 3
    got = _client("k-reader").get("/v1/etches").json()
    assert [e["property"] for e in got["etches"]] == ["ticket_note"]


def test_a_collection_with_kinds_does_not_show_facts_of_its_scope(svc):
    svc.remember(data="ebdr-price", source="x", scope="ebdr", extract_mode="immediate")
    _seed(svc)
    props = [e["current_value"] for e in _client("k-ebdr").get("/v1/etches").json()["etches"]]
    assert "9999 EUR" not in props            # a fact in scope ebdr: not in the playbook
    facts = _client("k-ebdr").get("/v1/entity/MSM-0808/etches").json()
    assert [e["current_value"] for e in facts["etches"]] == ["4200 EUR"]


def test_an_admin_can_filter_by_collection_and_kind_and_preview_an_agent(svc):
    _seed(svc)
    c = _client("k-admin")
    assert c.get("/v1/etches").json()["total"] == 3
    assert c.get("/v1/etches", params={"kind": "instruction"}).json()["total"] == 1
    assert c.get("/v1/etches", params={"collection": "support"}).json()["total"] == 1
    as_agent = _client("k-admin", **{"X-Etchmem-As-Agent": "ebdr"})
    assert as_agent.get("/v1/whoami").json() == {
        **_client("k-ebdr").get("/v1/whoami").json(), "preview": True}
    assert as_agent.get("/v1/etches").json()["total"] == 2
    # A preview reads; it never writes as the agent.
    assert as_agent.post("/v1/remember", json={"data": "x"}).status_code == 403
    assert _client("k-admin", **{"X-Etchmem-As-Agent": "nobody"}).get("/v1/whoami"
                                                                     ).status_code == 404
    # An agent cannot preview another one.
    who = _client("k-reader", **{"X-Etchmem-As-Agent": "general"}).get("/v1/whoami").json()
    assert who["name"] == "reader"


def test_raw_signals_an_agent_sees_are_only_its_own(svc):
    _seed(svc)
    _client("k-general").post("/v1/remember", json={"data": "general wrote this note"})
    svc.remember(data="somebody else wrote that note", source="other", scope="general")
    hits = _client("k-general").post("/v1/recall", json={
        "query": "wrote note", "top_k": 20, "include_etches": False}).json()["results"]
    assert [h["content"] for h in hits] == ["general wrote this note"]


# ── writes ───────────────────────────────────────────────────────────────────

def test_an_agents_deposits_are_pinned_to_its_scope_and_writer_name(svc):
    r = _client("k-ebdr").post("/v1/remember", json={
        "data": "lesson", "source": "maintainer:ceo", "scope": "support-eu"})
    assert r.status_code == 202
    sig = svc.stores.left.get_signal(r.json()["id"])
    assert (sig.source, sig.scope, sig.actor["agent"]) == ("ebdr-agent", "ebdr", "ebdr")
    assert _client("k-reader").post("/v1/remember", json={"data": "x"}).status_code == 403
    assert _client("k-admin").post("/v1/remember", json={"data": "x"}).status_code == 422


# ── review ───────────────────────────────────────────────────────────────────

def test_an_instruction_an_agent_proposes_waits_for_approval(svc):
    c = _client("k-ebdr")
    c.post("/v1/remember", json={"data": "rule-emoji", "extract_mode": "immediate"})
    tick = svc.sleep()
    assert tick["claims_held"] == 1 and tick["etches_formed"] == 0
    assert c.get("/v1/etches").json()["total"] == 0
    assert c.get("/v1/brief").json()["count"] == 0
    assert _client("k-admin").get("/v1/etches").json()["total"] == 0
    assert _client("k-admin").get("/v1/values", params={"active_only": "true"}
                                  ).json()["count"] == 0

    inbox = _client("t-anna").get("/v1/inbox").json()
    assert inbox["counts"] == {"candidate": 1}
    item = inbox["items"][0]
    assert (item["value"], item["kind"], item["sources"]) == (
        "use many emojis", "instruction", ["ebdr-agent"])
    assert item["quote"]["excerpt"] and item["current"] is None

    out = _client("t-anna").post(f"/v1/review/{item['id']}", json={"decision": "approve"}).json()
    assert out["state"] == "approved" and out["refold"] == "done"
    brief = c.get("/v1/brief").json()
    assert [i["label"] for s in brief["sections"] for i in s["items"]] == ["use many emojis"]
    assert brief["sections"][0]["items"][0]["origin"] == "learned"
    assert _client("t-anna").get("/v1/inbox").json()["total"] == 0
    acts = _client("k-admin").get("/v1/activity").json()["activity"]
    assert any(a["action"] == "review.approve" and a["actor"] == "anna" for a in acts)


def test_a_rejection_is_remembered_when_the_value_is_stated_again(svc):
    c = _client("k-ebdr")
    c.post("/v1/remember", json={"data": "rule-emoji", "extract_mode": "immediate"})
    svc.sleep()
    item = _client("k-admin").get("/v1/inbox").json()["items"][0]
    _client("k-admin").post(f"/v1/review/{item['id']}", json={"decision": "reject"})
    for n in range(2):
        c.post("/v1/remember", json={"data": f"rule-emoji #{n}", "extract_mode": "immediate"})
        assert svc.sleep()["claims_held"] == 0
    assert _client("k-admin").get("/v1/inbox").json()["total"] == 0
    assert c.get("/v1/brief").json()["count"] == 0
    # Stated a third time since, it is shown to a person again, and stays out.
    c.post("/v1/remember", json={"data": "rule-emoji #2", "extract_mode": "immediate"})
    assert svc.sleep()["claims_reopened"] == 1
    assert _client("k-admin").get("/v1/inbox").json()["items"][0]["waiting_for"] == "reopened"
    assert c.get("/v1/brief").json()["count"] == 0
    assert _client("k-admin").post("/v1/review/nope", json={"decision": "reject"}
                                   ).status_code == 404


def test_a_held_value_does_not_disturb_the_ones_in_force(svc):
    _seed(svc)
    c = _client("k-ebdr")
    c.post("/v1/remember", json={"data": "rule-emoji", "extract_mode": "immediate"})
    svc.sleep()
    labels = [i["label"] for s in c.get("/v1/brief").json()["sections"] for i in s["items"]]
    assert labels == ["keep it short"]
    item = _client("k-admin").get("/v1/inbox").json()["items"][0]
    assert item["current"]["value"]             # the reviewer sees what is in force now
    _client("k-admin").post(f"/v1/review/{item['id']}", json={"decision": "approve"})
    labels = {i["label"] for s in c.get("/v1/brief").json()["sections"] for i in s["items"]}
    assert labels == {"keep it short", "use many emojis"}


def test_experience_is_used_at_once_and_a_recorded_one_waits_for_a_second_sighting(svc):
    c = _client("k-ebdr")
    c.post("/v1/remember", json={"data": "lesson", "extract_mode": "immediate"})
    assert svc.sleep()["claims_held"] == 0
    assert c.get("/v1/etches", params={"kind": "experience"}).json()["total"] == 1

    g = _client("k-general")
    g.post("/v1/remember", json={"data": "ticket", "capture": "record",
                                 "extract_mode": "immediate"})
    assert svc.sleep()["claims_held"] == 1
    assert g.get("/v1/etches", params={"scope": "general"}).json()["total"] == 0
    assert "Only recorded" in _client("k-admin").get("/v1/inbox").json()["items"][0]["reason"]
    g.post("/v1/remember", json={"data": "ticket #2", "capture": "record",
                                 "extract_mode": "immediate"})
    svc.sleep()
    assert g.get("/v1/etches", params={"scope": "general"}).json()["total"] == 1
    assert _client("k-admin").get("/v1/inbox").json()["total"] == 0


def test_retiring_a_value_takes_it_out_of_force_and_keeps_history(svc):
    _seed(svc)
    c = _client("k-admin")
    etch = c.get("/v1/etches", params={"kind": "instruction"}).json()["etches"][0]
    out = c.post("/v1/retire", json={"etch_id": etch["id"], "value": "keep it short"}).json()
    assert out["retired"] == 1
    assert _client("k-ebdr").get("/v1/brief").json()["count"] == 0
    assert c.get("/v1/etches", params={"kind": "instruction"}).json()["total"] == 0
    old = c.get("/v1/etches", params={"kind": "instruction", "include_deprecated": "true"}
                ).json()["etches"]
    assert [e["state"] for e in old] == ["deprecated"]
    assert len(c.get(f"/v1/etch/{etch['id']}/history").json()["versions"]) == 2
    # Training it again brings it back: a maintainer's word needs no approval.
    c.post("/v1/train", json={"scope": "ebdr", "subject": "Cold outreach",
                              "property": "messaging_rule", "value": "keep it short"})
    assert _client("k-ebdr").get("/v1/brief").json()["count"] == 1


# ── training ─────────────────────────────────────────────────────────────────

def test_training_writes_an_instruction_that_is_in_force_at_once(svc):
    out = _client("t-anna").post("/v1/train", json={
        "scope": "ebdr", "subject": "Cold outreach", "property": "messaging_rule",
        "text": "Never mention a competitor by name."}).json()
    assert out["mode"] == "direct" and out["held"] == 0
    brief = _client("k-ebdr").get("/v1/brief").json()
    item = brief["sections"][0]["items"][0]
    assert item["text"] == "Never mention a competitor by name."
    assert item["origin"] == "maintainer" and brief["sections"][0]["subject"] == "Cold outreach"
    assert "Never mention a competitor" in brief["text"]
    sig = svc.stores.left.get_signal(out["signal_id"])
    assert sig.source == "maintainer:anna" and sig.actor == {"user": "anna"}

    version = brief["version"]
    assert _client("k-ebdr").get("/v1/brief").json()["version"] == version
    _client("t-anna").post("/v1/train", json={
        "scope": "ebdr", "subject": "Cold outreach", "property": "messaging_rule",
        "value": "one ask", "text": "One ask per message."})
    again = _client("k-ebdr").get("/v1/brief").json()
    assert again["version"] != version and again["count"] == 2

    bad = _client("t-anna").post("/v1/train", json={"scope": "ebdr", "text": "no subject"})
    assert bad.status_code == 422


def test_training_from_free_text_goes_through_the_pipeline_as_a_maintainer(svc):
    out = _client("t-anna").post("/v1/train", json={
        "scope": "ebdr", "mode": "text", "text": "rule-emoji"}).json()
    assert out["mode"] == "text" and out["stored"] is True
    assert svc.sleep()["claims_held"] == 0          # a maintainer's text needs no approval
    assert _client("k-ebdr").get("/v1/brief").json()["count"] == 1


def test_changes_since_and_the_catalogue(svc):
    _seed(svc)
    c = _client("k-admin")
    got = c.get("/v1/changes", params={"since": "2000-01-01T00:00:00Z"}).json()
    assert got["count"] == 3 and {x["kind"] for x in got["changes"]} == {"fact", "instruction"}
    assert _client("k-reader").get("/v1/changes", params={"since": "0"}).json()["count"] == 1
    assert c.get("/v1/changes", params={"since": "soon"}).status_code == 422
    cat = c.get("/v1/catalogue").json()
    by = {x["name"]: x for x in cat["collections"]}
    assert by["all"]["total"] == 3 and by["ebdr-playbook"]["by_kind"]["instruction"] == 1
    assert by["support"]["total"] == 1 and by["products"]["subjects"] == 1
    conf = c.get("/v1/config").json()
    assert {a["name"]: a["has_key"] for a in conf["agents"]} == {
        "ebdr": True, "general": True, "reader": True}
    assert conf["operators"] == ["anna"] and "k-ebdr" not in str(conf)


def test_erasure_also_removes_review_decisions(svc):
    c = _client("k-ebdr")
    c.post("/v1/remember", json={"data": "rule-emoji", "extract_mode": "immediate"})
    svc.sleep()
    assert svc.stores.right.count_reviews("candidate") == 1
    _client("k-admin").post("/v1/forget", json={"entity": "Cold outreach"})
    assert svc.stores.right.count_reviews("candidate") == 0
    assert _client("k-admin").get("/v1/inbox").json()["total"] == 0


# ── MCP ──────────────────────────────────────────────────────────────────────

def _mcp(client: TestClient, key: str | None, tool: str | None = None, args: dict | None = None):
    headers = {"Accept": "application/json, text/event-stream"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = ({"jsonrpc": "2.0", "id": 1, "method": "tools/list"} if tool is None else
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
             "params": {"name": tool, "arguments": args or {}}})
    r = client.post("/v1/mcp/", json=body, headers=headers)
    if tool is None:
        return r
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    return result.get("structuredContent", result)


def test_mcp_tools_answer_for_the_agent_behind_the_key(svc, monkeypatch):
    _seed(svc)
    monkeypatch.setattr(app_main, "MemoryService", lambda: svc)   # the lifespan's service
    with TestClient(app_main.app) as c:                           # runs the MCP session manager
        brief = _mcp(c, "k-ebdr", "brief")
        assert brief["count"] == 1 and "under 60 words" in brief["text"]
        hits = _mcp(c, "k-ebdr", "recall", {"query": "pump leaks", "top_k": 20})["result"]
        assert all(h.get("property") != "ticket_note" for h in hits)
        assert "error" in _mcp(c, "k-ebdr", "know", {"ref": "Acme"})
        out = _mcp(c, "k-ebdr", "record", {"data": "what happened in the call"})
        assert (out["scope"], out["source"], out["status"]) == ("ebdr", "ebdr-agent", "new")

        assert _mcp(c, "k-reader", "brief")["count"] == 0
        assert _mcp(c, "k-reader", "know", {"ref": "Acme"})["count"] == 1
        assert _mcp(c, "k-reader", "remember", {"data": "x"})["status"] == "refused"

        assert _mcp(c, None).status_code == 401
        names = {t["name"] for t in _mcp(c, "k-reader").json()["result"]["tools"]}
        assert names == {"brief", "recall", "know", "associate", "remember", "record",
                         "report_usage", "etches", "values", "search", "catalogue",
                         "changes", "whoami"}


def test_mcp_reads_everything_rest_reads_and_keeps_admin_reads_from_agents(svc, monkeypatch):
    from app import mcp_server

    _seed(svc)
    monkeypatch.setattr(app_main, "MemoryService", lambda: svc)
    with TestClient(app_main.app) as c:
        # an agent: the open reads, narrowed to its collections like REST
        rest = _client("k-reader").get("/v1/etches").json()
        got = _mcp(c, "k-reader", "etches")
        assert got["total"] == rest["total"] > 0
        assert {e["id"] for e in got["etches"]} == {e["id"] for e in rest["etches"]}
        assert _mcp(c, "k-ebdr", "etches")["total"] == _client("k-ebdr").get("/v1/etches").json()["total"]
        assert _mcp(c, "k-reader", "catalogue") == _client("k-reader").get("/v1/catalogue").json()
        assert _mcp(c, "k-reader", "search", {"q": "Acme"})["total"] == \
            _client("k-reader").get("/v1/search", params={"q": "Acme"}).json()["total"]
        assert "values" in _mcp(c, "k-reader", "values")
        assert "changes" in _mcp(c, "k-reader", "changes", {"since": "2000-01-01"})
        assert "error" in _mcp(c, "k-reader", "changes", {"since": "not a time"})
        who = _mcp(c, "k-ebdr", "whoami")
        assert (who["kind"], who["name"]) == ("agent", "ebdr") and who["writes"]["scope"] == "ebdr"

        # ... and every admin read is refused, whatever the arguments
        some = rest["etches"][0]["id"]
        args = {"items": {"etch_id": some}, "belief_history": {"etch_id": some},
                "dossier": {"etch_id": some}, "trace": {"etch_id": some},
                "signal": {"signal_id": "x"}, "context": {"context_id": "x"},
                "scope_diff": {"scope": "ebdr", "from_version": 0}}
        for tool in sorted(mcp_server.ADMIN_TOOLS):
            assert _mcp(c, "k-ebdr", tool, args.get(tool))["error"] == "this key may not do that", tool

        # the admin key sees all tools and gets what REST gives
        admin = _client("k-admin")
        names = {t["name"] for t in _mcp(c, "k-admin").json()["result"]["tools"]}
        assert mcp_server.ADMIN_TOOLS <= names and len(names) == 27
        assert _mcp(c, "k-admin", "drafts")["total"] == admin.get("/v1/inbox").json()["total"]
        assert _mcp(c, "k-admin", "drafts", {"type": "discarded"})["total"] == \
            admin.get("/v1/inbox", params={"type": "discarded"}).json()["total"]
        assert _mcp(c, "k-admin", "scope_history") == admin.get("/v1/history").json()
        scope = admin.get("/v1/history").json()["scopes"][0]["scope"]
        assert _mcp(c, "k-admin", "scope_history", {"scope": scope}) == \
            admin.get("/v1/history", params={"scope": scope}).json()
        assert _mcp(c, "k-admin", "scope_diff", {"scope": scope, "from_version": 0}) == \
            admin.get("/v1/history/diff", params={"scope": scope, "from": 0}).json()
        assert "error" in _mcp(c, "k-admin", "scope_diff", {"scope": "nowhere", "from_version": 9})
        assert _mcp(c, "k-admin", "belief_history", {"etch_id": some})["versions"] == \
            admin.get(f"/v1/etch/{some}/history").json()["versions"]
        assert _mcp(c, "k-admin", "dossier", {"etch_id": some})["etch"]["id"] == some
        assert _mcp(c, "k-admin", "trace", {"etch_id": some})["digest"] == \
            admin.get(f"/v1/etch/{some}/trace").json()["digest"]
        assert "error" in _mcp(c, "k-admin", "trace", {"etch_id": "no::such"})
        assert "error" in _mcp(c, "k-admin", "signal", {"signal_id": "nope"})
        assert _mcp(c, "k-admin", "usage")["total"] == admin.get("/v1/usage").json()["total"]
        assert _mcp(c, "k-admin", "stats")["etches"] == admin.get("/v1/stats").json()["etches"]
        assert "k-ebdr" not in str(_mcp(c, "k-admin", "config"))
        assert "erasures" in _mcp(c, "k-admin", "erasures")
        assert "events" in _mcp(c, "k-admin", "activity") or "activity" in _mcp(c, "k-admin", "activity")


# ── upgrade ──────────────────────────────────────────────────────────────────

def test_a_database_from_before_reviews_keeps_its_knowledge(svc):
    """Beliefs formed before a property required review stay in force."""
    _write(_config.settings.config_dir, ext=EXT.replace("    kind: instruction\n", ""))
    stream.reload()
    _client("k-general").post("/v1/remember", json={"data": "rule-emoji",
                                                    "extract_mode": "immediate"})
    svc.sleep()
    assert _client("k-admin").get("/v1/etches").json()["total"] == 1
    _write(_config.settings.config_dir)            # now an instruction: review required
    stream.reload()
    _client("k-general").post("/v1/remember", json={"data": "rule-short",
                                                    "extract_mode": "immediate"})
    tick = svc.sleep()
    assert tick["claims_held"] == 1
    etch = _client("k-admin").get("/v1/etches").json()["etches"][0]
    assert etch["kind"] == "instruction" and "use many emojis" in str(etch)
    assert "keep it short" not in str(etch)


# ── console, packaging ───────────────────────────────────────────────────────

def test_console_and_explorer_pages_are_served_without_a_key(svc):
    c = _client(None)
    assert "etchmem console" in c.get("/ui").text
    assert "Beliefs Explorer" in c.get("/explorer").text
    assert c.get("/", follow_redirects=False).headers["location"] == "ui"
    assert c.get("/v1/config").status_code == 401          # the data behind them is not


def test_the_example_configuration_is_valid():
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "config.example")
    snap, problems = read_folder(here, os.path.join(here, "ext"))
    assert problems == []
    assert snap.agent("ebdr").reads == ("outreach-playbook", "product-facts")
    assert snap.registry.kind_of("messaging_rule") == "instruction"


def test_health_reports_the_configuration_and_a_refused_change(svc, cfg):
    h = _client(None).get("/v1/health").json()
    assert h["config"] == stream.current().version and h["config_mode"] == "folder"
    assert h["config_error"] == [] and h["auth"] is True and h["version"] == "1.0.0"
    _write(cfg, collections="collections:\n  bad:\n    kinds: [rumour]\n")
    h = _client(None).get("/v1/health").json()
    assert h["config_error"] and h["status"] == "ok"
    acts = _client("k-admin").get("/v1/activity").json()["activity"]
    assert acts[0]["action"] == "config.refused"


def test_direct_training_never_calls_a_model(svc):
    """Also when the new rule is close to an existing one of the same subject."""
    class Boom:
        def same_value(self, *a, **k):
            raise AssertionError("training asked a model")
    pipe = svc.get_pipeline()
    pipe._judge, pipe._judge_injected = Boom(), True
    _config.settings.value_sim, saved = -1.0, _config.settings.value_sim   # everything is "near"
    try:
        for text in ("Keep it short.", "Keep it very short."):
            svc.train(scope="ebdr", by="anna", subject="Cold outreach",
                      property="messaging_rule", text=text)
    finally:
        _config.settings.value_sim = saved
    assert _client("k-ebdr").get("/v1/brief").json()["count"] == 2


# ── search, trace, report ────────────────────────────────────────────────────

def test_search_finds_by_words_groups_by_subject_and_respects_access(svc):
    _seed(svc)
    c = _client("t-anna")
    hit = c.get("/v1/search", params={"q": "outreach short"}).json()
    assert hit["subjects"][0]["entity_name"] == "Cold outreach"       # words before meaning
    b = hit["subjects"][0]["beliefs"][0]
    assert b["kind"] == "instruction" and b["match"] == "words" and b["origin"] == "maintainer"
    assert all(x["match"] == "meaning" for s in hit["subjects"][1:] for x in s["beliefs"])

    everything = c.get("/v1/search").json()
    assert everything["total"] == 3 and everything["subjects_total"] == 3
    assert everything["facets"]["kind"] == {"fact": 2, "instruction": 1}
    assert c.get("/v1/search", params={"kind": "fact"}).json()["total"] == 2
    assert c.get("/v1/search", params={"origin": "learned"}).json()["total"] == 2
    assert c.get("/v1/search", params={"entity_type": "product"}).json()["total"] == 1
    assert c.get("/v1/search", params={"limit": 1}).json()["subjects"].__len__() == 1

    # An agent, and an admin looking as that agent, find only what it may read.
    assert _client("k-reader").get("/v1/search").json()["total"] == 1
    as_ebdr = _client("t-anna", **{"X-Etchmem-As-Agent": "ebdr"}).get("/v1/search").json()
    assert {s["entity_name"] for s in as_ebdr["subjects"]} == {"Cold outreach", "MSM-0808"}


def test_trace_tells_the_whole_story_with_a_stable_digest(svc):
    svc.remember(data="rule-emoji", source="ebdr-agent", scope="ebdr", extract_mode="immediate")
    svc.sleep()
    c = _client("t-anna")
    held = c.get("/v1/inbox").json()["items"][0]
    c.post(f"/v1/review/{held['id']}", json={"decision": "approve", "note": "fine for now"})
    etch_id = f"{held['entity_id']}::messaging_rule"

    t = c.get(f"/v1/etch/{etch_id}/trace").json()
    assert t["belief"]["kind"] == "instruction" and t["policy"]["review"] == "required"
    claim = t["claims"][0]
    assert claim["in_force"] and claim["review"]["decided_by"] == "anna"
    assert claim["review"]["note"] == "fine for now"
    assert [s["source"] for s in t["signals"]] == ["ebdr-agent"]
    kinds = [e["type"] for e in t["timeline"]]
    assert kinds.index("signal") < kinds.index("decision") < kinds.index("version")
    assert t["generated_by"] == "anna" and t["counts"]["decisions"] == 1

    # Reading the record, also as a report, does not change it; a change does.
    digest = t["digest"]["value"]
    assert c.get(f"/v1/etch/{etch_id}/report").status_code == 200
    assert c.get(f"/v1/etch/{etch_id}/trace").json()["digest"]["value"] == digest
    c.post("/v1/confirm", json={"etch_id": etch_id})
    after = c.get(f"/v1/etch/{etch_id}/trace").json()
    assert after["digest"]["value"] != digest
    assert "Confirmed as still valid" in [e["title"] for e in after["timeline"]]

    assert _client("k-ebdr").get(f"/v1/etch/{etch_id}/trace").status_code == 403
    assert c.get("/v1/etch/nobody::nothing/trace").status_code == 404


def test_report_comes_as_a_printable_record_as_json_and_as_prov(svc):
    _seed(svc)
    c = _client("t-anna")
    etch_id = c.get("/v1/search", params={"q": "MSM-0808"}).json()["subjects"][0]["beliefs"][0]["id"]
    html = c.get(f"/v1/etch/{etch_id}/report")
    assert html.headers["content-type"].startswith("text/html")
    assert "attachment" in html.headers["content-disposition"]
    digest = c.get(f"/v1/etch/{etch_id}/trace").json()["digest"]["value"]
    for expected in ("Knowledge provenance record", "MSM-0808", "4200 EUR", digest,
                     "Decisions and human oversight", "Version history"):
        assert expected in html.text

    rec = c.get(f"/v1/etch/{etch_id}/report", params={"format": "json"}).json()
    assert rec["record"] == "etchmem.trace/1" and rec["digest"]["value"] == digest

    prov = c.get(f"/v1/etch/{etch_id}/report", params={"format": "prov"}).json()
    assert prov["prefix"]["prov"] == "http://www.w3.org/ns/prov#"
    types = {e["prov:type"] for e in prov["entity"].values()}
    assert types == {"em:Signal", "em:Statement", "em:BeliefVersion"}
    assert prov["wasDerivedFrom"] and prov["wasAttributedTo"] and prov["wasGeneratedBy"]

    acts = c.get("/v1/activity").json()["activity"]
    assert sum(1 for a in acts if a["action"] == "report") == 3
    assert c.get(f"/v1/etch/{etch_id}/report", params={"format": "docx"}).status_code == 422


def test_confirming_a_belief_takes_it_out_of_the_stale_queue(svc, cfg):
    _write(cfg, ext=EXT.replace("description: Catalogue price of a product.",
                                "description: Catalogue price of a product.\n"
                                "    stale_after_days: 30"))
    stream.reload()
    _seed(svc)
    c = _client("t-anna")
    etch = svc.stores.right.list_etches(properties=["list_price"], limit=5, offset=0)[0][0][0]
    svc.stores.right.touch_etch(etch.id, etch.updated_at - 40 * 86400)
    stale = [i for i in c.get("/v1/inbox").json()["items"] if i["type"] == "stale"]
    assert [i["id"] for i in stale] == [etch.id]
    assert c.post("/v1/confirm", json={"etch_id": etch.id}).status_code == 200
    assert not [i for i in c.get("/v1/inbox").json()["items"] if i["type"] == "stale"]
