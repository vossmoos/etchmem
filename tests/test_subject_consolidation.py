"""
Subject reconciliation: resolution by meaning at extraction time, the
consolidation job (merges, conflicts, dry run), and the opt-in defaults.
Stub models, no network. Run:  pytest -q tests/test_subject_consolidation.py

The stub judge reads a key at the start of a subject's meaning:
  "k1: ..."   same key        → the same subject
  "!k1: ..."  opposite of k1  → a conflict with k1
  "~k1: ..."  k1 under a condition → conditional next to k1
"""
from __future__ import annotations

import textwrap

import pytest
from fastapi.testclient import TestClient

from app import config as _cfg
from app import main as app_main
from app.agents import (ClaimExtractor, ClusterJudgement, ConflictResolution, ConflictResolver,
                        ExtractedClaim, ExtractionResult, SubjectJudge)
from app.embeddings import FakeEmbedding
from app.ext import load_extensions
from app.service import MemoryService
from app.stores import ERASED

S = _cfg.settings


class Lines(ClaimExtractor):
    """Signal text "name/type|property|value ; name/type|property|value ; ..."."""

    def extract(self, text, known_entities=None):
        claims = []
        for part in text.split(";"):
            head, prop, value = (x.strip() for x in part.split("|"))
            name, etype = head.rsplit("/", 1)
            claims.append(ExtractedClaim(entity_name=name.strip(), entity_type=etype.strip(),
                                         property=prop, value=value, confidence=0.9))
        return ExtractionResult(claims=claims)

    def extract_batch(self, texts, known_entities=None):
        return [self.extract(t) for t in texts]


class Res(ConflictResolver):
    def resolve(self, e, p, claims):
        return ConflictResolution(current_value=claims[0].value, status="settled",
                                  narrative=f"{e} {p}", confidence=0.8)


def _key(meaning: str) -> str:
    return meaning.split(":", 1)[0].strip()


class Judge(SubjectJudge):
    def __init__(self) -> None:
        self.match_on_resolve = True
        self.same_calls: list = []
        self.cluster_calls: list = []

    def same_subject(self, entity_type, new, candidates):
        self.same_calls.append((entity_type, new, candidates))
        if not self.match_on_resolve:
            return None
        for i, c in enumerate(candidates):
            if _key(c.meaning) == _key(new.meaning):
                return i
        return None

    def judge_cluster(self, entity_type, subjects):
        self.cluster_calls.append((entity_type, subjects))
        keys = [_key(s.meaning) for s in subjects]
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        out = ClusterJudgement(groups=[g for g in groups.values() if len(g) > 1])
        out.reasons = ["same key"] * len(out.groups)
        for i, a in enumerate(keys):
            for j in range(i + 1, len(keys)):
                b = keys[j]
                if a != b and a.lstrip("!~") == b.lstrip("!~") and a[0] not in "!~" + b[0]:
                    if "~" in a + b:
                        out.tensions.append((i, j, "conditional", "only for business customers", "narrower"))
                    else:
                        out.tensions.append((i, j, "conflict", "", "opposite"))
        return out


EXT = """
domain: t
entities:
  - type: guideline
    resolve_by: meaning
    identity_property: statement
    consolidate: true
    consolidate_sim: -1
  - type: note
    identity_property: statement
    consolidate: true
    consolidate_sim: -1
  - type: ticket
sources:
  crm: 0.8
  approvals:
    trust: 0.5
    reinforce_only: true
"""


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "t.yaml").write_text(textwrap.dedent(EXT), encoding="utf-8")
    for name, value in {"data_dir": str(tmp_path / "data"), "ext_dir": str(ext),
                        "extract_min_batch": 1, "verify_claims": False,
                        "claims_anonymization": False, "consolidate_max_passes": 4,
                        "consolidate_concurrency": 1, "consolidate_max_clusters": 1000,
                        "multi_value_properties": ""}.items():
        monkeypatch.setattr(S, name, value)
    judge = Judge()
    service = MemoryService(embedder=FakeEmbedding(), extractor=Lines(), resolver=Res(),
                            judge=judge)
    service.judge = judge
    return service


def put(svc, text, scope="shop", source="crm"):
    sid = svc.remember(text, source, scope, extract_mode="immediate")[0]
    svc.sleep()
    return sid


def subjects_of(svc, scope="shop", etype="guideline"):
    return sorted(e.name for e, _m, _v in svc.stores.right.entities_page(scope, etype, limit=1000))


def statement(svc, name, scope="shop"):
    k = svc.know(name, scope=scope)
    return next(e for e in k.etches if e.property == "statement")


# ── C. opt-in, safe defaults ─────────────────────────────────────────────────

def test_ext_options_default_off(tmp_path):
    (tmp_path / "a.yaml").write_text(textwrap.dedent("""
        entities:
          - type: plain
          - type: guideline
            resolve_by: meaning
            identity_property: statement
            consolidate: true
            judge_model: openai:some-model
          - type: odd
            resolve_by: telepathy
        sources:
          crm: 0.9
          approvals: {trust: 0.4, reinforce_only: true}
    """), encoding="utf-8")
    reg = load_extensions(str(tmp_path))
    assert not reg.resolves_by_meaning("plain") and not reg.consolidates("plain")
    assert not reg.resolves_by_meaning("odd")                  # unknown value: off
    assert not reg.resolves_by_meaning("undeclared")
    assert reg.resolves_by_meaning("guideline") and reg.consolidates("guideline")
    assert reg.identity_property("guideline") == "statement"
    assert reg.judge_model("guideline") == "openai:some-model"
    assert reg.consolidated_types() == ["guideline"]
    assert reg.reinforce_only("approvals") and not reg.reinforce_only("crm")
    assert not load_extensions(str(tmp_path / "none")).reconciles()


def test_opt_out_type_behaves_as_before(svc, tmp_path, monkeypatch):
    """A type that does not opt in: no model call, no merge, and the stored result
    equals a deployment with no reconciliation configured at all."""
    texts = ["Ticket 101/ticket|priority|high", "Ticket 101 copy/ticket|priority|urgent",
             "Ticket 102/ticket|status|open"]
    for t in texts:
        put(svc, t, scope="tickets")
    report = svc.consolidate(scope="tickets", dry_run=False)
    assert svc.judge.same_calls == [] and svc.judge.cluster_calls == []
    assert report["types"] == []
    here = sorted((e.entity_name, e.property, e.current_value, e.version)
                  for e in svc.etches(scope="tickets").etches)

    plain = tmp_path / "plain-ext"
    plain.mkdir()
    (plain / "t.yaml").write_text("entities:\n  - type: ticket\n", encoding="utf-8")
    monkeypatch.setattr(S, "ext_dir", str(plain))
    monkeypatch.setattr(S, "data_dir", str(tmp_path / "plain-data"))
    base = MemoryService(embedder=FakeEmbedding(), extractor=Lines(), resolver=Res())
    for t in texts:
        put(base, t, scope="tickets")
    there = sorted((e.entity_name, e.property, e.current_value, e.version)
                   for e in base.etches(scope="tickets").etches)
    assert here == there
    assert all(not e.subject_conflicts for e in svc.etches(scope="tickets").etches)


# ── A. resolution by meaning at extraction time ──────────────────────────────

def test_new_subject_resolved_by_meaning_reuses_existing(svc):
    put(svc, "returns — 30 days/guideline|statement|k1: returns are accepted within 30 days")
    put(svc, "returns — one month/guideline|statement|k1: items may be sent back for a month")
    assert subjects_of(svc) == ["returns — 30 days"]
    ent = svc.know("returns — one month", scope="shop").entity        # the new name is an alias
    assert ent.name == "returns — 30 days"
    ins = statement(svc, "returns — 30 days")
    assert ins.current_value == "k1: returns are accepted within 30 days"
    assert ins.evidence.signals == 2                                 # evidence adds up
    etype, new, cands = svc.judge.same_calls[-1]
    assert etype == "guideline" and new.meaning.startswith("k1: items")
    assert [c.name for c in cands] == ["returns — 30 days"]


def test_judge_says_new_creates_a_subject(svc):
    put(svc, "returns — window/guideline|statement|k1: thirty-day returns")
    put(svc, "shipping — free/guideline|statement|k2: shipping is free over 50 euros")
    assert subjects_of(svc) == ["returns — window", "shipping — free"]
    assert sum(r.claims_dropped for r in []) == 0


def test_candidates_never_cross_scopes(svc):
    put(svc, "returns — window/guideline|statement|k1: thirty-day returns", scope="tenant-a")
    put(svc, "returns — period/guideline|statement|k1: a one-month return period", scope="tenant-b")
    assert len(subjects_of(svc, "tenant-b")) == 1
    assert subjects_of(svc, "tenant-a") == ["returns — window"]
    assert subjects_of(svc, "tenant-b") == ["returns — period"]
    for _t, _new, cands in svc.judge.same_calls:
        assert all(c.name != "returns — window" for c in cands)


def test_reinforce_only_source_never_creates_subjects(svc):
    put(svc, "returns — window/guideline|statement|k1: thirty-day returns")
    sid = svc.remember("returns — invented/guideline|statement|k9: refunds are instant", "approvals",
                       "shop", extract_mode="immediate")[0]
    tick = svc.sleep()
    assert tick["claims_not_reinforcing"] == 1
    assert subjects_of(svc) == ["returns — window"]
    svc.remember("returns — window/guideline|statement|k1: thirty-day returns ", "approvals", "shop",
                 extract_mode="immediate")
    svc.sleep()
    assert statement(svc, "returns — window").evidence.signals == 2   # reinforced
    assert sid


# ── B. consolidation ─────────────────────────────────────────────────────────

def _duplicates(svc, scope="shop"):
    # Signal ids hash source and text only, so each scope gets its own wording.
    tag = "" if scope == "shop" else f" ({scope})"
    svc.judge.match_on_resolve = False          # the extraction step missed them
    put(svc, f"returns — window/guideline|statement|k1: thirty-day returns{tag}", scope=scope)
    put(svc, f"returns — period/guideline|statement|k1: a one-month return period{tag}", scope=scope)
    put(svc, f"returns — deadline/guideline|statement|k1: send items back within a month{tag} ; "
             f"returns — deadline/guideline|kind|do", scope=scope)
    put(svc, f"shipping — free/guideline|statement|k2: shipping is free over 50 euros{tag}", scope=scope)
    svc.judge.match_on_resolve = True


def test_dry_run_reports_and_changes_nothing(svc):
    _duplicates(svc)
    before = sorted((e.id, e.version) for e in svc.etches(scope="shop").etches)
    report = svc.consolidate(scope="shop", dry_run=True)
    assert report["dry_run"] is True
    t = report["types"][0]
    assert (t["scope"], t["entity_type"], t["subjects_before"], t["subjects_after"]) == \
        ("shop", "guideline", 4, 2)
    assert len(t["merges"]) == 1 and len(t["merges"][0]["members"]) == 2
    assert "MERGE into" in report["text"] and "DRY RUN" in report["text"]
    assert sorted((e.id, e.version) for e in svc.etches(scope="shop").etches) == before
    assert len(subjects_of(svc)) == 4
    assert svc.stats()["subjects_merged"] == 0


def test_consolidation_merges_and_evidence_adds_up(svc):
    _duplicates(svc)
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["subjects_merged_away"] == 2
    names = subjects_of(svc)
    assert len(names) == 2 and "shipping — free" in names
    canonical = next(n for n in names if n != "shipping — free")
    ins = statement(svc, canonical)
    assert ins.evidence.signals == 3
    assert [v.value for v in ins.values] == [ins.current_value]      # one value, no flip
    for old in ("returns — window", "returns — period", "returns — deadline"):   # old names resolve
        assert svc.know(old, scope="shop").entity.name == canonical
    kinds = [e for e in svc.know(canonical, scope="shop").etches if e.property == "kind"]
    assert kinds and kinds[0].current_value == "do"                  # other facts moved
    assert svc.stats()["subjects_merged"] == 2
    merged = svc.stores.right.merges_into([svc.know(canonical, scope="shop").entity.id])
    assert len(merged) == 2 and all(m["claims_moved"] >= 1 for m in merged)
    gone = merged[0]["from_id"]                                       # old ids still answer
    assert svc.know(gone).entity.name == canonical
    assert svc.stores.right.versions(merged[0]["etch_ids"][0])       # history kept


def test_consolidation_is_idempotent(svc):
    _duplicates(svc)
    svc.consolidate(scope="shop", dry_run=False)
    calls = len(svc.judge.cluster_calls)
    after = sorted((e.id, e.version, e.current_value) for e in svc.etches(scope="shop").etches)
    again = svc.consolidate(scope="shop", dry_run=False)
    assert again["totals"]["merges"] == 0 and again["totals"]["model_calls"] == 0
    assert len(svc.judge.cluster_calls) == calls
    assert sorted((e.id, e.version, e.current_value)
                  for e in svc.etches(scope="shop").etches) == after


def test_consolidation_never_crosses_scopes(svc):
    _duplicates(svc, scope="tenant-a")
    _duplicates(svc, scope="tenant-b")
    report = svc.consolidate(dry_run=False)
    assert sorted(t["scope"] for t in report["types"]) == ["tenant-a", "tenant-b"]
    for scope in ("tenant-a", "tenant-b"):
        assert len(subjects_of(svc, scope)) == 2
        for e in svc.etches(scope=scope).etches:
            assert e.scope == scope
            assert {s.scope for s in svc.stores.left.signals_by_ids(e.source_ids)} == {scope}
    for m in svc.stores.right.merges_into(
            [x.id for sc in ("tenant-a", "tenant-b")
             for x, _m, _v in svc.stores.right.entities_page(sc, "guideline", limit=100)]):
        into = svc.stores.right.get_entity(m["into_id"])
        assert into.scope == m["scope"]
    for _t, subjects in svc.judge.cluster_calls:
        tags = {("tenant-b" in s.meaning) for s in subjects}
        assert len(tags) == 1                           # one scope per model call


def test_type_without_resolve_by_meaning_is_indexed_and_merged(svc):
    put(svc, "a/note|statement|k1: the store opens at nine")
    put(svc, "b/note|statement|k1: opening time is 9 am")
    assert svc.judge.same_calls == []                    # note does not resolve by meaning
    svc.consolidate(scope="shop", entity_type="note", dry_run=False)
    assert len(subjects_of(svc, etype="note")) == 1


def test_conflicts_are_marked_not_merged(svc):
    svc.judge.match_on_resolve = False
    put(svc, "delivery — weekend/guideline|statement|k3: we deliver on Saturdays")
    put(svc, "delivery — saturday/guideline|statement|k3: Saturday delivery is available")
    put(svc, "delivery — weekdays only/guideline|statement|!k3: we never deliver on weekends")
    put(svc, "delivery — business/guideline|statement|~k3: Saturday delivery for business customers")
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["conflicts"] == 1 and report["totals"]["conditionals"] == 1
    assert len(subjects_of(svc)) == 3                          # only the two matching subjects merged
    listed = {e.entity_name: e for e in svc.etches(scope="shop", property="statement").etches}
    never = listed["delivery — weekdays only"].subject_conflicts
    assert [c.kind for c in never] == ["conflict"]
    assert never[0].other.signals == 2 and never[0].this.signals == 1   # weights both sides
    assert never[0].other.meaning.startswith("k3:")
    cond = listed["delivery — business"].subject_conflicts
    assert cond[0].kind == "conditional" and cond[0].condition == "only for business customers"
    canonical = next(n for n in listed if n not in ("delivery — weekdays only", "delivery — business"))
    assert sorted(c.kind for c in listed[canonical].subject_conflicts) == ["conditional", "conflict"]
    hits = svc.recall("never deliver on weekends", scope="shop", top_k=10)
    assert any(r.subject_conflicts for r in hits if r.entity_name == "delivery — weekdays only")
    assert svc.stats()["subject_conflicts"] == 1
    # and nothing is asked again
    calls = len(svc.judge.cluster_calls)
    svc.consolidate(scope="shop", dry_run=False)
    assert len(svc.judge.cluster_calls) == calls


def test_forget_after_merge(svc):
    svc.judge.match_on_resolve = False
    keep = put(svc, "returns — window/guideline|statement|k1: thirty-day returns")
    put(svc, "returns — period/guideline|statement|k1: a one-month return period")
    gone = put(svc, "returns — deadline/guideline|statement|k1: send items back within a month")
    svc.consolidate(scope="shop", dry_run=False)
    (canonical,) = subjects_of(svc)
    eid = svc.know(canonical, scope="shop").entity.id
    merged = svc.stores.right.merges_into([eid])

    report = svc.forget(signal_ids=[gone], reason="test")
    assert report.signals_deleted == 1
    ins = statement(svc, canonical)
    assert ins.evidence.signals == 2 and gone not in ins.source_ids
    for m in svc.stores.right.merges_into([eid]):
        assert all(gone not in v["signals"] for v in m["from_values"])
        assert "send items back within a month" not in str(m["from_values"])
    old_ids = [x for m in merged for x in m["etch_ids"]]
    deadline = [x for x in old_ids if "deadline" in x]
    assert deadline and all(v["current_value"] == ERASED
                           for v in svc.stores.right.versions(deadline[0]))

    report = svc.forget(entity="returns — period", reason="subject")    # an old name
    assert report.entity_found and subjects_of(svc) == []
    assert svc.stores.right.merges_into([eid]) == []
    assert all(svc.stores.right.versions(x) == [] for x in old_ids)
    assert keep


def test_new_signal_after_merge_lands_on_canonical(svc):
    _duplicates(svc)
    svc.consolidate(scope="shop", dry_run=False)
    put(svc, "returns — period/guideline|statement|k1: a one-month return period")       # an old name
    assert len(subjects_of(svc)) == 2


def test_admin_endpoint_defaults_to_dry_run(svc):
    _duplicates(svc)
    app_main._service = svc
    client = TestClient(app_main.app)
    r = client.post("/v1/admin/consolidate", json={"scope": "shop"})
    assert r.status_code == 200
    body = r.json()
    assert body["dry_run"] is True and body["totals"]["subjects_merged_away"] == 2
    assert len(subjects_of(svc)) == 4
    r = client.post("/v1/admin/consolidate", json={"scope": "shop", "dry_run": False})
    assert r.json()["dry_run"] is False and len(subjects_of(svc)) == 2
    etches = client.get("/v1/etches", params={"scope": "shop"}).json()
    assert all("subject_conflicts" in e for e in etches["etches"])
    assert client.get("/v1/stats").json()["subjects_merged"] == 2


def test_merge_refuses_another_scope_or_type(svc):
    from app.consolidate import merge_subjects
    put(svc, "returns — window/guideline|statement|k1: thirty-day returns", scope="tenant-a")
    put(svc, "returns — period/guideline|statement|k1: a one-month return period", scope="tenant-b")
    put(svc, "a/note|statement|k1: thirty-day returns", scope="tenant-a")
    right = svc.stores.right
    a = right.entities_page("tenant-a", "guideline")[0][0]
    b = right.entities_page("tenant-b", "guideline")[0][0]
    note = right.entities_page("tenant-a", "note")[0][0]
    pipeline = svc.get_pipeline()
    assert merge_subjects(svc.stores, pipeline.registry, a.id, [b.id, note.id]) == []
    assert right.get_entity(b.id) is not None and right.get_entity(note.id) is not None
    assert right.count_merges() == 0


def test_failing_judge_falls_back_to_a_new_subject(svc):
    def boom(*a, **k):
        raise RuntimeError("model down")
    put(svc, "returns — window/guideline|statement|k1: thirty-day returns")
    svc.judge.same_subject = boom
    put(svc, "returns — period/guideline|statement|k1: a one-month return period")
    assert subjects_of(svc) == ["returns — period", "returns — window"]
