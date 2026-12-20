"""
Values compared by meaning (`match: meaning`) and multi-valued properties
declared in ext/*.yaml: matching at extraction, listing and searching single
values, contradictions, the consolidation job, forgetting.
Stub models, no network. Run:  pytest -q tests/test_value_matching.py

The stub judge reads a key at the start of a value:
  "k1: ..."   same key        → states the same thing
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
                        ExtractedClaim, ExtractionResult, SameValue, ValueJudge)
from app.embeddings import FakeEmbedding
from app.ext import load_extensions
from app.service import MemoryService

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


def _key(text: str) -> str:
    return text.split(":", 1)[0].strip()


def _tension(a: str, b: str) -> str | None:
    """conflict / conditional between two keys, or None."""
    if a == b or a.lstrip("!~") != b.lstrip("!~") or a[0] in "!~" and b[0] in "!~":
        return None
    return "conditional" if "~" in a + b else "conflict"


class Judge(ValueJudge):
    def __init__(self) -> None:
        self.match_on_arrival = True
        self.same_calls: list = []
        self.cluster_calls: list = []

    def same_value(self, prop, new, candidates):
        self.same_calls.append((prop, new, candidates))
        if not self.match_on_arrival:
            return SameValue()
        out = SameValue()
        for i, c in enumerate(candidates):
            if out.match is None and _key(c) == _key(new):
                out.match = i
        for i, c in enumerate(candidates):
            kind = _tension(_key(new), _key(c))
            if kind and i != out.match:
                out.contradicts.append((i, kind, "only for business customers"
                                        if kind == "conditional" else "", "opposite"))
        return out

    def judge_cluster(self, prop, values):
        self.cluster_calls.append((prop, values))
        keys = [_key(v) for v in values]
        groups: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        out = ClusterJudgement(groups=[g for g in groups.values() if len(g) > 1])
        out.reasons = ["same key"] * len(out.groups)
        for i, a in enumerate(keys):
            for j in range(i + 1, len(keys)):
                kind = _tension(a, keys[j])
                if kind:
                    out.tensions.append((i, j, kind, "only for business customers"
                                         if kind == "conditional" else "", "opposite"))
        return out


EXT = """
domain: t
properties:
  - name: guideline
    multi: true
    match: meaning
  - name: tone
    match: meaning
  - name: tag
    multi: true
  - name: status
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
                        "claims_anonymization": False, "value_sim": -1.0,
                        "consolidate_max_passes": 6, "consolidate_concurrency": 1,
                        "consolidate_max_clusters": 1000, "llm_max_retries": 0,
                        "multi_value_properties": ""}.items():
        monkeypatch.setattr(S, name, value)
    judge = Judge()
    service = MemoryService(embedder=FakeEmbedding(), extractor=Lines(), resolver=Res(),
                            judge=judge)
    service.judge = judge
    yield service
    monkeypatch.setattr(S, "ext_multi_values", frozenset())


def put(svc, text, scope="shop", source="crm"):
    sid = svc.remember(text, source, scope, extract_mode="immediate")[0]
    svc.sleep()
    return sid


def held(svc, scope="shop", prop="guideline", **kw):
    """The values memory holds, as {value: ValueOut}."""
    return {v.value: v for v in svc.values(scope=scope, property=prop, **kw).values}


A = "k1: returns are accepted within 30 days"
B = "k1: items may be sent back for a month"
C = "k1: the return window is thirty days"
OTHER = "k2: shipping is free over 50 euros"


# ── declared in ext, off by default ──────────────────────────────────────────

def test_ext_options_default_off(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "multi_value_properties", "")
    (tmp_path / "a.yaml").write_text(textwrap.dedent("""
        properties:
          - name: plain
          - name: guideline
            multi: true
            match: meaning
            judge_model: openai:some-model
          - name: odd
            match: telepathy
        sources:
          crm: 0.9
          approvals: {trust: 0.4, reinforce_only: true}
    """), encoding="utf-8")
    reg = load_extensions(str(tmp_path))
    assert not reg.matches_by_meaning("plain") and not reg.matches_by_meaning("odd")
    assert not reg.matches_by_meaning("undeclared")
    assert reg.matches_by_meaning("guideline") and reg.meaning_properties() == ["guideline"]
    assert reg.judge_model("guideline") == "openai:some-model"
    assert reg.reinforce_only("approvals") and not reg.reinforce_only("crm")
    assert S.multi_value_set == {"guideline"}             # declared, not from the env
    assert load_extensions(str(tmp_path / "none")).meaning_properties() == []
    assert S.multi_value_set == set()
    monkeypatch.setattr(S, "ext_multi_values", frozenset())


def test_properties_without_match_meaning_behave_as_before(svc, tmp_path, monkeypatch):
    texts = ["Ticket 101/ticket|status|open", "Ticket 101/ticket|status|closed",
             "Ticket 101/ticket|tag|urgent", "Ticket 101/ticket|tag|billing"]
    for t in texts:
        put(svc, t, scope="tickets")
    report = svc.consolidate(scope="tickets", dry_run=False)
    assert svc.judge.same_calls == [] and svc.judge.cluster_calls == []
    assert report["sets"] == [] and svc.stats()["values"] == 0
    here = sorted((e.entity_name, e.property, e.current_value, e.status, e.version)
                  for e in svc.etches(scope="tickets").etches)
    assert ("Ticket 101", "tag", "billing, urgent", "settled", 2) in here   # declared multi

    plain = tmp_path / "plain-ext"
    plain.mkdir()
    (plain / "t.yaml").write_text("properties:\n  - name: status\n", encoding="utf-8")
    monkeypatch.setattr(S, "ext_dir", str(plain))
    monkeypatch.setattr(S, "data_dir", str(tmp_path / "plain-data"))
    monkeypatch.setattr(S, "multi_value_properties", "tag")       # the old, global way
    base = MemoryService(embedder=FakeEmbedding(), extractor=Lines(), resolver=Res())
    for t in texts:
        put(base, t, scope="tickets")
    there = sorted((e.entity_name, e.property, e.current_value, e.status, e.version)
                   for e in base.etches(scope="tickets").etches)
    assert here == there


# ── matching at extraction ───────────────────────────────────────────────────

def test_restatement_becomes_evidence_for_the_known_value(svc):
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"store/shop|guideline|{B}")
    vals = held(svc)
    assert list(vals) == [A] and vals[A].signals == 2 and vals[A].active
    (etch,) = svc.etches(scope="shop", property="guideline").etches
    assert etch.current_value == A and etch.evidence.signals == 2
    prop, new, cands = svc.judge.same_calls[-1]
    assert (prop, new, cands) == ("guideline", B, [A])
    assert svc.sleep()["values_matched"] == 0


def test_different_values_stand_side_by_side(svc):
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"store/shop|guideline|{OTHER}")
    vals = held(svc)
    assert sorted(vals) == [A, OTHER] and all(v.active for v in vals.values())
    (etch,) = svc.etches(scope="shop", property="guideline").etches
    assert etch.status == "settled" and len(etch.values) == 2       # none wins
    assert not etch.value_conflicts


def test_exact_repeat_makes_no_model_call(svc):
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"store/shop|guideline|{A} ", source="approvals")
    assert svc.judge.same_calls == []
    assert held(svc)[A].signals == 2


def test_matching_never_leaves_the_subject_or_the_scope(svc):
    put(svc, f"store/shop|guideline|{A}", scope="tenant-a")
    put(svc, f"store/shop|guideline|{B}", scope="tenant-b")
    put(svc, f"warehouse/shop|guideline|{C}", scope="tenant-a")
    assert svc.judge.same_calls == []                    # no candidate anywhere near
    assert sorted(held(svc, "tenant-a")) == sorted([A, C])
    assert list(held(svc, "tenant-b")) == [B]
    assert sorted(held(svc, "tenant-a", entity="store")) == [A]


def test_single_valued_property_agrees_instead_of_conflicting(svc):
    put(svc, "store/shop|tone|k1: warm and friendly")
    put(svc, "store/shop|tone|k1: friendly, warm")
    (etch,) = svc.etches(scope="shop", property="tone").etches
    assert etch.status == "settled" and etch.current_value == "k1: warm and friendly"
    assert etch.evidence.signals == 2


def test_reinforce_only_source_adds_evidence_but_no_new_value(svc):
    put(svc, f"store/shop|guideline|{A}")
    svc.remember(f"store/shop|guideline|{OTHER}", "approvals", "shop",
                 extract_mode="immediate")
    assert svc.sleep()["claims_not_reinforcing"] == 1
    assert list(held(svc)) == [A]
    put(svc, f"store/shop|guideline|{B}", source="approvals")
    assert held(svc)[A].signals == 2


def test_failing_judge_keeps_the_value_as_new(svc):
    def boom(*a, **k):
        raise RuntimeError("model down")
    put(svc, f"store/shop|guideline|{A}")
    svc.judge.same_value = boom
    put(svc, f"store/shop|guideline|{B}")
    assert sorted(held(svc)) == sorted([A, B])


# ── contradictions ───────────────────────────────────────────────────────────

def test_contradicting_values_are_marked_and_both_kept(svc):
    yes, no = "k3: we deliver on Saturdays", "!k3: we never deliver on weekends"
    cond = "~k3: Saturday delivery for business customers"
    put(svc, f"store/shop|guideline|{yes}")
    put(svc, f"store/shop|guideline|k3: Saturday delivery is available")
    put(svc, f"store/shop|guideline|{no}")
    put(svc, f"store/shop|guideline|{cond}")
    vals = held(svc)
    assert sorted(vals) == sorted([yes, no, cond])
    (c,) = vals[no].conflicts
    assert (c.kind, c.value, c.signals) == ("conflict", yes, 2) and vals[no].signals == 1
    (c,) = vals[cond].conflicts
    assert c.kind == "conditional" and c.condition == "only for business customers"
    assert sorted(x.kind for x in vals[yes].conflicts) == ["conditional", "conflict"]
    (etch,) = svc.etches(scope="shop", property="guideline").etches
    assert sorted(x.kind for x in etch.value_conflicts) == ["conditional", "conflict"]
    assert etch.status == "settled" and len(etch.values) == 3      # no winner picked
    assert svc.stats()["value_conflicts"] == 1


# ── listing and searching single values ──────────────────────────────────────

def test_values_are_listed_by_filter_and_searched_by_meaning(svc):
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"store/shop|guideline|{OTHER}")
    put(svc, "store/shop|tone|k1: warm and friendly")
    put(svc, f"store/shop|guideline|k7: gift cards never expire", scope="other")
    assert sorted(held(svc)) == sorted([A, OTHER])                 # scope + property
    assert list(held(svc, prop="tone")) == ["k1: warm and friendly"]
    page = svc.values(scope="shop", property="guideline", limit=1)
    assert page.count == 1 and page.total == 2
    hits = svc.values(scope="shop", property="guideline", q=OTHER, limit=1).values
    assert [h.value for h in hits] == [OTHER] and hits[0].similarity > 0.99
    assert all(h.scope == "shop" for h in svc.values(scope="shop", q=OTHER).values)
    assert svc.values(scope="shop", entity="nobody").values == []
    assert held(svc, writers=["crm"]) and not held(svc, writers=["someone-else"])


# ── the consolidation job ────────────────────────────────────────────────────

def _backlog(svc, scope="shop"):
    """Restatements the arrival check missed (as if stored before it existed)."""
    tag = "" if scope == "shop" else f" ({scope})"     # signal ids ignore the scope
    svc.judge.match_on_arrival = False
    ids = [put(svc, f"store/shop|guideline|{v}{tag}", scope=scope) for v in (A, B, C, OTHER)]
    svc.judge.match_on_arrival = True
    svc.judge.same_calls.clear()
    _unchecked(svc, scope)
    return ids


def _unchecked(svc, scope="shop"):
    """As if no value of the set was compared on arrival."""
    svc.stores.right.mark_values_checked(
        [v.id for v in svc.values(scope=scope, property="guideline").values], False)


def test_dry_run_reports_and_changes_nothing(svc):
    _backlog(svc)
    before = [(e.id, e.version, e.current_value) for e in svc.etches(scope="shop").etches]
    report = svc.consolidate(scope="shop", dry_run=True)
    assert report["dry_run"] is True and report["totals"]["values_merged_away"] == 2
    (t,) = report["sets"]
    assert (t["scope"], t["entity_name"], t["property"]) == ("shop", "store", "guideline")
    assert (t["values_before"], t["values_after"]) == (4, 2)
    assert "KEEP" in report["text"] and "DRY RUN" in report["text"]
    assert [(e.id, e.version, e.current_value)
            for e in svc.etches(scope="shop").etches] == before
    assert len(held(svc)) == 4 and svc.stats()["values_merged"] == 0
    assert svc.consolidate(scope="shop", dry_run=True)["totals"]["values_merged_away"] == 2


def test_consolidation_merges_and_evidence_adds_up(svc):
    _backlog(svc)
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["values_merged_away"] == 2
    vals = held(svc)
    assert len(vals) == 2 and OTHER in vals
    kept = next(v for v in vals if v != OTHER)
    assert vals[kept].signals == 3 and len(vals[kept].also_worded) == 2
    (etch,) = svc.etches(scope="shop", property="guideline").etches
    assert len(etch.values) == 2 and etch.evidence.signals == 4
    assert svc.stats()["values_merged"] == 2
    # A merged-away wording arriving again lands on the kept value, unasked.
    gone = next(v for v in (A, B, C) if v != kept)
    put(svc, f"store/shop|guideline|{gone}  ", source="approvals")
    assert svc.judge.same_calls == [] and held(svc)[kept].signals == 4


def test_consolidation_is_idempotent_and_searches_a_value_once(svc):
    _backlog(svc)
    svc.consolidate(scope="shop", dry_run=False)
    calls = len(svc.judge.cluster_calls)
    after = [(e.id, e.version, e.current_value) for e in svc.etches(scope="shop").etches]
    right = svc.stores.right
    assert right.value_sets(["guideline"], due_only=True) == []    # all checked
    searches = []
    original = right.search_values
    right.search_values = lambda *a, **k: searches.append(1) or original(*a, **k)
    again = svc.consolidate(scope="shop", dry_run=False)
    assert again["totals"]["merges"] == 0 and again["totals"]["model_calls"] == 0
    assert searches == [] and len(svc.judge.cluster_calls) == calls
    assert [(e.id, e.version, e.current_value)
            for e in svc.etches(scope="shop").etches] == after
    # Only a new value is searched; it still meets the checked ones.
    svc.judge.match_on_arrival = False
    put(svc, "store/shop|guideline|k2: free shipping from 50 euros")
    (new,) = [v.id for v in held(svc).values() if "from 50" in v.value]
    right.mark_values_checked([new], False)
    searches.clear()
    again = svc.consolidate(scope="shop", dry_run=False)
    assert len(searches) == 1 and again["totals"]["values_merged_away"] == 1
    assert len(held(svc)) == 2


def test_values_judged_on_arrival_are_not_judged_again(svc):
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"store/shop|guideline|{OTHER}")
    put(svc, f"store/shop|guideline|{B}")           # matched: no new value
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["model_calls"] == 0 and not svc.judge.cluster_calls
    assert sorted(held(svc)) == [A, OTHER]


def test_value_judged_new_on_arrival_is_left_for_the_job_when_recheck_is_on(svc, monkeypatch):
    monkeypatch.setattr(S, "consolidate_recheck_new", True)
    svc.judge.match_on_arrival = False               # the strict pair check says "new"
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"store/shop|guideline|{B}")            # judged new, left unchecked
    assert len(held(svc)) == 2
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["model_calls"] == 1 and len(held(svc)) == 1


def test_value_whose_arrival_judgement_failed_is_left_for_the_job(svc):
    def boom(*a, **k):
        raise RuntimeError("model down")
    put(svc, f"store/shop|guideline|{A}")
    ok, svc.judge.same_value = svc.judge.same_value, boom
    put(svc, f"store/shop|guideline|{B}")
    svc.judge.same_value = ok
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["model_calls"] == 1 and len(held(svc)) == 1


def test_consolidation_indexes_values_stored_before_the_option(svc):
    _backlog(svc)
    right = svc.stores.right
    right.delete_values([r["id"] for r in right.values_of_entity(
        right.values_page(*_set(svc))[0][0]["entity_id"])])
    assert svc.stats()["values"] == 0
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["values_indexed"] == 4
    assert report["totals"]["values_merged_away"] == 2 and len(held(svc)) == 2


def _set(svc, scope="shop"):
    (entity_id, prop, _sc, _n), = svc.stores.right.value_sets(["guideline"], scope)
    return entity_id, prop


def test_consolidation_never_crosses_scopes(svc):
    _backlog(svc, scope="tenant-a")
    _backlog(svc, scope="tenant-b")
    report = svc.consolidate(dry_run=False)
    assert sorted(t["scope"] for t in report["sets"]) == ["tenant-a", "tenant-b"]
    for scope in ("tenant-a", "tenant-b"):
        vals = held(svc, scope)
        assert len(vals) == 2 and all(scope in v for v in vals)
        for e in svc.etches(scope=scope).etches:
            assert {s.scope for s in svc.stores.left.signals_by_ids(e.source_ids)} == {scope}
    for _prop, texts in svc.judge.cluster_calls:
        assert len({("tenant-b" in t) for t in texts}) == 1        # one scope per call


def test_consolidation_marks_conflicts_and_does_not_ask_again(svc):
    svc.judge.match_on_arrival = False
    yes, no = "k3: we deliver on Saturdays", "!k3: we never deliver on weekends"
    put(svc, f"store/shop|guideline|{yes}")
    put(svc, "store/shop|guideline|k3: Saturday delivery is available")
    put(svc, f"store/shop|guideline|{no}")
    _unchecked(svc)
    report = svc.consolidate(scope="shop", dry_run=False)
    assert report["totals"]["conflicts"] == 1 and report["totals"]["merges"] == 1
    vals = held(svc)
    assert len(vals) == 2 and [c.kind for c in vals[no].conflicts] == ["conflict"]
    assert vals[no].conflicts[0].signals == 2
    calls = len(svc.judge.cluster_calls)
    svc.consolidate(scope="shop", dry_run=False)
    assert len(svc.judge.cluster_calls) == calls


def test_run_stops_at_the_model_call_budget_and_continues(svc):
    _backlog(svc)
    report = svc.consolidate(scope="shop", dry_run=False, max_clusters=0)
    assert report["totals"]["model_calls"] == 0 and len(held(svc)) == 4
    assert svc.consolidate(scope="shop", dry_run=False)["totals"]["values_merged_away"] == 2


def test_merge_refuses_values_of_another_subject(svc):
    from app.consolidate import merge_values
    put(svc, f"store/shop|guideline|{A}")
    put(svc, f"warehouse/shop|guideline|{B}")
    right = svc.stores.right
    rows = {row["value"]: row for row, _sim in right.find_values(properties=["guideline"])[0]}
    assert merge_values(svc.stores, rows[A]["entity_id"], "guideline", rows[A], [rows[B]]) == 0
    assert right.count_value_merges() == 0 and svc.stats()["values"] == 2


# ── forgetting ───────────────────────────────────────────────────────────────

def test_forget_after_merge(svc):
    ids = _backlog(svc)
    svc.consolidate(scope="shop", dry_run=False)
    kept = next(v for v in held(svc) if v != OTHER)
    gone_text, gone_id = next((v, i) for v, i in zip((A, B, C), ids) if v != kept)

    report = svc.forget(signal_ids=[gone_id], reason="test")
    assert report.signals_deleted == 1 and report.merge_records_deleted == 1
    v = held(svc)[kept]
    assert v.signals == 2 and gone_text not in v.also_worded
    assert gone_text not in str(svc.stores.right.value_merges())
    (etch,) = svc.etches(scope="shop", property="guideline").etches
    assert gone_id not in etch.source_ids and etch.evidence.signals == 3

    report = svc.forget(signal_ids=[ids[3]], reason="last evidence of a value")
    assert report.values_deleted == 1 and OTHER not in held(svc)

    report = svc.forget(entity="store", reason="subject")
    assert report.entity_found and held(svc) == {}
    assert svc.stats()["values"] == 0 and svc.stats()["values_merged"] == 0


# ── API ──────────────────────────────────────────────────────────────────────

def test_endpoints(svc):
    _backlog(svc)
    app_main._service = svc
    client = TestClient(app_main.app)
    r = client.post("/v1/admin/consolidate", json={"scope": "shop"})
    assert r.status_code == 200
    assert r.json()["dry_run"] is True and r.json()["totals"]["values_merged_away"] == 2
    assert len(held(svc)) == 4
    r = client.post("/v1/admin/consolidate", json={"scope": "shop", "dry_run": False})
    assert r.json()["dry_run"] is False and len(held(svc)) == 2
    body = client.get("/v1/values", params={"scope": "shop", "property": "guideline"}).json()
    assert body["total"] == 2 and {v["signals"] for v in body["values"]} == {1, 3}
    body = client.get("/v1/values", params={"scope": "shop", "q": OTHER, "limit": 1}).json()
    assert [v["value"] for v in body["values"]] == [OTHER]
    etches = client.get("/v1/etches", params={"scope": "shop"}).json()
    assert all("value_conflicts" in e for e in etches["etches"])
    assert client.get("/v1/stats").json()["values_merged"] == 2


def test_the_same_text_in_two_scopes_is_never_one_signal(svc):
    """Signals of two scopes queued in the same tick are grouped per scope: one scope's signal
    never becomes evidence for a claim filed under the other."""
    # Near-identical, not identical: identical text from one writer is one signal already at
    # deposit, so the batch pass's grouping is what this checks.
    a = svc.remember(f"store/shop|guideline|{A}", "crm", "scope-a", extract_mode="deferred")[0]
    b = svc.remember(f"store/shop|guideline|{A} days", "crm", "scope-b",
                     extract_mode="deferred")[0]
    assert a != b
    svc.sleep()
    left = svc.stores.left
    assert left.get_signal(a).canonical_id == a and left.get_signal(b).canonical_id == b
    assert list(held(svc, "scope-a")) == [A] and list(held(svc, "scope-b")) == [f"{A} days"]
