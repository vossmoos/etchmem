"""
Tests for when a belief happened: `occurred_at` / `last_occurred_at` on every
belief and list item, the date filter of the belief list, and `dated_at` /
`last_dated_at`, which count only a date that was given. No network, no LLM key.
"""
from __future__ import annotations

import os
import tempfile
import textwrap
import time

os.environ["EMBEDDING_PROVIDER"] = "fake"

import pytest                                          # noqa: E402
from fastapi.testclient import TestClient              # noqa: E402

from app import config as _config                      # noqa: E402
from app import main as app_main                       # noqa: E402
from app.agents import (                               # noqa: E402
    ClaimExtractor, ConflictResolver, ConflictResolution, ExtractedClaim,
    ExtractionResult,
)
from app.configstream import stream                    # noqa: E402
from app.embeddings import FakeEmbedding               # noqa: E402
from app.service import MemoryService, parse_timestamp  # noqa: E402

EXT = """
domain: t
properties:
  - name: leadership_change
    description: Someone took a leading role.
    multi: true
  - name: tier
    description: Support tier.
"""


def ts(day: str) -> float:
    return parse_timestamp(f"{day}T00:00:00Z")


# text -> (subject, property, value, deposited as having happened on, date in the text)
FACTS = {
    "acme hired a head of service": ("Acme", "leadership_change", "new head of service", "2026-03-01", None),
    "a second paper on the acme service lead": ("Acme", "leadership_change", "new head of service", "2026-03-10", None),
    "acme names a finance chief": ("Acme", "leadership_change", "new CFO", "2026-06-05", None),
    "bolt has a chief executive": ("Bolt", "leadership_change", "new CEO", "2025-11-20", None),
    "an annual report read in july": ("Bolt", "leadership_change", "new COO", "2026-07-01", "2026-02-14T00:00:00Z"),
    "acme is on the silver plan": ("Acme", "tier", "silver", "2026-01-10", None),
    "acme moved to gold": ("Acme", "tier", "gold", "2026-04-02", None),
    "acme confirmed gold again": ("Acme", "tier", "gold", "2026-05-01", None),
}


# The same, deposited by a test itself. Without a day it is deposited undated.
LATER = {
    "cato has a plant manager": ("Cato", "leadership_change", "new plant manager", None, None),
    "a dated paper on cato's plant manager": ("Cato", "leadership_change", "new plant manager", "2026-08-01", None),
    "cato is on the bronze plan": ("Cato", "tier", "bronze", None, None),
    "dora's report, read without a date": ("Dora", "tier", "bronze", None, "2026-02-14T00:00:00Z"),
}


class Scripted(ClaimExtractor):
    def extract(self, signal_text: str, known_entities=None) -> ExtractionResult:
        name, prop, value, _, stated = (FACTS | LATER)[signal_text.strip()]
        return ExtractionResult(claims=[ExtractedClaim(
            entity_name=name, entity_type="company", property=prop, value=value,
            confidence=0.9, event_time=stated)])


class Res(ConflictResolver):
    def resolve(self, entity_name, prop, claims) -> ConflictResolution:
        return ConflictResolution(current_value=claims[-1].value, status="settled",
                                  narrative="n", confidence=0.9)


@pytest.fixture
def svc(monkeypatch):
    s = _config.settings
    folder = tempfile.mkdtemp(prefix="etchmem-occurred-")
    os.makedirs(os.path.join(folder, "ext"))
    with open(os.path.join(folder, "ext/t.yaml"), "w") as f:
        f.write(textwrap.dedent(EXT))
    monkeypatch.setattr(s, "config_dir", folder)
    monkeypatch.setattr(s, "config_repo", "")
    monkeypatch.setattr(s, "extract_min_batch", 1)
    monkeypatch.setattr(s, "data_dir", tempfile.mkdtemp(prefix="etchmem-occurred-data-"))
    stream.reload()
    svc = MemoryService(embedder=FakeEmbedding(), extractor=Scripted(), resolver=Res())
    for i, (text, fact) in enumerate(FACTS.items()):
        svc.remember(text, f"paper-{i}", "market", extract_mode="immediate",
                     occurred_at=f"{fact[3]}T00:00:00Z")
        svc.sleep()
    app_main._service = svc
    yield svc
    monkeypatch.undo()
    stream.reload()


def by_value(resp) -> dict:
    return {e.item_name or e.current_value: e for e in resp.etches}


def say(svc, text: str) -> None:
    """Deposit one of the LATER facts, with its day when it has one."""
    day = LATER[text][3]
    svc.remember(text, f"later-{abs(hash(text))}", "market", extract_mode="immediate",
                 occurred_at=f"{day}T00:00:00Z" if day else None)
    svc.sleep()


def dates(etch) -> tuple:
    return etch.occurred_at, etch.last_occurred_at, etch.dated_at, etch.last_dated_at


def test_an_item_is_dated_by_its_earliest_and_latest_statement(svc):
    items = by_value(svc.etches(property="leadership_change", items=True))
    assert set(items) == {"new head of service", "new CFO", "new CEO", "new COO"}
    head = items["new head of service"]
    assert head.parent_id and head.entity_name == "Acme"
    assert head.occurred_at == ts("2026-03-01")           # first reported
    assert head.last_occurred_at == ts("2026-03-10")      # said again by a second paper
    assert items["new CFO"].occurred_at == items["new CFO"].last_occurred_at == ts("2026-06-05")


def test_a_date_stated_in_the_text_is_the_date_it_happened(svc):
    coo = by_value(svc.etches(property="leadership_change", items=True))["new COO"]
    assert coo.occurred_at == ts("2026-02-14")            # not July, when it was read


def test_a_list_spans_its_items(svc):
    lists = {e.entity_name: e for e in svc.etches(property="leadership_change").etches}
    assert set(lists) == {"Acme", "Bolt"}
    assert lists["Acme"].occurred_at == ts("2026-03-01")
    assert lists["Acme"].last_occurred_at == ts("2026-06-05")


def test_a_single_belief_is_dated_by_its_current_value(svc):
    tier = by_value(svc.etches(property="tier"))["gold"]
    assert tier.occurred_at == ts("2026-04-02")           # since it became gold, not silver
    assert tier.last_occurred_at == ts("2026-05-01")
    known = next(e for e in svc.know("Acme").etches if e.property == "tier")
    assert known.occurred_at == ts("2026-04-02")


def test_window_keeps_what_happened_inside_it(svc):
    q1 = svc.etches(items=True, occurred_from="2026-01-01T00:00:00Z",
                    occurred_to="2026-03-31T00:00:00Z")
    assert set(by_value(q1)) == {"new head of service", "new COO"}
    assert q1.total == 2 and q1.occurred_from == ts("2026-01-01")
    since = svc.etches(items=True, occurred_from=ts("2026-04-02"))      # inclusive, epoch
    assert set(by_value(since)) == {"gold", "new CFO"}
    before = svc.etches(items=True, occurred_to="2025-12-31T00:00:00Z")
    assert set(by_value(before)) == {"new CEO"}


def test_items_replace_their_lists_and_leave_single_beliefs(svc):
    assert svc.etches().total == 3                         # two lists and the tier
    every = svc.etches(items=True)
    assert every.total == 5                                # four items and the tier
    assert sum(1 for e in every.etches if e.parent_id) == 4


def test_sort_by_when_it_happened(svc):
    out = svc.etches(property="leadership_change", items=True, sort="occurred")
    assert [e.item_name for e in out.etches] == [
        "new CFO", "new head of service", "new COO", "new CEO"]
    page = svc.etches(property="leadership_change", items=True, sort="occurred",
                      limit=2, offset=2)
    assert [e.item_name for e in page.etches] == ["new COO", "new CEO"]


def test_items_of_a_list_carry_their_dates(svc):
    parent = next(e for e in svc.etches(property="leadership_change").etches
                  if e.entity_name == "Acme")
    dates = {i["item_name"]: i["occurred_at"] for i in svc.items(parent.id)["items"]}
    assert dates == {"new head of service": ts("2026-03-01"), "new CFO": ts("2026-06-05")}


def test_rest_agrees_and_refuses_a_date_it_cannot_read(svc):
    client = TestClient(app_main.app)
    params = {"items": "true", "occurred_from": "2026-01-01T00:00:00Z",
              "occurred_to": "2026-03-31T00:00:00Z", "sort": "occurred"}
    rest = client.get("/etches", params=params).json()
    assert [e["item_name"] for e in rest["etches"]] == ["new head of service", "new COO"]
    assert rest["etches"][0]["occurred_at"] == ts("2026-03-01")
    assert client.get("/etches", params={"occurred_from": "last spring"}).status_code == 422
    assert client.get("/etches", params={"sort": "sideways"}).status_code == 422


def test_time_travel_does_not_date_an_older_value_by_todays(svc):
    then = svc.know("Acme", as_of="2026-02-01T00:00:00Z", as_of_basis="event")
    tier = next(e for e in then.etches if e.property == "tier")
    assert tier.current_value == "silver"
    assert tier.occurred_at == 0.0 and tier.last_occurred_at == ts("2026-01-10")


def test_beliefs_folded_before_the_dates_were_kept_are_backfilled(svc):
    before = {e.id: (e.occurred_at, e.last_occurred_at)
              for e in svc.etches(items=True).etches + svc.etches().etches}
    right = svc.stores.right
    right._x("UPDATE etches SET occurred_at = NULL, last_occurred_at = NULL")
    assert svc.etches(occurred_from=0).total == 0          # undated beliefs match no window
    assert svc.stores.backfill_occurred() == len(before) == 7
    after = {e.id: (e.occurred_at, e.last_occurred_at)
             for e in svc.etches(items=True).etches + svc.etches().etches}
    assert after == before


def test_a_database_from_before_the_dates_is_upgraded(svc):
    before = {e.id: (e.occurred_at, e.last_occurred_at) for e in svc.etches(items=True).etches}
    left, right = svc.stores.left, svc.stores.right
    # The tables as an earlier version left them: without the date columns.
    for store, table, dropped in ((right, "etches", ("occurred_at", "last_occurred_at")),
                                  (left, "claims", ("first_event_time",))):
        kept = ", ".join(c for c in store._db.columns(table) if c not in dropped)
        store._x(f"CREATE TABLE {table}_old AS SELECT {kept} FROM {table}")
        store._x(f"DROP TABLE {table}")
        store._x(f"ALTER TABLE {table}_old RENAME TO {table}")
    with left._lock:
        left._migrate()
    with right._lock:
        right._migrate()
    assert right.occurred_missing
    assert svc.stores.backfill_occurred() == 7 and not right.occurred_missing
    after = {e.id: (e.occurred_at, e.last_occurred_at) for e in svc.etches(items=True).etches}
    # A repeated statement kept only its newest date before, so the two beliefs
    # that were stated twice are dated by the second time; the rest are as they were.
    repeated = {i for i, (first, last) in before.items() if first != last}
    assert len(repeated) == 2
    assert all(after[i] == (before[i][1], before[i][1]) for i in repeated)
    assert all(after[i] == before[i] for i in before if i not in repeated)



# ── a date that was given, and a time that is only when it arrived ───────────

def test_a_declared_date_is_a_date_that_was_given(svc):
    for etch in svc.etches(items=True).etches + svc.etches().etches:
        assert (etch.dated_at, etch.last_dated_at) == (etch.occurred_at, etch.last_occurred_at)
        assert etch.dated_at > 0
    coo = by_value(svc.etches(property="leadership_change", items=True))["new COO"]
    assert coo.dated_at == ts("2026-02-14")                 # the date in the text


def test_a_statement_without_a_date_is_timed_by_its_arrival_but_not_dated(svc):
    started = time.time()
    say(svc, "cato is on the bronze plan")
    tier = next(e for e in svc.know("Cato").etches if e.property == "tier")
    assert started <= tier.occurred_at == tier.last_occurred_at <= time.time()   # as before
    assert (tier.dated_at, tier.last_dated_at) == (0.0, 0.0)  # nothing said when it happened
    listed = by_value(svc.etches(property="tier"))["bronze"]
    assert dates(listed) == dates(tier)
    (claim,) = svc.dossier(tier.id).claims
    assert claim.dated_time == 0.0 and claim.event_time == tier.occurred_at


def test_a_date_in_the_text_dates_a_signal_that_declared_none(svc):
    say(svc, "dora's report, read without a date")
    tier = next(e for e in svc.know("Dora").etches if e.property == "tier")
    assert dates(tier) == (ts("2026-02-14"),) * 4


def test_what_a_person_teaches_is_dated_by_when_they_taught_it(svc):
    started = time.time()
    svc.train(scope="market", by="ann", subject="Eos", subject_type="company",
              property="tier", value="platinum", text="Eos is on the platinum plan.")
    tier = next(e for e in svc.know("Eos").etches if e.property == "tier")
    assert started <= tier.dated_at == tier.occurred_at <= time.time()


def test_one_dated_statement_dates_what_was_also_said_undated(svc):
    say(svc, "cato has a plant manager")                    # arrives now, undated
    item = by_value(svc.etches(property="leadership_change", items=True))["new plant manager"]
    assert item.dated_at == 0.0 and item.occurred_at > ts("2026-08-01")
    say(svc, "a dated paper on cato's plant manager")       # the same, dated last August
    item = by_value(svc.etches(property="leadership_change", items=True))["new plant manager"]
    assert (item.dated_at, item.last_dated_at) == (ts("2026-08-01"), ts("2026-08-01"))
    assert item.occurred_at == ts("2026-08-01")             # earliest of both
    assert item.last_occurred_at > ts("2026-08-01")         # when the undated one arrived
    whole = next(e for e in svc.etches(property="leadership_change").etches
                 if e.entity_name == "Cato")
    assert (whole.dated_at, whole.last_dated_at) == (ts("2026-08-01"), ts("2026-08-01"))


def test_rest_and_an_older_value_carry_the_given_dates(svc):
    say(svc, "cato is on the bronze plan")
    client = TestClient(app_main.app)
    rows = {e["entity_name"]: e for e in client.get("/etches", params={"property": "tier"}).json()["etches"]}
    assert rows["Cato"]["dated_at"] == 0.0 and rows["Cato"]["occurred_at"] > 0
    assert rows["Acme"]["dated_at"] == ts("2026-04-02")
    assert rows["Acme"]["last_dated_at"] == ts("2026-05-01")
    then = svc.know("Acme", as_of="2026-02-01T00:00:00Z", as_of_basis="event")
    tier = next(e for e in then.etches if e.property == "tier")
    assert (tier.dated_at, tier.last_dated_at) == (0.0, 0.0)  # not kept for an older value


def test_a_database_from_before_the_given_dates_is_upgraded(svc):
    for text in LATER:
        say(svc, text)
    before = {e.id: dates(e) for e in svc.etches(items=True).etches + svc.etches().etches}
    undated = {i for i, d in before.items() if not d[2]}
    mixed = {i for i, d in before.items() if d[2] and d[1] != d[3]}
    assert len(undated) == 1 and len(mixed) == 2 and len(before) == 11
    left, right = svc.stores.left, svc.stores.right
    # The tables as the version before left them: without the columns.
    for store, table, dropped in ((right, "etches", ("dated_at", "last_dated_at")),
                                  (left, "claims", ("dated_time", "first_dated_time"))):
        kept = ", ".join(c for c in store._db.columns(table) if c not in dropped)
        store._x(f"CREATE TABLE {table}_old AS SELECT {kept} FROM {table}")
        store._x(f"DROP TABLE {table}")
        store._x(f"ALTER TABLE {table}_old RENAME TO {table}")
    with left._lock:
        left._migrate()
    with right._lock:
        right._migrate()
    assert left.dated_missing and right.dated_missing
    assert svc.stores.backfill_dated() == len(before) - len(undated)
    assert not right.dated_missing
    after = {e.id: dates(e) for e in svc.etches(items=True).etches + svc.etches().etches}
    assert after == before

