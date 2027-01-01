"""
What a pass holds while it works.

Reading signals is model calls, and on a backlog they take minutes. The write lock
is not held for them: memory can be written (and taught) while a pass reads, what
was read is written and folded step by step, and a failure costs the signals it
happened on, not the pass. Stub models, no network.
Run:  pytest -q tests/test_pass_locking.py
"""
from __future__ import annotations

import inspect
import textwrap
import threading

import pytest
from fastapi.testclient import TestClient

from app import config as _cfg
from app import main as app_main
from app.agents import (ClaimCheck, ClaimExtractor, ConflictResolution, ConflictResolver,
                        ExtractedClaim, ExtractionResult, Resolution, ResolvedSubject,
                        SameValue, ValueJudge)
from app.embeddings import FakeEmbedding
from app.service import MemoryService
from app.stores import S_BATCHED, S_EXTRACTED

S = _cfg.settings
T = 1_800_000_000.0
WAIT = 10.0                       # seconds a test waits for another thread at most


def free(lock) -> bool:
    """Can another thread take `lock` right now?"""
    got: list[bool] = []

    def take():
        ok = lock.acquire(timeout=1.0)
        got.append(ok)
        if ok:
            lock.release()

    t = threading.Thread(target=take)
    t.start()
    t.join()
    return got[0]


class Res(ConflictResolver):
    def resolve(self, e, p, c):
        return ConflictResolution(current_value=c[0].value, status="settled",
                                  narrative=f"{e} {p} {c[0].value}", confidence=0.9)


class Slow(ClaimExtractor):
    """Signal text 'entity|property|value'. Every call notes whether the write lock
    was free; an extraction can be made to wait, or to fail."""

    def __init__(self):
        self.lock = None                                    # the pipeline's write lock
        self.lock_free: list[bool] = []
        self.read: list[str] = []                           # texts, in the order extracted
        self.fail: set[str] = set()
        self.wait_at: int | None = None                     # the n-th extraction waits
        self.waiting = threading.Event()                    # ... and says so here
        self.go = threading.Event()                         # ... until this is set
        self.at_wait = None                                 # called once it waits

    def _note(self):
        if self.lock is not None:
            self.lock_free.append(free(self.lock))

    def extract(self, text, known_entities=None):
        raise AssertionError("pipeline must call extract_signals")

    def resolve_subjects(self, signals, candidates, conversations=None):
        self._note()
        return [Resolution([ResolvedSubject(name=s.text.split("|")[0], entity_type="feature",
                                            existing=False, quote="", reason="named")])
                for s in signals]

    def extract_signals(self, signals, known_entities=None, known_labels=None):
        self._note()
        out = []
        for s in signals:
            if s.text in self.fail:
                raise RuntimeError("the model is down")
            self.read.append(s.text)
            if self.wait_at is not None and len(self.read) == self.wait_at:
                self.waiting.set()
                assert self.go.wait(WAIT), "the test never let the extraction go on"
            ent, prop, val = s.text.split("|")
            out.append(ExtractionResult(claims=[ExtractedClaim(
                entity_name=ent, entity_type="feature", property=prop, value=val)]))
        return out

    def verify_claims(self, signals, results, labels=None):
        self._note()
        return [[ClaimCheck(True, None) for _ in r.claims] for r in results]


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "t.yaml").write_text(textwrap.dedent("""
        domain: t
        entities:
          - type: feature
        properties:
          - name: owner
          - name: state
    """), encoding="utf-8")
    for name, value in {"data_dir": str(tmp_path / "data"), "ext_dir": str(ext),
                        "multi_value_properties": "", "extract_min_batch": 1,
                        "verify_claims": True, "claims_anonymization": False,
                        "llm_max_retries": 0, "extract_concurrency": 4,
                        "extract_llm_batch_size": 6}.items():
        monkeypatch.setattr(S, name, value)
    ext_ = Slow()
    service = MemoryService(embedder=FakeEmbedding(), extractor=ext_, resolver=Res())
    service.ext = ext_
    ext_.lock = service.get_pipeline().write_lock
    return service


def in_thread(fn):
    """Run `fn` in a thread; returns (thread, where its result or error lands)."""
    box: dict = {}

    def run():
        try:
            box["result"] = fn()
        except BaseException as e:                      # noqa: BLE001 - reported by the test
            box["error"] = e

    t = threading.Thread(target=run)
    t.start()
    return t, box


def done(t, box):
    t.join(WAIT)
    assert not t.is_alive(), "still running: it is waiting for something it should not need"
    if "error" in box:
        raise box["error"]
    return box.get("result")


def statuses(svc) -> dict[str, str]:
    left = svc.stores.left
    return {s.content: s.status for st in (S_BATCHED, S_EXTRACTED)
            for s in left.signals_by_status(st)}


def value_of(svc, name: str, prop: str):
    facts = svc.know(name, scope="t")
    return next((e.current_value for e in facts.etches if e.property == prop), None) \
        if facts is not None else None


# ── the lock is not held while a model reads ─────────────────────────────────

def test_signals_are_read_without_the_write_lock(svc):
    svc.remember("alpha|owner|ann", "slack", "t")
    svc.sleep()
    assert len(svc.ext.lock_free) == 3                     # resolve, extract, verify
    assert all(svc.ext.lock_free)
    assert value_of(svc, "alpha", "owner") == "ann"


def test_memory_can_be_taught_while_a_pass_reads(svc):
    svc.remember("alpha|owner|ann", "slack", "t")
    svc.ext.wait_at = 1
    tick, tick_box = in_thread(svc.sleep)
    assert svc.ext.waiting.wait(WAIT)                      # the pass is inside a model call
    taught, taught_box = in_thread(lambda: svc.train(
        scope="t", by="mia", subject="beta", subject_type="feature",
        property="state", value="live"))
    done(taught, taught_box)                               # does not wait for the pass
    assert value_of(svc, "beta", "state") == "live"
    assert statuses(svc)["alpha|owner|ann"] == S_BATCHED   # the pass is still reading
    svc.ext.go.set()
    assert done(tick, tick_box)["extracted_signals"] == 1
    assert value_of(svc, "alpha", "owner") == "ann"
    assert value_of(svc, "beta", "state") == "live"


# ── what was read is written and folded step by step ─────────────────────────

def test_a_long_pass_writes_and_folds_what_it_read_before_reading_on(svc, monkeypatch):
    monkeypatch.setattr(S, "extract_concurrency", 1)
    monkeypatch.setattr(S, "extract_llm_batch_size", 1)    # three signals, three steps
    for name in ("alpha", "beta", "gamma"):
        svc.remember(f"{name}|owner|ann", "slack", "t")
    svc.ext.wait_at = 3
    seen: dict = {}
    tick, tick_box = in_thread(svc.sleep)
    assert svc.ext.waiting.wait(WAIT)                      # the third signal is being read
    first, second, third = svc.ext.read
    seen["statuses"] = statuses(svc)
    seen["beliefs"] = [value_of(svc, t.split("|")[0], "owner") for t in (first, second)]
    seen["third"] = value_of(svc, third.split("|")[0], "owner")
    svc.ext.go.set()
    summary = done(tick, tick_box)
    assert seen["statuses"] == {first: S_EXTRACTED, second: S_EXTRACTED, third: S_BATCHED}
    assert seen["beliefs"] == ["ann", "ann"]               # readable while the pass goes on
    assert seen["third"] is None
    assert summary["extracted_signals"] == 3 and summary["etches_formed"] == 3
    assert set(statuses(svc).values()) == {S_EXTRACTED}


def said(svc, text, at, thread="300.0"):
    sid, stored, _ = svc.remember(text, "slack", "t", occurred_at=at,
                                  context=f"slack:C1:{thread}", context_parent="slack:C1")
    assert stored
    return sid


def test_a_long_conversation_is_read_in_order_across_steps(svc, monkeypatch):
    monkeypatch.setattr(S, "extract_llm_batch_size", 2)    # five messages, three steps
    texts = [f"alpha|owner|p{i}" for i in range(5)]
    for i in (3, 0, 4, 1, 2):                              # deposited out of order
        said(svc, texts[i], T + 60 * i)
    summary = svc.sleep()
    assert svc.ext.read == texts                           # in the order they were said
    assert summary["extracted_signals"] == 5
    assert all(svc.ext.lock_free)
    assert value_of(svc, "alpha", "owner") == "p4"         # the last one said stands


def test_a_failure_costs_the_signals_it_happened_on_not_the_pass(svc):
    a, b, c = (f"alpha|owner|p{i}" for i in range(3))
    for i, text in enumerate((a, b, c)):
        said(svc, text, T + 60 * i)
    svc.remember("beta|owner|bob", "slack", "t")           # not in the conversation
    svc.ext.fail = {b}
    summary = svc.sleep()
    # what was read before the failure is kept, and so is the other unit's signal
    assert statuses(svc) == {a: S_EXTRACTED, b: S_BATCHED, c: S_BATCHED,
                             "beta|owner|bob": S_EXTRACTED}
    assert summary["extracted_signals"] == 2
    assert value_of(svc, "alpha", "owner") == "p0" and value_of(svc, "beta", "owner") == "bob"
    svc.ext.fail = set()
    svc.ext.read.clear()
    assert svc.sleep()["extracted_signals"] == 2
    assert svc.ext.read == [b, c]                          # from the one it failed on, in order
    assert value_of(svc, "alpha", "owner") == "p2"


# ── what cannot happen now that a pass reads without the lock ────────────────

def test_two_passes_never_read_the_same_signal(svc):
    svc.remember("alpha|owner|ann", "slack", "t")
    svc.ext.wait_at = 1
    one, one_box = in_thread(svc.sleep)
    assert svc.ext.waiting.wait(WAIT)
    two, two_box = in_thread(svc.sleep)                    # POST /sleep during the worker's tick
    two.join(0.3)
    assert two.is_alive()                                  # waits for the pass, reads nothing
    svc.ext.go.set()
    assert done(one, one_box)["extracted_signals"] == 1
    assert done(two, two_box)["extracted_signals"] == 0
    assert svc.ext.read == ["alpha|owner|ann"]             # read once


def test_a_signal_erased_while_it_was_read_is_not_written(svc):
    sid = svc.remember("alpha|owner|ann", "slack", "t")[0]
    svc.ext.wait_at = 1
    tick, tick_box = in_thread(svc.sleep)
    assert svc.ext.waiting.wait(WAIT)
    svc.forget(signal_ids=[sid], reason="asked to")
    svc.ext.go.set()
    summary = done(tick, tick_box)
    assert summary["extracted_signals"] == 0 and summary["claims_written"] == 0
    assert svc.stores.left.claims_for_signal(sid) == []
    assert svc.know("alpha", scope="t") is None


# ── a value compared by meaning: the judge is asked without the lock ─────────

class Lines(ClaimExtractor):
    """Signal text "property|value ; property|value", all about one topic."""

    def extract(self, text, known_entities=None):
        claims = []
        for part in text.split(";"):
            prop, value = (x.strip() for x in part.split("|"))
            claims.append(ExtractedClaim(entity_name="shop", entity_type="topic",
                                         property=prop, value=value, confidence=0.9))
        return ExtractionResult(claims=claims)

    def extract_batch(self, texts, known_entities=None):
        return [self.extract(t) for t in texts]


class Judge(ValueJudge):
    """Values that start with the same key ("k1: ...") state the same thing."""

    def __init__(self):
        self.svc = None
        self.lock_free: list[bool] = []
        self.unfolded: list[list] = []
        self.taught: list = []
        self.fail = False

    def same_value(self, prop, new, candidates):
        pipeline = self.svc.get_pipeline()
        self.lock_free.append(free(pipeline.write_lock))
        # what the pass wrote before it asked is folded already
        self.unfolded.append(self.svc.stores.left.pairs_with_new_claims())
        if self.taught is not None:
            # someone writes while the judge thinks
            t, box = in_thread(lambda: self.svc.train(
                scope="shop", by="mia", subject="shop", subject_type="topic",
                property="status", value=f"open {len(self.lock_free)}"))
            self.taught.append(done(t, box))
        if self.fail:
            raise RuntimeError("the judge is down")
        key = new.split(":", 1)[0]
        return SameValue(match=next((i for i, c in enumerate(candidates)
                                     if c.split(":", 1)[0] == key), None))

    def judge_cluster(self, prop, values):
        raise AssertionError("not part of these tests")


@pytest.fixture()
def shop(tmp_path, monkeypatch):
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "t.yaml").write_text(textwrap.dedent("""
        domain: t
        properties:
          - name: tone
            match: meaning
          - name: guideline
            multi: true
            match: meaning
          - name: tag
          - name: status
    """), encoding="utf-8")
    for name, value in {"data_dir": str(tmp_path / "data"), "ext_dir": str(ext),
                        "extract_min_batch": 1, "verify_claims": False,
                        "claims_anonymization": False, "value_sim": -1.0,
                        "llm_max_retries": 0, "multi_value_properties": ""}.items():
        monkeypatch.setattr(S, name, value)
    judge = Judge()
    service = MemoryService(embedder=FakeEmbedding(), extractor=Lines(), resolver=Res(),
                            judge=judge)
    judge.svc, service.judge = service, judge
    yield service
    monkeypatch.setattr(S, "ext_multi_values", frozenset())


def put(svc, text):
    svc.remember(text, "crm", "shop", extract_mode="immediate")
    return svc.sleep()


def values(svc, prop):
    return sorted(v.value for v in svc.values(scope="shop", property=prop).values)


def test_the_judge_is_asked_without_the_write_lock(shop):
    put(shop, "tone|k1: be kind")
    assert shop.judge.lock_free == []                      # nothing to compare with yet
    summary = put(shop, "tag|new ; tone|k1: be friendly")
    assert shop.judge.lock_free == [True]
    assert shop.judge.unfolded == [[]]                     # `tag` was folded before asking
    assert len(shop.judge.taught) == 1                     # and memory was written meanwhile
    assert summary["values_matched"] == 1 and summary["claims_written"] == 2
    assert values(shop, "tone") == ["k1: be kind"]         # restated, not a second value
    facts = {e.property: e.current_value for e in shop.know("shop", scope="shop").etches}
    assert facts["tag"] == "new" and facts["status"] == "open 1"


def test_a_list_item_is_judged_without_the_lock_and_counted_once(shop):
    put(shop, "guideline|k1: greet the customer by name")
    summary = put(shop, "guideline|k1: always use the customer's name")
    assert shop.judge.lock_free and all(shop.judge.lock_free)
    assert summary["values_matched"] == 1 and summary["claims_written"] == 1
    assert values(shop, "guideline") == ["k1: greet the customer by name"]


def test_a_judge_that_fails_leaves_the_value_as_a_new_one(shop):
    put(shop, "tone|k1: be kind")
    shop.judge.fail, shop.judge.taught = True, None
    summary = put(shop, "tone|k1: be friendly")
    assert shop.judge.lock_free == [True]                  # asked once, not again under the lock
    assert summary["claims_written"] == 1 and summary["values_matched"] == 0
    assert values(shop, "tone") == ["k1: be friendly", "k1: be kind"]


# ── the health probe ─────────────────────────────────────────────────────────

def test_health_answers_while_memory_is_being_written(tmp_path, monkeypatch):
    # A handler that is not a coroutine runs on a worker thread, and there are only
    # so many: with all of them busy the probe would get no answer.
    assert inspect.iscoroutinefunction(app_main.health)
    monkeypatch.setattr(S, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(S, "worker_enabled", False)
    with TestClient(app_main.app) as client:
        pipeline = app_main.get_service().get_pipeline()
        with pipeline.write_lock:                          # someone is writing
            body = client.get("/health").json()
        assert body["status"] == "ok" and body["config"]
