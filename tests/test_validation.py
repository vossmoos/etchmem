"""
Validation of incoming knowledge against what is published, and lists whose
items are beliefs of their own.

A statement confirms, is new, or changes what is published. `review` decides
who validates: auto (everything automatically), changes (a change waits for a
person), required (everything waits). A change nobody could settle stays a
draft; what is published is never overwritten by it.
"""
from __future__ import annotations

import os
import tempfile
import textwrap

os.environ.setdefault("ETCHMEM_WORKER_ENABLED", "false")

import pytest                                           # noqa: E402

from app import config as _config                      # noqa: E402
from app.agents import (                               # noqa: E402
    ClaimExtractor, ClusterJudgement, ConflictResolver, ConflictResolution, ExtractedClaim,
    ExtractionResult, SameValue, ValueJudge,
)
from app.configstream import read_folder, stream        # noqa: E402
from app.embeddings import FakeEmbedding               # noqa: E402
from app.service import MemoryService                  # noqa: E402

EXT = """
domain: t
properties:
  - name: tier                      # a fact, single: review comes from the kind (auto)
    description: Support tier.
  - name: owner
    description: Account owner.
    review: changes
  - name: fault                     # a list of beliefs
    description: A known fault.
    multi: true
  - name: guide                     # a list whose contents are compared by meaning
    description: A guideline.
    multi: true
    match: meaning
  - name: rule
    kind: instruction               # list, review: required
    description: A rule.
    match: text
  - name: lesson
    kind: experience
    description: What worked.
    match: text
    reopen_after_signals: 2
sources:
  crm: {trust: 0.95}
  chat: {trust: 0.5}
  mail: {trust: 0.5}
"""
REVIEW = """
defaults:
  experience: auto
scopes:
  "support*":
    fact: changes
    properties:
      tier: required
  policy:
    "*": required
    reopen_after_signals: 0
"""


class Scripted(ClaimExtractor):
    """Signal text is 'subject|property|value|detail|when|polarity'."""

    def extract(self, text, known_entities=None):
        parts = (text.split(" #")[0].split("|") + [""] * 6)[:6]
        subject, prop, value, detail, when, polarity = (p.strip() for p in parts)
        return ExtractionResult(claims=[ExtractedClaim(
            entity_name=subject, entity_type="company", property=prop, value=value,
            detail=detail or None, event_time=when or None,
            polarity=polarity or "asserted", confidence=0.9)])

    def extract_batch(self, texts, known_entities=None):
        return [self.extract(t) for t in texts]


class Res(ConflictResolver):
    """Settles nothing unless told to."""
    settle = False
    calls = 0

    def resolve(self, entity_name, prop, claims) -> ConflictResolution:
        Res.calls += 1
        return ConflictResolution(current_value=claims[0].value,
                                  status="settled" if Res.settle else "contested",
                                  narrative="n", confidence=0.6)


@pytest.fixture
def folder(monkeypatch):
    s = _config.settings
    folder = tempfile.mkdtemp(prefix="etchmem-validation-")
    os.makedirs(os.path.join(folder, "ext"))
    for name, body in (("ext/t.yaml", EXT), ("review.yaml", REVIEW)):
        with open(os.path.join(folder, name), "w") as f:
            f.write(textwrap.dedent(body))
    monkeypatch.setattr(s, "config_dir", folder)
    monkeypatch.setattr(s, "config_repo", "")
    monkeypatch.setattr(s, "extract_min_batch", 1)
    monkeypatch.setattr(s, "data_dir", tempfile.mkdtemp(prefix="etchmem-validation-data-"))
    Res.settle, Res.calls = False, 0
    stream.reload()
    yield folder
    monkeypatch.undo()
    stream.reload()


@pytest.fixture
def svc(folder):
    return MemoryService(embedder=FakeEmbedding(), extractor=Scripted(), resolver=Res())


def say(svc, text, source="chat", scope="sales"):
    svc.remember(text, source, scope, extract_mode="immediate")
    return svc.sleep()


def belief(svc, prop, subject="Acme"):
    facts = svc.know(subject, entity_type="company")
    return next((e for e in facts.etches if e.property == prop), None)


def drafts(svc):
    return [i for i in svc.inbox()["items"] if i["type"] == "candidate"]


# ── settings ─────────────────────────────────────────────────────────────────

def test_the_most_specific_review_setting_applies(folder):
    reg = stream.current().registry
    mode = lambda prop, scope: reg.review_policy(prop, scope).mode   # noqa: E731
    assert mode("tier", "sales") == "auto"               # the default for a fact
    assert mode("owner", "sales") == "changes"           # the property in the vocabulary
    assert mode("rule", "sales") == "required"           # the default for an instruction
    assert mode("fault", "support-eu") == "changes"      # a kind within a scope
    assert mode("owner", "support-eu") == "changes"
    assert mode("tier", "support-eu") == "required"      # a property within a scope
    assert mode("lesson", "policy") == "required"        # "*" within a scope
    assert mode("undeclared_thing", "support-eu") == "changes"   # undeclared = a fact
    assert reg.review_policy("lesson", "sales").reopen_after == 2
    assert reg.review_policy("tier", "sales").reopen_after == 3
    assert reg.review_policy("lesson", "policy").reopen_after == 0


def test_a_wrong_review_file_is_refused(folder):
    with open(os.path.join(folder, "review.yaml"), "w") as f:
        f.write("defaults: {fact: sometimes}\nscopes: {sales: {nonsense: auto, "
                "properties: {unknown_prop: auto}}}\n")
    _, problems = read_folder(folder, os.path.join(folder, "ext"))
    text = " ".join(problems)
    assert "defaults.fact" in text and "unknown kind" in text and "unknown_prop" in text


# ── a single belief ──────────────────────────────────────────────────────────

def test_auto_a_newer_equally_trusted_value_replaces_the_published_one(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    tick = say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    assert tick["claims_held"] == 0
    assert belief(svc, "tier").current_value == "platinum"


def test_auto_a_change_nobody_can_settle_stays_a_draft(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "crm")
    tick = say(svc, "Acme|tier|platinum||2026-02-01", "chat")     # newer, far less trusted
    assert tick["claims_held"] == 1 and tick["claims_disputed"] == 1 and tick["contested"] == 0
    e = belief(svc, "tier")
    assert (e.current_value, e.status, e.version) == ("gold", "settled", 1)
    item = drafts(svc)[0]
    assert (item["value"], item["waiting_for"], item["change"]) == ("platinum", "disputed", True)
    assert item["current"]["value"] == "gold"
    # More of the same changes nothing; the model that settles it does.
    say(svc, "Acme|tier|platinum||2026-02-02 #2", "chat")
    assert belief(svc, "tier").current_value == "gold"
    Res.settle = True
    say(svc, "Acme|tier|platinum||2026-02-03 #3", "chat")
    assert drafts(svc) == []
    assert belief(svc, "tier").version == 2


def test_first_knowledge_that_disagrees_is_published_as_contested(svc):
    svc.remember("Acme|tier|gold||2026-01-01", "mail", "sales", extract_mode="immediate")
    svc.remember("Acme|tier|platinum||2026-01-01", "chat", "sales", extract_mode="immediate")
    tick = svc.sleep()
    assert tick["claims_held"] == 0 and tick["contested"] == 1
    assert belief(svc, "tier").status == "contested"


def test_changes_new_is_automatic_and_a_change_waits_for_a_person(svc):
    assert say(svc, "Acme|owner|Lisa||2026-01-01")["claims_held"] == 0
    assert say(svc, "Acme|owner|Lisa||2026-01-05 #again", "mail")["claims_held"] == 0   # confirms
    tick = say(svc, "Acme|owner|Tom||2026-02-01")
    assert tick["claims_held"] == 1 and Res.calls == 0
    assert belief(svc, "owner").current_value == "Lisa"
    item = drafts(svc)[0]
    assert (item["value"], item["waiting_for"]) == ("Tom", "person")
    assert "changes what is published" in item["reason"]

    out = svc.review(item["id"], "approve", by="anna")
    assert out["refold"] == "done"
    assert belief(svc, "owner").current_value == "Tom"
    assert drafts(svc) == []
    # The replaced value is discarded: stated again it is evidence, not a change.
    assert say(svc, "Acme|owner|Lisa||2026-03-01 #back")["claims_held"] == 0
    assert belief(svc, "owner").current_value == "Tom"


def test_changes_a_denial_of_the_published_value_waits_too(svc):
    say(svc, "Acme|owner|Lisa||2026-01-01")
    tick = say(svc, "Acme|owner|Lisa||2026-02-01|negated")
    assert tick["claims_held"] == 1
    assert belief(svc, "owner").current_value == "Lisa"
    assert "No longer valid" not in belief(svc, "owner").narrative
    assert drafts(svc)[0]["polarity"] == "negated"


def test_a_scope_setting_beats_the_vocabulary(svc):
    assert say(svc, "Acme|tier|gold", scope="support-eu")["claims_held"] == 1   # required there
    assert belief(svc, "tier") is None
    assert say(svc, "Beta|tier|gold", scope="sales")["claims_held"] == 0
    assert belief(svc, "tier", "Beta").current_value == "gold"


# ── lists: every item is a belief ────────────────────────────────────────────

def test_a_list_item_is_a_belief_with_its_own_id_and_history(svc):
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted|2026-01-01")
    say(svc, "Acme|fault|wrong tone|Too official|2026-01-02")
    parent = belief(svc, "fault")
    assert set(parent.current_value.split(", ")) == {"wrong ICP", "wrong tone"}
    assert parent.parent_id is None

    items = svc.items(parent.id)["items"]
    assert [i["id"] for i in items] == [f"{parent.id}::wrong_icp", f"{parent.id}::wrong_tone"]
    icp = items[0]
    assert (icp["item_name"], icp["current_value"], icp["parent_id"], icp["version"]) == (
        "wrong ICP", "CEO and CCO are targeted", parent.id, 1)

    # Another content for one item changes that item only.
    say(svc, "Acme|fault|wrong ICP|CFOs are targeted|2026-03-01", "mail")
    icp, tone = svc.items(parent.id)["items"]
    assert (icp["current_value"], icp["version"]) == ("CFOs are targeted", 2)
    assert (tone["current_value"], tone["version"]) == ("Too official", 1)
    history = svc.history(icp["id"])
    assert [v["current_value"] for v in history] == ["CEO and CCO are targeted",
                                                     "CFOs are targeted"]
    got = {d.value: d.detail for d in belief(svc, "fault").details}
    assert got == {"wrong ICP": "CFOs are targeted", "wrong tone": "Too official"}
    # The item's trace holds its own statements, not the whole list's.
    trace = svc.trace(icp["id"])
    assert {c["value"] for c in trace["claims"]} == {"wrong ICP"} and len(trace["claims"]) == 2


def test_items_are_not_listed_among_the_beliefs(svc):
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted")
    say(svc, "Acme|tier|gold")
    listed = svc.etches()
    assert sorted(e.property for e in listed.etches) == ["fault", "tier"] and listed.total == 2
    assert svc.stats()["etches"] == 2
    assert [r.property for r in svc.recall("wrong ICP", top_k=10)].count("fault") == 1


def test_a_changed_content_waits_while_the_published_content_stays(svc):
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted|2026-01-01", scope="support-eu")
    # support*: fact = changes. A new item is automatic, another content is a change.
    assert say(svc, "Acme|fault|wrong tone|Too official", scope="support-eu")["claims_held"] == 0
    tick = say(svc, "Acme|fault|wrong ICP|CFOs are targeted|2026-03-01", scope="support-eu")
    assert tick["claims_held"] == 1
    parent = belief(svc, "fault")
    got = {d.value: d.detail for d in parent.details}
    assert got["wrong ICP"] == "CEO and CCO are targeted"

    item = drafts(svc)[0]
    assert (item["value"], item["detail"], item["waiting_for"]) == (
        "wrong ICP", "CFOs are targeted", "person")
    assert item["item_id"] == f"{parent.id}::wrong_icp"
    assert item["current"]["details"][0]["detail"] == "CEO and CCO are targeted"
    assert svc.items(parent.id)["items"][0]["drafts"] == 1

    svc.review(item["id"], "approve", by="anna")
    icp = svc.items(parent.id)["items"][0]
    assert (icp["current_value"], icp["version"], icp["drafts"]) == ("CFOs are targeted", 2, 0)
    assert {d.value: d.detail for d in belief(svc, "fault").details}["wrong ICP"] == \
        "CFOs are targeted"


def test_naming_an_item_or_repeating_its_content_confirms_it(svc):
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted", scope="support-eu")
    before = belief(svc, "fault").confidence
    assert say(svc, "Acme|fault|wrong ICP", "mail", "support-eu")["claims_held"] == 0
    assert say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted. #2", "crm",
               "support-eu")["claims_held"] == 0
    e = belief(svc, "fault")
    assert e.confidence > before and len(e.claim_ids) == 1
    assert svc.items(e.id)["items"][0]["version"] == 1


def test_required_a_new_item_waits_and_a_maintainer_replaces_a_content(svc):
    assert say(svc, "Acme|rule|be brief|Under 60 words.")["claims_held"] == 1
    assert belief(svc, "rule") is None
    svc.review(drafts(svc)[0]["id"], "approve", by="anna")
    parent = belief(svc, "rule")
    assert svc.items(parent.id)["items"][0]["current_value"] == "Under 60 words."

    # A person rewrites the rule: in force at once, the old content is replaced.
    svc.train(scope="sales", by="anna", subject="Acme", subject_type="company",
              property="rule", value="be brief", text="Under 40 words.")
    item = svc.items(parent.id)["items"][0]
    assert (item["current_value"], item["version"]) == ("Under 40 words.", 2)
    assert [d.detail for d in belief(svc, "rule").details] == ["Under 40 words."]


def test_a_denied_item_is_retracted_and_stating_it_again_is_a_change(svc):
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted|2026-01-01", scope="support-eu")
    say(svc, "Acme|fault|wrong tone|Too official|2026-01-01", scope="support-eu")
    tick = say(svc, "Acme|fault|wrong ICP||2026-02-01|negated", scope="support-eu")
    assert tick["claims_held"] == 1                          # a denial changes what is published
    svc.review(drafts(svc)[0]["id"], "approve", by="anna")
    parent = belief(svc, "fault")
    assert parent.current_value == "wrong tone"
    icp = svc.items(parent.id)["items"][0]
    assert "No longer valid" in icp["narrative"] and icp["version"] == 2
    tick = say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted|2026-03-01 #again",
               scope="support-eu")
    assert tick["claims_held"] == 1
    assert belief(svc, "fault").current_value == "wrong tone"


class SameMonth(ValueJudge):
    """Two wordings say the same when both speak of a month."""
    calls = 0

    def same_value(self, prop, new, candidates):
        SameMonth.calls += 1
        out = SameValue()
        if "month" in new:
            out.match = next((i for i, c in enumerate(candidates) if "30 days" in c), None)
        return out

    def judge_cluster(self, prop, values):
        return ClusterJudgement(groups=[])


def test_a_content_in_other_words_confirms_where_items_are_compared_by_meaning(folder):
    SameMonth.calls = 0
    svc = MemoryService(embedder=FakeEmbedding(), extractor=Scripted(), resolver=Res(),
                        judge=SameMonth())
    say(svc, "Acme|guide|returns|Accepted within 30 days.|2026-01-01", scope="support-eu")
    parent = belief(svc, "guide")
    # The same thing in other words is evidence for the content the item has.
    tick = say(svc, "Acme|guide|returns|Items may be sent back for a month.|2026-02-01",
               "mail", "support-eu")
    assert tick["claims_held"] == 0 and SameMonth.calls == 1
    item = svc.items(parent.id)["items"][0]
    assert (item["current_value"], item["version"]) == ("Accepted within 30 days.", 1)
    assert len(belief(svc, "guide").claim_ids) == 1
    # Something else under the same name is a change to the item.
    tick = say(svc, "Acme|guide|returns|Never accepted.|2026-03-01", "mail", "support-eu")
    assert tick["claims_held"] == 1
    assert drafts(svc)[0]["detail"] == "Never accepted."
    assert svc.items(parent.id)["items"][0]["current_value"] == "Accepted within 30 days."


# ── discards ─────────────────────────────────────────────────────────────────

def test_a_discarded_value_is_reopened_after_enough_new_statements(svc):
    assert say(svc, "Acme|lesson|emojis work|They got replies.", scope="policy")["claims_held"] == 1
    svc.review(drafts(svc)[0]["id"], "reject", by="anna", note="not our style")
    for n in range(4):                                       # policy: reopen_after_signals: 0
        tick = say(svc, f"Acme|lesson|emojis work|They got replies. #{n}", scope="policy")
        assert tick["claims_held"] == 0
    assert drafts(svc) == []

    say(svc, "Beta|rule|use emojis|In every message.")
    svc.review(drafts(svc)[0]["id"], "reject", by="anna", note="not our style")
    for n in range(2):                                       # the default: three
        assert say(svc, f"Beta|rule|use emojis|In every message. #{n}")["claims_held"] == 0
    tick = say(svc, "Beta|rule|use emojis|In every message. #2")
    assert tick["claims_held"] == 1 and tick["claims_reopened"] == 1
    item = drafts(svc)[0]
    assert item["waiting_for"] == "reopened" and "not our style" in item["reason"]
    assert "3 more times" in item["reason"]
    assert belief(svc, "rule", "Beta") is None               # never published by itself
    # Discarding it again starts the count again.
    svc.review(item["id"], "reject", by="anna")
    assert say(svc, "Beta|rule|use emojis|In every message. #3")["claims_held"] == 0
    assert drafts(svc) == []


def discarded(svc):
    return svc.inbox(types=("discarded",))["items"]


def test_a_discard_can_be_found_and_published_after_all(svc):
    say(svc, "Beta|rule|use emojis|In every message.")
    say(svc, "Beta|rule|be brief|At most five sentences.")
    for d in drafts(svc):
        svc.review(d["id"], "reject", by="anna", note="by mistake" if d["value"] == "be brief" else None)
    assert drafts(svc) == [] and svc.inbox()["total"] == 0   # not among what waits
    found = {i["value"]: i for i in discarded(svc)}
    assert set(found) == {"use emojis", "be brief"}
    item = found["be brief"]
    assert (item["type"], item["discarded"]["note"], item["detail"]) == (
        "discarded", "by mistake", "At most five sentences.")
    assert item["discarded"]["at"] and item["quote"]["source"] == "chat"

    before = svc.scope_versions("sales")["version"]
    svc.review(item["id"], "approve", by="anna")
    assert belief(svc, "rule", "Beta").current_value == "be brief"
    assert [i["value"] for i in discarded(svc)] == ["use emojis"]
    assert svc.scope_versions("sales")["version"] == before + 1


def test_a_discard_can_be_moved_back_to_the_drafts(svc):
    say(svc, "Beta|rule|use emojis|In every message.")
    one = drafts(svc)[0]
    svc.review(one["id"], "reject", by="anna", note="not our style")
    before = svc.scope_versions("sales")["version"]
    svc.review(one["id"], "reopen", by="anna")
    back = drafts(svc)
    assert [(d["id"], d["waiting_for"]) for d in back] == [(one["id"], "person")]
    assert discarded(svc) == [] and belief(svc, "rule", "Beta") is None
    assert svc.scope_versions("sales")["version"] == before   # nothing published changed
    # Nothing but a person moves it from here, and only a discard can be moved back.
    assert say(svc, "Beta|rule|use emojis|In every message. #1")["claims_held"] == 0
    assert len(drafts(svc)) == 1
    with pytest.raises(ValueError):
        svc.review(one["id"], "reopen", by="anna")


def test_a_retired_value_is_listed_as_discarded_and_a_replaced_one_is_not(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    svc.train(scope="sales", by="anna", subject="Acme", subject_type="company",
              property="tier", value="platinum")              # replaces gold: history, not here
    assert discarded(svc) == []
    svc.retire(belief(svc, "tier").id, by="anna", note="wrong account")
    assert [(i["value"], i["discarded"]["note"]) for i in discarded(svc)] == [
        ("platinum", "wrong account")]


def test_a_property_can_set_its_own_reopen_threshold(svc):
    say(svc, "Acme|lesson|short works|Short mails got replies.")
    parent = belief(svc, "lesson")
    svc.retire(parent.id, "short works", by="anna")
    assert belief(svc, "lesson") is None
    assert say(svc, "Acme|lesson|short works|Short mails got replies. #1")["claims_held"] == 0
    tick = say(svc, "Acme|lesson|short works|Short mails got replies. #2")   # lesson: 2
    assert tick["claims_reopened"] == 1
    assert belief(svc, "lesson") is None


# ── existing data and erasure ────────────────────────────────────────────────

def test_a_list_from_before_items_keeps_what_it_holds(svc):
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted|2026-01-01", scope="support-eu")
    parent = belief(svc, "fault")
    right = svc.stores.right
    for item in right.items_of(parent.id):                   # as a database from before
        right.delete_etch(item.id)
    assert svc.items(parent.id)["count"] == 0
    # A confirmation rebuilds the item; another content is still a change.
    assert say(svc, "Acme|fault|wrong ICP", "mail", "support-eu")["claims_held"] == 0
    assert svc.items(parent.id)["items"][0]["current_value"] == "CEO and CCO are targeted"
    for item in right.items_of(parent.id):
        right.delete_etch(item.id)
    tick = say(svc, "Acme|fault|wrong ICP|CFOs are targeted|2026-03-01", scope="support-eu")
    assert tick["claims_held"] == 1
    assert {d.value: d.detail for d in belief(svc, "fault").details}["wrong ICP"] == \
        "CEO and CCO are targeted"


def test_erasure_removes_items_and_their_history(svc):
    svc.remember("Acme|fault|wrong ICP|CEO and CCO are targeted", "chat", "sales",
                 extract_mode="immediate", source_record_id="rec:1")
    svc.sleep()
    say(svc, "Acme|fault|wrong tone|Too official")
    parent = belief(svc, "fault")
    assert svc.items(parent.id)["count"] == 2
    svc.forget(source_record_ids=["rec:1"])
    items = svc.items(parent.id)["items"]
    assert [i["item_name"] for i in items if i["state"] == "approved"] == ["wrong tone"]
    assert svc.stores.right.get_etch(f"{parent.id}::wrong_icp") is None
    assert svc.stores.right.versions(f"{parent.id}::wrong_icp") == []
    svc.forget(entity="Acme", entity_type="company")
    assert svc.stores.right.items_of(parent.id) == []
