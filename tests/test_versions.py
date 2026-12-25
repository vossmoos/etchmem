"""
Versions of what is published, and the usage record.

  * a scope gets its next version each time its published knowledge changes;
    what changes in one action is one version, with who published it;
  * a draft, and a confirmation, change nothing that is published: no version;
  * two versions can be compared, belief by belief and item by item;
  * a scope, a belief or an item is restored by publishing its earlier content
    again, as the next version;
  * a run reports the beliefs it used and how it ended; a brief read with a
    run id is recorded by itself;
  * erasing a subject removes it from the versions and the usage record.
"""
from __future__ import annotations

import pytest

from app.service import MemoryService
from app.embeddings import FakeEmbedding
from tests.test_validation import Res, Scripted, belief, drafts, folder, say  # noqa: F401


@pytest.fixture
def svc(folder):  # noqa: F811
    return MemoryService(embedder=FakeEmbedding(), extractor=Scripted(), resolver=Res())


def head(svc, scope="sales"):
    return svc.scope_versions(scope)


# ── versions ─────────────────────────────────────────────────────────────────

def test_a_scope_gets_a_version_when_its_published_knowledge_changes(svc):
    assert svc.scope_versions()["scopes"] == []
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    h = head(svc)
    assert h["version"] == 1
    assert (h["versions"][0]["by"], h["versions"][0]["action"]) == ("auto", "consolidation")
    assert (h["versions"][0]["added"], h["versions"][0]["beliefs"]) == (1, 1)
    # A confirmation publishes nothing new.
    say(svc, "Acme|tier|gold||2026-01-05", "mail")
    assert head(svc)["version"] == 1
    # A change does; other scopes are untouched.
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    say(svc, "Beta|owner|Zed||2026-02-01", "mail", scope="support-eu")
    h = head(svc)
    assert h["version"] == 2 and h["versions"][0]["changed"] == 1
    assert {s["scope"]: s["version"] for s in svc.scope_versions()["scopes"]} == {
        "sales": 2, "support-eu": 1}


def test_versions_since_a_time_and_the_version_to_compare_with(svc):
    import time
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    say(svc, "Acme|owner|Anna||2026-01-01", "chat")
    time.sleep(0.05); cut = time.time(); time.sleep(0.05)
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted.|2026-02-02", "chat")
    h = svc.scope_versions("sales", since=cut)
    assert ([v["version"] for v in h["versions"]], h["base"], h["version"]) == ([4, 3], 2, 4)
    # Everything since then, in one comparison; restoring the base undoes it.
    assert svc.compare_versions("sales", h["base"])["count"] == 2
    assert svc.restore_scope("sales", h["base"], by="dora")["beliefs"] == 2
    assert belief(svc, "tier").current_value == "gold"
    # Before anything was published the base is 0, and that can be restored to as well.
    assert svc.scope_versions("sales", since=0.0)["base"] == 0
    assert svc.scope_versions("sales", since=time.time() + 60)["versions"] == []


def test_what_changes_in_one_action_is_one_version(svc):
    svc.remember("Acme|tier|gold||2026-01-01", "chat", "sales", extract_mode="immediate")
    svc.remember("Acme|owner|Anna||2026-01-01", "chat", "sales", extract_mode="immediate")
    svc.sleep()
    h = head(svc)
    assert h["version"] == 1 and h["versions"][0]["beliefs"] == 2


def test_a_draft_is_no_version_and_its_approval_is_one_by_that_person(svc):
    say(svc, "Acme|owner|Anna||2026-01-01", "chat")
    say(svc, "Acme|owner|Bob||2026-02-01", "mail")          # owner: a change needs a person
    assert head(svc)["version"] == 1 and len(drafts(svc)) == 1
    svc.review(drafts(svc)[0]["id"], "approve", by="carla", note="Bob took over.")
    v = head(svc)["versions"][0]
    assert (v["version"], v["by"], v["action"], v["note"]) == (2, "carla", "approve",
                                                               "Bob took over.")
    assert belief(svc, "owner").current_value == "Bob"


def test_two_versions_are_compared_belief_by_belief_and_item_by_item(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")                                  # v1
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted.|2026-01-02", "chat")   # v2
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")                              # v3
    say(svc, "Acme|fault|wrong tone|Too official.|2026-02-02", "chat")              # v4
    svc.retire(belief(svc, "fault").id, "wrong ICP", by="carla")                    # v5
    assert head(svc)["version"] == 5

    diff = svc.compare_versions("sales", 2)
    by_key = {(c["property"], c["item"]): c for c in diff["changes"]}
    assert (diff["from"], diff["to"], diff["count"]) == (2, 5, 3)
    tier = by_key[("tier", None)]
    assert (tier["change"], tier["before"]["value"], tier["after"]["value"]) == (
        "changed", "gold", "platinum")
    tone = by_key[("fault", "wrong tone")]
    assert (tone["change"], tone["before"], tone["after"]["text"]) == (
        "added", None, "Too official.")
    icp = by_key[("fault", "wrong ICP")]
    assert (icp["change"], icp["before"]["text"]) == ("retired", "CEO and CCO are targeted.")
    assert icp["etch_id"] == "company_acme::fault::wrong_icp"
    # A narrower window; one that does not exist.
    assert [c["property"] for c in svc.compare_versions("sales", 0, 1)["changes"]] == ["tier"]
    assert svc.compare_versions("sales", 9) is None
    assert svc.compare_versions("nowhere", 0) is None


def test_a_scope_is_restored_by_publishing_its_earlier_content_again(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted.|2026-01-02", "chat")   # v2
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    say(svc, "Acme|fault|wrong tone|Too official.|2026-02-02", "chat")
    svc.retire(belief(svc, "fault").id, "wrong ICP", by="carla")                    # v5

    out = svc.restore_scope("sales", 2, by="dora", note="The February import was wrong.")
    assert (out["restored_to"], out["version"], out["beliefs"], out["failed"]) == (2, 6, 3, [])
    assert belief(svc, "tier").current_value == "gold"
    fault = belief(svc, "fault")
    items = {i["item_name"]: i for i in svc.items(fault.id)["items"]}
    assert items["wrong ICP"]["state"] == "approved"
    assert items["wrong ICP"]["current_value"] == "CEO and CCO are targeted."
    assert items["wrong tone"]["state"] == "deprecated"
    v = head(svc)["versions"][0]
    assert (v["by"], v["action"], v["note"]) == ("dora", "restore",
                                                 "The February import was wrong.")
    # Version 6 says what version 2 said; the versions in between are still there.
    assert svc.compare_versions("sales", 2, 6)["count"] == 0
    assert svc.compare_versions("sales", 5, 6)["count"] == 3
    # What was restored holds against the evidence that had replaced it.
    say(svc, "Acme|tier|platinum||2026-02-03", "mail")
    assert belief(svc, "tier").current_value == "gold"
    assert svc.restore_scope("sales", 99, by="dora") is None


def test_one_belief_and_one_item_are_restored_to_an_earlier_version(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    tier = belief(svc, "tier")
    out = svc.restore_belief(tier.id, 1, by="dora")
    assert (out["version"], out["scope_version"]) == (3, 3)
    assert belief(svc, "tier").current_value == "gold"

    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted.|2026-01-02", "chat")
    say(svc, "Acme|fault|wrong ICP|Only the CFO is targeted.|2026-03-01", "mail")
    item = svc.items(belief(svc, "fault").id)["items"][0]
    assert (item["current_value"], item["version"]) == ("Only the CFO is targeted.", 2)
    svc.restore_belief(item["id"], 1, by="dora")
    item = svc.items(belief(svc, "fault").id)["items"][0]
    assert (item["current_value"], item["version"]) == ("CEO and CCO are targeted.", 3)

    assert svc.restore_belief(tier.id, 42, by="dora") is None
    with pytest.raises(ValueError):
        svc.restore_belief(belief(svc, "fault").id, 1, by="dora")      # a list as a whole


# ── usage ────────────────────────────────────────────────────────────────────

def test_a_run_reports_what_it_used_and_how_it_ended(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    say(svc, "Acme|fault|wrong ICP|CEO and CCO are targeted.|2026-01-02", "chat")
    tier = belief(svc, "tier")
    item = svc.items(belief(svc, "fault").id)["items"][0]

    out = svc.report_usage(run_id="job-1", agent="outreach", beliefs=[tier.id, "no::such"])
    assert (out["recorded"], out["unknown"], out["outcome"]) == (1, ["no::such"], None)
    assert out["scope_versions"] == {"sales": 2}
    # The same run reports again: beliefs add up, the outcome is set.
    svc.report_usage(run_id="job-1", agent="outreach", beliefs=[item["id"], tier.id],
                     outcome="Failure", note="Bounced.")
    svc.report_usage(run_id="job-2", agent="outreach", beliefs=[tier.id], outcome="success")

    runs = svc.usage()
    assert runs["total"] == 2
    job1 = next(r for r in runs["runs"] if r["run_id"] == "job-1")
    assert (job1["agent"], job1["outcome"], job1["note"]) == ("outreach", "failure", "Bounced.")
    assert {b["etch_id"] for b in job1["beliefs"]} == {tier.id, item["id"]}
    assert all(not b["outdated"] for b in job1["beliefs"])

    # The knowledge moves on: the run is shown to have used an older version.
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    used = svc.usage(etch_id=tier.id)
    assert used["summary"] == {"runs": 2, "by_outcome": {"failure": 1, "success": 1}}
    b = next(b for b in used["runs"][0]["beliefs"] if b["etch_id"] == tier.id)
    assert (b["version"], b["current_version"], b["outdated"]) == (1, 2, True)
    # A list answers for its items, and an item for its list; filters narrow.
    assert svc.usage(etch_id=belief(svc, "fault").id)["summary"]["runs"] == 1
    svc.report_usage(run_id="job-3", agent="outreach", beliefs=[belief(svc, "fault").id])
    assert svc.usage(etch_id=item["id"])["summary"]["runs"] == 2
    assert svc.usage(outcome="success")["total"] == 1 and svc.usage()["total"] == 3
    with pytest.raises(ValueError):
        svc.report_usage(run_id=" ", agent="outreach")


def test_a_brief_read_with_a_run_id_is_recorded_as_used(svc):
    svc.train(scope="sales", by="anna", subject="Cold outreach", property="rule",
              value="no competitors", text="Never mention a competitor by name.")
    brief = svc.brief(scope="sales", run_id="job-7", agent="outreach")
    assert brief["version"] == "sales@1" and brief["scope_versions"] == {"sales": 1}
    assert brief["sections"][0]["items"][0]["item_id"].endswith("::rule::no_competitors")
    run = svc.usage(run_id="job-7")["runs"][0]
    assert run["scope_versions"] == {"sales": 1}
    assert [b["item"] for b in run["beliefs"]] == ["no competitors"]
    # Without a run id nothing is recorded; the version follows the scope.
    digest = brief["digest"]
    svc.train(scope="sales", by="anna", subject="Cold outreach", property="rule",
              value="one ask", text="One ask per message.")
    again = svc.brief(scope="sales")
    assert again["version"] == "sales@2" and again["digest"] != digest
    assert svc.usage()["total"] == 1


def test_versions_and_usage_over_rest(svc, monkeypatch):
    from fastapi.testclient import TestClient
    from app import main as app_main
    monkeypatch.setattr(app_main, "_service", svc)
    c = TestClient(app_main.app)
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    say(svc, "Acme|tier|platinum||2026-02-01", "mail")
    assert c.get("/v1/versions").json()["scopes"][0]["version"] == 2
    assert [v["version"] for v in c.get("/v1/versions", params={"scope": "sales"}).json()[
        "versions"]] == [2, 1]
    diff = c.get("/v1/versions/diff", params={"scope": "sales", "from": 1}).json()
    assert (diff["to"], diff["changes"][0]["after"]["value"]) == (2, "platinum")
    assert c.get("/v1/versions/diff", params={"scope": "sales", "from": 7}).status_code == 404

    used = c.post("/v1/usage", json={"run_id": "job-1", "outcome": "success", "beliefs": [
        "company_acme::tier", {"etch_id": "company_acme::tier", "version": 1}]}).json()
    assert used["recorded"] == 2 and used["scope_versions"] == {"sales": 2}
    assert c.get("/v1/usage", params={"etch_id": "company_acme::tier"}).json()[
        "summary"] == {"runs": 1, "by_outcome": {"success": 1}}
    assert c.post("/v1/usage", json={"run_id": ""}).status_code == 422

    out = c.post("/v1/versions/restore", json={"scope": "sales", "version": 1}).json()
    assert (out["version"], out["beliefs"]) == (3, 1)
    assert belief(svc, "tier").current_value == "gold"
    back = c.post("/v1/etch/company_acme::tier/restore", json={"version": 2}).json()
    assert back["scope_version"] == 4 and belief(svc, "tier").current_value == "platinum"
    assert c.post("/v1/etch/company_acme::tier/restore", json={"version": 40}).status_code == 404
    assert c.post("/v1/versions/restore", json={"scope": "sales", "version": 40}).status_code == 404


def test_erasing_a_subject_removes_it_from_versions_and_usage(svc):
    say(svc, "Acme|tier|gold||2026-01-01", "chat")
    say(svc, "Beta|tier|silver||2026-01-01", "chat")
    acme, beta = belief(svc, "tier"), belief(svc, "tier", "Beta")
    svc.report_usage(run_id="job-1", agent="outreach", beliefs=[acme.id, beta.id])
    svc.forget(entity="Acme", entity_type="company")
    right = svc.stores.right
    mentioned = {c["etch_id"] for v in right.scope_versions("sales") for c in v["changes"]}
    assert mentioned == {beta.id}
    assert [b["etch_id"] for b in svc.usage()["runs"][0]["beliefs"]] == [beta.id]
