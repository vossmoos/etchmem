"""
Value consolidation — fold restatements of one value together, mark the ones
that contradict.

A property declared `match: meaning` in ext/*.yaml compares a new value by
meaning with the values its subject already holds (see worker._known_value), so
a restatement becomes evidence instead of one more value. This job does the
same for values that were stored before that, or that the first check missed.
One (subject, property) at a time:

  1. index    every value of the set gets a row with the embedding of its
              wording. A new row is "not checked".
  2. pair     each not-checked value is searched ONCE for its nearest values in
              the same set, above a similarity floor. Pairs a model already
              judged are skipped. A checked value is not searched again; it is
              still found as the neighbour of a new one.
  3. cluster  pairs form small star clusters; each goes to a model once.
  4. merge    values the model says state one thing become the best-evidenced
              one: their claims are rewritten to it (evidence adds up), the
              belief is refolded, and a merge record keeps each old wording so
              it resolves to the kept value from then on.
  5. link     values that contradict are linked `conflict`, or `conditional`
              with the condition that reconciles them. Both stay.

A search never leaves one (subject, property), so it never crosses scopes. A
run is bounded by `consolidate_max_clusters` model calls and continues where
the last one stopped. A dry run judges and reports, and changes nothing except
the derived index.
"""
from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from app.agents import ClusterJudgement, ValueJudge
from app.config import settings
from app.hashing import claim_hash
from app.stores import C_NEW, Stores, pair_sig, value_id
from app.text import value_wording

if TYPE_CHECKING:
    from app.worker import Pipeline

log = logging.getLogger("etchmem.consolidate")

LINK_DISTINCT = "distinct"
LINK_CONFLICT = "conflict"
LINK_CONDITIONAL = "conditional"
TENSIONS = (LINK_CONFLICT, LINK_CONDITIONAL)


# ── report ──────────────────────────────────────────────────────────────────

def _brief(row: dict) -> dict[str, Any]:
    return {"id": row["id"], "value": row["value"], "text": row["text"]}


@dataclass
class SetReport:
    scope: str | None
    entity_id: str
    entity_name: str
    property: str
    values_before: int = 0
    values_after: int = 0
    passes: int = 0
    clusters: int = 0
    model_calls: int = 0
    merges: list[dict] = field(default_factory=list)       # {into, members, reason}
    tensions: list[dict] = field(default_factory=list)     # {a, b, kind, condition, reason}
    errors: int = 0

    @property
    def merged_away(self) -> int:
        return sum(len(m["members"]) for m in self.merges)

    def count(self, kind: str) -> int:
        return sum(1 for x in self.tensions if x["kind"] == kind)


@dataclass
class ConsolidationReport:
    run_id: str
    dry_run: bool
    started_at: float
    finished_at: float = 0.0
    indexed: int = 0
    sets: list[SetReport] = field(default_factory=list)
    budget_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "dry_run": self.dry_run,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "budget_exhausted": self.budget_exhausted,
            "totals": {
                "sets": len(self.sets),
                "values_indexed": self.indexed,
                "values_before": sum(t.values_before for t in self.sets),
                "values_after": sum(t.values_after for t in self.sets),
                "clusters": sum(t.clusters for t in self.sets),
                "model_calls": sum(t.model_calls for t in self.sets),
                "merges": sum(len(t.merges) for t in self.sets),
                "values_merged_away": sum(t.merged_away for t in self.sets),
                "conflicts": sum(t.count(LINK_CONFLICT) for t in self.sets),
                "conditionals": sum(t.count(LINK_CONDITIONAL) for t in self.sets),
            },
            "sets": [{
                "scope": t.scope, "entity_id": t.entity_id, "entity_name": t.entity_name,
                "property": t.property, "values_before": t.values_before,
                "values_after": t.values_after, "passes": t.passes, "clusters": t.clusters,
                "model_calls": t.model_calls, "errors": t.errors,
                "merges": t.merges, "tensions": t.tensions,
            } for t in self.sets],
            "text": self.text(),
        }

    def text(self) -> str:
        """The report as a person reads it before anything is applied."""
        head = "DRY RUN — nothing merged" if self.dry_run else "applied"
        lines = [f"Value consolidation ({head}), run {self.run_id}"]
        if self.budget_exhausted:
            lines.append("Stopped at the model-call budget (consolidate_max_clusters); "
                         "run again to continue.")
        if not self.sets:
            lines.append("Nothing to compare: no unchecked values.")
        for t in self.sets:
            lines.append("")
            lines.append(
                f"scope {t.scope!r} · {t.entity_name!r} · {t.property}: {t.values_before} "
                f"values → {t.values_after} ({t.merged_away} merged away in "
                f"{len(t.merges)} groups) · {t.model_calls} model calls · "
                f"{t.count(LINK_CONFLICT)} conflicts · {t.count(LINK_CONDITIONAL)} conditional")
            for m in t.merges:
                lines.append(f"  KEEP  {m['into']['text']}")
                for x in m["members"]:
                    lines.append(f"     ← {x['text']}")
                if m.get("reason"):
                    lines.append(f"     why: {m['reason']}")
            for x in t.tensions:
                lines.append("  CONFLICT" if x["kind"] == LINK_CONFLICT else "  CONDITIONAL")
                lines.append(f"     {x['a']['text']}")
                lines.append(f"     {x['b']['text']}")
                if x.get("condition"):
                    lines.append(f"     condition: {x['condition']}")
                if x.get("reason"):
                    lines.append(f"     why: {x['reason']}")
        return "\n".join(lines)


# ── the job ─────────────────────────────────────────────────────────────────

def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


class Consolidator:
    def __init__(self, pipeline: "Pipeline", judge: ValueJudge | None = None) -> None:
        self._p = pipeline
        self._s: Stores = pipeline.stores
        self._judge = judge

    def judge(self) -> ValueJudge:
        judge = self._judge or self._p.value_judge()
        if judge is None:
            raise RuntimeError("no value judge: set a model (ETCHMEM_VALUE_MODEL or "
                               "ETCHMEM_CLAIM_MODEL) and its key")
        return judge

    def run(self, *, scope: str | list[str] | None = None, property: str | None = None,
            dry_run: bool = False, max_clusters: int | None = None) -> ConsolidationReport:
        report = ConsolidationReport(run_id=uuid.uuid4().hex[:12], dry_run=dry_run,
                                     started_at=time.time())
        props = self._p.registry.meaning_properties()
        if property is not None:
            props = [p for p in props if p == property]
        budget = [max(0, settings.consolidate_max_clusters if max_clusters is None
                      else int(max_clusters))]
        report.indexed = self.index(props, scope)
        for entity_id, prop, sc, n in self._s.right.value_sets(props, scope, due_only=True):
            if budget[0] <= 0:
                report.budget_exhausted = True
                break
            ent = self._s.right.get_entity(entity_id)
            sr = SetReport(scope=sc, entity_id=entity_id, property=prop,
                           entity_name=ent.name if ent else entity_id, values_before=n)
            report.sets.append(sr)
            try:
                self._run_set(entity_id, prop, sc, dry_run, sr, report.run_id, budget)
            except Exception:
                log.exception("consolidation failed for %s · %s", entity_id, prop)
                sr.errors += 1
        report.sets = [t for t in report.sets if t.clusters or t.errors]
        report.finished_at = time.time()
        return report

    # ── 1. index ─────────────────────────────────────────────────────────────

    def index(self, props: list[str], scope=None) -> int:
        """Give every value held in claims a row in the index. Values stored
        before a property declared `match: meaning` enter here."""
        left, right, n = self._s.left, self._s.right, 0
        for entity_id, prop, distinct in left.pairs_for_properties(props, scope):
            if right.count_values_of(entity_id, prop) >= distinct:
                continue
            best: dict[str, Any] = {}
            for c in left.claims_for_pair(entity_id, prop):
                if c.polarity != "asserted" or c.value_entity_id:
                    continue
                if right.get_value(value_id(entity_id, prop, c.value_norm)) is not None:
                    continue
                cur = best.get(c.value_norm)
                if cur is None or (c.detail and (not cur.detail
                                                 or c.event_time >= cur.event_time)):
                    best[c.value_norm] = c
            page = max(1, settings.consolidate_page_size)
            todo = list(best.values())
            for i in range(0, len(todo), page):
                chunk = todo[i:i + page]
                texts = [value_wording(c.value, c.detail) for c in chunk]
                for c, text, vec in zip(chunk, texts, self._p.embedder.embed(texts)):
                    right.add_value(entity_id=entity_id, prop=prop, scope=c.scope,
                                    value=c.value, value_norm=c.value_norm, text=text,
                                    vec=vec)
                n += len(chunk)
        return n

    # ── one (subject, property) ──────────────────────────────────────────────

    def _run_set(self, entity_id, prop, scope, dry_run, sr: SetReport, run_id, budget):
        right = self._s.right
        rep: dict[str, str] = {}                  # merged-away id → kept id (this run)
        judged: dict[tuple[str, str], str] = {}   # this run: pair → sig
        done: set[str] = set()                    # this run: values fully compared

        def root(x: str) -> str:
            while x in rep:
                x = rep[x]
            return x

        for _ in range(max(1, settings.consolidate_max_passes)):
            edges, info, searched = self._edges(entity_id, prop, root, judged, done, rep)
            clusters = self._clusters(edges)[:max(0, budget[0])] if edges else []
            verdicts: list[ClusterJudgement | None] = []
            plans: list[dict] = []
            tensions: list[dict] = []
            distinct: list[tuple[str, str]] = []
            if clusters:
                sr.passes += 1
                budget[0] -= len(clusters)
                sr.clusters += len(clusters)
                verdicts = self._judge_all(prop, clusters, info, sr)
                plans, tensions, distinct = self._plan(entity_id, prop, clusters, verdicts,
                                                       info, edges)
            for a, b in distinct + [(x["a_id"], x["b_id"]) for x in tensions]:
                judged[_pair(a, b)] = pair_sig(info[a]["text"], info[b]["text"])
            for plan in plans:
                sr.merges.append({"into": _brief(info[plan["into"]]),
                                  "members": [_brief(info[m]) for m in plan["members"]],
                                  "reason": plan["reason"]})
                for m in plan["members"]:
                    rep[m] = plan["into"]
            for x in tensions:
                sr.tensions.append({"a": _brief(info[x["a_id"]]), "b": _brief(info[x["b_id"]]),
                                    "kind": x["kind"], "condition": x["condition"],
                                    "reason": x["reason"]})
            # A value is fully compared once none of its pairs is left unjudged.
            open_ids = {x for p in edges if _pair(root(p[0]), root(p[1])) not in judged
                        and root(p[0]) != root(p[1]) for x in p}
            finished = [x for x in searched if root(x) == x and x not in open_ids]
            done.update(finished)
            if not dry_run:
                with self._p.write_lock:
                    for x in tensions:
                        right.upsert_value_link(
                            x["a_id"], x["b_id"], x["kind"], entity_id=entity_id, prop=prop,
                            scope=scope, condition=x["condition"], reason=x["reason"],
                            sig=judged[_pair(x["a_id"], x["b_id"])], run_id=run_id)
                    for a, b in distinct:
                        right.upsert_value_link(a, b, LINK_DISTINCT, entity_id=entity_id,
                                                prop=prop, scope=scope,
                                                sig=judged[_pair(a, b)], run_id=run_id)
                    for plan in plans:
                        merge_values(self._s, entity_id, prop, info[plan["into"]],
                                     [info[m] for m in plan["members"]],
                                     reason=plan["reason"], run_id=run_id)
                    right.mark_values_checked(finished)
                    if plans:
                        from app.worker import TickSummary
                        self._p.fold_pass(TickSummary())
            if not clusters or all(v is None for v in verdicts) or budget[0] <= 0:
                break
        sr.values_after = sr.values_before - len(rep)

    # ── 2. candidate pairs ───────────────────────────────────────────────────

    def _edges(self, entity_id, prop, root, judged, done, rep):
        """Pairs worth showing a model, found by searching each value that has
        not been fully compared yet. Paged; never leaves the (subject, property)."""
        right = self._s.right
        page = max(1, settings.consolidate_page_size)
        k = max(1, settings.consolidate_neighbors)
        edges: dict[tuple[str, str], float] = {}
        info: dict[str, dict] = {}
        searched: list[str] = []
        after = ""
        while True:
            rows = right.values_page(entity_id, prop, after=after, limit=page, due_only=True)
            if not rows:
                break
            after = rows[-1][0]["id"]
            todo = [(row, vec) for row, vec in rows
                    if vec is not None and row["id"] not in done and row["id"] not in rep]
            links = {_pair(x["a_id"], x["b_id"]): x
                     for x in right.value_links_for([row["id"] for row, _ in todo])}
            for row, vec in todo:
                info.setdefault(row["id"], row)
                searched.append(row["id"])
                for other, sim in right.search_values(vec, entity_id=entity_id, prop=prop,
                                                      top_k=k + 1):
                    if other["id"] == row["id"] or sim < settings.value_sim:
                        continue
                    a, b = root(row["id"]), root(other["id"])
                    if a == b:
                        continue
                    info.setdefault(other["id"], other)
                    for x in (a, b):
                        if x not in info:
                            found = right.get_value(x)
                            if found is not None:
                                info[x] = found
                    if a not in info or b not in info:
                        continue
                    p = _pair(a, b)
                    sig = pair_sig(info[a]["text"], info[b]["text"])
                    if judged.get(p) == sig:
                        continue
                    link = links.get(p)
                    if link is not None and (not link["sig"] or link["sig"] == sig):
                        continue
                    edges[p] = max(edges.get(p, 0.0), sim)
        return edges, info, searched

    # ── 3. clusters ──────────────────────────────────────────────────────────

    @staticmethod
    def _clusters(edges: dict[tuple[str, str], float]) -> list[list[str]]:
        """Star clusters: the best-connected unassigned value and its closest
        unassigned neighbours. Every member is close to the centre, so a cluster
        never grows by chaining (A~B~C~D) into unrelated values."""
        cap = max(2, settings.consolidate_cluster_max)
        adj: dict[str, dict[str, float]] = {}
        for (a, b), sim in edges.items():
            adj.setdefault(a, {})[b] = sim
            adj.setdefault(b, {})[a] = sim
        order = sorted(adj, key=lambda n: (-len(adj[n]), -sum(adj[n].values()), n))
        assigned: set[str] = set()
        out: list[list[str]] = []
        for n in order:
            if n in assigned:
                continue
            near = sorted((m for m in adj[n] if m not in assigned),
                          key=lambda m: (-adj[n][m], m))[:cap - 1]
            if not near:
                continue
            cluster = [n] + near
            assigned.update(cluster)
            out.append(cluster)
        return out

    # ── 4. judge ─────────────────────────────────────────────────────────────

    def _judge_all(self, prop, clusters, info, sr: SetReport) -> list[ClusterJudgement | None]:
        from app.worker import _with_retry

        judge = self.judge()
        texts = [[info[m]["text"] for m in c] for c in clusters]

        def one(i: int) -> ClusterJudgement | None:
            try:
                return _with_retry(lambda: judge.judge_cluster(prop, texts[i]))
            except Exception:
                log.exception("cluster judgement failed; the cluster is left as it is")
                return None

        workers = max(1, settings.consolidate_concurrency)
        if workers == 1 or len(clusters) == 1:
            out = [one(i) for i in range(len(clusters))]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                out = list(pool.map(one, range(len(clusters))))
        sr.model_calls += len(clusters)
        sr.errors += sum(1 for v in out if v is None)
        return out

    def _plan(self, entity_id, prop, clusters, verdicts, info, edges):
        """Turn verdicts into merges (the best-evidenced value is kept), tensions
        and pairs judged distinct."""
        weight: dict[str, int] = {}
        for c in self._s.left.claims_for_pair(entity_id, prop):
            if c.polarity == "asserted":
                vid = value_id(entity_id, prop, c.value_norm)
                weight[vid] = weight.get(vid, 0) + len(c.evidence_signal_ids)
        plans, tensions, distinct = [], [], []
        for cluster, verdict in zip(clusters, verdicts):
            if verdict is None:
                continue
            group_of: dict[str, int] = {}
            for gi, members in enumerate(verdict.groups):
                ids = [cluster[m] for m in members]
                for x in ids:
                    group_of[x] = gi
                into = max(ids, key=lambda x: (weight.get(x, 0),
                                               -(info[x]["created_at"] or 0.0), x))
                reason = verdict.reasons[gi] if gi < len(verdict.reasons) else ""
                plans.append({"into": into, "members": [x for x in ids if x != into],
                              "reason": reason})
            tense: set[tuple[str, str]] = set()
            for a, b, kind, condition, reason in verdict.tensions:
                ia, ib = cluster[a], cluster[b]
                if group_of.get(ia) is not None and group_of.get(ia) == group_of.get(ib):
                    continue          # grouped as one and contradicting: trust neither
                p = _pair(ia, ib)
                if p in tense:
                    continue
                tense.add(p)
                tensions.append({"a_id": p[0], "b_id": p[1], "kind": kind,
                                 "condition": condition if kind == LINK_CONDITIONAL else "",
                                 "reason": reason})
            for i, a in enumerate(cluster):
                for b in cluster[i + 1:]:
                    p = _pair(a, b)
                    if p not in edges or p in tense:
                        continue
                    ga, gb = group_of.get(a), group_of.get(b)
                    if ga is None or ga != gb:
                        distinct.append(p)
        # A tension or a difference with a value that is merged away is about
        # the value that is kept.
        canon = {m: p["into"] for p in plans for m in p["members"]}
        unique: dict[tuple[str, str], dict] = {}
        for x in tensions:
            a, b = canon.get(x["a_id"], x["a_id"]), canon.get(x["b_id"], x["b_id"])
            if a == b:
                continue
            x["a_id"], x["b_id"] = p = _pair(a, b)
            # One verdict per pair; a conflict outranks a condition.
            if p not in unique or (x["kind"] == LINK_CONFLICT
                                   and unique[p]["kind"] != LINK_CONFLICT):
                unique[p] = x
        kept = {_pair(canon.get(a, a), canon.get(b, b)) for a, b in distinct}
        kept = [p for p in sorted(kept) if p[0] != p[1] and p not in unique]
        return plans, list(unique.values()), kept


# ── merging ─────────────────────────────────────────────────────────────────

def merge_values(stores: Stores, entity_id: str, prop: str, into: dict, members: list[dict],
                 *, reason: str = "", run_id: str = "") -> int:
    """Fold values of one (subject, property) into the value `into`.

    The members' claims become claims of the kept value, so their evidence
    counts for it (identical claims unite). Each member leaves a merge record:
    its wording resolves to the kept value from then on, and the record names
    the signals it came from, so erasing them erases the wording too. Links of
    a member pass to the kept value. Returns the claims rewritten."""
    left, right = stores.left, stores.right
    members = [m for m in members if m["id"] != into["id"]
               and m["entity_id"] == entity_id == into["entity_id"]
               and m["property"] == prop == into["property"]]
    if not members:
        return 0
    by_norm = {m["value_norm"]: m for m in members}
    signals: dict[str, set[str]] = {m["id"]: set() for m in members}
    moved, now = 0, time.time()
    for c in left.claims_for_pair(entity_id, prop):
        m = by_norm.get(c.value_norm)
        if m is None or c.value_entity_id:
            continue
        signals[m["id"]].update(c.evidence_signal_ids)
        left.upsert_claim(replace(
            c, id=claim_hash(entity_id, prop, into["value_norm"], c.polarity),
            value=into["value"], value_norm=into["value_norm"], detail=None,
            status=C_NEW, updated_at=now))
        left.delete_claims([c.id])
        moved += 1
    gone = {m["id"] for m in members}
    for link in right.value_links_for(sorted(gone)):
        other = link["b_id"] if link["a_id"] in gone else link["a_id"]
        if other in gone or other == into["id"]:
            continue
        have = {_pair(x["a_id"], x["b_id"]): x for x in right.value_links_for([into["id"]])}
        cur = have.get(_pair(into["id"], other))
        if cur is None or (link["kind"] == LINK_CONFLICT and cur["kind"] != LINK_CONFLICT):
            right.upsert_value_link(into["id"], other, link["kind"], entity_id=entity_id,
                                    prop=prop, scope=link["scope"],
                                    condition=link["condition"], reason=link["reason"],
                                    run_id=run_id)
    for m in members:
        right.add_value_merge(from_id=m["id"], into_id=into["id"], entity_id=entity_id,
                              prop=prop, scope=into["scope"], from_value=m["value"],
                              from_norm=m["value_norm"], from_text=m["text"],
                              signals=sorted(signals[m["id"]]), reason=reason, run_id=run_id)
    right.delete_values(sorted(gone))
    return moved
