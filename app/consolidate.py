"""
Subject consolidation — reconcile subjects with each other, not only values.

The fold reconciles the values of one property on one subject. Nothing there
asks whether two SUBJECTS are one: "returns within 30 days" and "a one-month
return window" stay two subjects, each with half the evidence, and "X" next to
"not X" stays two subjects that nothing relates. This job does, for entity types
declared `consolidate: true` in ext/*.yaml, one (scope, type) at a time:

  1. index    each subject's meaning (name + its identity property's current
              value) is embedded and stored next to it. Paged.
  2. pair     each subject's nearest subjects by meaning, above a similarity
              floor, in the SAME scope and type. Pairs a model already judged
              (with the same meanings) are skipped. Paged.
  3. cluster  pairs form star clusters around well-connected subjects, at most
              `consolidate_cluster_max` subjects each.
  4. judge    one model call per cluster: which members are one subject, and
              which contradict ("conflict") or hold under a condition
              ("conditional").
  5. merge    each confirmed group goes into one canonical subject (the one with
              the most evidence): aliases are unioned, claims and relations are
              re-pointed, the identity claims of the merged subjects become
              corroboration of the canonical value, and beliefs are refolded so
              evidence adds up. A merge record keeps who went where, when, why
              and what it said; old belief versions stay under their old ids.
  6. link     conflicts and conditions become subject links, shown on the
              subjects' beliefs. Nothing picks a winner.

Then the next pass runs on the merged subjects, so groups split across clusters
meet again. A second run over unchanged data makes no merges and no model calls.

Never crosses scopes, never touches types that did not opt in. The dry run
judges and reports but changes nothing except the derived meaning index.
"""
from __future__ import annotations

import hashlib
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from app.agents import ClusterJudgement, SubjectJudge, SubjectView
from app.config import settings
from app.entities import meaning_text
from app.hashing import claim_hash
from app.stores import C_NEW, ERASED, Entity, Stores
from app.text import normalize_entity_name, normalize_value

if TYPE_CHECKING:
    from app.worker import Pipeline

log = logging.getLogger("etchmem.consolidate")

LINK_DISTINCT = "distinct"
LINK_CONFLICT = "conflict"
LINK_CONDITIONAL = "conditional"


# ── report ──────────────────────────────────────────────────────────────────

def _brief(e: Entity, meaning: str | None) -> dict[str, Any]:
    return {"id": e.id, "name": e.name, "meaning": meaning or ""}


@dataclass
class TypeReport:
    scope: str | None
    entity_type: str
    subjects_before: int = 0
    subjects_after: int = 0
    indexed: int = 0
    passes: int = 0
    clusters: int = 0
    model_calls: int = 0
    merges: list[dict] = field(default_factory=list)       # {into, members, reason}
    tensions: list[dict] = field(default_factory=list)     # {a, b, kind, condition, reason}
    errors: int = 0

    @property
    def merged_away(self) -> int:
        return sum(len(m["members"]) for m in self.merges)


@dataclass
class ConsolidationReport:
    run_id: str
    dry_run: bool
    started_at: float
    finished_at: float = 0.0
    types: list[TypeReport] = field(default_factory=list)
    budget_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "dry_run": self.dry_run,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "budget_exhausted": self.budget_exhausted,
            "totals": {
                "subjects_before": sum(t.subjects_before for t in self.types),
                "subjects_after": sum(t.subjects_after for t in self.types),
                "clusters": sum(t.clusters for t in self.types),
                "model_calls": sum(t.model_calls for t in self.types),
                "merges": sum(len(t.merges) for t in self.types),
                "subjects_merged_away": sum(t.merged_away for t in self.types),
                "conflicts": sum(1 for t in self.types for x in t.tensions
                                 if x["kind"] == LINK_CONFLICT),
                "conditionals": sum(1 for t in self.types for x in t.tensions
                                    if x["kind"] == LINK_CONDITIONAL),
            },
            "types": [{
                "scope": t.scope, "entity_type": t.entity_type,
                "subjects_before": t.subjects_before, "subjects_after": t.subjects_after,
                "indexed": t.indexed, "passes": t.passes, "clusters": t.clusters,
                "model_calls": t.model_calls, "errors": t.errors,
                "merges": t.merges, "tensions": t.tensions,
            } for t in self.types],
            "text": self.text(),
        }

    def text(self) -> str:
        """The report as a person reads it before anything is applied."""
        head = "DRY RUN — nothing merged" if self.dry_run else "applied"
        lines = [f"Subject consolidation ({head}), run {self.run_id}"]
        if self.budget_exhausted:
            lines.append("Stopped at the model-call budget (consolidate_max_clusters); "
                         "run again to continue.")
        for t in self.types:
            lines.append("")
            lines.append(
                f"scope {t.scope!r} · type {t.entity_type}: {t.subjects_before} subjects → "
                f"{t.subjects_after} ({t.merged_away} merged away in {len(t.merges)} groups) · "
                f"{t.clusters} clusters · {t.model_calls} model calls · "
                f"{sum(1 for x in t.tensions if x['kind'] == LINK_CONFLICT)} conflicts · "
                f"{sum(1 for x in t.tensions if x['kind'] == LINK_CONDITIONAL)} conditional")
            for m in t.merges:
                into = m["into"]
                lines.append(f"  MERGE into {into['name']!r} — {into['meaning']}")
                for x in m["members"]:
                    lines.append(f"     ← {x['name']!r} — {x['meaning']}")
                if m.get("reason"):
                    lines.append(f"     why: {m['reason']}")
            for x in t.tensions:
                mark = "CONFLICT" if x["kind"] == LINK_CONFLICT else "CONDITIONAL"
                lines.append(f"  {mark} {x['a']['name']!r} ⟷ {x['b']['name']!r}")
                lines.append(f"     {x['a']['meaning']}")
                lines.append(f"     {x['b']['meaning']}")
                if x.get("condition"):
                    lines.append(f"     condition: {x['condition']}")
                if x.get("reason"):
                    lines.append(f"     why: {x['reason']}")
        return "\n".join(lines)


# ── the job ─────────────────────────────────────────────────────────────────

def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _sig(a_text: str, b_text: str) -> str:
    x, y = sorted((a_text, b_text))
    return hashlib.sha1(f"{x}\x1f{y}".encode("utf-8")).hexdigest()[:16]


class Consolidator:
    def __init__(self, pipeline: "Pipeline", judge: SubjectJudge | None = None) -> None:
        self._p = pipeline
        self._judge = judge

    @property
    def _s(self) -> Stores:
        return self._p.stores

    def judge(self) -> SubjectJudge:
        judge = self._judge or self._p.subject_judge()
        if judge is None:
            raise RuntimeError("no subject judge: set a model (ETCHMEM_SUBJECT_MODEL or "
                               "ETCHMEM_CLAIM_MODEL) and its key")
        return judge

    # ── entry point ──────────────────────────────────────────────────────────

    def run(self, *, scope: str | list[str] | None = None, entity_type: str | None = None,
            dry_run: bool = False, max_clusters: int | None = None) -> ConsolidationReport:
        reg = self._p.registry
        report = ConsolidationReport(run_id=uuid.uuid4().hex[:12], dry_run=dry_run,
                                     started_at=time.time())
        types = reg.consolidated_types()
        if entity_type is not None:
            types = [t for t in types if t == entity_type]
        budget = [max(0, settings.consolidate_max_clusters if max_clusters is None
                      else int(max_clusters))]
        for sc, t in self._s.right.scope_types(types, scope):
            tr = TypeReport(scope=sc, entity_type=t)
            report.types.append(tr)
            try:
                self._run_type(sc, t, dry_run, tr, report.run_id, budget)
            except Exception:
                log.exception("consolidation failed for scope %r type %s", sc, t)
                tr.errors += 1
            if budget[0] <= 0:
                report.budget_exhausted = True
        report.finished_at = time.time()
        return report

    # ── one (scope, type) ────────────────────────────────────────────────────

    def _run_type(self, scope, etype, dry_run, tr: TypeReport, run_id: str, budget) -> None:
        right = self._s.right
        tr.subjects_before = right.count_subjects(scope, etype)
        tr.indexed = self._index(scope, etype)
        rep: dict[str, str] = {}           # dry run: merged-away id → canonical id
        judged: dict[tuple[str, str], str] = {}  # this run: pair → sig
        thr = self._p.registry.consolidate_sim(etype, settings.consolidate_sim)

        def root(x: str) -> str:
            while x in rep:
                x = rep[x]
            return x

        for _ in range(max(1, settings.consolidate_max_passes)):
            if budget[0] <= 0:
                break
            edges, info = self._edges(scope, etype, thr, root, judged)
            if not edges:
                break
            tr.passes += 1
            clusters = self._clusters(edges)[:budget[0]]
            if not clusters:
                break
            budget[0] -= len(clusters)
            tr.clusters += len(clusters)
            verdicts = self._judge_all(etype, clusters, info, tr)
            plans, tensions, distinct = self._plan(clusters, verdicts, info, edges, etype)
            for a, b in distinct + [(x["a_id"], x["b_id"]) for x in tensions]:
                judged[_pair(a, b)] = _sig(info[a]["text"], info[b]["text"])
            for plan in plans:
                tr.merges.append({
                    "into": _brief(info[plan["into"]]["entity"], info[plan["into"]]["meaning"]),
                    "members": [_brief(info[m]["entity"], info[m]["meaning"])
                                for m in plan["members"]],
                    "reason": plan["reason"]})
            for x in tensions:
                tr.tensions.append({
                    "a": _brief(info[x["a_id"]]["entity"], info[x["a_id"]]["meaning"]),
                    "b": _brief(info[x["b_id"]]["entity"], info[x["b_id"]]["meaning"]),
                    "kind": x["kind"], "condition": x["condition"], "reason": x["reason"]})
            if dry_run:
                for plan in plans:
                    for m in plan["members"]:
                        rep[m] = plan["into"]
                continue
            with self._p.write_lock:
                for x in tensions:
                    right.upsert_link(x["a_id"], x["b_id"], x["kind"], scope=scope,
                                      entity_type=etype, condition=x["condition"],
                                      reason=x["reason"], sig=judged[_pair(x["a_id"], x["b_id"])],
                                      run_id=run_id)
                for a, b in distinct:
                    right.upsert_link(a, b, LINK_DISTINCT, scope=scope, entity_type=etype,
                                      sig=judged[_pair(a, b)], run_id=run_id)
                for plan in plans:
                    merge_subjects(self._s, self._p.registry, plan["into"], plan["members"],
                                   reason=plan["reason"], run_id=run_id)
                if plans:
                    from app.worker import TickSummary
                    self._p.fold_pass(TickSummary())
            if plans:
                self._index(scope, etype)
        if dry_run:
            tr.subjects_after = tr.subjects_before - len(rep)
        else:
            tr.subjects_after = right.count_subjects(scope, etype)

    # ── 1. meaning index ─────────────────────────────────────────────────────

    def _identity_value(self, entity_id: str, etype: str) -> str:
        prop = self._p.registry.identity_property(etype)
        if not prop:
            return ""
        etch = self._s.right.get_etch(f"{entity_id}::{prop}")
        if etch is None or etch.current_value == ERASED:
            return ""
        return (etch.current_value or "").strip()

    def _index(self, scope, etype) -> int:
        """Bring every subject's meaning vector up to date, one page at a time.
        Returns how many were (re)embedded."""
        right, n, after = self._s.right, 0, ""
        page = max(1, settings.consolidate_page_size)
        while True:
            rows = right.entities_page(scope, etype, after=after, limit=page)
            if not rows:
                return n
            after = rows[-1][0].id
            stale = []
            for e, meaning, vec in rows:
                value = self._identity_value(e.id, etype)
                if vec is None or (meaning or "") != value:
                    stale.append((e, value))
            if stale:
                vecs = self._p.embedder.embed([meaning_text(e.name, v) for e, v in stale])
                for (e, value), vec in zip(stale, vecs):
                    right.set_meaning(e.id, value, vec)
                n += len(stale)

    # ── 2. candidate pairs ───────────────────────────────────────────────────

    def _edges(self, scope, etype, thr, root, judged):
        """Pairs of (current) subjects worth showing a model, with their
        similarity, and what is known about each. Paged; never leaves the scope.

        A pair is skipped when a model already judged it with the same two
        meanings: in this run (`judged`) or an earlier one (a subject link)."""
        right = self._s.right
        page = max(1, settings.consolidate_page_size)
        k = max(1, settings.consolidate_neighbors)
        edges: dict[tuple[str, str], float] = {}
        info: dict[str, dict] = {}
        after = ""

        def know(e: Entity, meaning: str | None) -> None:
            if e.id not in info:
                info[e.id] = {"entity": e, "meaning": meaning or "",
                              "text": meaning_text(e.name, meaning)}

        def known(x: str) -> bool:
            if x not in info:
                ent = right.get_entity(x)
                if ent is None:
                    return False
                know(ent, right.meaning_of(x)[0])
            return True

        while True:
            rows = right.entities_page(scope, etype, after=after, limit=page)
            if not rows:
                break
            after = rows[-1][0].id
            roots = list(dict.fromkeys(root(e.id) for e, _m, _v in rows))
            links = {_pair(x["a_id"], x["b_id"]): x for x in right.links_for(roots)}
            for e, meaning, vec in rows:
                if vec is None:
                    continue
                know(e, meaning)
                for other, om, sim in right.search_meaning(vec, scope=scope,
                                                           entity_type=etype, top_k=k + 1):
                    if other.id == e.id or sim < thr or other.scope != scope \
                            or other.type != etype:
                        continue
                    know(other, om)
                    a, b = root(e.id), root(other.id)
                    if a == b or not known(a) or not known(b):
                        continue
                    p = _pair(a, b)
                    sig = _sig(info[a]["text"], info[b]["text"])
                    if judged.get(p) == sig:
                        continue
                    link = links.get(p)
                    if link is not None and (not link["sig"] or link["sig"] == sig):
                        continue
                    edges[p] = max(edges.get(p, 0.0), sim)
        return edges, info

    # ── 3. clusters ──────────────────────────────────────────────────────────

    @staticmethod
    def _clusters(edges: dict[tuple[str, str], float]) -> list[list[str]]:
        """Star clusters: the best-connected unassigned subject and its closest
        unassigned neighbours. Every member is close to the centre, so a cluster
        never grows by chaining (A~B~C~D) into unrelated subjects."""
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

    def _view(self, entity_id: str, info: dict) -> SubjectView:
        e = info[entity_id]["entity"]
        prop = self._p.registry.identity_property(e.type)
        facts = tuple(f"{x.property}: {x.current_value[:80]}"
                      for x in self._s.right.etches_for_entity(e.id)
                      if x.property != prop and x.current_value != ERASED)[:4]
        return SubjectView(e.name, info[entity_id]["meaning"], facts)

    def _judge_all(self, etype, clusters, info, tr: TypeReport) -> list[ClusterJudgement | None]:
        from app.worker import _with_retry

        judge = self.judge()
        views = [[self._view(m, info) for m in c] for c in clusters]

        def one(i: int) -> ClusterJudgement | None:
            try:
                return _with_retry(lambda: judge.judge_cluster(etype, views[i]))
            except Exception:
                log.exception("cluster judgement failed; the cluster is left as it is")
                return None

        workers = max(1, settings.consolidate_concurrency)
        if workers == 1 or len(clusters) == 1:
            out = [one(i) for i in range(len(clusters))]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                out = list(pool.map(one, range(len(clusters))))
        tr.model_calls += len(clusters)
        tr.errors += sum(1 for v in out if v is None)
        return out

    # ── 5. plan ──────────────────────────────────────────────────────────────

    def _weight(self, entity_id: str, etype: str) -> tuple[int, int]:
        """(evidence signals behind its identity, behind everything): the canonical
        subject of a group is the one that rests on the most evidence."""
        right = self._s.right
        prop = self._p.registry.identity_property(etype)
        etches = right.etches_for_entity(entity_id)
        ident = next((x for x in etches if x.property == prop), None)
        return (len(ident.source_ids) if ident else 0,
                len({sid for x in etches for sid in x.source_ids}))

    def _plan(self, clusters, verdicts, info, edges, etype):
        plans, tensions, distinct = [], [], []
        for cluster, verdict in zip(clusters, verdicts):
            if verdict is None:
                continue
            group_of: dict[str, int] = {}
            for gi, members in enumerate(verdict.groups):
                ids = [cluster[m] for m in members]
                for x in ids:
                    group_of[x] = gi
                into = max(ids, key=lambda x: (*self._weight(x, etype),
                                               -info[x]["entity"].created_at, x))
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
        # A tension between two subjects that are merged into different
        # canonicals is about the canonicals.
        canon = {m: p["into"] for p in plans for m in p["members"]}
        for x in tensions:
            a, b = canon.get(x["a_id"], x["a_id"]), canon.get(x["b_id"], x["b_id"])
            x["a_id"], x["b_id"] = _pair(a, b)
        unique: dict[tuple[str, str], dict] = {}
        for x in tensions:
            p = (x["a_id"], x["b_id"])
            if p[0] == p[1]:
                continue
            # One verdict per pair of subjects; a conflict outranks a condition.
            if p not in unique or (x["kind"] == LINK_CONFLICT
                                   and unique[p]["kind"] != LINK_CONFLICT):
                unique[p] = x
        return plans, list(unique.values()), distinct


# ── merging ─────────────────────────────────────────────────────────────────

def merge_subjects(stores: Stores, registry, into_id: str, member_ids: list[str], *,
                   reason: str = "", run_id: str = "") -> list[tuple[str, str]]:
    """Merge subjects into one canonical subject of the same type and scope.

    Claims and relations are re-pointed (identical claims fold into one, with
    their evidence united); the members' identity claims become claims of the
    canonical value, so their evidence counts for it. The members' belief heads
    go; their versions stay under their old ids. Aliases are united, so every
    old name still resolves. Returns the (entity, property) pairs to refold.
    The caller folds.
    """
    left, right = stores.left, stores.right
    into = right.get_entity(into_id)
    if into is None:
        return []
    prop = registry.identity_property(into.type)
    canon_value = canon_norm = None
    if prop:
        head = right.get_etch(f"{into.id}::{prop}")
        if head is not None and head.current_value != ERASED:
            want = normalize_value(head.current_value)
            for c in left.claims_for_pair(into.id, prop):
                if c.polarity == "asserted" and (c.value_norm == want or
                                                 normalize_value(c.value) == want):
                    canon_value, canon_norm = c.value, c.value_norm
                    break
    display = next((c.entity_name for c in left.claims_about(into.id)
                    if c.entity_id == into.id), into.name)
    pairs: set[tuple[str, str]] = set()
    # The canonical subject's meaning vector becomes the centre of everything
    # merged into it, so later paraphrases of any member still find it.
    meaning, centre = right.meaning_of(into.id)
    weight = 1 + sum(1 for _ in right.merges_into([into.id]))
    for mid in dict.fromkeys(member_ids):
        if mid == into.id:
            continue
        member = right.get_entity(mid)
        if member is None:
            continue
        if member.scope != into.scope or member.type != into.type:
            # Scope isolation is absolute; a type is merged only with itself.
            log.error("refusing to merge %s into %s: scope or type differ", mid, into.id)
            continue
        _m, vec = right.meaning_of(mid)
        if centre is not None and vec is not None and len(vec) == len(centre):
            members = 1 + sum(1 for _ in right.merges_into([mid]))
            centre = [(a * weight + b * members) / (weight + members)
                      for a, b in zip(centre, vec)]
            weight += members
        moved, from_values = 0, []
        for c in left.claims_about(mid):
            new = replace(c)
            if c.entity_id == mid:
                new.entity_id, new.entity_name = into.id, display
                if prop and c.property == prop and canon_norm is not None \
                        and c.value_norm != canon_norm:
                    from_values.append({"value": c.value, "polarity": c.polarity,
                                        "signals": list(c.evidence_signal_ids)})
                    new.value, new.value_norm, new.detail = canon_value, canon_norm, None
            if c.value_entity_id == mid:
                new.value_entity_id = into.id
                if c.value_norm == mid:
                    new.value_norm = into.id
            new.id = claim_hash(new.entity_id, new.property, new.value_norm, new.polarity)
            new.status = C_NEW
            left.upsert_claim(new)
            if new.id != c.id:
                left.delete_claims([c.id])
            pairs.add((new.entity_id, new.property))
            moved += 1
        etch_ids = []
        for etch in right.etches_for_entity(mid):
            right.delete_etch_head(etch.id)
            etch_ids.append(etch.id)
        right.repoint_links(mid, into.id)
        right.repoint_context(mid, into.id)
        names = [normalize_entity_name(member.name, member.type), *member.aliases]
        for alias in names:
            if alias and alias not in into.aliases:
                into.aliases.append(alias)
        into.updated_at = time.time()
        right.upsert_entity(into)
        right.add_merge(from_id=mid, into_id=into.id, scope=into.scope,
                        entity_type=into.type, from_name=member.name,
                        from_aliases=list(member.aliases), from_values=from_values,
                        etch_ids=etch_ids, claims_moved=moved, reason=reason, run_id=run_id)
        right.delete_entity(mid)
    if centre is not None:
        right.set_meaning(into.id, meaning, centre)
    return sorted(pairs)
