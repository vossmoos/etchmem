"""
Knowledge management on top of the consolidation engine: what the company
knows, what is proposed, what was decided and by whom.

  brief      the complete set of instructions (and, on request, experience) a
             reader is entitled to, in one reply with a version id. Search is
             the wrong instrument for rules: one that ranks badly would be
             missing without anyone noticing.
  inbox      what waits for a person: values held for review, beliefs the gate
             could not settle, values that contradict each other, beliefs not
             touched for longer than their property allows.
  review     approve or reject one held value. A decision is remembered: a
             rejected value stays out when it is stated again.
  retire     take a value that is in force out of force.
  train      a person writes knowledge directly ("maintainer"), in force at once.
  catalogue  how much is known, per collection, scope, kind and property.
  changes    what changed since a point in time.
  activity   who trained, approved, rejected, and which configuration loaded.

These are methods of MemoryService (see service.py); they live here to keep
the reading and writing paths apart from the governance ones.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

from app.config import settings
from app.ext import KIND_INSTRUCTION, KINDS, MAINTAINER_PREFIX, REVIEW_REQUIRED, load_extensions
from app.quotes import excerpt
from app.stores import (
    C_NEW, E_APPROVED, R_APPROVED, R_CANDIDATE, R_REJECTED, WAIT_DISPUTED, WAIT_EVIDENCE,
    WAIT_PERSON, WAIT_REOPENED, item_id,
)
from app.text import normalize_value

log = logging.getLogger("etchmem.governance")

_SCAN = 20000          # beliefs read at most for a catalogue, a brief or the changes list


def _origin(sources) -> str:
    """Who stands behind a value: a maintainer, what agents learned, or both."""
    sources = list(sources or ())
    by_person = [s for s in sources if s.startswith(MAINTAINER_PREFIX)]
    if by_person and len(by_person) == len(sources):
        return "maintainer"
    return "maintainer+learned" if by_person else "learned"


def label_from(text: str) -> str:
    """A short label for a wording given without one: its first words."""
    words = re.findall(r"\S+", text or "")[:6]
    return " ".join(words).strip(" .,;:!?—-")[:60]


def _limited(access) -> bool:
    return access is not None and not access.unrestricted


class Governance:
    # Provided by MemoryService.
    stores: Any
    embedder: Any

    # ── helpers ─────────────────────────────────────────────────────────────

    def _visible(self, access, scope, limit: int = _SCAN, **filters):
        """(etch, entity type) pairs a reader may see, newest first."""
        if access is not None:
            scope = access.narrow(scope)
        rows, _ = self.stores.right.list_etches(scope=scope, limit=limit, offset=0, **filters)
        if _limited(access):
            rows = [(e, t) for e, t in rows if access.allows(e.scope, e.property, lambda t=t: t)]
        return rows

    def _claims_by_value(self, etches) -> dict[tuple[str, str], dict[str, dict]]:
        """(entity, property) → normalised value → what states it."""
        ids = sorted({cid for e in etches for cid in e.claim_ids})
        out: dict[tuple[str, str], dict[str, dict]] = {}
        for c in self.stores.left.claims_by_ids(ids):
            if c.polarity != "asserted":
                continue
            b = out.setdefault((c.entity_id, c.property), {}).setdefault(
                c.value_norm, {"sources": set(), "signals": set(), "detail": "", "at": -1.0,
                               "claim_id": c.id})
            b["sources"].update(c.sources)
            b["signals"].update(c.evidence_signal_ids)
            if c.detail and c.event_time >= b["at"]:
                b["detail"], b["at"] = c.detail, c.event_time
        return out

    def _refold(self, by: str | None = None, action: str = "consolidation",
                note: str | None = None) -> str:
        """Fold what changed now; "pending" when no model is reachable for a
        belief that needs one (the worker folds it later). With `by`, what
        changes is published under that person's name."""
        from app.worker import TickSummary
        try:
            pipeline = self._get_pipeline()
            if by:
                with pipeline.publishing(by, action, note):
                    pipeline.fold_pass(TickSummary())
            else:
                pipeline.fold_pass(TickSummary())
            return "done"
        except Exception:
            log.exception("fold after a review decision failed; the worker will retry")
            return "pending"

    def _log(self, actor: str, action: str, target: str = "", **detail) -> None:
        from app.configstream import stream
        self.stores.right.add_activity(actor, action, target,
                                       {**detail, "config": stream.current().version})

    # ── brief ───────────────────────────────────────────────────────────────

    def brief(self, *, access=None, kinds=(KIND_INSTRUCTION,), scope=None,
              subject: str | None = None, run_id: str | None = None,
              agent: str | None = None) -> dict:
        """Everything of these kinds the reader may see, grouped by subject.

        Exhaustive, approved values only. `version` names the version of each
        scope it was read from (`outreach@12`); `digest` changes exactly when
        the content of this brief does. With `run_id`, what was handed out is
        recorded as used by that run."""
        from app.configstream import stream
        from app.service import _scopes
        kinds = tuple(k for k in (kinds or (KIND_INSTRUCTION,)) if k in KINDS) or (KIND_INSTRUCTION,)
        registry = load_extensions()
        rows = [(e, t) for e, t in self._visible(access, _scopes(scope))
                if registry.kind_of(e.property) in kinds]
        if subject:
            wanted = {s.id for s in self._resolve_refs(subject, None, _scopes(scope))}
            rows = [(e, t) for e, t in rows if e.entity_id in wanted]
        claims = self._claims_by_value([e for e, _ in rows])
        sections: dict[tuple[str, str], dict] = {}
        for e, etype in sorted(rows, key=lambda r: (r[0].scope or "", r[0].entity_name.lower(),
                                                    r[0].property)):
            sec = sections.setdefault((e.scope or "", e.entity_id), {
                "subject": e.entity_name, "subject_id": e.entity_id, "type": etype,
                "scope": e.scope, "items": []})
            wording = {normalize_value(d.get("value", "")): d.get("detail", "")
                       for d in (e.details or [])}
            active = [v for v in (e.values or []) if v.get("active", True)]
            labels = [(v["value"], v.get("weight", 0.0)) for v in active] or \
                     [(e.current_value, 1.0)]
            by_norm = claims.get((e.entity_id, e.property), {})
            own = ({i.item_key: i for i in self.stores.right.items_of(e.id, False)}
                   if e.property in settings.multi_value_set else {})
            for label, weight in labels:
                ev = by_norm.get(normalize_value(label), {})
                item = own.get(normalize_value(label))
                sec["items"].append({
                    "etch_id": e.id, "item_id": item.id if item else None,
                    "belief_version": (item or e).version, "property": e.property,
                    "kind": registry.kind_of(e.property), "label": label,
                    "text": wording.get(normalize_value(label), "") or ev.get("detail", ""),
                    "origin": _origin(ev.get("sources")),
                    "signals": len(ev.get("signals", ())),
                    "weight": round(float(weight or 0.0), 3),
                    "contested": e.status == "contested",
                    "updated_at": e.updated_at})
        out = [s for s in sections.values() if s["items"]]
        digest = hashlib.sha256(json.dumps(
            [[s["subject_id"], [[i["property"], i["label"], i["text"]] for i in s["items"]]]
             for s in out], sort_keys=True).encode()).hexdigest()[:12]
        right = self.stores.right
        scope_versions = {s: right.scope_version(s)
                          for s in sorted({sec["scope"] or "" for sec in out})}
        if run_id and out:
            try:
                self.report_usage(run_id=run_id, agent=agent or "", beliefs=[
                    {"etch_id": i["item_id"] or i["etch_id"], "version": i["belief_version"]}
                    for sec in out for i in sec["items"]])
            except Exception:
                log.exception("usage of a brief was not recorded")
        return {"version": ",".join(f"{s or '-'}@{n}" for s, n in scope_versions.items()),
                "scope_versions": scope_versions, "digest": digest,
                "config": stream.current().version,
                "generated_at": time.time(), "kinds": list(kinds),
                "count": sum(len(s["items"]) for s in out), "sections": out,
                "text": self._brief_text(out)}

    @staticmethod
    def _brief_text(sections: list[dict]) -> str:
        """The brief as plain text, ready to go into a prompt."""
        lines: list[str] = []
        for s in sections:
            lines.append(f"## {s['subject']}" + (f" [{s['scope']}]" if s["scope"] else ""))
            prop = None
            for i in s["items"]:
                if i["property"] != prop:
                    prop = i["property"]
                    lines.append(f"{prop.replace('_', ' ').capitalize()}:")
                text = i["text"].strip()
                line = f"- {i['label']}" + (f": {text}" if text and text != i["label"] else "")
                lines.append(line + (" (disputed)" if i["contested"] else ""))
            lines.append("")
        return "\n".join(lines).strip()

    # ── inbox ───────────────────────────────────────────────────────────────

    def inbox(self, *, access=None, kinds=None, types=None, limit: int = 200) -> dict:
        """What waits for a person, newest first within each type.

        `discarded` is listed only when asked for: what a person discarded or
        retired, to be decided again (published, or moved back to the drafts)."""
        left, right = self.stores.left, self.stores.right
        registry = load_extensions()
        etype = self._entity_types()
        types = set(types or ("candidate", "contested", "conflict", "stale"))
        kinds = set(kinds or ())

        def shown(scope, prop, entity_id) -> bool:
            if kinds and registry.kind_of(prop) not in kinds:
                return False
            return not _limited(access) or access.allows(scope, prop, lambda: etype(entity_id))

        def subject(entity_id) -> tuple[str, str | None]:
            ent = right.get_entity(entity_id)
            return (ent.name, ent.type) if ent else (entity_id, None)

        items: list[dict] = []
        for state, shape in ((R_CANDIDATE, "candidate"), (R_REJECTED, "discarded")):
            if shape not in types:
                continue
            reviews, _ = right.list_reviews(state, limit=2000)
            if shape == "discarded":
                # Not what a person's own publish replaced: that is in the history.
                reviews = sorted((r for r in reviews if r.get("note") != "replaced"),
                                 key=lambda r: r.get("decided_at") or 0.0, reverse=True)
            claims = {c.id: c for c in left.claims_by_ids([r["claim_id"] for r in reviews])}
            gone = [r["claim_id"] for r in reviews if r["claim_id"] not in claims]
            if gone:
                right.delete_reviews(gone)          # the claim was erased or merged away
            evidence = {s.id: s for s in left.signals_by_ids(sorted(
                {sid for c in claims.values() for sid in c.evidence_signal_ids}))}
            for r in reviews:
                c = claims.get(r["claim_id"])
                if c is None or not shown(c.scope, c.property, c.entity_id):
                    continue
                name, kind_of_subject = subject(c.entity_id)
                head = right.get_etch(f"{c.entity_id}::{c.property}")
                sigs = [evidence[sid] for sid in c.evidence_signal_ids if sid in evidence]
                newest = max(sigs, key=lambda s: (s.event_at, s.created_at)) if sigs else None
                policy = registry.review_policy(c.property, c.scope)
                # A list item is a belief of its own: show its content, not the list.
                listed = c.property in settings.multi_value_set
                item = (right.get_etch(item_id(f"{c.entity_id}::{c.property}", c.value_norm))
                        if listed else None)
                if item is not None and item.state == E_APPROVED:
                    head = item
                published = (item is not None and item.state == E_APPROVED) if listed else (
                    head is not None and head.state == E_APPROVED)
                why = r.get("reason") or (
                    WAIT_PERSON if policy.mode == REVIEW_REQUIRED else WAIT_EVIDENCE)
                if shape == "discarded":
                    why, reason = None, r.get("note") or ""
                elif why == WAIT_REOPENED:
                    since = r.get("decided_at") or 0.0
                    again = sum(1 for s in sigs if s.created_at > since)
                    reason = (f"Discarded earlier ({r.get('note') or 'no note'}); stated "
                              f"{again} more time{'s' if again != 1 else ''} since.")
                elif why == WAIT_DISPUTED:
                    reason = ("It contradicts what is published, and automatic validation "
                              "could not settle which holds.")
                elif why == WAIT_PERSON and policy.mode == REVIEW_REQUIRED:
                    reason = "This property requires approval."
                elif why == WAIT_PERSON:
                    reason = ("It changes what is published; a change to this property "
                              "needs a person.")
                elif sigs and all((s.metadata or {}).get("capture") == "record" for s in sigs):
                    reason = (f"Only recorded so far ({len(sigs)} of "
                              f"{settings.record_min_signals} signals); nobody asked to keep it.")
                else:
                    reason = (f"Below the threshold: {len(set(c.sources))} of "
                              f"{policy.min_sources} sources, {len(c.evidence_signal_ids)} of "
                              f"{policy.min_signals} signals.")
                hidden = settings.claims_anonymization
                items.append({
                    "type": shape, "id": c.id, "entity_id": c.entity_id,
                    "entity_name": name, "entity_type": kind_of_subject,
                    "property": c.property, "kind": registry.kind_of(c.property),
                    "scope": c.scope, "value": c.value, "detail": c.detail or "",
                    "polarity": c.polarity, "sources": c.sources,
                    "signals": len(c.evidence_signal_ids), "reason": reason,
                    "waiting_for": why,
                    "change": bool(published),
                    "item_id": item.id if item is not None else None,
                    "current": (None if head is None or head.state != E_APPROVED else
                                {"value": head.item_name or head.current_value,
                                 # An item: its content, when it has one beside its name.
                                 "text": (head.current_value if head.parent_id and
                                          normalize_value(head.current_value)
                                          != normalize_value(head.item_name or "") else ""),
                                 "is_item": bool(head.parent_id),
                                 "details": head.details, "version": head.version}),
                    "quote": (None if newest is None else {
                        "signal_id": newest.id, "source": newest.source,
                        "actor": {} if hidden else dict(newest.actor or {}),
                        "occurred_at": newest.event_at,
                        "excerpt": None if hidden else excerpt(
                            newest.content, [c.value, name], max(settings.quote_chars, 300))}),
                    "created_at": r["created_at"]})
                if shape == "discarded":
                    items[-1].update(created_at=r.get("decided_at") or r["created_at"],
                                     discarded={"at": r.get("decided_at"), "note": r.get("note")})
        if "contested" in types:
            for e in right.contested_etches(limit=500):
                if not shown(e.scope, e.property, e.entity_id):
                    continue
                items.append({
                    "type": "contested", "id": e.id, "entity_id": e.entity_id,
                    "entity_name": e.entity_name, "entity_type": etype(e.entity_id),
                    "property": e.property, "kind": registry.kind_of(e.property),
                    "scope": e.scope, "value": e.current_value, "values": e.values,
                    "narrative": e.narrative, "confidence": e.confidence,
                    "reason": "Sources disagree and no rule settles it.",
                    "created_at": e.updated_at})
        if "conflict" in types:
            links = right.list_value_links(("conflict",), limit=500)
            rows = {r["id"]: r for r in right.values_by_ids(
                sorted({x for link in links for x in (link["a_id"], link["b_id"])}))}
            for link in links:
                a, b = rows.get(link["a_id"]), rows.get(link["b_id"])
                if a is None or b is None or not shown(link["scope"], link["property"],
                                                       link["entity_id"]):
                    continue
                name, kind_of_subject = subject(link["entity_id"])
                items.append({
                    "type": "conflict", "id": f"{link['a_id']}:{link['b_id']}",
                    "entity_id": link["entity_id"], "entity_name": name,
                    "entity_type": kind_of_subject, "property": link["property"],
                    "kind": registry.kind_of(link["property"]), "scope": link["scope"],
                    "etch_id": f"{link['entity_id']}::{link['property']}",
                    "a": {"value": a["value"], "text": a["text"]},
                    "b": {"value": b["value"], "text": b["text"]},
                    "reason": link["reason"] or "These two values contradict each other.",
                    "created_at": link["created_at"]})
        if "stale" in types:
            now = time.time()
            for spec in registry.specs:
                if spec.stale_after_days <= 0:
                    continue
                for e in right.etches_unchanged_since(
                        [spec.name], now - spec.stale_after_days * 86400.0, limit=200):
                    if not shown(e.scope, e.property, e.entity_id):
                        continue
                    items.append({
                        "type": "stale", "id": e.id, "entity_id": e.entity_id,
                        "entity_name": e.entity_name, "entity_type": etype(e.entity_id),
                        "property": e.property, "kind": registry.kind_of(e.property),
                        "scope": e.scope, "value": e.current_value, "details": e.details,
                        "reason": (f"Unchanged for more than {spec.stale_after_days:g} days."),
                        "created_at": e.updated_at})
        counts: dict[str, int] = {}
        for i in items:
            counts[i["type"]] = counts.get(i["type"], 0) + 1
        return {"items": items[:max(1, int(limit))], "total": len(items), "counts": counts}

    # ── decisions ───────────────────────────────────────────────────────────

    def review(self, claim_id: str, decision: str, *, by: str,
               note: str | None = None) -> dict | None:
        """Approve or reject one held value, or move a discarded one back to the
        drafts (`reopen`: it waits for a person again). None = no such claim."""
        left, right = self.stores.left, self.stores.right
        found = left.claims_by_ids([claim_id])
        if not found:
            return None
        c = found[0]
        if decision == "reopen":
            was = right.get_review(c.id)
            if was is None or was["state"] != R_REJECTED:
                raise ValueError("Only a discarded statement can be moved back to the drafts.")
            state = R_CANDIDATE
            right.set_review(c.id, entity_id=c.entity_id, prop=c.property, scope=c.scope,
                             state=state, reason=WAIT_PERSON)
        else:
            state = R_APPROVED if decision == "approve" else R_REJECTED
            right.set_review(c.id, entity_id=c.entity_id, prop=c.property, scope=c.scope,
                             state=state, decided_by=by, note=note)
        left.set_claims_status([c.id], C_NEW)
        replaced = 0
        if state == R_APPROVED:
            from app.worker import supersede
            replaced = supersede(self.stores, c, by=by)
        etch_id = f"{c.entity_id}::{c.property}"
        self._log(by, f"review.{decision}", etch_id, claim_id=c.id, polarity=c.polarity,
                  replaced=replaced)
        return {"claim_id": c.id, "etch_id": etch_id, "state": state,
                "refold": self._refold(by, decision, note)}

    def retire(self, etch_id: str, value: str | None = None, *, by: str,
               note: str | None = None) -> dict | None:
        """Take a value that is in force out of force (all values when none is
        named). It stays in the history, and stays out if it is stated again."""
        left, right = self.stores.left, self.stores.right
        e = right.get_etch(etch_id)
        if e is None:
            return None
        wanted = None if value is None else normalize_value(value)
        out = {cid for cid, r in right.reviews_for_pair(e.entity_id, e.property).items()
               if r["state"] == R_REJECTED}      # already out: its own decision stands
        hit = [c for c in left.claims_for_pair(e.entity_id, e.property)
               if c.polarity == "asserted" and c.id not in out and (
                   wanted is None or c.value_norm == wanted or normalize_value(c.value) == wanted)]
        for c in hit:
            right.set_review(c.id, entity_id=c.entity_id, prop=c.property, scope=c.scope,
                             state=R_REJECTED, decided_by=by, note=note)
        left.set_claims_status([c.id for c in hit], C_NEW)
        self._log(by, "retire", etch_id, values=len(hit))
        return {"etch_id": etch_id, "retired": len(hit),
                "refold": self._refold(by, "retire", note) if hit else "none"}

    # ── training ────────────────────────────────────────────────────────────

    def train(self, *, scope: str, by: str, mode: str = "direct", subject: str | None = None,
              subject_type: str = "topic", property: str | None = None,
              value: str | None = None, text: str | None = None,
              context: str | None = None) -> dict:
        """Knowledge written by a person. `direct` stores it as given, at once;
        `text` deposits free text for the pipeline to read. Raises ValueError
        when something needed is missing."""
        source = f"{MAINTAINER_PREFIX}{by}"
        actor = {"user": by}
        text = (text or "").strip()
        if mode == "text":
            if not text:
                raise ValueError("give the text to learn from")
            sig_id, stored, _ = self.remember(
                data=text, source=source, scope=scope, extract_mode="immediate",
                context=context, actor=actor, metadata={"capture": "train"})
            self._log(by, "train.text", sig_id, scope=scope)
            return {"mode": "text", "signal_id": sig_id, "stored": stored,
                    "note": "Accepted. It is read on the next worker tick."}
        if not (subject and subject.strip()) or not (property and property.strip()):
            raise ValueError("direct training needs a subject and a property")
        label = (value or "").strip() or label_from(text)
        if not label:
            raise ValueError("give a label or a text")
        registry = load_extensions()
        if not registry.accept(property=property, value=label, entity_type=subject_type):
            raise ValueError(f"{property} does not allow the value {label!r} "
                             f"for a subject of type {subject_type}")
        pipeline = self._get_pipeline()
        with pipeline.publishing(by, "train"):
            out = pipeline.teach(
                scope=scope, subject=subject.strip(), subject_type=subject_type or "topic",
                prop=property.strip(), value=label,
                detail=text if text and text != label else None, source=source, actor=actor)
        self._log(by, "train", out["etch_id"], scope=scope)
        return {"mode": "direct", **out}

    # ── overview ────────────────────────────────────────────────────────────

    def catalogue(self, access=None) -> dict:
        """How much is known: per collection, per scope, per kind, per property."""
        from app.configstream import ALL_COLLECTION, stream
        snap = stream.current()
        registry = snap.registry
        rows = self._visible(access, None)
        cols = [ALL_COLLECTION, *snap.collections.values()]
        if _limited(access):
            cols = list(access.collections or [])
        by_col = {c.name: {**c.to_dict(), "total": 0, "by_kind": {k: 0 for k in KINDS},
                           "subjects": set()} for c in cols}
        scopes: dict[str, dict] = {}
        props: dict[str, dict] = {}
        for e, etype in rows:
            kind = registry.kind_of(e.property)
            sc = scopes.setdefault(e.scope or "", {"scope": e.scope or "", "total": 0,
                                                   "by_kind": {k: 0 for k in KINDS}})
            sc["total"] += 1
            sc["by_kind"][kind] += 1
            pr = props.setdefault(e.property, {
                "property": e.property, "kind": kind, "count": 0,
                "review": registry.review_policy(e.property, e.scope).mode,
                "declared": e.property in registry.by_name})
            pr["count"] += 1
            for c in cols:
                if c.matches(e.scope, e.property, kind, lambda etype=etype: etype):
                    b = by_col[c.name]
                    b["total"] += 1
                    b["by_kind"][kind] += 1
                    b["subjects"].add(e.entity_id)
        for b in by_col.values():
            b["subjects"] = len(b["subjects"])
        return {"collections": list(by_col.values()),
                "scopes": sorted(scopes.values(), key=lambda s: s["scope"]),
                "properties": sorted(props.values(), key=lambda p: (-p["count"], p["property"])),
                "total": len(rows), "truncated": len(rows) >= _SCAN,
                "held_for_review": (self.stores.right.count_reviews(R_CANDIDATE)
                                    if access is None or access.candidates else 0),
                "config": snap.version}

    def changes(self, since: float, *, access=None, limit: int = 200) -> dict:
        """Every belief change after `since` that the reader may see, newest first."""
        right = self.stores.right
        registry = load_extensions()
        etype = self._entity_types()
        etches: dict[str, Any] = {}
        history: dict[str, dict[int, dict]] = {}
        out: list[dict] = []
        for v in right.versions_since(since, limit=max(limit * 5, 500)):
            eid = v["etch_id"]
            if eid not in etches:
                etches[eid] = right.get_etch(eid)
            e = etches[eid]
            if e is None or (_limited(access) and not access.allows(
                    e.scope, e.property, lambda e=e: etype(e.entity_id))):
                continue
            if eid not in history:
                history[eid] = {x["version"]: x for x in right.versions(eid)}
            before = history[eid].get(v["version"] - 1)
            out.append({
                "etch_id": eid, "entity_name": e.entity_name, "property": e.property,
                "kind": registry.kind_of(e.property), "scope": e.scope,
                "version": v["version"], "value": v["current_value"], "status": v["status"],
                "previous": before["current_value"] if before else None,
                "narrative": v["narrative"], "at": v["created_at"]})
            if len(out) >= limit:
                break
        return {"since": since, "count": len(out), "changes": out}

    # ── search ──────────────────────────────────────────────────────────────

    def search(self, q: str = "", *, access=None, scope=None, kinds=None, properties=None,
               entity_types=None, status: str | None = None, origin: str | None = None,
               limit: int = 20, offset: int = 0) -> dict:
        """What is known about a topic, grouped by subject.

        Finds by words (subject, property, value, wording) and by meaning, in
        that order; without `q` it lists everything the filters allow, newest
        first. `facets` count the whole match, so filters can show numbers."""
        from app.service import _etch_out, _scopes
        registry = load_extensions()
        rows = self._visible(access, _scopes(scope), properties=properties or None,
                             entity_types=entity_types or None, status=status or None)
        kinds = set(kinds or ())
        if kinds:
            rows = [(e, t) for e, t in rows if registry.kind_of(e.property) in kinds]
        if origin:
            rows = [(e, t) for e, t in rows if _origin(
                (e.source or "").split(", ") if e.source else ()).startswith(origin)]
        q = (q or "").strip()
        rank: dict[str, tuple[int, float]] = {}        # etch id → (tier, score); lower tier first
        if q:
            terms = [t for t in re.findall(r"\w+", q.lower()) if t]
            for e, _ in rows:
                name = e.entity_name.lower()
                hay = " ".join([name, e.property.replace("_", " "), e.current_value or "",
                                e.narrative or "",
                                *[f"{d.get('value', '')} {d.get('detail', '')}"
                                  for d in (e.details or [])]]).lower()
                if terms and all(t in hay for t in terms):
                    rank[e.id] = (0 if all(t in name for t in terms) else 1, 1.0)
            try:
                narrowed = access.narrow(_scopes(scope)) if access is not None else _scopes(scope)
                hits = self.stores.right.search_etches(self.embedder.embed_one(q), top_k=200,
                                                       scope=narrowed)
            except Exception:
                log.exception("meaning search failed; words only")
                hits = []
            best = max((h.similarity for h in hits), default=0.0)
            related = 0
            for h in hits:                                   # closest first
                # Meaning-only hits well below the best one are noise, not answers.
                if (h.id not in rank and related < 12 and best > 0
                        and h.similarity >= max(0.3, best * 0.8)):
                    rank[h.id] = (2, float(h.similarity))
                    related += 1
            rows = [(e, t) for e, t in rows if e.id in rank]
            rows.sort(key=lambda r: (rank[r[0].id][0], -rank[r[0].id][1], -r[0].updated_at))

        facets = {"kind": {}, "scope": {}, "property": {}, "entity_type": {}, "status": {}}
        subjects: dict[tuple[str, str], dict] = {}
        for e, etype in rows:
            kind = registry.kind_of(e.property)
            for name, value in (("kind", kind), ("scope", e.scope or ""), ("property", e.property),
                                ("entity_type", etype or ""), ("status", e.status)):
                facets[name][value] = facets[name].get(value, 0) + 1
            s = subjects.setdefault((e.scope or "", e.entity_id), {
                "entity_id": e.entity_id, "entity_name": e.entity_name, "entity_type": etype,
                "scope": e.scope, "beliefs": []})
            tier, score = rank.get(e.id, (1, 0.0))
            b = _etch_out(e).model_dump(exclude={"claim_ids", "source_ids"})
            b.update(kind=kind, origin=_origin((e.source or "").split(", ") if e.source else ()),
                     match=("" if not q else "meaning" if tier == 2 else "words"),
                     score=round(score, 3))
            s["beliefs"].append(b)
        ordered = list(subjects.values())
        limit, offset = max(1, min(int(limit), 200)), max(0, int(offset))
        return {"query": q, "total": len(rows), "subjects_total": len(ordered),
                "subjects": ordered[offset:offset + limit], "limit": limit, "offset": offset,
                "facets": facets, "truncated": len(rows) >= _SCAN}

    # ── trace ───────────────────────────────────────────────────────────────

    def trace(self, etch_id: str, *, by: str = "") -> dict | None:
        """The whole story of one belief, as one record: what is in force, every
        statement made about it (also held and rejected ones), the signals behind
        them, each decision a person or the policy took, and every version.

        `digest` is a SHA-256 over the record's content, so a copy can be
        checked against the system later. None = no such belief."""
        from app import __version__
        from app.configstream import stream
        from app.service import _claim_out, _etch_out
        left, right = self.stores.left, self.stores.right
        e = right.get_etch(etch_id)
        if e is None:
            return None
        registry = load_extensions()
        ent = right.get_entity(e.entity_id)
        policy = registry.review_policy(e.property, e.scope)
        reviews = right.reviews_for_pair(e.entity_id, e.property)
        in_force = set(e.claim_ids)
        claims = []
        about = left.claims_for_pair(e.entity_id, e.property)
        if e.item_key:                               # one item of a list: its statements only
            about = [c for c in about if c.value_norm == e.item_key]
        for c in sorted(about, key=lambda c: c.created_at):
            r = reviews.get(c.id) or {}
            claims.append({**_claim_out(c).model_dump(),
                           "in_force": c.id in in_force,
                           "review": {"state": r.get("state") or ("approved" if c.id in in_force
                                                                 else "not_reviewed"),
                                      "decided_by": r.get("decided_by"),
                                      "decided_at": r.get("decided_at"), "note": r.get("note"),
                                      "waiting_for": (r.get("reason")
                                                      if r.get("state") == R_CANDIDATE else None)}})
        hidden = settings.claims_anonymization
        sig_ids = sorted({sid for c in claims for sid in c["evidence_signal_ids"]}
                         | set(e.source_ids))
        signals = [{"id": s.id, "source": s.source, "scope": s.scope,
                    "source_record_id": s.source_record_id,
                    "actor": {} if hidden else dict(s.actor or {}),
                    "content": None if hidden else s.content,
                    "capture": (s.metadata or {}).get("capture"),
                    "context": s.context_id,
                    "received_at": s.created_at, "occurred_at": s.event_at}
                   for s in left.signals_by_ids(sig_ids)]
        signals.sort(key=lambda s: s["received_at"])
        versions = right.versions(etch_id)
        actions = [a for a in right.list_activity(limit=1000, target=etch_id)[0]
                   if a["action"] != "report"]        # reading the record does not change it

        # A claim keeps only its latest decision; the activity log has every one.
        by_id = {c["id"]: c for c in claims}
        logged = {((a["detail"] or {}).get("claim_id"),
                   R_APPROVED if a["action"] == "review.approve" else R_REJECTED)
                  for a in actions if a["action"].startswith("review.")}
        timeline: list[dict] = []
        for s in signals:
            timeline.append({"at": s["received_at"], "type": "signal", "ref": s["id"],
                             "actor": s["source"], "title": "Signal received",
                             "text": (None if s["content"] is None else
                                      excerpt(s["content"], [e.current_value, e.entity_name], 280))})
        for c in claims:
            timeline.append({"at": c["created_at"], "type": "claim", "ref": c["id"],
                             "actor": ", ".join(c["sources"]),
                             "title": ("Stated" if c["polarity"] == "asserted"
                                       else f"Stated ({c['polarity']})"),
                             "text": c["value"]})
            r = c["review"]
            if r["decided_at"] and (c["id"], r["state"]) not in logged:
                # Decided by the rule or by training: there is no review entry for it.
                timeline.append({"at": r["decided_at"], "type": "decision", "ref": c["id"],
                                 "actor": r["decided_by"] or "policy",
                                 "title": "Approved" if r["state"] == R_APPROVED else "Rejected",
                                 "text": c["value"], "note": r["note"]})
        before = None
        for v in versions:
            timeline.append({"at": v["created_at"], "type": "version", "ref": f"v{v['version']}",
                             "actor": "etchmem",
                             "title": (f"Version {v['version']}: "
                                       + ("first recorded" if before is None else
                                          "value changed" if before != v["current_value"]
                                          else "evidence updated")),
                             "text": v["current_value"], "previous": before,
                             "status": v["status"], "note": v["narrative"]})
            before = v["current_value"]
        for a in actions:
            if a["action"].startswith("review."):
                c = by_id.get((a["detail"] or {}).get("claim_id")) or {}
                r = c.get("review") or {}
                state = R_APPROVED if a["action"] == "review.approve" else R_REJECTED
                last = r.get("state") == state and r.get("decided_by") == a["actor"]
                timeline.append({"at": a["at"], "type": "decision", "ref": c.get("id") or a["id"],
                                 "actor": a["actor"],
                                 "title": "Approved" if state == R_APPROVED else "Rejected",
                                 "text": c.get("value"), "note": r.get("note") if last else None})
                continue
            timeline.append({"at": a["at"], "type": "action", "ref": a["id"], "actor": a["actor"],
                             "title": {"train": "Written by a maintainer", "retire": "Retired",
                                       "confirm": "Confirmed as still valid"}.get(
                                           a["action"], a["action"]),
                             "text": None, "note": (a["detail"] or {}).get("note")})
        timeline.sort(key=lambda x: (x["at"] or 0.0))

        record = {
            "record": "etchmem.trace/1",
            "belief": {**_etch_out(e).model_dump(), "entity_id": e.entity_id,
                       "entity_type": ent.type if ent else None,
                       "kind": registry.kind_of(e.property)},
            "policy": {"review": policy.mode, "min_sources": policy.min_sources,
                       "min_signals": policy.min_signals,
                       "stale_after_days": registry.stale_after(e.property)},
            "claims": claims, "signals": signals, "signals_omitted": hidden,
            "versions": versions, "actions": actions, "timeline": timeline,
            "counts": {"claims": len(claims), "signals": len(signals),
                       "versions": len(versions),
                       "sources": len({s for c in claims for s in c["sources"]}),
                       "decisions": sum(1 for t in timeline if t["type"] == "decision")},
        }
        digest = hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()
        return {**record, "digest": {"algorithm": "SHA-256", "value": digest},
                "generated_at": time.time(), "generated_by": by,
                "system": {"name": "etchmem", "version": __version__,
                           "config": stream.current().version}}

    def confirm(self, etch_id: str, *, by: str, note: str | None = None) -> dict | None:
        """A person says this belief still holds. It leaves the "not confirmed
        lately" queue and the confirmation is kept in its history."""
        e = self.stores.right.get_etch(etch_id)
        if e is None:
            return None
        now = time.time()
        self.stores.right.touch_etch(etch_id, now)
        self._log(by, "confirm", etch_id, **({"note": note} if note else {}))
        return {"etch_id": etch_id, "confirmed_at": now}

    def activity(self, limit: int = 200, offset: int = 0) -> dict:
        rows, total = self.stores.right.list_activity(limit=limit, offset=offset)
        return {"activity": rows, "total": total}

    def config_info(self) -> dict:
        """The configuration in force, for the read-only Config view."""
        from app.access import agents_overview, auth_required, ui_tokens
        from app.configstream import stream
        status = stream.status()
        snap = stream.current()
        reg = snap.registry
        return {
            **status,
            "collections": [c.to_dict() for c in snap.collections.values()],
            "agents": agents_overview(snap),
            "operators": sorted(ui_tokens()),
            "auth": auth_required(),
            "properties": [{
                "name": s.name, "kind": s.knowledge, "review": s.review,
                "description": s.description, "domain": s.domain, "multi": s.multi,
                "match": s.match, "detail": s.detail, "values": list(s.values or ()),
                "entity_types": list(s.entity_types or ()),
                "auto_min_sources": s.auto_min_sources, "auto_min_signals": s.auto_min_signals,
                "stale_after_days": s.stale_after_days,
                "reopen_after_signals": s.reopen_after_signals} for s in reg.specs],
            "review": {
                "defaults": dict(reg.rules.defaults),
                "reopen_after_signals": reg.rules.reopen_after_signals,
                "scopes": [{"scope": r.pattern, **r.kinds, "properties": dict(r.properties),
                            "reopen_after_signals": r.reopen_after_signals}
                           for r in reg.rules.scopes]},
            "entities": [{"type": e.type, "description": e.description, "match": e.match,
                          "ignore": e.ignore} for e in reg.entities],
            "sources": [{"name": s.name, "trust": s.trust, "approves": s.approves,
                         "reinforce_only": s.reinforce_only} for s in reg.sources],
        }
