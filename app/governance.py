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
from app.stores import C_NEW, E_APPROVED, R_APPROVED, R_CANDIDATE, R_REJECTED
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

    def _refold(self) -> str:
        """Fold what changed now; "pending" when no model is reachable for a
        belief that needs one (the worker folds it later)."""
        from app.worker import TickSummary
        try:
            self._get_pipeline().fold_pass(TickSummary())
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
              subject: str | None = None) -> dict:
        """Everything of these kinds the reader may see, grouped by subject.

        Exhaustive, approved values only. `version` changes exactly when the
        content does, so a run can record which rules it worked from."""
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
            for label, weight in labels:
                ev = by_norm.get(normalize_value(label), {})
                sec["items"].append({
                    "etch_id": e.id, "property": e.property,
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
        return {"version": digest, "config": stream.current().version,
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
        """What waits for a person, newest first within each type."""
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
        if "candidate" in types:
            reviews, _ = right.list_reviews(R_CANDIDATE, limit=2000)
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
                policy = registry.review_policy(c.property)
                if policy.mode == REVIEW_REQUIRED:
                    reason = "This property requires approval."
                elif sigs and all((s.metadata or {}).get("capture") == "record" for s in sigs):
                    reason = (f"Only recorded so far ({len(sigs)} of "
                              f"{settings.record_min_signals} signals); nobody asked to keep it.")
                else:
                    reason = (f"Below the threshold: {len(set(c.sources))} of "
                              f"{policy.min_sources} sources, {len(c.evidence_signal_ids)} of "
                              f"{policy.min_signals} signals.")
                hidden = settings.claims_anonymization
                items.append({
                    "type": "candidate", "id": c.id, "entity_id": c.entity_id,
                    "entity_name": name, "entity_type": kind_of_subject,
                    "property": c.property, "kind": registry.kind_of(c.property),
                    "scope": c.scope, "value": c.value, "detail": c.detail or "",
                    "polarity": c.polarity, "sources": c.sources,
                    "signals": len(c.evidence_signal_ids), "reason": reason,
                    "current": (None if head is None or head.state != E_APPROVED else
                                {"value": head.current_value, "details": head.details,
                                 "version": head.version}),
                    "quote": (None if newest is None else {
                        "signal_id": newest.id, "source": newest.source,
                        "actor": {} if hidden else dict(newest.actor or {}),
                        "occurred_at": newest.event_at,
                        "excerpt": None if hidden else excerpt(
                            newest.content, [c.value, name], max(settings.quote_chars, 300))}),
                    "created_at": r["created_at"]})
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
        """Approve or reject one held value. None = no such claim."""
        left, right = self.stores.left, self.stores.right
        found = left.claims_by_ids([claim_id])
        if not found:
            return None
        c = found[0]
        state = R_APPROVED if decision == "approve" else R_REJECTED
        right.set_review(c.id, entity_id=c.entity_id, prop=c.property, scope=c.scope,
                         state=state, decided_by=by, note=note)
        left.set_claims_status([c.id], C_NEW)
        etch_id = f"{c.entity_id}::{c.property}"
        self._log(by, f"review.{decision}", etch_id, claim_id=c.id, polarity=c.polarity)
        return {"claim_id": c.id, "etch_id": etch_id, "state": state, "refold": self._refold()}

    def retire(self, etch_id: str, value: str | None = None, *, by: str,
               note: str | None = None) -> dict | None:
        """Take a value that is in force out of force (all values when none is
        named). It stays in the history, and stays out if it is stated again."""
        left, right = self.stores.left, self.stores.right
        e = right.get_etch(etch_id)
        if e is None:
            return None
        wanted = None if value is None else normalize_value(value)
        hit = [c for c in left.claims_for_pair(e.entity_id, e.property)
               if c.polarity == "asserted" and (
                   wanted is None or c.value_norm == wanted or normalize_value(c.value) == wanted)]
        for c in hit:
            right.set_review(c.id, entity_id=c.entity_id, prop=c.property, scope=c.scope,
                             state=R_REJECTED, decided_by=by, note=note)
        left.set_claims_status([c.id for c in hit], C_NEW)
        self._log(by, "retire", etch_id, values=len(hit))
        return {"etch_id": etch_id, "retired": len(hit),
                "refold": self._refold() if hit else "none"}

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
        out = self._get_pipeline().teach(
            scope=scope, subject=subject.strip(), subject_type=subject_type or "topic",
            prop=property.strip(), value=label, detail=text if text and text != label else None,
            source=source, actor=actor)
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
                "review": registry.review_policy(e.property).mode,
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
                "stale_after_days": s.stale_after_days} for s in reg.specs],
            "entities": [{"type": e.type, "description": e.description, "match": e.match,
                          "ignore": e.ignore} for e in reg.entities],
            "sources": [{"name": s.name, "trust": s.trust, "approves": s.approves,
                         "reinforce_only": s.reinforce_only} for s in reg.sources],
        }
