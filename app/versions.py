"""
Versions of what is published, and the record of what agents used.

  scope versions   Each time the published knowledge of a scope changes, the
                   scope gets its next number. What changes in one action (a
                   worker tick, one approval, one training, one restore) is one
                   version, with who published it. A version names beliefs and
                   their own version numbers, never their text: the text is in
                   each belief's history, so erasure reaches it.
  compare          What differs between two versions of a scope.
  restore          Put a scope, or one belief, back to how it stood. Nothing is
                   rewound: the earlier content is published again, as the next
                   version, under the name of whoever restored it.
  usage            A run reports which beliefs it worked from and how it ended.
                   With the scope version recorded alongside, "which knowledge
                   was behind this result" has an answer.

These are methods of MemoryService (see service.py).
"""
from __future__ import annotations

import logging
from typing import Any

from app.ext import MAINTAINER_PREFIX, load_extensions
from app.stores import E_DEPRECATED
from app.text import normalize_value

log = logging.getLogger("etchmem.versions")

_HISTORY = 100000      # versions of one scope read at most for a compare
OUTCOME_MAX = 40


class Versions:
    # Provided by MemoryService / Governance.
    stores: Any

    # ── reading ─────────────────────────────────────────────────────────────

    @staticmethod
    def _kind_of_change(c: dict) -> str:
        if c.get("out"):
            return "retired"
        return "added" if c.get("previous") is None else "changed"

    def scope_versions(self, scope: str | None = None, limit: int = 50,
                       since: float | None = None) -> dict:
        """Without a scope: the current version of every scope. With one: its
        history, newest first, each version with who published it and how many
        beliefs it added, changed or retired. With `since`, only the versions
        from that time on, and `base`: the version that was current just before
        it, to compare with or restore to."""
        right = self.stores.right
        if scope is None:
            return {"scopes": [
                {"scope": h["scope"], "version": h["version"], "at": h["created_at"],
                 "by": h["actor"], "action": h["action"]} for h in right.scope_heads()]}
        out = []
        for v in right.scope_versions(scope, limit=limit, since=since):
            counts = {"added": 0, "changed": 0, "retired": 0}
            for c in v["changes"]:
                counts[self._kind_of_change(c)] += 1
            out.append({"version": v["version"], "at": v["created_at"], "by": v["actor"],
                        "action": v["action"], "note": v["note"],
                        "beliefs": len(v["changes"]), **counts})
        res = {"scope": scope, "version": right.scope_version(scope), "versions": out}
        if since is not None:
            res.update(since=since, base=right.scope_version_at(scope, since))
        return res

    def _side(self, etch, history: dict[int, dict], version: int | None,
              out: bool) -> dict | None:
        """One belief as it stood at one of its versions. None = it did not exist."""
        row = history.get(version) if version else None
        if row is None:
            return None
        value = row["current_value"] or ""
        if etch.parent_id:                       # an item: its name, then its content
            label = etch.item_name or value
            text = "" if normalize_value(value) == normalize_value(label) else value
        else:
            label = value
            text = next((d.get("detail", "") for d in (row.get("details") or [])
                         if normalize_value(d.get("value", "")) == normalize_value(value)), "")
        return {"version": version, "value": label, "text": text, "status": row["status"],
                "in_force": not out, "at": row["created_at"]}

    def compare_versions(self, scope: str, base: int, head: int | None = None) -> dict | None:
        """What differs in `scope` between version `base` and version `head`
        (default: the current one). Only beliefs whose published content
        differs are listed. None = no such version."""
        right = self.stores.right
        current = right.scope_version(scope)
        head = current if head is None else head
        if not (0 <= base <= head <= current) or current == 0:
            return None
        rows = right.scope_versions(scope, upto=head, limit=_HISTORY, newest_first=False)
        before: dict[str, dict] = {}             # belief id → its entry as of `base`
        after: dict[str, dict] = {}              # belief id → its last entry in (base, head]
        first: dict[str, dict] = {}              # belief id → its first entry in (base, head]
        for v in rows:
            for c in v["changes"]:
                if v["version"] <= base:
                    before[c["etch_id"]] = c
                else:
                    first.setdefault(c["etch_id"], c)
                    after[c["etch_id"]] = c
        registry = load_extensions()
        changes = []
        for eid in sorted(after):
            e = right.get_etch(eid)
            if e is None:                        # erased since
                continue
            history = {x["version"]: x for x in right.versions(eid)}
            b = before.get(eid)
            was = (self._side(e, history, b["version"], bool(b.get("out"))) if b
                   # Older than the first version of the scope: it stood as its
                   # previous version says.
                   else self._side(e, history, first[eid].get("previous"), False))
            a = after[eid]
            now = self._side(e, history, a["version"], bool(a.get("out")))
            was_on, now_on = bool(was and was["in_force"]), bool(now and now["in_force"])
            if was_on and now_on:
                if (was["value"], was["text"], was["status"]) == \
                        (now["value"], now["text"], now["status"]):
                    continue
                kind = "changed"
            elif now_on:
                kind = "added"
            elif was_on:
                kind = "retired"
            else:
                continue
            parent = right.get_etch(e.parent_id) if e.parent_id else None
            changes.append({
                "etch_id": eid, "list_id": e.parent_id, "subject": e.entity_name,
                "property": e.property, "kind": registry.kind_of(e.property),
                "item": e.item_name if parent else None,
                "change": kind, "before": was, "after": now})
        return {"scope": scope, "from": base, "to": head, "current": current,
                "count": len(changes), "changes": changes}

    # ── restoring ───────────────────────────────────────────────────────────

    def _publish_side(self, e, side: dict | None, by: str) -> bool:
        """Make belief `e` say what `side` says (None / not in force = retire
        it). True when something was done."""
        right = self.stores.right
        if side is None or not side["in_force"]:
            if e.state == E_DEPRECATED:
                return False
            target = (e.parent_id, e.item_name) if e.parent_id else (e.id, None)
            self.retire(target[0], target[1], by=by, note="restore")
            return True
        ent = right.get_entity(e.entity_id)
        self._get_pipeline().teach(
            scope=e.scope, subject=e.entity_name,
            subject_type=(ent.type if ent else None) or "topic", prop=e.property,
            value=side["value"], detail=side["text"] or None,
            source=f"{MAINTAINER_PREFIX}{by}", actor={"user": by})
        return True

    def restore_scope(self, scope: str, version: int, *, by: str,
                      note: str | None = None) -> dict | None:
        """Publish again what `scope` said at `version`. It becomes the next
        version; everything in between stays in the history. None = no such
        version."""
        diff = self.compare_versions(scope, version)
        if diff is None:
            return None
        right = self.stores.right
        pipeline = self._get_pipeline()
        restored, failed = 0, []
        with pipeline.publishing(by, "restore", note or f"Restored to version {version}."):
            for c in diff["changes"]:
                e = right.get_etch(c["etch_id"])
                if e is None:
                    continue
                try:
                    restored += self._publish_side(e, c["before"], by)
                except ValueError as err:        # erased text, or a value no longer allowed
                    failed.append({"etch_id": e.id, "reason": str(err)})
        self._log(by, "restore", scope, version=version, beliefs=restored)
        return {"scope": scope, "restored_to": version, "version": right.scope_version(scope),
                "beliefs": restored, "failed": failed}

    def restore_belief(self, etch_id: str, version: int, *, by: str,
                       note: str | None = None) -> dict | None:
        """Publish again what one belief (or one item of a list) said at one of
        its versions. None = no such belief or version. Raises ValueError for a
        list as a whole: restore its items, or the scope."""
        right = self.stores.right
        e = right.get_etch(etch_id)
        history = {x["version"]: x for x in right.versions(etch_id)} if e else {}
        if e is None or version not in history:
            return None
        from app.config import settings
        if e.parent_id is None and e.property in settings.multi_value_set:
            raise ValueError("a list is restored item by item, or with its scope")
        out = False                              # was it in force at that version?
        for v in right.scope_versions(e.scope or "", limit=_HISTORY):
            hit = next((c for c in v["changes"]
                        if c["etch_id"] == etch_id and c["version"] == version), None)
            if hit:
                out = bool(hit.get("out"))
                break
        side = self._side(e, history, version, out)
        with self._get_pipeline().publishing(
                by, "restore", note or f"Restored to its version {version}."):
            self._publish_side(e, side, by)
        self._log(by, "restore", etch_id, version=version)
        head = right.get_etch(etch_id)
        return {"etch_id": etch_id, "restored_to": version,
                "version": head.version if head else None,
                "scope_version": right.scope_version(e.scope or "")}

    # ── usage ───────────────────────────────────────────────────────────────

    def report_usage(self, *, run_id: str, agent: str, beliefs: list | None = None,
                     outcome: str | None = None, note: str | None = None) -> dict:
        """One run says which beliefs it worked from and, when it knows, how it
        ended. A run may report more than once; what it reported adds up.

        `beliefs`: ids, or {"etch_id", "version"}. Without a version, the one in
        force now is recorded. Ids that name no belief are returned as unknown."""
        run_id = (run_id or "").strip()
        if not run_id:
            raise ValueError("run_id is required")
        if outcome is not None:
            outcome = outcome.strip().lower()[:OUTCOME_MAX] or None
        right = self.stores.right
        used, unknown, scopes = [], [], set()
        for b in beliefs or []:
            eid, version = (b, None) if isinstance(b, str) else (
                b.get("etch_id"), b.get("version"))
            e = right.get_etch(eid) if eid else None
            if e is None:
                unknown.append(eid)
                continue
            used.append((e.id, int(version or e.version)))
            scopes.add(e.scope or "")
        row = right.record_usage(
            run_id=run_id, agent=agent, beliefs=used, outcome=outcome, note=note,
            versions={s: right.scope_version(s) for s in sorted(scopes)})
        return {"run_id": run_id, "agent": agent, "recorded": len(used), "unknown": unknown,
                "outcome": row["outcome"], "scope_versions": row["scope_versions"]}

    def usage(self, *, etch_id: str | None = None, run_id: str | None = None,
              agent: str | None = None, outcome: str | None = None,
              limit: int = 100, offset: int = 0) -> dict:
        """Runs, newest first, with the beliefs each used. A belief the run used
        in an older version than the one in force now is marked `outdated`."""
        right = self.stores.right
        target = right.get_etch(etch_id) if etch_id else None
        list_id = target.parent_id if target else None       # a run that used the list
        runs, total = right.usage(etch_id=etch_id, run_id=run_id, agent=agent,
                                  outcome=outcome, limit=limit, offset=offset, list_id=list_id)
        heads: dict[str, Any] = {}
        for r in runs:
            for b in r["beliefs"]:
                if b["etch_id"] not in heads:
                    heads[b["etch_id"]] = right.get_etch(b["etch_id"])
                e = heads[b["etch_id"]]
                b["subject"] = e.entity_name if e else None
                b["property"] = e.property if e else None
                b["item"] = e.item_name if e and e.parent_id else None
                b["current_version"] = e.version if e else None
                b["outdated"] = bool(e and e.version != b["version"])
        out = {"total": total, "runs": runs}
        if etch_id:
            counts = right.usage_counts(etch_id, list_id)
            out["summary"] = {"runs": sum(counts.values()),
                              "by_outcome": {k or "not reported": n for k, n in counts.items()}}
        return out
