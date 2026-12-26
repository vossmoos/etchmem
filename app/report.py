"""
A belief's trace as a file someone outside the system can read and keep.

  render_html   a printable provenance record (print it to PDF). Fixed sections,
                so two records read the same way: what is in force, the rule it
                was accepted under, who stated it, who decided, how it changed,
                the source texts, and a digest to check the copy against.
  to_prov       the same content as W3C PROV-JSON (entities, activities, agents
                and the relations between them), for tools that read provenance.

No law prescribes one form for this. The record is laid out to serve the
record-keeping and traceability duties that do exist (it says which on its last
page) and makes no claim to certify anything.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from html import escape as h
from typing import Any

_CONTENT_MAX = 4000        # characters of one source text printed in the record


def _iso(ts: float | None) -> str:
    if not ts:
        return ""
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _iso8601(ts: float | None) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _words(name: str) -> str:
    return (name or "").replace("_", " ")


def filename(record: dict) -> str:
    b = record["belief"]
    slug = re.sub(r"[^a-z0-9]+", "-", f"{b['entity_name']}-{b['property']}".lower()).strip("-")
    return f"etchmem-trace-{slug[:60]}-{record['digest']['value'][:8]}"


def _values(b: dict) -> list[tuple[str, str]]:
    """(value, wording) of what is in force."""
    wording = {str(d["value"]).lower(): d["detail"] for d in (b.get("details") or [])}
    active = [v["value"] for v in (b.get("values") or []) if v.get("active", True)]
    return [(v, wording.get(str(v).lower(), "")) for v in (active or [b["current_value"]])]


def _table(head: list[str], rows: list[list[str]], empty: str = "None.") -> str:
    if not rows:
        return f'<p class="none">{h(empty)}</p>'
    return ("<table><thead><tr>" + "".join(f"<th>{h(c)}</th>" for c in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
            + "</tbody></table>")


_STATE = {"approved": "In force", "candidate": "Held for review", "rejected": "Rejected",
          "not_reviewed": "Not in force"}

_CSS = """
*{box-sizing:border-box}
body{font:13px/1.5 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif;color:#111;margin:0;background:#f3f4f6}
.page{max-width:820px;margin:24px auto;background:#fff;padding:44px 52px;border:1px solid #d9dce1}
h1{font-size:22px;margin:0 0 2px;letter-spacing:-.01em}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.07em;margin:30px 0 8px;padding-bottom:5px;border-bottom:1.5px solid #111}
h2 span{color:#666;font-weight:400;margin-right:8px}
.sub{color:#555;margin:0 0 18px}
dl{display:grid;grid-template-columns:190px 1fr;gap:4px 16px;margin:0}
dt{color:#555}dd{margin:0;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:12px;margin:4px 0}
th{text-align:left;font-weight:600;color:#444;border-bottom:1px solid #999;padding:5px 8px 5px 0;vertical-align:bottom}
td{border-bottom:1px solid #e3e5e8;padding:6px 8px 6px 0;vertical-align:top;overflow-wrap:anywhere}
.value{border:1px solid #c9ccd2;border-left:4px solid #111;padding:10px 14px;margin:8px 0}
.value b{font-size:14px}.value p{margin:4px 0 0;white-space:pre-wrap}
.src{border:1px solid #d9dce1;padding:10px 14px;margin:8px 0;break-inside:avoid}
.src .meta{color:#555;font-size:11.5px;margin-bottom:6px}
.src pre{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px;overflow-wrap:anywhere}
.none{color:#666;font-style:italic;margin:4px 0}
.small{font-size:11.5px;color:#555}
.bar{max-width:820px;margin:16px auto 0;display:flex;gap:10px;justify-content:flex-end}
.bar button{font:inherit;padding:7px 14px;border:1px solid #111;background:#111;color:#fff;border-radius:6px;cursor:pointer}
tr,.value{break-inside:avoid}
@media print{body{background:#fff}.page{border:0;margin:0;padding:0;max-width:none}.bar{display:none}
  @page{margin:18mm 16mm}}
"""


def render_html(record: dict) -> str:
    b, pol, c = record["belief"], record["policy"], record["counts"]
    sysinfo, digest = record["system"], record["digest"]["value"]
    claims, signals = record["claims"], record["signals"]

    values = "".join(
        f'<div class="value"><b>{h(v)}</b>{f"<p>{h(w)}</p>" if w and w != v else ""}</div>'
        for v, w in _values(b))
    rule = ("Every new value needs a person's approval before agents may use it."
            if pol["review"] == "required" else
            f"A value is used once {pol['min_sources']} source(s) and {pol['min_signals']} "
            f"signal(s) state it; below that it waits for a person."
            if pol["min_sources"] > 1 or pol["min_signals"] > 1 else
            "A value is used as soon as it is stated; a person may retire it.")

    ev = (b.get("evidence") or {}).get("sources") or []
    sources = _table(["Source", "Declared trust", "Signals"],
                     [[h(s["source"]), f"{s['trust']:.2f}", str(s["signals"])] for s in ev],
                     "No source weights were recorded for the current version.")

    statements = _table(
        ["#", "Stated value", "By", "First stated", "Signals", "Standing"],
        [[str(i), h(x["value"]) + ("" if x["polarity"] == "asserted"
                                    else f' <span class="small">({h(x["polarity"])})</span>'),
          h(", ".join(x["sources"])), _iso(x["created_at"]), str(len(x["evidence_signal_ids"])),
          h(_STATE.get(x["review"]["state"], x["review"]["state"]))]
         for i, x in enumerate(claims, 1)], "No statement is on record.")

    decisions = _table(
        ["When", "Decision", "By", "On value", "Note"],
        [[_iso(t["at"]), h(t["title"]), h(t["actor"] or ""), h(t.get("text") or ""),
          h(t.get("note") or "")]
         for t in record["timeline"] if t["type"] in ("decision", "action")],
        "No person took a decision on this belief; it stands on the rule in section 3.")

    versions = _table(
        ["Version", "Recorded", "Value", "Status", "Confidence", "Reason given"],
        [[f"v{v['version']}", _iso(v["created_at"]), h(v["current_value"]), h(v["status"]),
          f"{round(v['confidence'] * 100)}%", h(v["narrative"])] for v in record["versions"]])

    if record["signals_omitted"]:
        texts = ('<p class="none">Source texts are withheld: anonymization is on for this '
                 'system. Their identifiers and times are listed in the chronology.</p>')
    else:
        texts = "".join(
            f'<div class="src"><div class="meta">{h(s["source"])}'
            f'{" · record " + h(s["source_record_id"]) if s["source_record_id"] else ""}'
            f' · received {_iso(s["received_at"])}'
            f'{" · occurred " + _iso(s["occurred_at"]) if s["occurred_at"] else ""}'
            f'<br><span class="mono">{h(s["id"])}</span></div>'
            f'<pre>{h((s["content"] or "")[:_CONTENT_MAX])}'
            f'{"…" if len(s["content"] or "") > _CONTENT_MAX else ""}</pre></div>'
            for s in signals) or '<p class="none">No source text is kept.</p>'

    chronology = _table(
        ["When", "Event", "By", "Detail"],
        [[_iso(t["at"]), h(t["title"]), h(t["actor"] or ""),
          h((t.get("text") or "")[:300]) + (f'<div class="small">{h(t["note"])}</div>'
                                           if t.get("note") else "")]
         for t in record["timeline"]])

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Provenance record: {h(b['entity_name'])}, {h(_words(b['property']))}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{_CSS}</style></head><body>
<div class="bar"><button onclick="window.print()">Print or save as PDF</button></div>
<div class="page">
<h1>Knowledge provenance record</h1>
<p class="sub">{h(b['entity_name'])} · {h(_words(b['property']))}</p>
<dl>
  <dt>Record digest (SHA-256)</dt><dd class="mono">{h(digest)}</dd>
  <dt>Generated</dt><dd>{_iso(record['generated_at'])}{' by ' + h(record['generated_by']) if record['generated_by'] else ''}</dd>
  <dt>System</dt><dd>etchmem {h(sysinfo['version'])}, configuration <span class="mono">{h(sysinfo['config'])}</span></dd>
</dl>

<h2><span>1</span>Subject of this record</h2>
<dl>
  <dt>Subject</dt><dd>{h(b['entity_name'])}{' (' + h(b['entity_type']) + ')' if b.get('entity_type') else ''}</dd>
  <dt>Property</dt><dd>{h(_words(b['property']))}</dd>
  <dt>Kind of knowledge</dt><dd>{h(b.get('kind') or 'fact')}</dd>
  <dt>Scope</dt><dd>{h(b.get('scope') or '')}</dd>
  <dt>Identifier</dt><dd class="mono">{h(b['id'])}</dd>
</dl>

<h2><span>2</span>What is in force</h2>
{values}
<dl>
  <dt>Standing</dt><dd>{h(b['state'])}, {h(b['status'])}</dd>
  <dt>Version</dt><dd>v{b['version']}, last changed {_iso(b['updated_at'])}</dd>
  <dt>Confidence</dt><dd>{round(b['confidence'] * 100)}%</dd>
  <dt>Reason recorded</dt><dd>{h(b['narrative'])}</dd>
</dl>

<h2><span>3</span>Rule it was accepted under</h2>
<p>{h(rule)}</p>
<p class="small">Review mode: {h(pol['review'])}. Based on {c['signals']} signal(s) from {c['sources']} source(s), {c['claims']} statement(s), {c['decisions']} recorded decision(s), {c['versions']} version(s).</p>

<h2><span>4</span>Sources and their weight</h2>
{sources}

<h2><span>5</span>Statements on record</h2>
<p class="small">Every statement made about this property of this subject, including those held or rejected.</p>
{statements}

<h2><span>6</span>Decisions and human oversight</h2>
{decisions}

<h2><span>7</span>Version history</h2>
{versions}

<h2><span>8</span>Source texts</h2>
{texts}

<h2><span>9</span>Chronology</h2>
{chronology}

<h2><span>10</span>Integrity and use of this record</h2>
<p>The digest on the first page is a SHA-256 over the content of this record (sections 1 to 9 as data, without the generation time and the name of who generated it). The same belief gives the same digest for as long as nothing about it changes; request <span class="mono">GET /v1/etch/{h(b['id'])}/trace</span> and compare its <span class="mono">digest.value</span>. The record is also available as JSON and as W3C PROV-JSON from the same system.</p>
<p class="small">This record documents where a piece of knowledge used by AI agents came from, who approved it and how it changed. It is laid out to support record-keeping and traceability duties such as those in Regulation (EU) 2024/1689 (AI Act) Art. 12 and the accountability principle of Regulation (EU) 2016/679 (GDPR) Art. 5(2), and the documentation practices of the NIST AI Risk Management Framework. It is a technical record, not a legal opinion or a certificate of compliance; whether it is sufficient for a given duty is for the responsible organisation to decide.</p>
</div></body></html>"""


# ── W3C PROV-JSON ────────────────────────────────────────────────────────────

def _q(kind: str, ident: Any) -> str:
    return f"em:{kind}/" + re.sub(r"[^A-Za-z0-9._-]+", "_", str(ident))


def to_prov(record: dict) -> dict:
    """The trace as PROV-JSON: signals, statements and belief versions are
    entities; receiving, reviewing and folding are activities; sources, people
    and etchmem itself are agents."""
    b = record["belief"]
    entity: dict[str, dict] = {}
    activity: dict[str, dict] = {}
    agent: dict[str, dict] = {_q("agent", "etchmem"): {
        "prov:type": "prov:SoftwareAgent",
        "em:version": record["system"]["version"], "em:config": record["system"]["config"]}}
    rel: dict[str, dict[str, dict]] = {k: {} for k in (
        "wasAttributedTo", "wasDerivedFrom", "wasGeneratedBy", "wasAssociatedWith", "used")}
    n = 0

    def link(kind: str, **body) -> None:
        nonlocal n
        n += 1
        rel[kind][f"_:r{n}"] = body

    def who(name: str) -> str:
        key = _q("agent", name)
        agent.setdefault(key, {"prov:type": ("prov:Person" if name.startswith("maintainer:")
                                             else "prov:SoftwareAgent"), "em:name": name})
        return key

    for s in record["signals"]:
        sid = _q("signal", s["id"])
        entity[sid] = {"prov:type": "em:Signal", "em:source": s["source"],
                       "em:sourceRecord": s["source_record_id"],
                       "prov:generatedAtTime": _iso8601(s["received_at"]),
                       "em:occurredAt": _iso8601(s["occurred_at"])}
        link("wasAttributedTo", **{"prov:entity": sid, "prov:agent": who(s["source"])})
    for c in record["claims"]:
        cid = _q("statement", c["id"])
        entity[cid] = {"prov:type": "em:Statement", "em:value": c["value"],
                       "em:polarity": c["polarity"], "em:standing": c["review"]["state"],
                       "prov:generatedAtTime": _iso8601(c["created_at"])}
        for sid in c["evidence_signal_ids"]:
            link("wasDerivedFrom", **{"prov:generatedEntity": cid,
                                      "prov:usedEntity": _q("signal", sid)})
        r = c["review"]
        if r["decided_at"]:
            aid = _q("review", c["id"])
            activity[aid] = {"prov:type": "em:Review", "em:decision": r["state"],
                             "em:note": r["note"], "prov:endTime": _iso8601(r["decided_at"])}
            link("used", **{"prov:activity": aid, "prov:entity": cid})
            link("wasAssociatedWith", **{"prov:activity": aid,
                                         "prov:agent": who(r["decided_by"] or "policy")})
    previous = None
    in_force = [_q("statement", c["id"]) for c in record["claims"] if c["in_force"]]
    for v in record["versions"]:
        vid = _q("belief", f"{b['id']}@v{v['version']}")
        entity[vid] = {"prov:type": "em:BeliefVersion", "em:subject": b["entity_name"],
                       "em:property": b["property"], "em:value": v["current_value"],
                       "em:status": v["status"], "em:confidence": v["confidence"],
                       "prov:generatedAtTime": _iso8601(v["created_at"])}
        aid = _q("fold", f"{b['id']}@v{v['version']}")
        activity[aid] = {"prov:type": "em:Consolidation", "prov:endTime": _iso8601(v["created_at"])}
        link("wasGeneratedBy", **{"prov:entity": vid, "prov:activity": aid})
        link("wasAssociatedWith", **{"prov:activity": aid, "prov:agent": _q("agent", "etchmem")})
        if previous:
            link("wasDerivedFrom", **{"prov:generatedEntity": vid, "prov:usedEntity": previous,
                                      "prov:type": "prov:Revision"})
        previous = vid
    if previous:
        for cid in in_force:
            link("wasDerivedFrom", **{"prov:generatedEntity": previous, "prov:usedEntity": cid})
    for a in record["actions"]:
        if a["action"] not in ("train", "retire", "confirm"):
            continue
        aid = _q("action", a["id"])
        activity[aid] = {"prov:type": f"em:{a['action'].capitalize()}",
                         "prov:endTime": _iso8601(a["at"])}
        link("wasAssociatedWith", **{"prov:activity": aid, "prov:agent": who(a["actor"])})
    return {"prefix": {"em": "urn:etchmem:", "prov": "http://www.w3.org/ns/prov#"},
            "entity": entity, "activity": activity, "agent": agent,
            **{k: v for k, v in rel.items() if v},
            "em:digest": record["digest"], "em:generatedAt": _iso8601(record["generated_at"])}
