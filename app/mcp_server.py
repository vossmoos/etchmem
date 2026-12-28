"""
MCP interface — what an agent needs for a task, every read REST has, and no
operation that changes what is published.

Mounted into the FastAPI app at /mcp and /v1/mcp (streamable HTTP, stateless,
JSON responses), so one process serves both REST and MCP. Point any MCP client
at:

    http://<host>:<port>/v1/mcp          Authorization: Bearer <agent key>

Tools:
  brief      — the complete instructions this agent may use (load at task start)
  recall     — search knowledge by wording (+ time-travel via as_of)
  know       — every belief about one subject
  associate  — beliefs for a phrase, their subjects, and what those connect to
  remember   — deposit something worth keeping
  record     — deposit what happened (passive capture), for later consolidation
  report_usage — say which beliefs a task worked from and how it ended

Reads open to every key (narrowed to what the key may see):
  etches     — every belief matching filters, across subjects
  values     — values of properties compared by meaning, or the closest to a text
  search     — what is known about a topic, grouped by subject
  catalogue  — how much is known per collection, scope, kind and property
  changes    — belief changes after a point in time
  whoami     — what the calling key is and what it reads and writes

Reads for the admin key or a UI token only (ADMIN_TOOLS; an agent key is
refused and does not see them listed):
  items, belief_history, dossier, trace, signal, context   one belief or signal
  drafts, usage, scope_history, scope_diff                 review and change log
  activity, config, erasures, stats                        operations

What an agent sees is decided by its key: the collections it was granted in
agents.yaml, published knowledge only. Its deposits are stamped with its own
scope and writer name. Whatever changes knowledge or runs an operation
(publish, discard, retire, train, restore, sleep, export, erasure) is REST-only
on purpose: an agent cannot approve its own knowledge or delete memory.
"""
from __future__ import annotations

from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from app import access

mcp = FastMCP(
    "etchmem",
    instructions=(
        "etchmem is your organisation's governed memory. At the start of a task call "
        "`brief` for the instructions that apply to you: it is complete, so follow it. "
        "Use `recall` to search what is known by wording, `know` for everything about "
        "one named subject, and `associate` when you cannot name the subject. Deposit "
        "facts, decisions and outcomes worth keeping with `remember`; deposit what "
        "happened (a transcript, a tool result) with `record`. When a task ends, say "
        "which beliefs it worked from and how it ended with `report_usage`. `etches` lists "
        "every belief of a kind across subjects, `values` the values of one property or "
        "the closest in meaning to a text, `search` what is known about a topic. You see "
        "only published knowledge in the collections you were granted; a belief marked "
        "contested is an open question, not a fact."
    ),
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",       # final path is where main.py mounts it: /mcp
    # The SDK's DNS-rebinding check only admits Host: localhost, which rejects
    # in-cluster clients calling the service name (421). etchmem is not exposed
    # to browsers, so the check is off.
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


def _svc():
    from app.main import get_service  # lazy: avoids a circular import

    return get_service()


def _reader(collection=None, kind=None):
    """The read filter of the calling key (see app.access)."""
    p = access.current()
    if p.is_admin and collection is None and kind is None:
        return None
    return access.access_for(p, collection, kind)


def _deposit(capture: str, data, source, scope, extract_mode, metadata, occurred_at, context,
             context_parent, source_record_id, actor) -> dict[str, Any]:
    from fastapi import HTTPException

    from app.main import deposit_as
    try:
        source, scope, actor = deposit_as(access.current(), source, scope, actor)
    except HTTPException as e:
        return {"stored": False, "status": "refused", "error": e.detail}
    svc = _svc()
    sig_id, stored, parsed = svc.remember(
        data=data, source=source, scope=scope, extract_mode=extract_mode, metadata=metadata,
        occurred_at=occurred_at, context=context, context_parent=context_parent,
        source_record_id=source_record_id, actor=actor, capture=capture)
    status = "new" if stored else ("erased" if svc.was_erased(sig_id) else "duplicate")
    return {"id": sig_id, "stored": stored, "status": status, "scope": scope, "source": source,
            "occurred_at": parsed, "occurred_at_declared": bool(parsed)}


@mcp.tool()
def brief(
    collection: str | list[str] | None = None,
    include_experience: bool = False,
    scope: str | list[str] | None = None,
    subject: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """The complete set of instructions that apply to you: rules written by a
    maintainer and rules learned from experience that a person approved.

    Call it once at the start of a task and follow it. It is exhaustive, not a
    search: nothing is left out for ranking badly. `text` is the brief as plain
    text; `sections` the same per subject, each item with its `origin`
    (maintainer or learned) and how many `signals` support it. `version`
    names the version of the knowledge you read: quote it when you report what
    you worked from. Give `run_id` (your id for this task) and the brief is
    recorded as used by that run; report how the run ended with `report_usage`.
    `include_experience` adds what worked and what failed. `collection`,
    `scope` and `subject` narrow it."""
    p = access.current()
    kinds = ("instruction", "experience") if include_experience else ("instruction",)
    reader = access.access_for(p, collection) if (p.is_agent or collection) else None
    return _svc().brief(access=reader, kinds=kinds, scope=scope, subject=subject,
                        run_id=None if p.preview else run_id, agent=p.actor)


@mcp.tool()
def report_usage(
    run_id: str,
    beliefs: list[str] | None = None,
    outcome: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Say which knowledge a task worked from and how it ended.

    `run_id` is your id for the task (the same one you gave `brief`, if you
    did). `beliefs` are the ids of what you actually relied on: `id` of a
    `recall` or `know` result, `item_id` or `etch_id` of a brief item.
    `outcome` is how the task ended, in one word: `success`, `failure`, or
    your own. Call it again for the same run to add beliefs or set the outcome.
    People use this to see which knowledge is behind good and bad results."""
    p = access.current()
    if p.preview:
        return {"error": "a preview is read-only"}
    try:
        return _svc().report_usage(run_id=run_id, agent=p.actor, beliefs=beliefs or [],
                                   outcome=outcome, note=note)
    except ValueError as e:
        return {"error": str(e)}


@mcp.tool()
def recall(
    query: str,
    scope: str | list[str] | None = None,
    top_k: int = 5,
    collection: str | list[str] | None = None,
    kind: str | list[str] | None = None,
    include_signals: bool = True,
    as_of: str | None = None,
    as_of_basis: Literal["ingest", "event"] = "ingest",
    quotes: Literal["ref", "full"] = "full",
    source: str | None = None,
    include_etches: bool = True,
) -> list[dict[str, Any]]:
    """Search knowledge by wording: consolidated beliefs, optionally blended with
    fresh raw signals you are allowed to see.

    Each belief has `kind` (fact, instruction, experience), `status` (settled or
    contested), `confidence`, `details` (the wording) and a `quote`: who said
    it, in which source record, when, and an excerpt of the original text.
    quotes='ref' keeps the excerpt only where a belief has no wording, for
    shorter replies. `collection` and `kind` narrow the search. Pass an
    ISO-8601 `as_of` for time-travel: what was believed at that moment?
    include_etches=False searches raw signals only (with `source`, the texts
    one writer deposited)."""
    results = _svc().recall(
        query=query, scope=scope, source=source, top_k=top_k,
        include_signals=include_signals, as_of=as_of, as_of_basis=as_of_basis,
        quotes=quotes, include_etches=include_etches, access=_reader(collection, kind))
    return [r.model_dump() for r in results]


@mcp.tool()
def know(
    ref: str,
    scope: str | list[str] | None = None,
    entity_type: str | None = None,
    collection: str | list[str] | None = None,
    as_of: str | None = None,
    as_of_basis: Literal["ingest", "event"] = "ingest",
    quotes: Literal["ref", "full"] = "full",
) -> dict[str, Any]:
    """EVERY belief about one subject — exhaustive, unlike `recall`.

    Use this when the question is "what do we know about X". `recall` ranks by
    wording and returns top_k, so a fact can be missing without you being able
    to tell. `ref` is an entity id ('product_msm_0808') or a surface name
    ('MSM-0808'). `as_of` (ISO-8601) gives the beliefs as they stood then. Each
    belief has `details` (the wording) and a `quote` (who said it, which source
    record, when, and an excerpt of the original text)."""
    facts = _svc().know(ref, as_of=as_of, entity_type=entity_type,
                        as_of_basis=as_of_basis, scope=scope, quotes=quotes,
                        access=_reader(collection))
    if facts is None:
        return {"error": f"no entity matching {ref!r}", "etches": []}
    return facts.model_dump()


@mcp.tool()
def associate(
    query: str,
    scope: str | list[str] | None = None,
    top_k: int = 5,
    hops: int = 1,
    collection: str | list[str] | None = None,
    as_of: str | None = None,
    min_score: float = 0.15,
    as_of_basis: Literal["ingest", "event"] = "ingest",
) -> dict[str, Any]:
    """What the memory holds for a phrase — beliefs, their subjects, and the
    connected nodes.

    Use when you do NOT already know which entity you are asking about.
    `recall` ranks beliefs by wording; this also returns every fact about each
    matched subject and follows declared relations one hop, so a fault reached
    by wording leads to the part that fixes it, which wording alone never
    would."""
    return _svc().associate(query=query, scope=scope, top_k=top_k, hops=hops,
                            as_of=as_of, min_score=min_score, as_of_basis=as_of_basis,
                            access=_reader(collection)).model_dump()


@mcp.tool()
def remember(
    data: str,
    scope: str | None = None,
    source: str | None = None,
    extract_mode: Literal["immediate", "deferred"] = "deferred",
    occurred_at: str | float | None = None,
    context: str | None = None,
    context_parent: str | None = None,
    source_record_id: str | None = None,
    actor: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deposit something worth keeping: a fact, a decision, an outcome, a lesson.

    Write it as it was said; the memory extracts and consolidates it. With an
    agent key, `scope` and `source` are yours and need not be given. A rule or
    lesson you deposit may wait for a person's approval before any agent sees
    it. `occurred_at` = when it actually happened (ISO-8601 or epoch seconds),
    defaulting to now — always set it for historical records. `context` = the
    conversation it was said in (a thread, a ticket's comments, a meeting) and
    `context_parent` the one around it (the channel). `source_record_id` = the
    record it came from in its source system; `actor` = the person you act for,
    e.g. {"user": "anna@acme.com"}. 'immediate' extract_mode skips batching for
    urgent facts."""
    return _deposit("remember", data, source, scope, extract_mode, metadata, occurred_at,
                    context, context_parent, source_record_id, actor)


@mcp.tool()
def record(
    data: str,
    scope: str | None = None,
    source: str | None = None,
    occurred_at: str | float | None = None,
    context: str | None = None,
    context_parent: str | None = None,
    source_record_id: str | None = None,
    actor: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deposit what happened, without claiming it is worth remembering: a
    conversation turn, a tool result, an outcome.

    The raw text is never shown to other readers. Facts found in it are
    consolidated like any others, but one that only recorded signals support
    waits until it is seen again or a person approves it. Use `remember` for
    what you already know matters. Parameters as for `remember`."""
    return _deposit("record", data, source, scope, "deferred", metadata, occurred_at,
                    context, context_parent, source_record_id, actor)


# ── reads open to every key ──────────────────────────────────────────────────

@mcp.tool()
def etches(
    scope: str | list[str] | None = None,
    property: str | list[str] | None = None,
    entity_type: str | list[str] | None = None,
    status: str | None = None,
    min_confidence: float | None = None,
    collection: str | list[str] | None = None,
    kind: str | list[str] | None = None,
    limit: int = 100,
    offset: int = 0,
    items: bool = False,
    occurred_from: str | float | None = None,
    occurred_to: str | float | None = None,
    sort: str = "updated",
) -> dict[str, Any]:
    """EVERY belief matching the filters, across subjects — exhaustive, not
    ranked. Use it for "every known fault of every product": name the
    `property` (and `scope`, `entity_type`, `kind`, `collection` to narrow).
    Newest first; page with `offset` until `offset + count >= total`.

    For a timeline ("what happened at these companies last quarter"): set
    `items=true` so each entry of a list comes back on its own, give
    `occurred_from` / `occurred_to` (ISO-8601 or epoch seconds) and
    `sort="occurred"`. Each belief carries `occurred_at`, when it happened."""
    try:
        return _svc().etches(scope=scope, property=property, entity_type=entity_type,
                             status=status, min_confidence=min_confidence, limit=limit,
                             offset=offset, access=_reader(collection, kind), items=items,
                             occurred_from=occurred_from, occurred_to=occurred_to,
                             sort=sort).model_dump()
    except ValueError as e:
        return {"error": str(e)}


@mcp.tool()
def values(
    scope: str | list[str] | None = None,
    property: str | list[str] | None = None,
    entity: str | None = None,
    q: str | None = None,
    collection: str | list[str] | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Single values of properties compared by meaning (rules, lessons,
    patterns). Without `q`: every value matching `scope` / `property` /
    `entity`, newest first. With `q`: the values closest in meaning to that
    text, e.g. the lessons that fit the situation at hand. Each value carries
    its evidence and what it contradicts."""
    return _svc().values(scope=scope, property=property, entity=entity, q=q, limit=limit,
                         offset=offset, active_only=True,
                         access=_reader(collection)).model_dump()


@mcp.tool()
def search(
    q: str = "",
    collection: str | list[str] | None = None,
    kind: str | list[str] | None = None,
    scope: str | list[str] | None = None,
    property: str | list[str] | None = None,
    entity_type: str | list[str] | None = None,
    status: str | None = None,
    origin: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """What is known about a topic, grouped by subject: found by words and by
    meaning, narrowed by collection, kind, scope, property, subject type,
    status (`contested`) and origin (`maintainer` | `learned`). Without `q` it
    lists everything the filters allow. `facets` count the whole match."""
    return _svc().search(q, access=_reader(collection), scope=scope, kinds=access._names(kind),
                         properties=access._names(property),
                         entity_types=access._names(entity_type), status=status,
                         origin=origin, limit=limit, offset=offset)


@mcp.tool()
def catalogue(collection: str | list[str] | None = None) -> dict[str, Any]:
    """How much is known: per collection, per scope, per kind and per property.
    Use it to see what there is to ask about."""
    return _svc().catalogue(access=_reader(collection))


@mcp.tool()
def changes(
    since: str,
    collection: str | list[str] | None = None,
    kind: str | list[str] | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Every belief change after `since` (ISO-8601 or epoch seconds), newest
    first: what you would have to re-read to be up to date."""
    from app.service import parse_timestamp

    ts = parse_timestamp(since)
    if ts is None:
        return {"error": "since: ISO-8601 time or epoch seconds"}
    return _svc().changes(ts, access=_reader(collection, kind),
                          limit=max(1, min(int(limit), 2000)))


@mcp.tool()
def whoami() -> dict[str, Any]:
    """What the calling key is (admin, UI token or agent) and, for an agent,
    which collections it reads and where it writes."""
    from app.configstream import stream

    p = access.current()
    out: dict[str, Any] = {"kind": p.kind, "name": p.name, "preview": p.preview,
                           "config": stream.current().version}
    if p.is_agent:
        out.update(reads=list(p.agent.reads), writes=p.agent.to_dict()["writes"])
    return out


# ── reads for the admin key or a UI token ────────────────────────────────────

ADMIN_TOOLS = frozenset({
    "items", "belief_history", "dossier", "trace", "signal", "context",
    "drafts", "usage", "scope_history", "scope_diff",
    "activity", "config", "erasures", "stats"})
_REFUSED = {"error": "this key may not do that"}


def _is_admin() -> bool:
    return access.current().is_admin


def _found(out, what: str, ref: str) -> dict[str, Any]:
    if out is None:
        return {"error": f"unknown {what}: {ref}"}
    return out.model_dump() if hasattr(out, "model_dump") else out


@mcp.tool()
def items(etch_id: str) -> dict[str, Any]:
    """The items of a list belief: each a belief of its own, with its content,
    state, confidence, version and the drafts waiting for it."""
    if not _is_admin():
        return _REFUSED
    return _found(_svc().items(etch_id), "belief", etch_id)


@mcp.tool()
def belief_history(etch_id: str) -> dict[str, Any]:
    """The versions of one belief, or of one item of a list, oldest first:
    what it said, when it changed, and when the fact behind it became true."""
    if not _is_admin():
        return _REFUSED
    versions = _svc().history(etch_id)
    if versions is None:
        return {"error": f"unknown belief: {etch_id}"}
    return {"etch_id": etch_id, "versions": versions}


@mcp.tool()
def dossier(etch_id: str) -> dict[str, Any]:
    """Why a belief says what it says: the belief, its versions, the claims
    behind it and the source signals those came from."""
    if not _is_admin():
        return _REFUSED
    return _found(_svc().dossier(etch_id), "belief", etch_id)


@mcp.tool()
def trace(etch_id: str) -> dict[str, Any]:
    """The whole story of one belief as one record: what is published, every
    statement about it (also drafts and discarded ones), the signals behind
    them, every decision and every version, with a SHA-256 digest."""
    if not _is_admin():
        return _REFUSED
    return _found(_svc().trace(etch_id, by=access.current().actor), "belief", etch_id)


@mcp.tool()
def signal(signal_id: str) -> dict[str, Any]:
    """What one deposited signal became: its status, the conversation it was
    read in, the subjects it was found to be about, and the claims taken
    from it."""
    if not _is_admin():
        return _REFUSED
    return _found(_svc().signal(signal_id), "signal", signal_id)


@mcp.tool()
def context(context_id: str) -> dict[str, Any]:
    """One conversation: what it has been about, and its signals in the order
    they were said."""
    if not _is_admin():
        return _REFUSED
    return _found(_svc().context(context_id), "context", context_id)


@mcp.tool()
def drafts(
    type: str | list[str] | None = None,
    collection: str | list[str] | None = None,
    kind: str | list[str] | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """What waits for a person: drafts (`candidate`), beliefs that could not be
    settled (`contested`), contradicting values (`conflict`) and beliefs not
    confirmed lately (`stale`). `type="discarded"` lists what was discarded or
    retired, newest first. Reading only: publishing and discarding are REST."""
    if not _is_admin():
        return _REFUSED
    return _svc().inbox(access=_reader(collection), kinds=access._names(kind),
                        types=access._names(type), limit=limit)


@mcp.tool()
def usage(
    etch_id: str | None = None,
    run_id: str | None = None,
    agent: str | None = None,
    outcome: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Runs, newest first, with the beliefs each used and the version of each
    scope at the time. `etch_id` narrows to the runs that used one belief and
    adds a summary by outcome."""
    if not _is_admin():
        return _REFUSED
    return _svc().usage(etch_id=etch_id, run_id=run_id, agent=agent, outcome=outcome,
                        limit=max(1, min(int(limit), 1000)), offset=max(0, int(offset)))


@mcp.tool()
def scope_history(scope: str | None = None, since: str | None = None,
                  limit: int = 50) -> dict[str, Any]:
    """Without `scope`: the current version of every scope. With it: every
    change to what that scope publishes, newest first. `since` (ISO-8601 or
    epoch seconds) keeps the changes from that time on and adds `base`, the
    version that was current just before it."""
    from app.service import parse_timestamp

    if not _is_admin():
        return _REFUSED
    ts = parse_timestamp(since) if since else None
    if since and ts is None:
        return {"error": "since: ISO-8601 time or epoch seconds"}
    return _svc().scope_versions(scope, limit=max(1, min(int(limit), 1000)), since=ts)


@mcp.tool()
def scope_diff(scope: str, from_version: int, to_version: int | None = None) -> dict[str, Any]:
    """What differs in a scope between two of its versions (`to_version`
    defaults to the current one): beliefs and list items added, changed and
    retired, each as it stood before and after."""
    if not _is_admin():
        return _REFUSED
    out = _svc().compare_versions(scope, from_version, to_version)
    return out if out is not None else {"error": "no such version of this scope"}


@mcp.tool()
def activity(limit: int = 200, offset: int = 0) -> dict[str, Any]:
    """What was trained, published, discarded, retired or downloaded, and
    which configuration loaded or was refused. Ids and counts, no knowledge
    text."""
    if not _is_admin():
        return _REFUSED
    return _svc().activity(limit=max(1, min(int(limit), 1000)), offset=max(0, int(offset)))


@mcp.tool()
def config() -> dict[str, Any]:
    """The configuration in force: its version and source, collections, agents
    (never their keys), vocabulary and how each scope validates."""
    if not _is_admin():
        return _REFUSED
    return _svc().config_info()


@mcp.tool()
def erasures() -> dict[str, Any]:
    """Every erasure performed: id, time, reason and counts. No personal data."""
    if not _is_admin():
        return _REFUSED
    return {"erasures": _svc().stores.right.erasures()}


@mcp.tool()
def stats() -> dict[str, Any]:
    """Queue depths and counts: signals, claims, entities, beliefs, contested."""
    if not _is_admin():
        return _REFUSED
    return _svc().stats()


async def _list_tools():
    """An agent key is shown only the tools it may call."""
    tools = await mcp.list_tools()
    if _is_admin():
        return tools
    return [t for t in tools if t.name not in ADMIN_TOOLS]


mcp._mcp_server.list_tools()(_list_tools)
