"""
MCP interface — the seven tools an agent needs, and nothing it does not.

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

What an agent sees is decided by its key: the collections it was granted in
agents.yaml, approved knowledge only. Its deposits are stamped with its own
scope and writer name. Operations (sleep, export, stats, dossier, history,
review, erasure) are REST-only on purpose: an agent should not be able to
delete memory or run operations by mistake.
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
        "which beliefs it worked from and how it ended with `report_usage`. You see only approved "
        "knowledge in the collections you were granted; a belief marked contested is "
        "an open question, not a fact."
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
