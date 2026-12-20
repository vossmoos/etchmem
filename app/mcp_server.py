"""
MCP interface — the same operations as the REST API, exposed as MCP *tools*.

Mounted into the FastAPI app at /mcp (streamable HTTP, stateless, JSON
responses), so one process serves both REST and MCP. Point any MCP client at:

    http://<host>:<port>/mcp

Tools:
  remember      — deposit a raw signal
  recall        — semantic recall over etches (+ time-travel via as_of)
  sleep         — run one worker tick now (batch → extract → fold)
  know          — every belief about one subject
  etches        — every belief matching filters (scope, property, entity type...)
  export        — dump all etches to JSON files
  stats         — queue depths + counts
  etch_history  — version timeline of one etch
  dossier       — full provenance of one etch: versions, claims, raw signals
  signal        — one signal: its status, what it is about, the claims from it
  context       — one conversation: what it has been about, its signals in order

Reads take `scope` as one scope or a list (any of them). Erasure (`forget`) is
REST-only on purpose: an agent should not be able to delete memory by mistake.
"""
from __future__ import annotations

import asyncio
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

mcp = FastMCP(
    "etchmem",
    instructions=(
        "etchmem is a knowledge consolidation engine: deposit raw experience "
        "with `remember`, let the pipeline fold it into consolidated, versioned "
        "beliefs (etches), and query them with `recall` (ranked by wording), `know` "
        "(one subject, exhaustive) or `etches` (filtered by scope, property and "
        "entity type, exhaustive). Use `sleep` to force "
        "a consolidation tick, `stats` for queue depths, `etch_history` for "
        "the version timeline of one belief, `dossier` for why the system believes it, "
        "`signal` for what one deposited signal became."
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


@mcp.tool()
def remember(
    data: str,
    source: str,
    scope: str,
    extract_mode: Literal["immediate", "deferred"] = "deferred",
    metadata: dict[str, Any] | None = None,
    occurred_at: str | float | None = None,
    context: str | None = None,
    context_parent: str | None = None,
    source_record_id: str | None = None,
    actor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deposit a raw signal (call note, tool output, email, decision...).
    `source` = who produced it (e.g. 'agent-33'); `scope` = domain tag
    (e.g. 'sales'). 'immediate' extract_mode skips batching for urgent facts.
    `occurred_at` = when the fact actually happened (ISO-8601 or epoch
    seconds), defaulting to now — always set it for historical records, or
    they all arrive dated today and cannot be ordered against each other.
    `context` = the conversation it was said in (a thread, a ticket's comments, a
    meeting) and `context_parent` the one around it (the channel): it is then read
    with what that conversation has been about. `source_record_id` = the record
    it came from in its source system; `actor` = who deposited it."""
    svc = _svc()
    sig_id, stored, parsed = svc.remember(
        data=data, source=source, scope=scope,
        extract_mode=extract_mode, metadata=metadata, occurred_at=occurred_at,
        context=context, context_parent=context_parent,
        source_record_id=source_record_id, actor=actor)
    status = "new" if stored else ("erased" if svc.was_erased(sig_id) else "duplicate")
    return {"id": sig_id, "stored": stored, "status": status,
            "occurred_at": parsed, "occurred_at_declared": bool(parsed)}


@mcp.tool()
def recall(
    query: str,
    scope: str | list[str] | None = None,
    source: str | None = None,
    top_k: int = 5,
    include_signals: bool = True,
    as_of: str | None = None,
    as_of_basis: Literal["ingest", "event"] = "ingest",
    quotes: Literal["ref", "full"] = "full",
    writers: list[str] | None = None,
    include_etches: bool = True,
) -> list[dict[str, Any]]:
    """Semantic recall over consolidated beliefs (etches), optionally blended
    with fresh raw signals. include_etches=False searches raw signals only:
    with `source`, the texts one writer deposited (e.g. stored templates). Each belief has `details` (the wording) and a
    `quote`: who said it, in which source record, when, and an excerpt of the
    original text. quotes='ref' keeps the excerpt only where a belief has no
    wording, for shorter replies. Pass an ISO-8601 `as_of` for time-travel: what
    did the system believe at that moment?"""
    results = _svc().recall(
        query=query, scope=scope, source=source, top_k=top_k,
        include_signals=include_signals, as_of=as_of, as_of_basis=as_of_basis,
        quotes=quotes, writers=writers, include_etches=include_etches)
    return [r.model_dump() for r in results]


@mcp.tool()
def associate(
    query: str,
    scope: str | list[str] | None = None,
    top_k: int = 5,
    hops: int = 1,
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
                            as_of=as_of, min_score=min_score,
                            as_of_basis=as_of_basis).model_dump()


@mcp.tool()
def know(
    ref: str,
    as_of: str | None = None,
    entity_type: str | None = None,
    as_of_basis: Literal["ingest", "event"] = "ingest",
    scope: str | list[str] | None = None,
    quotes: Literal["ref", "full"] = "full",
    writers: list[str] | None = None,
) -> dict[str, Any]:
    """EVERY belief about one subject — exhaustive, unlike `recall`.

    recall retrieves by cue and can miss; `know` is direct access to everything
    held about a subject.

    Use this when the question is "what do we know about X". `recall` ranks by
    embedding distance and returns top_k, so a fact can be missing without the
    caller being able to tell. `ref` is an entity id ('product_msm_0808') or a
    surface name ('MSM-0808'). `as_of` (ISO-8601) gives the beliefs as they
    stood then. Each belief has `details` (the wording) and a `quote` (who said
    it, which source record, when, and an excerpt of the original text);
    quotes='ref' keeps the excerpt only where a belief has no wording."""
    facts = _svc().know(ref, as_of=as_of, entity_type=entity_type,
                        as_of_basis=as_of_basis, scope=scope, quotes=quotes,
                        writers=writers)
    if facts is None:
        return {"error": f"no entity matching {ref!r}", "etches": []}
    return facts.model_dump()


@mcp.tool()
def etches(
    scope: str | list[str] | None = None,
    property: str | list[str] | None = None,
    entity_type: str | list[str] | None = None,
    status: Literal["settled", "contested"] | None = None,
    min_confidence: float | None = None,
    limit: int = 500,
    offset: int = 0,
) -> dict[str, Any]:
    """EVERY belief matching the filters — exhaustive, not ranked, across subjects.

    Use this for "all <property> beliefs in <scope>", e.g. every
    incorrect_assumption for one tenant: scope='reportingmonetization',
    property='incorrect_assumption'. `property` and `entity_type` take one name
    or a list. Newest first; `total` counts every match, so page with `offset`
    until offset + count >= total (`limit` is capped at 2000). `recall` ranks by
    wording and cuts at top_k; `know` covers one subject; this filters."""
    return _svc().etches(scope=scope, property=property, entity_type=entity_type,
                         status=status, min_confidence=min_confidence,
                         limit=limit, offset=offset).model_dump()


@mcp.tool()
def values(
    scope: str | list[str] | None = None,
    property: str | list[str] | None = None,
    entity: str | None = None,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Single values of properties that hold many values compared by meaning.

    Without `q`: every value matching the filters, newest first, e.g. all
    values of one property for one tenant: scope='acme', property='guideline'.
    With `q`: the values closest in meaning to that text, within the same
    filters. Each value comes with its full wording, how many signals stated it,
    its sources, and the values it contradicts (`conflicts`): memory does not
    pick a winner between those, you do. `entity` narrows to one subject."""
    return _svc().values(scope=scope, property=property, entity=entity, q=q,
                         limit=limit, offset=offset).model_dump()


@mcp.tool()
async def sleep() -> dict[str, int]:
    """Run one full pipeline tick now: batch (dedup) → extract (claims) →
    fold (etches). Returns counts of work done."""
    # In a worker thread, never on the server's event loop: the pipeline makes blocking LLM
    # calls (pydantic-ai run_sync), which fail with "this event loop is already running" on a
    # running loop, and the server would answer nothing until the tick ended.
    return await asyncio.to_thread(_svc().sleep)


@mcp.tool()
def export() -> dict[str, Any]:
    """Export all consolidated etches to JSON files; returns the export
    directory and the etches themselves."""
    export_dir, etches = _svc().export()
    return {"export_dir": export_dir, "count": len(etches),
            "etches": [e.model_dump() for e in etches]}


@mcp.tool()
def stats() -> dict[str, Any]:
    """Queue depths and counts: signals by status, claims, entities, etches,
    contested beliefs, known scopes."""
    return _svc().stats()


@mcp.tool()
def etch_history(etch_id: str) -> dict[str, Any]:
    """Version timeline of one etch (id format: '<entity_id>::<property>') —
    every belief change with narrative, confidence and triggering claims."""
    return {"etch_id": etch_id, "versions": _svc().history(etch_id)}


@mcp.tool()
def dossier(etch_id: str) -> dict[str, Any]:
    """Why the system believes something: the etch, its version timeline, the
    claims that formed it (values, polarity, corroboration, sources) and the raw
    signals behind them. Raw signals are withheld when claims anonymization is on
    (`signals_omitted`). Id format: '<entity_id>::<property>'."""
    d = _svc().dossier(etch_id)
    if d is None:
        return {"error": f"unknown etch {etch_id!r}"}
    return d.model_dump()


@mcp.tool()
def signal(signal_id: str) -> dict[str, Any]:
    """What one deposited signal became: its pipeline status (new, batched,
    extracted), the subjects it was found to be about (`metadata.subjects`, with
    the words that refer to each and why), and every claim extracted from it.
    Use the id `remember` returned."""
    s = _svc().signal(signal_id)
    if s is None:
        return {"error": f"unknown signal {signal_id!r}"}
    return s.model_dump()


@mcp.tool()
def context(context_id: str) -> dict[str, Any]:
    """One conversation as recorded (the id you passed as `context` or
    `context_parent`): what it has been about (`focus`, most recent first) and its
    signals in the order they were said."""
    return _svc().context(context_id).model_dump()
