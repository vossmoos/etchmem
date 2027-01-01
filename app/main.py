"""
FastAPI application for etchmem-server.

The API lives under /v1 (the unprefixed paths below still answer, as before).

For agents (an agent key, or an admin key):

  POST /v1/remember          — deposit a raw signal (capture: remember | record)
  POST /v1/recall            — semantic recall over beliefs (+ time-travel via as_of)
  POST /v1/associate         — beliefs for a phrase, their subjects, connected nodes
  GET  /v1/entity/{ref}/etches — every belief about one subject
  GET  /v1/etches            — every belief matching filters (scope, property, kind...)
  GET  /v1/values            — single values of `match: meaning` properties
  GET  /v1/brief             — the complete instructions a reader may use, versioned
  GET  /v1/whoami            — who this key is and what it may read and write
  GET  /v1/health            — liveness + active config (never needs a key)

For people and operations (an admin key or a UI token):

  GET  /v1/catalogue         — how much is known per collection, scope, kind, property
  GET  /v1/inbox             — what waits for a person: drafts, disputes, stale beliefs
  POST /v1/review/{claim_id} — publish (approve) or discard (reject) one draft
  GET  /v1/history           — every change to what a scope publishes; /diff compares
  POST /v1/history/restore   — publish again what a scope said at an earlier point
  POST /v1/usage             — a run reports the beliefs it worked from and its outcome
  GET  /v1/usage             — runs and what each used
  POST /v1/retire            — take a value out of force
  POST /v1/train             — write knowledge directly, as a maintainer
  GET  /v1/changes           — belief changes since a point in time
  GET  /v1/activity          — who trained, approved, rejected; which configuration loaded
  GET  /v1/config            — the configuration in force (read-only)
  POST /v1/config/reload     — pull the repository (if any) and re-read the folder now
  POST /v1/admin/consolidate — fold restated values, mark contradicting ones (dry run default)
  POST /v1/sleep             — run one worker tick now (batch → extract → fold)
  POST /v1/export            — dump all etches to JSON files
  POST /v1/forget            — erase a subject, source records or signals; returns a report
  GET  /v1/erasures          — erasure tombstones (no personal data)
  GET  /v1/stats             — queue depths + counts
  GET  /v1/etch/{id}/history — version timeline of one etch
  GET  /v1/etch/{id}/dossier — full provenance: etch + versions + claims + signals
  GET  /v1/signal/{id}, /v1/context/{id}
  GET  /ui                   — the console: knowledge, training, inbox, agents, config
  GET  /explorer             — the Beliefs Explorer report page

An MCP interface is mounted at /v1/mcp and /mcp (streamable HTTP): the agent
tools (brief, recall, know, associate, remember, record, report_usage) and
every read REST has, the admin-only ones refused to agent keys. Whatever
changes knowledge or runs an operation is REST-only on purpose: an agent
should not be able to approve its own knowledge or delete memory.

Keys: see app/access.py. With no key of any kind set, etchmem is open.

A single in-process WorkerLoop runs the pipeline on a cadence (no broker).
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query

from app import __version__, access
from app.config import settings
from app.configstream import stream
from app.schemas import (
    AssociateRequest, AssociateResponse, ConsolidateRequest, ConsolidateResponse,
    ContextResponse, DossierResponse, ValueListResponse,
    EtchListResponse, ExportResponse, ForgetRequest, ForgetResponse, HealthResponse,
    HistoryResponse, KnowledgeResponse, RecallRequest, RecallResponse, RememberRequest,
    RememberResponse, RestoreBeliefRequest, RestoreScopeRequest, RetireRequest, ReviewRequest,
    UsageRequest, SignalRecordResponse, SleepResponse,
    StatsResponse, TrainRequest, VersionOut,
)
from app.mcp_server import mcp as mcp_server
from app.service import MemoryService, parse_timestamp
from app.worker import WorkerLoop

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("etchmem")

_service: MemoryService | None = None
_worker: WorkerLoop | None = None

API_PREFIX = "/v1"
# Probes, and the UI pages themselves (they hold no data; their API calls carry the key).
_OPEN_PATHS = {"/health", f"{API_PREFIX}/health", "/", "/ui", "/explorer"}


def get_service() -> MemoryService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return _service


def _on_config(event: str, version: str, problems: list[str]) -> None:
    """Keep a trace of every configuration that loaded or was refused."""
    if _service is None:
        return
    try:
        if event == "loaded":
            # A restart re-reads the same configuration: not worth an entry.
            rows, _ = _service.stores.right.list_activity(limit=100)
            last = next((r for r in rows if r["action"].startswith("config.")), None)
            if last and last["action"] == "config.loaded" and last["target"] == version:
                return
        _service.stores.right.add_activity(
            "config", f"config.{event}", version,
            {"problems": problems[:20]} if problems else {})
    except Exception:
        log.exception("could not record the configuration event")


stream.on_change(_on_config)


async def _follow_config(stop: asyncio.Event) -> None:
    """Pull the configuration repository on its cadence, and notice a changed
    folder even when no request arrives."""
    last_sync = 0.0
    while not stop.is_set():
        try:
            now = asyncio.get_running_loop().time()
            if settings.config_repo and now - last_sync >= max(5.0, settings.config_sync_seconds):
                last_sync = now
                await asyncio.to_thread(stream.sync_git)
            else:
                await asyncio.to_thread(stream.current)
        except Exception:
            log.exception("configuration check failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service, _worker
    if settings.config_repo:
        await asyncio.to_thread(stream.sync_git)
    _service = MemoryService()
    snap = stream.current()
    _on_config("loaded", snap.version, [])
    if settings.worker_enabled:
        _worker = WorkerLoop(_service.get_pipeline())
        _worker.start()
    stop = asyncio.Event()
    follower = asyncio.create_task(_follow_config(stop))
    async with mcp_server.session_manager.run():
        yield
    stop.set()
    await follower
    if _worker:
        await _worker.stop()


class KeyGuard:
    """Pure ASGI middleware: identifies the caller of every HTTP request and
    refuses one without a valid key (when any key is configured). Covers the
    mounted MCP app too. Keys are read per request, so a changed environment
    or configuration takes effect at once."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in _OPEN_PATHS:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        given = headers.get("x-api-key", "")
        auth = headers.get("authorization", "")
        if not given and auth.lower().startswith("bearer "):
            given = auth[7:].strip()
        as_agent = headers.get("x-etchmem-as-agent", "").strip() or None
        principal = access.authenticate(given, as_agent)
        if principal is None:
            unknown = as_agent and access.authenticate(given) is not None
            status = 404 if unknown else 401
            detail = (f"no agent named {as_agent}" if unknown else "missing or invalid API key")
            body = ('{"detail":"%s"}' % detail).encode()
            await send({"type": "http.response.start", "status": status,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"www-authenticate", b"Bearer")]})
            await send({"type": "http.response.body", "body": body})
            return
        token = access.set_current(principal)
        try:
            await self.app(scope, receive, send)
        finally:
            access.reset_current(token)


app = FastAPI(
    title="etchmem-server",
    version=__version__,
    summary="Governed knowledge for AI agents: raw signals → claims → reviewed, versioned beliefs.",
    lifespan=lifespan,
)
app.add_middleware(KeyGuard)

router = APIRouter()


# ── who is calling ───────────────────────────────────────────────────────────

def _admin() -> access.Principal:
    """The caller, who must be an admin or an operator."""
    p = access.current()
    if not p.is_admin:
        raise HTTPException(status_code=403, detail="this key may not do that")
    return p


def _reader(collection=None, kind=None):
    """The read filter for this caller. None = no filter (an admin who names no
    collection and no kind sees everything, exactly as before 0.7)."""
    p = access.current()
    if p.is_admin and collection is None and kind is None:
        return None
    return access.access_for(p, collection, kind)


def deposit_as(p: access.Principal, source: str | None, scope: str | None,
               actor: dict | None) -> tuple[str, str, dict]:
    """Where a deposit goes and who wrote it. An agent's deposits are pinned to
    its own scope and writer name; what it sends for those is not trusted."""
    actor = dict(actor or {})
    if p.is_agent:
        if p.preview:
            raise HTTPException(status_code=403, detail="a preview is read-only")
        a = p.agent
        if not a.can_write:
            raise HTTPException(status_code=403, detail=f"agent {a.name} may not write")
        scope = scope if scope in a.write_scopes else a.write_scope
        return a.write_source, scope, {**actor, "agent": a.name}
    if not source or not scope:
        raise HTTPException(status_code=422, detail="source and scope are required")
    return source, scope, actor


@router.get("/whoami")
def whoami() -> dict:
    """Who this key is, and what it may read and write."""
    p = access.current()
    out = {"kind": p.kind, "name": p.name, "preview": p.preview,
           "config": stream.current().version}
    if p.is_agent:
        out.update(reads=list(p.agent.reads), writes=p.agent.to_dict()["writes"])
    return out


# ── agents: write ────────────────────────────────────────────────────────────

@router.post("/remember", response_model=RememberResponse, status_code=202)
def remember(req: RememberRequest) -> RememberResponse:
    svc = get_service()
    source, scope, actor = deposit_as(access.current(), req.source, req.scope, req.actor)
    sig_id, stored, occurred_at = svc.remember(
        data=req.data, source=source, scope=scope,
        extract_mode=req.extract_mode, metadata=req.metadata,
        occurred_at=req.occurred_at, context=req.context, context_parent=req.context_parent,
        source_record_id=req.source_record_id, actor=actor, capture=req.capture)
    if stored:
        status, message = "new", "Accepted."
    elif svc.was_erased(sig_id):
        status, message = "erased", "Refused: this signal was erased before."
    else:
        status, message = "duplicate", "Already present (idempotent)."
    return RememberResponse(
        id=sig_id, stored=stored, status=status, message=message,
        occurred_at=occurred_at, occurred_at_declared=bool(occurred_at))


# ── agents: read ─────────────────────────────────────────────────────────────

@router.post("/recall", response_model=RecallResponse)
def recall(req: RecallRequest) -> RecallResponse:
    results = get_service().recall(
        query=req.query, scope=req.scope, source=req.source, top_k=req.top_k,
        include_signals=req.include_signals, as_of=req.as_of,
        as_of_basis=req.as_of_basis, quotes=req.quotes, writers=req.writers,
        include_etches=req.include_etches, access=_reader(req.collection, req.kind))
    return RecallResponse(query=req.query, as_of=req.as_of, results=results)


@router.post("/associate", response_model=AssociateResponse)
def associate(req: AssociateRequest) -> AssociateResponse:
    """What the memory holds for a phrase: matching beliefs, their subjects'
    full facts, and the nodes those subjects are connected to."""
    return get_service().associate(
        query=req.query, scope=req.scope, top_k=req.top_k, hops=req.hops,
        as_of=req.as_of, min_score=req.min_score, as_of_basis=req.as_of_basis,
        access=_reader(req.collection))


@router.get("/entity/{ref}/etches", response_model=KnowledgeResponse)
def know(ref: str, as_of: str | None = None,
         entity_type: str | None = None,
         as_of_basis: str = "ingest",
         scope: list[str] | None = Query(default=None),
         quotes: Literal["ref", "full"] = "full",
         writers: list[str] | None = Query(default=None),
         collection: list[str] | None = Query(default=None)) -> KnowledgeResponse:
    """Every belief about one subject — exhaustive, not similarity-ranked.

    `ref` is an entity id (`product_msm_0808`) or a surface name (`MSM-0808`,
    `MSM 0808`), resolved the same way ingestion resolved it. `as_of` gives the
    beliefs as they stood at that time. `scope` repeats or takes a
    comma-separated list: only beliefs in those scopes. Every belief's quote
    carries the source excerpt (default `quotes=full`); `quotes=ref` keeps it only
    where a belief has no wording.
    """
    facts = get_service().know(ref, as_of=as_of, entity_type=entity_type,
                               as_of_basis=as_of_basis, scope=scope, quotes=quotes,
                               writers=writers, access=_reader(collection))
    if facts is None:
        raise HTTPException(status_code=404, detail=f"no entity matching {ref!r}")
    return facts


@router.get("/etches", response_model=EtchListResponse)
def etches(scope: list[str] | None = Query(default=None),
           property: list[str] | None = Query(default=None),
           entity_type: list[str] | None = Query(default=None),
           status: str | None = None,
           min_confidence: float | None = None,
           limit: int = 500, offset: int = 0,
           writers: list[str] | None = Query(default=None),
           collection: list[str] | None = Query(default=None),
           kind: list[str] | None = Query(default=None),
           include_deprecated: bool = False,
           items: bool = False,
           occurred_from: str | None = None,
           occurred_to: str | None = None,
           sort: str = "updated") -> EtchListResponse:
    """Every belief matching the filters — exhaustive, not similarity-ranked.

    `scope`, `property`, `entity_type`, `collection` and `kind` repeat
    (`?property=a&property=b`) or take a comma-separated list. Newest first;
    page with `offset` until `offset + count >= total`.

    `occurred_from` / `occurred_to` (ISO-8601 or epoch seconds, inclusive) keep
    what happened between them, by each belief's `occurred_at`. `items=true`
    returns a list as its items, each with its own date, which is what a
    timeline needs. `sort=occurred` orders by that date, newest first.
    """
    if include_deprecated:
        _admin()
    try:
        return get_service().etches(
            scope=scope, property=property, entity_type=entity_type,
            status=status, min_confidence=min_confidence,
            limit=limit, offset=offset, writers=writers,
            access=_reader(collection, kind),
            include_deprecated=include_deprecated, items=items,
            occurred_from=occurred_from, occurred_to=occurred_to, sort=sort)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/values", response_model=ValueListResponse)
def values(scope: list[str] | None = Query(default=None),
           property: list[str] | None = Query(default=None),
           entity: str | None = None, q: str | None = None,
           limit: int = 100, offset: int = 0, active_only: bool = True,
           writers: list[str] | None = Query(default=None),
           collection: list[str] | None = Query(default=None)) -> ValueListResponse:
    """Single values of properties compared by meaning (`match: meaning`).

    Without `q`: every value matching `scope` / `property` / `entity`, newest
    first. With `q`: the values closest in meaning to that text, within the
    same filters. Each value carries its evidence and what it contradicts.
    """
    if not active_only:
        _admin()                      # values not in force: held, rejected, retracted
    return get_service().values(scope=scope, property=property, entity=entity, q=q,
                                limit=limit, offset=offset, active_only=active_only,
                                writers=writers, access=_reader(collection))


@router.get("/brief")
def brief(collection: list[str] | None = Query(default=None),
          kind: list[str] | None = Query(default=None),
          scope: list[str] | None = Query(default=None),
          subject: str | None = None, run_id: str | None = None) -> dict:
    """The complete set of instructions the caller may use — exhaustive, not
    ranked, approved values only — grouped by subject, with a `text` ready for
    a prompt. `version` names the version of each scope it was read from
    (`outreach@12`); `digest` changes exactly when the content does. With
    `run_id`, what was handed out is recorded as used by that run.

    `kind` defaults to `instruction`; add `experience` (or `fact`) to include
    those. Load it at the start of a task; use `recall` for everything else."""
    p = access.current()
    kinds = access._names(kind) or ["instruction"]
    reader = access.access_for(p, collection) if (p.is_agent or collection) else None
    return get_service().brief(access=reader, kinds=tuple(kinds), scope=scope, subject=subject,
                               run_id=None if p.preview else run_id, agent=p.actor)


# ── history of what is published ─────────────────────────────────────────────

@router.get("/history")
def history(scope: str | None = None, limit: int = 50, since: str | None = None) -> dict:
    """Without `scope`: the current version of every scope. With it: that
    scope's history, newest first. A scope gets its next version each time its
    published knowledge changes; what changes in one action is one version.

    `since` (ISO-8601 or epoch seconds) keeps the versions from that time on
    and adds `base`, the version that was current just before it: `diff` from
    `base` lists everything that changed since then, `restore` to it undoes it."""
    _admin()
    ts = parse_timestamp(since) if since else None
    if since and ts is None:
        raise HTTPException(status_code=422, detail="since: ISO-8601 time or epoch seconds")
    return get_service().scope_versions(scope, limit=max(1, min(int(limit), 1000)), since=ts)


@router.get("/history/diff")
def history_diff(scope: str, base: int = Query(..., alias="from", ge=0),
                  head: int | None = Query(default=None, alias="to", ge=0)) -> dict:
    """What differs in a scope between two of its versions (`to` defaults to
    the current one): beliefs added, changed and retired, each as it stood
    before and after."""
    _admin()
    out = get_service().compare_versions(scope, base, head)
    if out is None:
        raise HTTPException(status_code=404, detail="no such version of this scope")
    return out


@router.post("/history/restore")
def history_restore(req: RestoreScopeRequest) -> dict:
    """Publish again what a scope said at an earlier version. It becomes the
    next version; nothing in between is lost."""
    p = _admin()
    out = get_service().restore_scope(req.scope, req.version, by=p.actor, note=req.note)
    if out is None:
        raise HTTPException(status_code=404, detail="no such version of this scope")
    return out


# ── usage: which run worked from which knowledge ─────────────────────────────

@router.post("/usage")
def report_usage(req: UsageRequest) -> dict:
    """A run reports the beliefs it worked from and, when known, how it ended.
    Ids and versions only; the run's own data stays with the agent."""
    p = access.current()
    if p.preview:
        raise HTTPException(status_code=403, detail="a preview is read-only")
    return get_service().report_usage(
        run_id=req.run_id, agent=p.actor,
        beliefs=[b if isinstance(b, str) else b.model_dump() for b in req.beliefs],
        outcome=req.outcome, note=req.note)


@router.get("/usage")
def usage(etch_id: str | None = None, run_id: str | None = None, agent: str | None = None,
          outcome: str | None = None, limit: int = 100, offset: int = 0) -> dict:
    """Runs, newest first, with the beliefs each used and the version of each
    scope at the time. `etch_id` narrows to the runs that used one belief (for
    a list: any of its items) and adds a summary by outcome."""
    _admin()
    return get_service().usage(etch_id=etch_id, run_id=run_id, agent=agent, outcome=outcome,
                               limit=max(1, min(int(limit), 1000)), offset=max(0, int(offset)))


@router.get("/catalogue")
def catalogue(collection: list[str] | None = Query(default=None)) -> dict:
    """How much is known: per collection, per scope, per kind and per property."""
    return get_service().catalogue(access=_reader(collection))


@router.get("/changes")
def changes(since: str, limit: int = 200,
            collection: list[str] | None = Query(default=None),
            kind: list[str] | None = Query(default=None)) -> dict:
    """Every belief change after `since` (ISO-8601 or epoch seconds), newest first."""
    ts = parse_timestamp(since)
    if ts is None:
        raise HTTPException(status_code=422, detail="since: ISO-8601 time or epoch seconds")
    return get_service().changes(ts, access=_reader(collection, kind),
                                 limit=max(1, min(int(limit), 2000)))


# ── people: review and training ──────────────────────────────────────────────

@router.get("/inbox")
def inbox(collection: list[str] | None = Query(default=None),
          kind: list[str] | None = Query(default=None),
          type: list[str] | None = Query(default=None),
          limit: int = 200) -> dict:
    """What waits for a person: held values (`candidate`), beliefs the gate could
    not settle (`contested`), contradicting values (`conflict`), and beliefs
    unchanged for too long (`stale`). `type=discarded` lists instead what was
    discarded or retired, newest first, to decide again."""
    _admin()
    return get_service().inbox(access=_reader(collection), kinds=access._names(kind),
                               types=access._names(type), limit=limit)


@router.post("/review/{claim_id}")
def review(claim_id: str, req: ReviewRequest) -> dict:
    """Approve or reject one held value (an inbox item of type `candidate`).
    An approved value joins the belief at once; a rejected one stays out, also
    when it is stated again. A discarded one (inbox `type=discarded`) can be
    approved after all, or moved back to the drafts with `reopen`."""
    p = _admin()
    try:
        out = get_service().review(claim_id, req.decision, by=p.actor, note=req.note)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if out is None:
        raise HTTPException(status_code=404, detail=f"Unknown claim: {claim_id}")
    return out


@router.post("/retire")
def retire(req: RetireRequest) -> dict:
    """Take a value that is in force out of force. Its history stays."""
    p = _admin()
    out = get_service().retire(req.etch_id, req.value, by=p.actor, note=req.note)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {req.etch_id}")
    return out


@router.post("/train")
def train(req: TrainRequest) -> dict:
    """Write knowledge as a maintainer: in force at once, with your name on it.

    `mode: direct` (default) stores one value of one property of one subject
    exactly as given, with no model involved. `mode: text` deposits free text
    that the pipeline reads like any other signal."""
    p = _admin()
    try:
        return get_service().train(
            scope=req.scope, by=p.actor, mode=req.mode, subject=req.subject,
            subject_type=req.subject_type, property=req.property, value=req.value,
            text=req.text, context=req.context)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/confirm")
def confirm(req: RetireRequest) -> dict:
    """Say that a belief still holds (an inbox item of type `stale`). It counts
    as fresh again and the confirmation stays in its history."""
    p = _admin()
    out = get_service().confirm(req.etch_id, by=p.actor, note=req.note)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {req.etch_id}")
    return out


@router.get("/search")
def search(q: str = "", collection: list[str] | None = Query(default=None),
           kind: list[str] | None = Query(default=None),
           scope: list[str] | None = Query(default=None),
           property: list[str] | None = Query(default=None),
           entity_type: list[str] | None = Query(default=None),
           status: str | None = None, origin: str | None = None,
           limit: int = 20, offset: int = 0) -> dict:
    """What is known about a topic, grouped by subject: found by words and by
    meaning, narrowed by collection, kind, scope, property, subject type,
    status (`contested`) and origin (`maintainer` | `learned`). Without `q` it
    lists everything the filters allow. `facets` count the whole match."""
    return get_service().search(
        q, access=_reader(collection), scope=scope, kinds=access._names(kind),
        properties=access._names(property), entity_types=access._names(entity_type),
        status=status, origin=origin, limit=limit, offset=offset)


@router.get("/activity")
def activity(limit: int = 200, offset: int = 0) -> dict:
    """Who trained, approved, rejected or retired what, and which configuration
    loaded or was refused. Ids and counts only, no knowledge text."""
    _admin()
    return get_service().activity(limit=max(1, min(int(limit), 1000)), offset=max(0, offset))


@router.get("/config")
def config() -> dict:
    """The configuration in force: its version and source, collections, agents
    (never their keys), vocabulary. Read-only: change it in the folder or the
    repository."""
    _admin()
    return get_service().config_info()


@router.post("/config/reload")
def config_reload() -> dict:
    """Pull the configuration repository (when one is set) and re-read the
    folder now, instead of waiting for the next check."""
    _admin()
    if settings.config_repo:
        stream.sync_git()
    stream.reload()
    return stream.status()


# ── operations ───────────────────────────────────────────────────────────────

@router.post("/admin/consolidate", response_model=ConsolidateResponse)
def consolidate(req: ConsolidateRequest | None = None) -> ConsolidateResponse:
    """Fold restatements among values compared by meaning and mark the ones that
    contradict. A dry run by default: it reports what it would do."""
    _admin()
    req = req or ConsolidateRequest()
    try:
        return ConsolidateResponse(**get_service().consolidate(
            scope=req.scope, property=req.property, dry_run=req.dry_run,
            max_clusters=req.max_clusters))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/sleep", response_model=SleepResponse)
def sleep() -> SleepResponse:
    _admin()
    try:
        return SleepResponse(**get_service().sleep())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"sleep failed: {exc}") from exc


@router.post("/export", response_model=ExportResponse)
def export() -> ExportResponse:
    _admin()
    export_dir, etches = get_service().export()
    return ExportResponse(export_dir=export_dir, count=len(etches), etches=etches)


@router.post("/forget", response_model=ForgetResponse)
def forget(req: ForgetRequest) -> ForgetResponse:
    """Erase a subject, source records or signals from every layer (GDPR Art. 17).

    Returns the erasure report, which is also kept as a tombstone without
    personal data. Beliefs that lost only part of their evidence are blanked
    at once and re-consolidated from what remains."""
    _admin()
    if not (req.entity or req.source_record_ids or req.signal_ids):
        raise HTTPException(status_code=422,
                            detail="give entity, source_record_ids or signal_ids")
    return get_service().forget(
        entity=req.entity, entity_type=req.entity_type,
        source_record_ids=req.source_record_ids, signal_ids=req.signal_ids,
        reason=req.reason)


@router.get("/erasures")
def erasures() -> dict:
    """Every erasure performed: id, time, reason and counts. No personal data."""
    _admin()
    return {"erasures": get_service().stores.right.erasures()}


@router.post("/etch/{etch_id:path}/restore")
def restore_belief(etch_id: str, req: RestoreBeliefRequest) -> dict:
    """Publish again what one belief, or one item of a list, said at one of its
    versions. It becomes its next version."""
    p = _admin()
    try:
        out = get_service().restore_belief(etch_id, req.version, by=p.actor, note=req.note)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if out is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch or version: {etch_id}")
    return out


@router.get("/etch/{etch_id:path}/items")
def items(etch_id: str) -> dict:
    """The items of a list (a `multi` property): each a belief of its own, with
    its content, state, confidence, version and the drafts waiting for it. An
    item's id works on `history`, `dossier`, `trace` and `report`."""
    _admin()
    out = get_service().items(etch_id)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {etch_id}")
    return out


@router.get("/etch/{etch_id:path}/history", response_model=HistoryResponse)
def history(etch_id: str, writers: list[str] | None = Query(default=None)) -> HistoryResponse:
    _admin()
    versions = get_service().history(etch_id, writers=writers)
    if versions is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {etch_id}")
    return HistoryResponse(etch_id=etch_id, versions=[VersionOut(**v) for v in versions])


@router.get("/etch/{etch_id:path}/dossier", response_model=DossierResponse)
def dossier(etch_id: str, writers: list[str] | None = Query(default=None)) -> DossierResponse:
    _admin()
    d = get_service().dossier(etch_id, writers=writers)
    if d is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {etch_id}")
    return d


@router.get("/etch/{etch_id:path}/trace")
def trace(etch_id: str) -> dict:
    """The whole story of one belief as one record: what is in force, every
    statement about it (also held and rejected ones), the signals behind them,
    every decision and every version, with a SHA-256 digest of the content."""
    p = _admin()
    out = get_service().trace(etch_id, by=p.actor)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {etch_id}")
    return out


@router.get("/etch/{etch_id:path}/report")
def report(etch_id: str, format: Literal["html", "json", "prov"] = "html"):
    """The trace of one belief as a file: `html` (a printable provenance
    record; print it to PDF), `json` (the same record, machine-readable) or
    `prov` (W3C PROV-JSON, for tools that read provenance)."""
    from fastapi.responses import Response

    from app import report as reports
    p = _admin()
    record = get_service().trace(etch_id, by=p.actor)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown etch: {etch_id}")
    get_service()._log(p.actor, "report", etch_id, format=format)
    name = reports.filename(record)
    if format == "html":
        body, media, ext = reports.render_html(record), "text/html; charset=utf-8", "html"
    else:
        import json
        data = record if format == "json" else reports.to_prov(record)
        body, media = json.dumps(data, indent=2, default=str), "application/json"
        ext = "json" if format == "json" else "prov.json"
    return Response(body, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="{name}.{ext}"'})


@router.get("/signal/{signal_id}", response_model=SignalRecordResponse)
def signal(signal_id: str) -> SignalRecordResponse:
    _admin()
    s = get_service().signal(signal_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Unknown signal: {signal_id}")
    return s


@router.get("/context/{context_id:path}", response_model=ContextResponse)
def context(context_id: str) -> ContextResponse:
    _admin()
    return get_service().context(context_id)


@router.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    _admin()
    return StatsResponse(**get_service().stats())


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Answered on the event loop itself, not on a worker thread. A probe has to
    get its answer while every worker thread is busy; otherwise a server that is
    only busy is restarted as a dead one. Nothing here waits for memory: the
    configuration is the one check made, as for every authenticated request."""
    svc = get_service()
    snap = stream.current()
    return HealthResponse(
        status="ok", version=__version__,
        embedding_provider=svc.embedder.name, embedding_dim=svc.embedder.dim,
        claim_model=settings.claim_model, etch_model=settings.etch_model,
        worker_enabled=settings.worker_enabled,
        claims_anonymization=settings.claims_anonymization,
        database=svc.stores.engine, auth=access.auth_required(),
        config=snap.version, config_mode=snap.mode, config_error=list(stream.error))


# The versioned API, and the original unprefixed paths for existing clients.
app.include_router(router, prefix=API_PREFIX)
app.include_router(router, include_in_schema=False)


# ── UI: the console and the Beliefs Explorer (static pages; they hold no data) ──
if settings.ui_enabled:
    from pathlib import Path

    from fastapi.responses import FileResponse

    _STATIC = Path(__file__).parent / "static"

    @app.get("/", include_in_schema=False)
    def root():
        from fastapi.responses import RedirectResponse
        return RedirectResponse("ui")

    @app.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(_STATIC / "console.html", media_type="text/html")

    @app.get("/explorer", include_in_schema=False)
    def explorer() -> FileResponse:
        return FileResponse(_STATIC / "explorer.html", media_type="text/html")


# MCP interface (tools over streamable HTTP) — one process, both protocols.
_mcp_app = mcp_server.streamable_http_app()
app.mount(f"{API_PREFIX}/mcp", _mcp_app)
app.mount("/mcp", _mcp_app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port)
