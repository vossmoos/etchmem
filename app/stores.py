"""
Stores — two layers of memory, on PostgreSQL + pgvector or embedded DuckDB.

  LeftStore
      signals : raw deposits (status lifecycle: new→batched→extracted)
      claims  : structured assertions extracted from signals (corroboration-aware)

  RightStore
      entities      : canonical entity registry (+ aliases, embedding)
      etches        : current belief per (entity, property)  [HEAD]
      etch_versions : immutable snapshots of every belief change
      erasures      : tombstones of erasure requests (no personal data)

The engine comes from `app.db`: Postgres when ETCHMEM_DATABASE_URL is set (one
database, optionally one schema per instance), else two DuckDB files in
ETCHMEM_DATA_DIR. SQL is written once with `?` placeholders and the tokens
`app.db` renders. Semantic search orders by cosine distance, which pgvector's
HNSW index serves. A per-store lock keeps one connection safe to share across
the API process and the worker task.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from app.db import Db, connect
from app.hashing import content_hash
from app.text import normalize_value

# Signal status lifecycle (the in-process "queue" contract).
S_NEW = "new"
S_BATCHED = "batched"
S_EXTRACTED = "extracted"

# Claim status.
C_NEW = "new"
C_CONSOLIDATED = "consolidated"

# What an erased belief version reads afterwards.
ERASED = "[erased]"

# Whether a belief is in force. Separate from `status` (settled / contested),
# which says how well it is known.
E_APPROVED = "approved"
E_DEPRECATED = "deprecated"            # no approved value left; kept for its history

# Review state of one claim (a value of one subject and property).
R_CANDIDATE = "candidate"              # held: proposed, not used
R_APPROVED = "approved"
R_REJECTED = "rejected"                # remembered: the same value stays out

# Why a held value waits (claim_reviews.reason).
WAIT_PERSON = "person"                 # its review setting asks for a person
WAIT_EVIDENCE = "evidence"             # too little evidence yet; rechecked as more arrives
WAIT_DISPUTED = "disputed"             # validation could not settle it against what is published
WAIT_REOPENED = "reopened"             # discarded earlier, stated again often enough

# Content key of a list item that was stated by its name alone.
NAME_ONLY = "="


# ── Row dataclasses ──────────────────────────────────────────────────────────

@dataclass
class Signal:
    id: str
    content: str
    source: str
    scope: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    # When the fact actually happened, as declared by the caller. 0.0 = not
    # declared, in which case `event_at` falls back to ingest time. Kept apart
    # from created_at so the audit trail still shows when we received it.
    occurred_at: float = 0.0
    expires_at: float = 0.0
    status: str = S_NEW
    extract_mode: str = "deferred"          # "immediate" | "deferred"
    canonical_id: str | None = None         # representative signal for its dup cluster
    embedding: list[float] | None = None
    # Where it was said, as the client addresses it: the conversation (a Slack
    # thread, a ticket's comments, a meeting) and the one around it (the channel).
    # Plain ids from the client; etchmem never interprets them.
    context_id: str | None = None
    context_parent: str | None = None
    # The record this signal came from in its source system (e.g.
    # "zendesk:ticket:123"), so a deletion there can be followed here.
    source_record_id: str | None = None
    # Who deposited it: the agent and, when known, the person it acted for.
    actor: dict[str, Any] = field(default_factory=dict)

    @property
    def event_at(self) -> float:
        """When this signal's content happened: declared time, else ingest."""
        return self.occurred_at or self.created_at


@dataclass
class Claim:
    id: str
    entity_id: str
    entity_name: str
    property: str
    value: str
    value_norm: str
    polarity: str = "asserted"              # "asserted" | "negated"
    # When the fact became true, as last stated. Repeats of one statement merge
    # into one claim: `event_time` keeps the newest date (what the gate's
    # recency rule needs), `first_event_time` the earliest (since when).
    event_time: float = 0.0
    first_event_time: float = 0.0
    # The same two, counting only a date that was given: read from the text or
    # declared on the signal. `event_time` falls back to when the signal
    # arrived, which orders statements well but is not when anything happened.
    # 0.0 = no statement of this claim carried a date.
    dated_time: float = 0.0
    first_dated_time: float = 0.0
    ingest_time: float = 0.0
    sources: list[str] = field(default_factory=list)
    evidence_signal_ids: list[str] = field(default_factory=list)
    corroboration_count: int = 1
    confidence: float = 0.5
    value_entity_id: str | None = None      # set when `property` is a relation
    # Full wording behind the label in `value`, for properties declared
    # `detail: true`. Not part of the claim's identity.
    detail: str | None = None
    scope: str | None = None
    status: str = C_NEW
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class Entity:
    id: str
    name: str
    type: str
    aliases: list[str] = field(default_factory=list)
    scope: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    embedding: list[float] | None = None


@dataclass
class Etch:
    id: str                                  # entity_id::property
    entity_id: str
    entity_name: str
    property: str
    current_value: str
    status: str                              # "settled" | "contested"
    confidence: float
    narrative: str
    version: int
    scope: str | None = None
    source: str | None = None
    claim_ids: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    embedding: list[float] | None = None
    # Set when `property` is a declared relation: the entity this belief points
    # at. Turns the etch from an edge into a literal into a real graph edge.
    value_entity_id: str | None = None
    # [{"value": label, "detail": full wording}], for `detail: true` properties.
    # `current_value` stays the label(s); this carries the wording.
    details: list[dict] = field(default_factory=list)
    # What the confidence rests on: {"signals", "sources": [{source, trust,
    # signals}], "max_trust"}. Computed at fold time with the trust declared then.
    evidence: dict = field(default_factory=dict)
    # One entry per value ever asserted for this (entity, property), heaviest
    # first: [{"value", "weight", "active", "last_asserted_at", "retracted_at"}].
    # A retracted value is not deleted: it stays here with a low weight, so the
    # memory knows both that it is no longer valid and that it once was.
    values: list[dict] = field(default_factory=list)
    state: str = E_APPROVED
    # Set on an item of a list (`multi`) property: the list it belongs to
    # (entity_id::property), the item's key (its normalised name) and its name.
    # An item is a belief of its own: `current_value` is its content.
    parent_id: str | None = None
    item_key: str | None = None
    item_name: str | None = None
    # When what the belief says happened, by the dates on the statements in
    # force for its current value: the earliest (`occurred_at`, since when it
    # holds) and the latest (`last_occurred_at`, when it was last stated to).
    # 0.0 = not known. A list spans its items.
    occurred_at: float = 0.0
    last_occurred_at: float = 0.0
    # The same span over the statements that carried a date of their own (read
    # from the text or declared on the signal). 0.0 = none did: `occurred_at`
    # is then only when the signals arrived.
    dated_at: float = 0.0
    last_dated_at: float = 0.0


@dataclass
class Hit:
    id: str
    content: str
    similarity: float
    row: dict[str, Any]


def occurred_span(claims: Sequence[Claim], value: str | None = None) -> tuple[float, float]:
    """When what a belief says happened: the earliest and the latest date on
    the statements that assert it. `value` narrows to the statements of that
    value (the current one of a single belief); when none carries it, as after
    a resolver reworded it, every asserting statement counts. (0.0, 0.0) = no
    dated statement."""
    asserted = _asserting(claims, value)
    timed = [c for c in asserted if c.event_time]
    if not timed:
        return 0.0, 0.0
    return (min(c.first_event_time or c.event_time for c in timed),
            max(c.event_time for c in timed))


def dated_span(claims: Sequence[Claim], value: str | None = None) -> tuple[float, float]:
    """`occurred_span` over the statements that carried a date of their own:
    read from the text or declared on the signal. A statement dated only by
    when its signal arrived does not count. (0.0, 0.0) = none carried a date."""
    dated = [c for c in _asserting(claims, value) if c.dated_time]
    if not dated:
        return 0.0, 0.0
    return (min(c.first_dated_time or c.dated_time for c in dated),
            max(c.dated_time for c in dated))


def _asserting(claims: Sequence[Claim], value: str | None) -> list[Claim]:
    """The statements that assert a belief: those of `value` when one is given
    and any statement carries it, else every asserting statement."""
    asserted = [c for c in claims if c.polarity == "asserted"]
    if value is not None:
        wanted = normalize_value(value)
        asserted = [c for c in asserted
                    if wanted in (c.value_norm, normalize_value(c.detail or ""))] or asserted
    return asserted


def _newest(*times: float | None) -> float:
    """The latest of the times that are known (0.0 and None are not)."""
    known = [t for t in times if t]
    return max(known) if known else 0.0


def _earliest(*times: float | None) -> float:
    known = [t for t in times if t]
    return min(known) if known else 0.0


def _j(x: Any) -> str:
    return json.dumps(x)


def _u(s: str | None, default: Any) -> Any:
    return json.loads(s) if s else default


def _vec(v: Any) -> list[float] | None:
    """An embedding as read back: a list from DuckDB, pgvector text from Postgres."""
    if v is None:
        return None
    if isinstance(v, str):
        return [float(x) for x in json.loads(v)]
    return [float(x) for x in v]


def _open(db: Db | str, dim: int | None) -> Db:
    if isinstance(db, Db):
        return db
    if dim is None:
        raise TypeError("a DuckDB path needs the embedding dimension")
    return connect(database_url=None, path=db, dim=dim)


def _in(column: str, values: Sequence[Any]) -> tuple[str, list[Any]]:
    """`column IN (?, ...)`, or a clause that matches nothing for an empty list."""
    if not values:
        return "1 = 0", []
    return f"{column} IN ({', '.join('?' * len(values))})", list(values)


def value_id(entity_id: str, prop: str, value_norm: str) -> str:
    """Identity of one value of one (subject, property)."""
    return content_hash(f"{entity_id}\x00{prop}\x00{value_norm}")


def item_id(parent_id: str, key: str) -> str:
    """Id of one item of a list: the list's id and the item's name, readable.

    A name that does not survive as a slug, or is long, also carries a short
    hash, so two different names never share an id."""
    from app.text import slugify
    slug = slugify(key)
    if slug != key.replace(" ", "_") or len(slug) > 64:
        slug = f"{slug[:56]}-{content_hash(key)[:6]}"
    return f"{parent_id}::{slug}"


def content_key(name: str, content: str | None) -> str:
    """What an item says, for comparing two statements of it. An item stated by
    its name alone, or whose content repeats its name, has the same key."""
    from app.text import normalize_value
    key = normalize_value(content or "")
    return key if key and key != normalize_value(name or "") else NAME_ONLY


def pair_sig(a_text: str, b_text: str) -> str:
    """Fingerprint of two wordings that were judged against each other."""
    return content_hash("\x00".join(sorted((a_text or "", b_text or ""))))[:16]


def scope_clause(column: str, scope: str | Sequence[str] | None) -> tuple[str | None, list[Any]]:
    """Filter by one scope or any of several. None = every scope; [] = none."""
    if scope is None:
        return None, []
    if isinstance(scope, str):
        return (f"{column} = ?", [scope]) if scope else (None, [])
    return _in(column, list(scope))


_SIGNAL_COLS = """id, content, source, scope, metadata, embedding, created_at,
                 occurred_at, expires_at, status, extract_mode, canonical_id,
                 context_id, context_parent, source_record_id, actor"""
_N_SIGNAL_COLS = len(_SIGNAL_COLS.split(","))
_CLAIM_COLS = """id, entity_id, entity_name, property, value, value_norm,
                polarity, event_time, ingest_time, sources,
                evidence_signal_ids, corroboration_count, confidence, scope,
                status, created_at, updated_at, value_entity_id, detail, first_event_time,
                dated_time, first_dated_time"""

_ETCH_COLS = """id, entity_id, entity_name, property, current_value, status,
                confidence, narrative, version, scope, source, claim_ids,
                source_ids, created_at, updated_at, embedding, value_entity_id,
                details, evidence, value_weights, state, parent_id, item_key,
                item_name, occurred_at, last_occurred_at, dated_at, last_dated_at"""

# List items live in the same table as the beliefs they belong to; every read
# of "the beliefs" leaves them out.
_TOP = "parent_id IS NULL"
_ENTITY_COLS = "id, name, type, aliases, scope, created_at, updated_at, embedding"


# ── Left store ───────────────────────────────────────────────────────────────

class LeftStore:
    def __init__(self, db: Db | str, dim: int | None = None) -> None:
        # A path (with its dim) opens a DuckDB file, as before the engine choice.
        self._db = _open(db, dim)
        self._lock = self._db.lock
        self._init_schema()

    def _x(self, sql: str, params: Sequence[Any] = ()):
        return self._db.execute(sql, params)

    def _init_schema(self) -> None:
        with self._lock:
            self._x("""
                CREATE TABLE IF NOT EXISTS signals (
                    id            VARCHAR PRIMARY KEY,
                    content       VARCHAR,
                    source        VARCHAR,
                    scope         VARCHAR,
                    metadata      VARCHAR,
                    embedding     {VECTOR},
                    created_at    {DOUBLE},
                    occurred_at   {DOUBLE},
                    expires_at    {DOUBLE},
                    status        VARCHAR,
                    extract_mode  VARCHAR,
                    canonical_id  VARCHAR,
                    context_id    VARCHAR,
                    context_parent VARCHAR,
                    source_record_id VARCHAR,
                    actor         VARCHAR
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS claims (
                    id                  VARCHAR PRIMARY KEY,
                    entity_id           VARCHAR,
                    entity_name         VARCHAR,
                    property            VARCHAR,
                    value               VARCHAR,
                    value_norm          VARCHAR,
                    polarity            VARCHAR,
                    event_time          {DOUBLE},
                    ingest_time         {DOUBLE},
                    sources             VARCHAR,
                    evidence_signal_ids VARCHAR,
                    corroboration_count INTEGER,
                    confidence          {DOUBLE},
                    value_entity_id     VARCHAR,
                    detail              VARCHAR,
                    scope               VARCHAR,
                    status              VARCHAR,
                    created_at          {DOUBLE},
                    updated_at          {DOUBLE},
                    first_event_time    {DOUBLE},
                    dated_time          {DOUBLE},
                    first_dated_time    {DOUBLE}
                )""")
            self._migrate()
            for sql in (
                "CREATE INDEX IF NOT EXISTS signals_status_idx ON signals (status)",
                "CREATE INDEX IF NOT EXISTS signals_canonical_idx ON signals (canonical_id)",
                "CREATE INDEX IF NOT EXISTS signals_record_idx ON signals (source_record_id)",
                "CREATE INDEX IF NOT EXISTS claims_pair_idx ON claims (entity_id, property)",
                "CREATE INDEX IF NOT EXISTS claims_status_idx ON claims (status)",
            ):
                self._x(sql)
            self._db.check_vector_dim("signals", "embedding")
            self._db.vector_index("signals", "embedding")

    def _migrate(self) -> None:
        """Additive migrations for databases created by an earlier version.

        Called with the lock held. Adding occurred_at to an existing signals
        table backfills it from created_at, which preserves the old behaviour
        exactly: undeclared event time means ingest time.
        """
        cols = self._db.columns("signals")
        if "occurred_at" not in cols:
            self._x("ALTER TABLE signals ADD COLUMN occurred_at {DOUBLE}")
            self._x("UPDATE signals SET occurred_at = created_at WHERE occurred_at IS NULL")
        for col in ("context_id", "context_parent", "source_record_id", "actor"):
            if col not in cols:
                self._x(f"ALTER TABLE signals ADD COLUMN {col} VARCHAR")
        ccols = self._db.columns("claims")
        for col in ("value_entity_id", "detail"):
            if col not in ccols:
                self._x(f"ALTER TABLE claims ADD COLUMN {col} VARCHAR")
        if "first_event_time" not in ccols:
            # Older claims kept only the newest date of a repeated statement.
            self._x("ALTER TABLE claims ADD COLUMN first_event_time {DOUBLE}")
            self._x("UPDATE claims SET first_event_time = event_time "
                    "WHERE first_event_time IS NULL")
        # Statements written before the given dates were kept apart. A time is
        # a date that was given unless it is exactly when a signal without a
        # declared date arrived: that is where an undated statement got its time.
        self.dated_missing = "dated_time" not in ccols
        if self.dated_missing:
            for col in ("dated_time", "first_dated_time"):
                self._x(f"ALTER TABLE claims ADD COLUMN {col} {{DOUBLE}}")
            # Set-based, as anti-joins: one pass over each table however large.
            arrived = ("EXISTS (SELECT 1 FROM signals s WHERE s.created_at = claims.{col} "
                       "AND COALESCE(s.occurred_at, 0) = 0)")
            self._x("UPDATE claims SET dated_time = 0, first_dated_time = 0")
            for target, col in (("dated_time", "event_time"),
                                ("first_dated_time", "first_event_time")):
                self._x(f"UPDATE claims SET {target} = {col} "
                        f"WHERE COALESCE({col}, 0) <> 0 AND NOT {arrived.format(col=col)}")
            # One given date among several statements is both its first and its newest.
            self._x("UPDATE claims SET dated_time = first_dated_time "
                    "WHERE dated_time = 0 AND first_dated_time <> 0")
            self._x("UPDATE claims SET first_dated_time = dated_time "
                    "WHERE first_dated_time = 0 AND dated_time <> 0")

    # ── signals ──────────────────────────────────────────────────────────

    def add_signal(self, sig: Signal) -> bool:
        with self._lock:
            if self._x("SELECT 1 FROM signals WHERE id = ?", [sig.id]).fetchone():
                return False
            self._x(
                """
                INSERT INTO signals (id, content, source, scope, metadata, embedding,
                    created_at, occurred_at, expires_at, status, extract_mode,
                    canonical_id, context_id, context_parent, source_record_id,
                    actor)
                VALUES (?, ?, ?, ?, ?, {VEC}, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [sig.id, sig.content, sig.source, sig.scope, _j(sig.metadata),
                 self._db.vec(sig.embedding), sig.created_at, sig.occurred_at,
                 sig.expires_at, sig.status, sig.extract_mode, sig.canonical_id,
                 sig.context_id, sig.context_parent, sig.source_record_id,
                 _j(sig.actor)],
            )
            return True

    def signals_by_status(self, status: str) -> list[Signal]:
        with self._lock:
            rows = self._x(
                f"""SELECT {_SIGNAL_COLS}
                   FROM signals WHERE status = ? ORDER BY created_at""",
                [status],
            ).fetchall()
        return [self._row_to_signal(r) for r in rows]

    def signals_with_canonical(self, canonical_id: str) -> list[Signal]:
        with self._lock:
            rows = self._x(
                f"""SELECT {_SIGNAL_COLS}
                   FROM signals WHERE canonical_id = ?""",
                [canonical_id],
            ).fetchall()
        return [self._row_to_signal(r) for r in rows]

    def set_signal_status(self, ids: list[str], status: str) -> None:
        if not ids:
            return
        with self._lock:
            self._db.executemany(
                "UPDATE signals SET status = ? WHERE id = ?",
                [[status, i] for i in ids],
            )

    def set_canonical(self, signal_id: str, canonical_id: str, status: str) -> None:
        with self._lock:
            self._x(
                "UPDATE signals SET canonical_id = ?, status = ? WHERE id = ?",
                [canonical_id, status, signal_id],
            )

    def search_signals(self, qvec, top_k, scope=None, source=None) -> list[Hit]:
        clauses, params = ["embedding IS NOT NULL"], []
        sc, sp = scope_clause("scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        if source:
            clauses.append("source = ?"); params.append(source)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._x(
                f"""SELECT id, content, source, scope, created_at, metadata,
                           {{DIST:embedding}} AS dist
                    FROM signals WHERE {where} ORDER BY dist LIMIT ?""",
                [self._db.vec(qvec), *params, top_k],
            ).fetchall()
        return [Hit(r[0], r[1], 1.0 - float(r[6]),
                    {"source": r[2], "scope": r[3], "created_at": r[4],
                     "metadata": _u(r[5], {})}) for r in rows]

    def expire(self, now: float | None = None) -> int:
        now = now or time.time()
        with self._lock:
            before = self._x("SELECT count(*) FROM signals").fetchone()[0]
            self._x("DELETE FROM signals WHERE expires_at > 0 AND expires_at < ?", [now])
            after = self._x("SELECT count(*) FROM signals").fetchone()[0]
        return int(before - after)

    # ── claims ───────────────────────────────────────────────────────────

    def upsert_claim(self, claim: Claim) -> None:
        """Insert a claim, or merge corroboration into an existing one."""
        with self._lock:
            existing = self._x(
                """SELECT sources, evidence_signal_ids, corroboration_count, event_time,
                          detail, first_event_time, dated_time, first_dated_time
                   FROM claims WHERE id = ?""", [claim.id]).fetchone()
            if existing:
                sources = sorted(set(_u(existing[0], []) + claim.sources))
                evidence = sorted(set(_u(existing[1], []) + claim.evidence_signal_ids))
                count = len(evidence)
                event_time = max(existing[3] or 0.0, claim.event_time)
                first = min(t for t in (existing[5] or existing[3], claim.first_event_time
                                        or claim.event_time, event_time) if t)
                # Same label, possibly new wording: the newest wording wins. An
                # older signal arriving late never overwrites a newer detail.
                detail = existing[4]
                if claim.detail and (not detail or claim.event_time >= (existing[3] or 0.0)):
                    detail = claim.detail
                dated = _newest(existing[6], claim.dated_time)
                first_dated = _earliest(existing[7], existing[6], claim.first_dated_time,
                                        claim.dated_time)
                self._x(
                    """UPDATE claims SET sources = ?, evidence_signal_ids = ?,
                       corroboration_count = ?, event_time = ?, detail = ?, status = ?,
                       updated_at = ?, first_event_time = ?, dated_time = ?,
                       first_dated_time = ? WHERE id = ?""",
                    [_j(sources), _j(evidence), count, event_time, detail, C_NEW,
                     time.time(), first, dated, first_dated, claim.id])
            else:
                self._x(
                    """INSERT INTO claims (id, entity_id, entity_name, property, value,
                        value_norm, polarity, event_time, ingest_time, sources,
                        evidence_signal_ids, corroboration_count, confidence, scope,
                        status, created_at, updated_at, value_entity_id, detail,
                        first_event_time, dated_time, first_dated_time)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [claim.id, claim.entity_id, claim.entity_name, claim.property,
                     claim.value, claim.value_norm, claim.polarity, claim.event_time,
                     claim.ingest_time, _j(claim.sources), _j(claim.evidence_signal_ids),
                     claim.corroboration_count, claim.confidence, claim.scope,
                     claim.status, claim.created_at, claim.updated_at,
                     claim.value_entity_id, claim.detail,
                     claim.first_event_time or claim.event_time,
                     claim.dated_time or 0.0,
                     _earliest(claim.first_dated_time, claim.dated_time)])

    def pairs_with_new_claims(self) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._x(
                """SELECT DISTINCT entity_id, property FROM claims WHERE status = ?""",
                [C_NEW]).fetchall()
        return [(r[0], r[1]) for r in rows]

    def claims_for_pair(self, entity_id: str, prop: str) -> list[Claim]:
        with self._lock:
            rows = self._x(
                f"""SELECT {_CLAIM_COLS}
                   FROM claims WHERE entity_id = ? AND property = ?""",
                [entity_id, prop]).fetchall()
        return [self._row_to_claim(r) for r in rows]

    def pairs_for_properties(self, properties: Sequence[str],
                             scope: str | Sequence[str] | None = None,
                             ) -> list[tuple[str, str, int]]:
        """(entity_id, property, distinct values) holding claims of these properties."""
        if not properties:
            return []
        clause, params = _in("property", list(properties))
        sc, sp = scope_clause("scope", scope)
        if sc:
            clause += f" AND {sc}"; params.extend(sp)
        with self._lock:
            rows = self._x(
                f"""SELECT entity_id, property, count(DISTINCT value_norm) FROM claims
                    WHERE {clause} AND value_entity_id IS NULL AND polarity = 'asserted'
                    GROUP BY entity_id, property ORDER BY entity_id, property""",
                params).fetchall()
        return [(r[0], r[1], int(r[2])) for r in rows]

    def claims_by_ids(self, ids: list[str]) -> list[Claim]:
        if not ids:
            return []
        clause, params = _in("id", ids)
        with self._lock:
            rows = self._x(f"SELECT {_CLAIM_COLS} FROM claims WHERE {clause}", params).fetchall()
        return [self._row_to_claim(r) for r in rows]

    def signals_by_ids(self, ids: list[str]) -> list[Signal]:
        if not ids:
            return []
        clause, params = _in("id", ids)
        with self._lock:
            rows = self._x(
                f"""SELECT {_SIGNAL_COLS}
                    FROM signals WHERE {clause}
                    ORDER BY created_at""", params).fetchall()
        return [self._row_to_signal(r) for r in rows]

    def signals_in_context(self, *, context_id: str | None = None,
                           context_parent: str | None = None, before: float,
                           since: float = 0.0, limit: int = 5) -> list[Signal]:
        """The latest signals said in one conversation (or around it), before a time.
        Event time orders them: when it was said, not when it arrived."""
        col, val = ("context_id", context_id) if context_id else ("context_parent", context_parent)
        if not val:
            return []
        # Postgres has no float infinity literal in a bound parameter's place
        # here; "no upper bound" is simply a very large timestamp.
        before = min(before, 1e18)
        with self._lock:
            rows = self._x(
                f"""SELECT {_SIGNAL_COLS} FROM signals
                    WHERE {col} = ?
                      AND COALESCE(NULLIF(occurred_at, 0), created_at) < ?
                      AND COALESCE(NULLIF(occurred_at, 0), created_at) >= ?
                    ORDER BY COALESCE(NULLIF(occurred_at, 0), created_at) DESC LIMIT ?""",
                [val, before, since, limit]).fetchall()
        return list(reversed([self._row_to_signal(r) for r in rows]))

    def similar_signals(self, qvec, *, scope: str | None, top_k: int = 10,
                        exclude: str | None = None) -> list[tuple[Signal, float]]:
        """Already-extracted signals most similar to this one (by embedding)."""
        clauses, params = ["embedding IS NOT NULL", "status = 'extracted'"], []
        if scope:
            clauses.append("scope = ?"); params.append(scope)
        if exclude:
            clauses.append("id <> ?"); params.append(exclude)
        with self._lock:
            rows = self._x(
                f"""SELECT {_SIGNAL_COLS}, {{DIST:embedding}} AS dist
                    FROM signals WHERE {' AND '.join(clauses)}
                    ORDER BY dist LIMIT ?""", [self._db.vec(qvec), *params, top_k]).fetchall()
        return [(self._row_to_signal(r[:_N_SIGNAL_COLS]), 1.0 - float(r[_N_SIGNAL_COLS]))
                for r in rows]

    def get_signal(self, signal_id: str) -> Signal | None:
        found = self.signals_by_ids([signal_id])
        return found[0] if found else None

    def claims_for_signal(self, signal_id: str) -> list[Claim]:
        """Every claim this signal is evidence for (including as a duplicate)."""
        with self._lock:
            rows = self._x(
                f"""SELECT {_CLAIM_COLS} FROM claims
                    WHERE evidence_signal_ids LIKE '%' || ? || '%'
                    ORDER BY created_at""", [signal_id]).fetchall()
        return [c for c in (self._row_to_claim(r) for r in rows)
                if signal_id in c.evidence_signal_ids]

    def update_signal_metadata(self, signal_id: str, metadata: dict[str, Any]) -> None:
        with self._lock:
            self._x("UPDATE signals SET metadata = ? WHERE id = ?",
                    [_j(metadata), signal_id])

    def set_claims_status(self, ids: list[str], status: str) -> None:
        if not ids:
            return
        with self._lock:
            self._db.executemany(
                "UPDATE claims SET status = ? WHERE id = ?", [[status, i] for i in ids])

    # ── erasure ──────────────────────────────────────────────────────────

    def signal_ids_for_records(self, record_ids: list[str]) -> list[str]:
        clause, params = _in("source_record_id", record_ids)
        with self._lock:
            rows = self._x(f"SELECT id FROM signals WHERE {clause}", params).fetchall()
        return [r[0] for r in rows]

    def signal_ids_mentioning(self, names: list[str]) -> list[str]:
        """Signals whose raw text contains any of these names (case-insensitive)."""
        names = [n for n in dict.fromkeys(n.strip() for n in names) if len(n) >= 3]
        if not names:
            return []
        # strpos, not LIKE: a name with "_" or "%" must match literally.
        clause = " OR ".join("strpos(lower(content), ?) > 0" for _ in names)
        with self._lock:
            rows = self._x(f"SELECT id FROM signals WHERE {clause}",
                           [n.lower() for n in names]).fetchall()
        return [r[0] for r in rows]

    def claims_about(self, entity_id: str) -> list[Claim]:
        """Claims whose subject or whose value is this entity."""
        with self._lock:
            rows = self._x(
                f"""SELECT {_CLAIM_COLS} FROM claims
                    WHERE entity_id = ? OR value_entity_id = ?""",
                [entity_id, entity_id]).fetchall()
        return [self._row_to_claim(r) for r in rows]

    def claims_citing(self, signal_ids: list[str]) -> list[Claim]:
        """Claims that cite any of these signals as evidence."""
        out: dict[str, Claim] = {}
        for sid in dict.fromkeys(signal_ids):
            for c in self.claims_for_signal(sid):
                out[c.id] = c
        return list(out.values())

    def delete_claims(self, ids: list[str]) -> int:
        if not ids:
            return 0
        clause, params = _in("id", ids)
        with self._lock:
            self._x(f"DELETE FROM claims WHERE {clause}", params)
        return len(ids)

    def replace_claim_evidence(self, claim_id: str, evidence: list[str],
                               sources: list[str]) -> None:
        """What a claim rests on after some of its signals were erased; it will
        be folded again."""
        with self._lock:
            self._x(
                """UPDATE claims SET evidence_signal_ids = ?, sources = ?,
                   corroboration_count = ?, status = ?, updated_at = ?
                   WHERE id = ?""",
                [_j(sorted(evidence)), _j(sorted(sources)), len(evidence),
                 C_NEW, time.time(), claim_id])

    def delete_signals(self, ids: list[str]) -> int:
        if not ids:
            return 0
        clause, params = _in("id", ids)
        with self._lock:
            self._x(f"DELETE FROM signals WHERE {clause}", params)
        return len(ids)

    # ── counts ───────────────────────────────────────────────────────────

    def count_signals(self, status: str | None = None) -> int:
        with self._lock:
            if status:
                return int(self._x(
                    "SELECT count(*) FROM signals WHERE status = ?", [status]).fetchone()[0])
            return int(self._x("SELECT count(*) FROM signals").fetchone()[0])

    def count_claims(self) -> int:
        with self._lock:
            return int(self._x("SELECT count(*) FROM claims").fetchone()[0])

    def scopes(self) -> list[str]:
        with self._lock:
            rows = self._x(
                "SELECT DISTINCT scope FROM signals WHERE scope IS NOT NULL").fetchall()
        return sorted(r[0] for r in rows)

    def sources(self) -> list[str]:
        with self._lock:
            rows = self._x(
                "SELECT DISTINCT source FROM signals WHERE source IS NOT NULL").fetchall()
        return sorted(r[0] for r in rows)

    # ── row mappers ──────────────────────────────────────────────────────

    @staticmethod
    def _row_to_signal(r) -> Signal:
        return Signal(
            id=r[0], content=r[1], source=r[2], scope=r[3], metadata=_u(r[4], {}),
            embedding=_vec(r[5]), created_at=r[6],
            occurred_at=r[7] or 0.0, expires_at=r[8], status=r[9],
            extract_mode=r[10], canonical_id=r[11], context_id=r[12],
            context_parent=r[13], source_record_id=r[14], actor=_u(r[15], {}))

    @staticmethod
    def _row_to_claim(r) -> Claim:
        return Claim(
            id=r[0], entity_id=r[1], entity_name=r[2], property=r[3], value=r[4],
            value_norm=r[5], polarity=r[6], event_time=r[7], ingest_time=r[8],
            sources=_u(r[9], []), evidence_signal_ids=_u(r[10], []),
            corroboration_count=r[11], confidence=r[12], scope=r[13], status=r[14],
            created_at=r[15], updated_at=r[16], value_entity_id=r[17], detail=r[18],
            first_event_time=r[19] or r[7] or 0.0,
            dated_time=r[20] or 0.0, first_dated_time=r[21] or r[20] or 0.0)


# ── Right store ──────────────────────────────────────────────────────────────

class RightStore:
    def __init__(self, db: Db | str, dim: int | None = None) -> None:
        # A path (with its dim) opens a DuckDB file, as before the engine choice.
        self._db = _open(db, dim)
        self._lock = self._db.lock
        # Ids of the beliefs that got a new version, for whoever collects them
        # into a scope version (the pipeline). None = nobody listens.
        self.journal: list[str] | None = None
        self._init_schema()

    def _x(self, sql: str, params: Sequence[Any] = ()):
        return self._db.execute(sql, params)

    def _init_schema(self) -> None:
        with self._lock:
            self._x("""
                CREATE TABLE IF NOT EXISTS entities (
                    id          VARCHAR PRIMARY KEY,
                    name        VARCHAR,
                    type        VARCHAR,
                    aliases     VARCHAR,
                    scope       VARCHAR,
                    created_at  {DOUBLE},
                    updated_at  {DOUBLE},
                    embedding   {VECTOR}
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS etches (
                    id           VARCHAR PRIMARY KEY,
                    entity_id    VARCHAR,
                    entity_name  VARCHAR,
                    property     VARCHAR,
                    current_value VARCHAR,
                    status       VARCHAR,
                    confidence   {DOUBLE},
                    narrative    VARCHAR,
                    version      INTEGER,
                    scope        VARCHAR,
                    source       VARCHAR,
                    claim_ids    VARCHAR,
                    source_ids   VARCHAR,
                    created_at   {DOUBLE},
                    updated_at   {DOUBLE},
                    embedding    {VECTOR},
                    value_entity_id VARCHAR,
                    details      VARCHAR,
                    evidence     VARCHAR,
                    value_weights VARCHAR,
                    state        VARCHAR,
                    parent_id    VARCHAR,
                    item_key     VARCHAR,
                    item_name    VARCHAR,
                    occurred_at  {DOUBLE},
                    last_occurred_at {DOUBLE}
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS claim_reviews (
                    claim_id    VARCHAR PRIMARY KEY,
                    entity_id   VARCHAR,
                    property    VARCHAR,
                    scope       VARCHAR,
                    state       VARCHAR,
                    decided_by  VARCHAR,
                    decided_at  {DOUBLE},
                    note        VARCHAR,
                    created_at  {DOUBLE},
                    reason      VARCHAR
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS activity (
                    id          VARCHAR PRIMARY KEY,
                    happened_at {DOUBLE},
                    actor       VARCHAR,
                    action      VARCHAR,
                    target      VARCHAR,
                    detail      VARCHAR
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS etch_versions (
                    etch_id      VARCHAR,
                    event_at     {DOUBLE},
                    version      INTEGER,
                    current_value VARCHAR,
                    status       VARCHAR,
                    confidence   {DOUBLE},
                    narrative    VARCHAR,
                    triggered_by VARCHAR,
                    created_at   {DOUBLE},
                    details      VARCHAR,
                    evidence     VARCHAR,
                    value_weights VARCHAR,
                    PRIMARY KEY (etch_id, version)
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS context_subjects (
                    context_id    VARCHAR,
                    entity_id     VARCHAR,
                    mentions      INTEGER,
                    last_seen_at  {DOUBLE},
                    PRIMARY KEY (context_id, entity_id)
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS anon_tokens (
                    entity_id   VARCHAR PRIMARY KEY,
                    token       VARCHAR,
                    created_at  {DOUBLE}
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS erasures (
                    id          VARCHAR PRIMARY KEY,
                    created_at  {DOUBLE},
                    reason      VARCHAR,
                    signal_ids  VARCHAR,
                    report      VARCHAR
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS scope_versions (
                    scope       VARCHAR,
                    version     INTEGER,
                    created_at  {DOUBLE},
                    actor       VARCHAR,
                    action      VARCHAR,
                    note        VARCHAR,
                    changes     VARCHAR,
                    PRIMARY KEY (scope, version)
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS usage_runs (
                    id          VARCHAR PRIMARY KEY,
                    run_id      VARCHAR,
                    agent       VARCHAR,
                    started_at  {DOUBLE},
                    updated_at  {DOUBLE},
                    outcome     VARCHAR,
                    note        VARCHAR,
                    versions    VARCHAR
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS usage_beliefs (
                    usage_id    VARCHAR,
                    etch_id     VARCHAR,
                    version     INTEGER,
                    used_at     {DOUBLE},
                    PRIMARY KEY (usage_id, etch_id)
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS value_index (
                    id          VARCHAR PRIMARY KEY,
                    entity_id   VARCHAR,
                    property    VARCHAR,
                    scope       VARCHAR,
                    value       VARCHAR,
                    value_norm  VARCHAR,
                    text        VARCHAR,
                    checked     {DOUBLE},
                    created_at  {DOUBLE},
                    embedding   {VECTOR}
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS value_links (
                    a_id        VARCHAR,
                    b_id        VARCHAR,
                    entity_id   VARCHAR,
                    property    VARCHAR,
                    scope       VARCHAR,
                    kind        VARCHAR,
                    condition   VARCHAR,
                    reason      VARCHAR,
                    sig         VARCHAR,
                    run_id      VARCHAR,
                    created_at  {DOUBLE},
                    PRIMARY KEY (a_id, b_id)
                )""")
            self._x("""
                CREATE TABLE IF NOT EXISTS value_merges (
                    from_id     VARCHAR PRIMARY KEY,
                    into_id     VARCHAR,
                    entity_id   VARCHAR,
                    property    VARCHAR,
                    scope       VARCHAR,
                    from_value  VARCHAR,
                    from_norm   VARCHAR,
                    from_text   VARCHAR,
                    signals     VARCHAR,
                    reason      VARCHAR,
                    run_id      VARCHAR,
                    merged_at   {DOUBLE}
                )""")
            self._migrate()
            for sql in (
                "CREATE INDEX IF NOT EXISTS value_index_set_idx ON value_index (entity_id, property)",
                "CREATE INDEX IF NOT EXISTS value_index_scope_idx ON value_index (scope, property)",
                "CREATE INDEX IF NOT EXISTS value_links_b_idx ON value_links (b_id)",
                "CREATE INDEX IF NOT EXISTS value_merges_into_idx ON value_merges (into_id)",
                "CREATE INDEX IF NOT EXISTS etches_entity_idx ON etches (entity_id)",
                "CREATE INDEX IF NOT EXISTS etches_parent_idx ON etches (parent_id)",
                "CREATE INDEX IF NOT EXISTS usage_beliefs_etch_idx ON usage_beliefs (etch_id)",
                "CREATE INDEX IF NOT EXISTS usage_runs_run_idx ON usage_runs (run_id)",
                "CREATE INDEX IF NOT EXISTS etches_value_entity_idx ON etches (value_entity_id)",
                "CREATE INDEX IF NOT EXISTS etches_scope_idx ON etches (scope)",
                "CREATE INDEX IF NOT EXISTS etches_occurred_idx ON etches (occurred_at)",
                "CREATE INDEX IF NOT EXISTS claim_reviews_pair_idx ON claim_reviews (entity_id, property)",
                "CREATE INDEX IF NOT EXISTS claim_reviews_state_idx ON claim_reviews (state)",
                "CREATE INDEX IF NOT EXISTS activity_at_idx ON activity (happened_at)",
                "CREATE INDEX IF NOT EXISTS etch_versions_at_idx ON etch_versions (created_at)",
            ):
                self._x(sql)
            self._db.check_vector_dim("entities", "embedding")
            self._db.check_vector_dim("etches", "embedding")
            self._db.vector_index("entities", "embedding")
            self._db.vector_index("etches", "embedding")
            self._db.check_vector_dim("value_index", "embedding")
            self._db.vector_index("value_index", "embedding")

    # ── entities ─────────────────────────────────────────────────────────

    def _migrate(self) -> None:
        """Additive migration for right DBs created before relations existed."""
        cols = self._db.columns("etches")
        for col in ("value_entity_id", "details", "evidence", "value_weights", "state",
                    "parent_id", "item_key", "item_name"):
            if col not in cols:
                self._x(f"ALTER TABLE etches ADD COLUMN {col} VARCHAR")
        # Beliefs folded before the dates were kept have none until
        # `Stores.backfill_occurred` reads them from their statements.
        self.occurred_missing = "occurred_at" not in cols
        for col in ("occurred_at", "last_occurred_at"):
            if col not in cols:
                self._x(f"ALTER TABLE etches ADD COLUMN {col} {{DOUBLE}}")
        # The same for the dates that were given: `Stores.backfill_dated`.
        self.dated_missing = "dated_at" not in cols
        for col in ("dated_at", "last_dated_at"):
            if col not in cols:
                self._x(f"ALTER TABLE etches ADD COLUMN {col} {{DOUBLE}}")
        if "reason" not in self._db.columns("claim_reviews"):
            self._x("ALTER TABLE claim_reviews ADD COLUMN reason VARCHAR")
        vcols = self._db.columns("etch_versions")
        for col in ("details", "evidence", "value_weights"):
            if col not in vcols:
                self._x(f"ALTER TABLE etch_versions ADD COLUMN {col} VARCHAR")
        if "event_at" not in vcols:
            # Older rows only know when we learned it. Seeding event_at from
            # created_at makes event-basis time travel degrade to ingest-basis
            # for them rather than returning nothing.
            self._x("ALTER TABLE etch_versions ADD COLUMN event_at {DOUBLE}")
            self._x("UPDATE etch_versions SET event_at = created_at WHERE event_at IS NULL")

    # ── conversation focus ──────────────────────────────────────────────────

    def touch_context(self, context_id: str, entity_ids: list[str], at: float) -> None:
        """These subjects came up in this conversation at this (event) time."""
        if not context_id or not entity_ids:
            return
        with self._lock:
            for eid in dict.fromkeys(entity_ids):
                self._x(
                    """INSERT INTO context_subjects VALUES (?, ?, 1, ?)
                       ON CONFLICT (context_id, entity_id) DO UPDATE SET
                         mentions = context_subjects.mentions + 1,
                         last_seen_at = greatest(context_subjects.last_seen_at, excluded.last_seen_at)""",
                    [context_id, eid, at])

    def context_focus(self, context_id: str, *, since: float = 0.0, before: float | None = None,
                      limit: int = 5) -> list[tuple[Entity, int, float]]:
        """What a conversation has been about: subjects, mentions, last seen —
        most recent first."""
        if not context_id:
            return []
        upper = "AND c.last_seen_at < ?" if before is not None else ""
        params = [context_id, since] + ([before] if before is not None else []) + [limit]
        with self._lock:
            rows = self._x(
                f"""SELECT e.id, e.name, e.type, e.aliases, e.scope, e.created_at, e.updated_at,
                           e.embedding, c.mentions, c.last_seen_at
                    FROM context_subjects c JOIN entities e ON e.id = c.entity_id
                    WHERE c.context_id = ? AND c.last_seen_at >= ? {upper}
                    ORDER BY c.last_seen_at DESC, c.mentions DESC LIMIT ?""", params).fetchall()
        return [(self._row_to_entity(r[:8]), int(r[8]), float(r[9])) for r in rows]

    def etches_referencing(self, entity_id: str) -> list[Etch]:
        """Every belief whose VALUE points at this entity — the reverse edge.

        "Which products list DK-1120 as their fix?" is one indexed lookup here,
        and was a text search before the value became a resolved reference.
        """
        with self._lock:
            rows = self._x(
                f"""SELECT {_ETCH_COLS} FROM etches WHERE value_entity_id = ?
                    ORDER BY entity_name, property""", [entity_id]).fetchall()
        return [self._row_to_etch(r) for r in rows]

    def get_entity(self, entity_id: str) -> Entity | None:
        with self._lock:
            r = self._x(f"SELECT {_ENTITY_COLS} FROM entities WHERE id = ?",
                        [entity_id]).fetchone()
        return self._row_to_entity(r) if r else None

    def find_entity_by_alias(self, alias_norm: str,
                             scope: str | Sequence[str] | None = None) -> Entity | None:
        """Match where the normalized alias appears in the stored alias list,
        optionally only among entities of these scopes."""
        found = self.find_entities_by_alias(alias_norm, scope)
        return found[0] if found else None

    def find_entities_by_alias(self, alias_norm: str,
                               scope: str | Sequence[str] | None = None) -> list[Entity]:
        """Every entity carrying this alias — one per scope it was seen in."""
        clauses, params = ["aliases LIKE '%' || ? || '%'"], [json.dumps(alias_norm)]
        sc, sp = scope_clause("scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        with self._lock:
            rows = self._x(
                f"""SELECT {_ENTITY_COLS} FROM entities WHERE {' AND '.join(clauses)}
                    ORDER BY created_at, id""", params).fetchall()
        return [self._row_to_entity(r) for r in rows if alias_norm in set(_u(r[3], []))]

    def recent_context(self, scope: str | None, *, entities: int = 50,
                       label_properties: set[str] | None = None,
                       labels_per_belief: int = 10, beliefs: int = 30,
                       ) -> tuple[list[str], list[str]]:
        """What the extractor should reuse: recently active subject names, and
        the labels already held for label-like properties, in one scope.

        Returns (entity_names, label_lines) where each label line reads
        "subject · property: label, label". Labels include retracted ones, so
        "we dropped X" can name exactly the X that was asserted.
        """
        where, params = ("WHERE e.scope = ?", [scope]) if scope else ("", [])
        names: list[str] = []
        lines: list[str] = []
        with self._lock:
            if entities > 0:
                names = [r[0] for r in self._x(
                    f"""SELECT n.name, max(e.updated_at) AS m FROM etches e
                        JOIN entities n ON n.id = e.entity_id {where}
                        GROUP BY n.name ORDER BY m DESC LIMIT ?""",
                    [*params, entities]).fetchall()]
            props = sorted(label_properties or ())
            if props and labels_per_belief > 0:
                clause = (f"{where} AND" if where else "WHERE") + \
                    f" e.property IN ({', '.join('?' * len(props))})"
                rows = self._x(
                    f"""SELECT e.entity_name, e.property, e.current_value, e.value_weights
                        FROM etches e {clause} AND e.parent_id IS NULL
                        ORDER BY e.updated_at DESC LIMIT ?""",
                    [*params, *props, beliefs]).fetchall()
                for ent, prop, current, weights in rows:
                    labels = [v["value"] for v in _u(weights, [])] or \
                        [x.strip() for x in (current or "").split(",") if x.strip()]
                    if labels:
                        lines.append(f"{ent} · {prop}: "
                                     + ", ".join(labels[:labels_per_belief]))
        return names, lines

    def search_entities(self, qvec, top_k=5,
                        scope: str | Sequence[str] | None = None) -> list[tuple[Entity, float]]:
        clauses, params = ["embedding IS NOT NULL"], []
        sc, sp = scope_clause("scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        with self._lock:
            rows = self._x(
                f"""SELECT {_ENTITY_COLS}, {{DIST:embedding}} AS dist
                    FROM entities WHERE {' AND '.join(clauses)} ORDER BY dist LIMIT ?""",
                [self._db.vec(qvec), *params, top_k]).fetchall()
        return [(self._row_to_entity(r[:8]), 1.0 - float(r[8])) for r in rows]

    def upsert_entity(self, e: Entity) -> None:
        with self._lock:
            self._x("DELETE FROM entities WHERE id = ?", [e.id])
            self._x(
                """INSERT INTO entities (id, name, type, aliases, scope, created_at,
                    updated_at, embedding)
                    VALUES (?,?,?,?,?,?,?,{VEC})""",
                [e.id, e.name, e.type, _j(e.aliases), e.scope, e.created_at,
                 e.updated_at, self._db.vec(e.embedding)])

    def delete_entity(self, entity_id: str) -> None:
        """An erased subject: the registry row, its pseudonym and where it came up."""
        with self._lock:
            self._x("DELETE FROM entities WHERE id = ?", [entity_id])
            self._x("DELETE FROM anon_tokens WHERE entity_id = ?", [entity_id])
            self._x("DELETE FROM context_subjects WHERE entity_id = ?", [entity_id])

    def count_entities(self) -> int:
        with self._lock:
            return int(self._x("SELECT count(*) FROM entities").fetchone()[0])

    # ── anonymization tokens ─────────────────────────────────────────────

    def get_or_assign_anon_token(self, entity_id: str, label: str) -> str:
        """Return the pseudonym for an entity, assigning the next numbered
        token of its label ([PERSON_3], [COMPANY_1], ...) on first use.
        Persisted, so the same entity always maps to the same token."""
        with self._lock:
            r = self._x(
                "SELECT token FROM anon_tokens WHERE entity_id = ?", [entity_id]).fetchone()
            if r:
                return r[0]
            n = self._x(
                "SELECT count(*) FROM anon_tokens WHERE starts_with(token, ?)",
                [f"[{label}_"]).fetchone()[0]
            token = f"[{label}_{int(n) + 1}]"
            self._x(
                "INSERT INTO anon_tokens (entity_id, token, created_at) VALUES (?,?,?)",
                [entity_id, token, time.time()])
            return token

    # ── etches ───────────────────────────────────────────────────────────

    def get_etch(self, etch_id: str) -> Etch | None:
        with self._lock:
            r = self._x(
                f"""SELECT {_ETCH_COLS}
                   FROM etches WHERE id = ?""", [etch_id]).fetchone()
        return self._row_to_etch(r) if r else None

    def upsert_etch(self, e: Etch) -> None:
        with self._lock:
            self._x("DELETE FROM etches WHERE id = ?", [e.id])
            self._x(
                """INSERT INTO etches (id, entity_id, entity_name, property,
                    current_value, status, confidence, narrative, version, scope,
                    source, claim_ids, source_ids, created_at, updated_at, embedding,
                    value_entity_id, details, evidence, value_weights, state,
                    parent_id, item_key, item_name, occurred_at, last_occurred_at,
                    dated_at, last_dated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,{VEC},?,?,?,?,?,?,?,?,?,?,?,?)""",
                [e.id, e.entity_id, e.entity_name, e.property, e.current_value, e.status,
                 e.confidence, e.narrative, e.version, e.scope, e.source,
                 _j(e.claim_ids), _j(e.source_ids), e.created_at, e.updated_at,
                 self._db.vec(e.embedding), e.value_entity_id, _j(e.details),
                 _j(e.evidence), _j(e.values), e.state or E_APPROVED,
                 e.parent_id, e.item_key, e.item_name,
                 e.occurred_at or None, e.last_occurred_at or None,
                 e.dated_at or None, e.last_dated_at or None])

    def items_of(self, parent_id: str, include_deprecated: bool = True) -> list[Etch]:
        """The items of one list, each a belief of its own, by name."""
        extra = "" if include_deprecated else " AND (state IS NULL OR state <> 'deprecated')"
        with self._lock:
            rows = self._x(
                f"""SELECT {_ETCH_COLS} FROM etches WHERE parent_id = ?{extra}
                    ORDER BY item_name, id""", [parent_id]).fetchall()
        return [self._row_to_etch(r) for r in rows]

    def delete_etch(self, etch_id: str) -> int:
        """A belief and every version of it; for a list, its items too. Returns
        the versions removed."""
        n = 0
        for item in self.items_of(etch_id):
            n += self.delete_etch(item.id)
        with self._lock:
            n += int(self._x("SELECT count(*) FROM etch_versions WHERE etch_id = ?",
                             [etch_id]).fetchone()[0])
            self._x("DELETE FROM etch_versions WHERE etch_id = ?", [etch_id])
            self._x("DELETE FROM etches WHERE id = ?", [etch_id])
        return n

    def redact_versions(self, etch_id: str, note: str) -> int:
        """Blank what every stored version of a belief said, keeping when it
        changed. Returns the number of versions redacted."""
        with self._lock:
            n = int(self._x("SELECT count(*) FROM etch_versions WHERE etch_id = ?",
                            [etch_id]).fetchone()[0])
            self._x(
                """UPDATE etch_versions SET current_value = ?, narrative = ?,
                   details = ?, evidence = ?, value_weights = ?, triggered_by = ?
                   WHERE etch_id = ?""",
                [ERASED, note, _j([]), _j({}), _j([]), _j([]), etch_id])
        return n

    def add_version(self, etch_id, version, value, status, confidence, narrative,
                    triggered_by, created_at, event_at: float | None = None,
                    details: list[dict] | None = None,
                    evidence: dict | None = None,
                    values: list[dict] | None = None) -> None:
        """Snapshot one belief change.

        `created_at` is when we learned it; `event_at` is when the newest fact
        behind it became true. Keeping both is what lets a caller ask either
        "what did we believe in August" or "what was true in August" — which
        are different questions whenever a source reports late.
        """
        if self.journal is not None:
            self.journal.append(etch_id)
        with self._lock:
            self._x("DELETE FROM etch_versions WHERE etch_id = ? AND version = ?",
                    [etch_id, version])
            self._x(
                """INSERT INTO etch_versions (etch_id, version, current_value, status,
                    confidence, narrative, triggered_by, created_at, event_at, details,
                    evidence, value_weights)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                [etch_id, version, value, status, confidence, narrative,
                 _j(triggered_by), created_at, event_at or created_at,
                 _j(details or []), _j(evidence or {}), _j(values or [])])

    def versions(self, etch_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._x(
                """SELECT version, current_value, status, confidence, narrative,
                          triggered_by, created_at, event_at, details, evidence,
                          value_weights
                   FROM etch_versions WHERE etch_id = ? ORDER BY version""",
                [etch_id]).fetchall()
        return [self._row_to_version(r) for r in rows]

    def version_as_of(self, etch_id: str, as_of: float,
                      basis: str = "ingest") -> dict[str, Any] | None:
        """The belief as it stood at `as_of`.

        basis="ingest" (default) — what we BELIEVED then. Answers "what would
            this system have told a customer on that date", which is the
            question an audit or a dispute actually asks.
        basis="event" — what was TRUE then, by the dates on the underlying
            facts. Differs whenever a source reported late: a job change on the
            2nd that reached us on the 15th is invisible to ingest-basis on the
            10th, and visible to event-basis.
        """
        column = "event_at" if basis == "event" else "created_at"
        with self._lock:
            r = self._x(
                f"""SELECT version, current_value, status, confidence, narrative,
                           triggered_by, created_at, event_at, details, evidence,
                           value_weights
                    FROM etch_versions WHERE etch_id = ? AND {column} <= ?
                    ORDER BY {column} DESC, version DESC LIMIT 1""",
                [etch_id, as_of]).fetchone()
        return self._row_to_version(r) if r else None

    def search_etches(self, qvec, top_k, scope=None) -> list[Hit]:
        clauses, params = ["embedding IS NOT NULL", _TOP,
                           "(state IS NULL OR state <> 'deprecated')"], []
        sc, sp = scope_clause("scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._x(
                f"""SELECT id, entity_id, entity_name, property, current_value, status,
                           confidence, narrative, version, scope, source, created_at,
                           updated_at, details, evidence, value_weights,
                           {{DIST:embedding}} AS dist
                    FROM etches WHERE {where} ORDER BY dist LIMIT ?""",
                [self._db.vec(qvec), *params, top_k]).fetchall()
        out = []
        for r in rows:
            out.append(Hit(r[0], r[7], 1.0 - float(r[16]), {
                "entity_id": r[1], "entity_name": r[2], "property": r[3],
                "current_value": r[4], "status": r[5], "confidence": r[6],
                "version": r[8], "scope": r[9], "source": r[10],
                "created_at": r[11], "updated_at": r[12],
                "details": _u(r[13], []), "evidence": _u(r[14], {}),
                "values": _u(r[15], [])}))
        return out

    def etches_for_entity(self, entity_id: str,
                          scope: str | Sequence[str] | None = None,
                          include_deprecated: bool = False,
                          include_items: bool = False) -> list[Etch]:
        """Every belief held about one subject (`include_items`: also the items
        of its lists, each a belief of its own).

        Exhaustive and ordered, unlike `search_etches`, which ranks by
        embedding distance and returns top_k. "What do we know about X" needs
        completeness: a fact whose narrative embeds poorly against the query
        must not silently drop out of the answer.
        """
        clauses, params = ["entity_id = ?"], [entity_id]
        sc, sp = scope_clause("scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        if not include_deprecated:
            clauses.append("(state IS NULL OR state <> 'deprecated')")
        if not include_items:
            clauses.append(_TOP)
        with self._lock:
            rows = self._x(
                f"""SELECT {_ETCH_COLS} FROM etches WHERE {' AND '.join(clauses)}
                    ORDER BY property, id""", params).fetchall()
        return [self._row_to_etch(r) for r in rows]

    def list_etches(self, *, scope: str | Sequence[str] | None = None,
                    properties: list[str] | None = None,
                    entity_types: list[str] | None = None,
                    status: str | None = None,
                    min_confidence: float | None = None,
                    limit: int = 500, offset: int = 0,
                    include_deprecated: bool = False,
                    items: bool = False,
                    occurred_from: float | None = None,
                    occurred_to: float | None = None,
                    sort: str = "updated",
                    ) -> tuple[list[tuple[Etch, str | None]], int]:
        """Beliefs matching plain filters, newest first, with the subject's type.

        Exhaustive within the filters, unlike `search_etches`: "every
        incorrect_assumption in scope X" is a WHERE clause, not a similarity
        ranking, so nothing drops out because its narrative embeds poorly.
        Returns one page and the total match count, for paging.

        `items` returns a list as its items, each a belief of its own, instead
        of as one row. `occurred_from` / `occurred_to` (inclusive) keep the
        beliefs whose `occurred_at` lies between them; a belief without a date
        matches neither. `sort="occurred"` orders by that date, newest first.
        """
        if items:
            has_items = "EXISTS (SELECT 1 FROM etches i WHERE i.parent_id = e.id)"
            clauses = [f"(e.parent_id IS NOT NULL OR NOT {has_items})"]
        else:
            clauses = ["e.parent_id IS NULL"]
        params: list[Any] = []
        if occurred_from is not None:
            clauses.append("e.occurred_at >= ?"); params.append(occurred_from)
        if occurred_to is not None:
            clauses.append("e.occurred_at <= ?"); params.append(occurred_to)
        sc, sp = scope_clause("e.scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        if properties:
            clauses.append(f"e.property IN ({', '.join('?' * len(properties))})")
            params.extend(properties)
        if entity_types:
            clauses.append(f"n.type IN ({', '.join('?' * len(entity_types))})")
            params.extend(entity_types)
        if status:
            clauses.append("e.status = ?"); params.append(status)
        if min_confidence is not None:
            clauses.append("e.confidence >= ?"); params.append(min_confidence)
        if not include_deprecated:
            clauses.append("(e.state IS NULL OR e.state <> 'deprecated')")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cols = ", ".join(f"e.{c.strip()}" for c in _ETCH_COLS.split(","))
        order = ("COALESCE(e.occurred_at, 0) DESC, e.updated_at DESC" if sort == "occurred"
                 else "e.updated_at DESC")
        with self._lock:
            total = int(self._x(
                f"""SELECT count(*) FROM etches e
                    LEFT JOIN entities n ON n.id = e.entity_id {where}""",
                params).fetchone()[0])
            rows = self._x(
                f"""SELECT {cols}, n.type FROM etches e
                    LEFT JOIN entities n ON n.id = e.entity_id {where}
                    ORDER BY {order}, e.id LIMIT ? OFFSET ?""",
                [*params, limit, offset]).fetchall()
        return [(self._row_to_etch(r), r[-1]) for r in rows], total

    def all_etches(self) -> list[Etch]:
        with self._lock:
            rows = self._x(
                f"""SELECT {_ETCH_COLS}
                    FROM etches WHERE (state IS NULL OR state <> 'deprecated') AND {_TOP}
                    ORDER BY updated_at DESC""").fetchall()
        return [self._row_to_etch(r) for r in rows]

    def count_etches(self) -> int:
        with self._lock:
            return int(self._x(
                f"""SELECT count(*) FROM etches
                    WHERE (state IS NULL OR state <> 'deprecated') AND {_TOP}"""
            ).fetchone()[0])

    def count_contested(self) -> int:
        with self._lock:
            return int(self._x(
                f"""SELECT count(*) FROM etches WHERE status = 'contested' AND {_TOP}
                   AND (state IS NULL OR state <> 'deprecated')""").fetchone()[0])

    def contested_etches(self, limit: int = 500) -> list[Etch]:
        with self._lock:
            rows = self._x(
                f"""SELECT {_ETCH_COLS} FROM etches WHERE status = 'contested' AND {_TOP}
                    AND (state IS NULL OR state <> 'deprecated')
                    ORDER BY updated_at DESC LIMIT ?""", [limit]).fetchall()
        return [self._row_to_etch(r) for r in rows]

    def etches_unchanged_since(self, properties: Sequence[str], before: float,
                               limit: int = 500) -> list[Etch]:
        """Beliefs of these properties nobody touched since `before`."""
        if not properties:
            return []
        clause, params = _in("property", list(properties))
        with self._lock:
            rows = self._x(
                f"""SELECT {_ETCH_COLS} FROM etches WHERE {clause} AND updated_at < ?
                    AND {_TOP} AND (state IS NULL OR state <> 'deprecated')
                    ORDER BY updated_at LIMIT ?""", [*params, before, limit]).fetchall()
        return [self._row_to_etch(r) for r in rows]

    def touch_etch(self, etch_id: str, at: float) -> None:
        """A person confirmed this belief still holds: it counts as fresh again."""
        with self._lock:
            self._x("UPDATE etches SET updated_at = ? WHERE id = ?", [at, etch_id])

    def versions_since(self, since: float, limit: int = 500) -> list[dict[str, Any]]:
        """Every belief change recorded after `since`, newest first."""
        with self._lock:
            rows = self._x(
                """SELECT version, current_value, status, confidence, narrative,
                          triggered_by, created_at, event_at, details, evidence,
                          value_weights, etch_id
                   FROM etch_versions WHERE created_at >= ?
                     AND etch_id NOT IN (SELECT id FROM etches WHERE parent_id IS NOT NULL)
                   ORDER BY created_at DESC, version DESC LIMIT ?""",
                [since, limit]).fetchall()
        return [{**self._row_to_version(r), "etch_id": r[11]} for r in rows]

    # ── review: which claims are in force ────────────────────────────────
    # A row exists only for a claim that was held or decided by a person. A
    # claim without a row follows its property's policy.

    _REVIEW_COLS = ("claim_id, entity_id, property, scope, state, decided_by, decided_at, "
                    "note, created_at, reason")

    @staticmethod
    def _row_to_review(r) -> dict[str, Any]:
        return {"claim_id": r[0], "entity_id": r[1], "property": r[2], "scope": r[3],
                "state": r[4], "decided_by": r[5], "decided_at": r[6], "note": r[7],
                "created_at": r[8], "reason": r[9]}

    def reviews_for_pair(self, entity_id: str, prop: str) -> dict[str, dict]:
        with self._lock:
            rows = self._x(
                f"""SELECT {self._REVIEW_COLS} FROM claim_reviews
                    WHERE entity_id = ? AND property = ?""", [entity_id, prop]).fetchall()
        return {r[0]: self._row_to_review(r) for r in rows}

    def get_review(self, claim_id: str) -> dict | None:
        with self._lock:
            r = self._x(f"SELECT {self._REVIEW_COLS} FROM claim_reviews WHERE claim_id = ?",
                        [claim_id]).fetchone()
        return self._row_to_review(r) if r else None

    def set_review(self, claim_id: str, *, entity_id: str, prop: str, scope: str | None,
                   state: str, decided_by: str | None = None, note: str | None = None,
                   reason: str | None = None, decided_at: float | None = None) -> None:
        """`decided_at` carries an earlier decision's time over (a discarded value
        shown again keeps when it was discarded); else it is now."""
        now = time.time()
        with self._lock:
            existing = self._x("SELECT created_at FROM claim_reviews WHERE claim_id = ?",
                               [claim_id]).fetchone()
            self._x("DELETE FROM claim_reviews WHERE claim_id = ?", [claim_id])
            self._x(
                f"INSERT INTO claim_reviews ({self._REVIEW_COLS}) VALUES (?,?,?,?,?,?,?,?,?,?)",
                [claim_id, entity_id, prop, scope, state, decided_by,
                 (decided_at or now) if decided_by else None, note,
                 existing[0] if existing else now, reason])

    def list_reviews(self, state: str = R_CANDIDATE, limit: int = 500,
                     offset: int = 0) -> tuple[list[dict], int]:
        with self._lock:
            total = int(self._x("SELECT count(*) FROM claim_reviews WHERE state = ?",
                                [state]).fetchone()[0])
            rows = self._x(
                f"""SELECT {self._REVIEW_COLS} FROM claim_reviews WHERE state = ?
                    ORDER BY created_at DESC, claim_id LIMIT ? OFFSET ?""",
                [state, limit, offset]).fetchall()
        return [self._row_to_review(r) for r in rows], total

    def count_reviews(self, state: str = R_CANDIDATE) -> int:
        with self._lock:
            return int(self._x("SELECT count(*) FROM claim_reviews WHERE state = ?",
                               [state]).fetchone()[0])

    def delete_reviews(self, claim_ids: Sequence[str]) -> int:
        if not claim_ids:
            return 0
        clause, params = _in("claim_id", list(claim_ids))
        with self._lock:
            self._x(f"DELETE FROM claim_reviews WHERE {clause}", params)
        return len(claim_ids)

    # ── scope versions: what was published together ──────────────────────
    # One row each time the published knowledge of a scope changes. `changes`
    # names beliefs and their versions, never their text: what a version said
    # is read from the belief's own history, so erasure reaches it.

    _SV_COLS = "scope, version, created_at, actor, action, note, changes"

    @staticmethod
    def _row_to_scope_version(r) -> dict[str, Any]:
        return {"scope": r[0], "version": int(r[1]), "created_at": r[2], "actor": r[3],
                "action": r[4], "note": r[5], "changes": _u(r[6], [])}

    def add_scope_version(self, scope: str, actor: str, action: str, note: str | None,
                          changes: list[dict]) -> int:
        with self._lock:
            n = int(self._x("SELECT coalesce(max(version), 0) FROM scope_versions "
                            "WHERE scope = ?", [scope]).fetchone()[0]) + 1
            self._x(f"INSERT INTO scope_versions ({self._SV_COLS}) VALUES (?,?,?,?,?,?,?)",
                    [scope, n, time.time(), actor, action, note, _j(changes)])
        return n

    def scope_heads(self) -> list[dict[str, Any]]:
        """The current version of every scope that has one."""
        with self._lock:
            rows = self._x(
                f"""SELECT {self._SV_COLS} FROM scope_versions v
                    WHERE version = (SELECT max(version) FROM scope_versions
                                     WHERE scope = v.scope)
                    ORDER BY scope""").fetchall()
        return [self._row_to_scope_version(r) for r in rows]

    def scope_version(self, scope: str) -> int:
        with self._lock:
            return int(self._x("SELECT coalesce(max(version), 0) FROM scope_versions "
                               "WHERE scope = ?", [scope]).fetchone()[0])

    def scope_version_at(self, scope: str, at: float) -> int:
        """The version of a scope that was current just before `at` (0 = none yet)."""
        with self._lock:
            return int(self._x("SELECT coalesce(max(version), 0) FROM scope_versions "
                               "WHERE scope = ? AND created_at < ?", [scope, at]).fetchone()[0])

    def scope_versions(self, scope: str, *, after: int = 0, upto: int | None = None,
                       limit: int = 100, newest_first: bool = True,
                       since: float | None = None) -> list[dict[str, Any]]:
        clauses, params = ["scope = ?", "version > ?"], [scope, after]
        if upto is not None:
            clauses.append("version <= ?"); params.append(upto)
        if since is not None:
            clauses.append("created_at >= ?"); params.append(since)
        order = "DESC" if newest_first else "ASC"
        with self._lock:
            rows = self._x(
                f"""SELECT {self._SV_COLS} FROM scope_versions
                    WHERE {' AND '.join(clauses)} ORDER BY version {order} LIMIT ?""",
                [*params, limit]).fetchall()
        return [self._row_to_scope_version(r) for r in rows]

    def get_scope_version(self, scope: str, version: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._x(f"SELECT {self._SV_COLS} FROM scope_versions "
                        "WHERE scope = ? AND version = ?", [scope, version]).fetchone()
        return self._row_to_scope_version(r) if r else None

    def forget_in_scope_versions(self, etch_prefix: str) -> int:
        """Remove every mention of beliefs whose id starts with `etch_prefix`
        (an erased subject) from the scope versions. Returns the mentions removed."""
        removed = 0
        with self._lock:
            rows = self._x(
                "SELECT scope, version, changes FROM scope_versions WHERE changes LIKE ?",
                [f"%{json.dumps(etch_prefix)[1:-1]}%"]).fetchall()
            for scope, version, raw in rows:
                changes = _u(raw, [])
                kept = [c for c in changes
                        if not str(c.get("etch_id", "")).startswith(etch_prefix)]
                if len(kept) != len(changes):
                    removed += len(changes) - len(kept)
                    self._x("UPDATE scope_versions SET changes = ? "
                            "WHERE scope = ? AND version = ?", [_j(kept), scope, version])
        return removed

    # ── usage: which run used which belief ───────────────────────────────
    # Ids and versions only. What a belief said at that version is in its
    # history; the run's own data stays with the agent.

    def record_usage(self, *, run_id: str, agent: str, beliefs: list[tuple[str, int]],
                     outcome: str | None, note: str | None,
                     versions: dict[str, int]) -> dict[str, Any]:
        """Add to what one run of one agent used. Reported again, a run keeps
        what it had: beliefs add up, versions merge, a later outcome replaces."""
        uid = content_hash(f"{agent}\x00{run_id}")
        now = time.time()
        with self._lock:
            r = self._x("SELECT started_at, outcome, note, versions FROM usage_runs "
                        "WHERE id = ?", [uid]).fetchone()
            started = r[0] if r else now
            merged = {**(_u(r[3], {}) if r else {}), **versions}
            outcome = outcome if outcome is not None else (r[1] if r else None)
            note = note if note is not None else (r[2] if r else None)
            self._x("DELETE FROM usage_runs WHERE id = ?", [uid])
            self._x("""INSERT INTO usage_runs (id, run_id, agent, started_at, updated_at,
                       outcome, note, versions) VALUES (?,?,?,?,?,?,?,?)""",
                    [uid, run_id, agent, started, now, outcome, note, _j(merged)])
            for etch_id, version in beliefs:
                seen = self._x("SELECT 1 FROM usage_beliefs WHERE usage_id = ? AND etch_id = ?",
                               [uid, etch_id]).fetchone()
                if not seen:
                    self._x("INSERT INTO usage_beliefs (usage_id, etch_id, version, used_at) "
                            "VALUES (?,?,?,?)", [uid, etch_id, version, now])
        return {"id": uid, "run_id": run_id, "agent": agent, "started_at": started,
                "updated_at": now, "outcome": outcome, "note": note, "scope_versions": merged}

    def usage(self, *, etch_id: str | None = None, run_id: str | None = None,
              agent: str | None = None, outcome: str | None = None,
              limit: int = 100, offset: int = 0,
              list_id: str | None = None) -> tuple[list[dict[str, Any]], int]:
        """Runs, newest first, each with the beliefs it used. `etch_id` matches
        that belief and, for a list, its items; for an item give its list as
        `list_id`: a run that used the list used the item."""
        clauses, params = [], []
        if etch_id:
            clauses.append("""id IN (SELECT usage_id FROM usage_beliefs
                                     WHERE etch_id = ? OR substr(etch_id, 1, ?) = ?
                                        OR etch_id = ?)""")
            params += [etch_id, len(etch_id) + 2, etch_id + "::", list_id or etch_id]
        for column, value in (("run_id", run_id), ("agent", agent), ("outcome", outcome)):
            if value:
                clauses.append(f"{column} = ?"); params.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            total = int(self._x(f"SELECT count(*) FROM usage_runs {where}",
                                params).fetchone()[0])
            rows = self._x(
                f"""SELECT id, run_id, agent, started_at, updated_at, outcome, note, versions
                    FROM usage_runs {where} ORDER BY updated_at DESC, id LIMIT ? OFFSET ?""",
                [*params, limit, offset]).fetchall()
            out = []
            for r in rows:
                used = self._x("SELECT etch_id, version, used_at FROM usage_beliefs "
                               "WHERE usage_id = ? ORDER BY used_at, etch_id", [r[0]]).fetchall()
                out.append({"run_id": r[1], "agent": r[2], "started_at": r[3],
                            "updated_at": r[4], "outcome": r[5], "note": r[6],
                            "scope_versions": _u(r[7], {}),
                            "beliefs": [{"etch_id": u[0], "version": u[1], "used_at": u[2]}
                                        for u in used]})
        return out, total

    def usage_counts(self, etch_id: str, list_id: str | None = None) -> dict[str, int]:
        """How many runs used a belief (an item of it, or the list it is an
        item of), by outcome."""
        with self._lock:
            rows = self._x(
                """SELECT coalesce(outcome, ''), count(*) FROM usage_runs
                   WHERE id IN (SELECT usage_id FROM usage_beliefs
                                WHERE etch_id = ? OR substr(etch_id, 1, ?) = ?
                                   OR etch_id = ?)
                   GROUP BY 1""", [etch_id, len(etch_id) + 2, etch_id + "::",
                                   list_id or etch_id]).fetchall()
        return {str(k): int(n) for k, n in rows}

    def forget_usage(self, etch_prefix: str) -> int:
        """Remove beliefs whose id starts with `etch_prefix` from every run."""
        with self._lock:
            args = [len(etch_prefix), etch_prefix]
            n = int(self._x("SELECT count(*) FROM usage_beliefs "
                            "WHERE substr(etch_id, 1, ?) = ?", args).fetchone()[0])
            self._x("DELETE FROM usage_beliefs WHERE substr(etch_id, 1, ?) = ?", args)
        return n

    # ── activity: who changed what ───────────────────────────────────────
    # Governance and configuration events only (training, approvals,
    # rejections, reloads). `detail` holds ids and counts, never knowledge text.

    def add_activity(self, actor: str, action: str, target: str = "",
                     detail: dict | None = None) -> None:
        with self._lock:
            self._x("INSERT INTO activity (id, happened_at, actor, action, target, detail) "
                    "VALUES (?,?,?,?,?,?)",
                    [content_hash(f"{time.time_ns()}{actor}{action}{target}")[:24],
                     time.time(), actor, action, target, _j(detail or {})])

    def delete_activity_for(self, target_prefix: str) -> None:
        """Entries about an erased subject: its id is part of the target."""
        with self._lock:
            self._x("DELETE FROM activity WHERE starts_with(target, ?)", [target_prefix])

    def list_activity(self, limit: int = 200, offset: int = 0,
                      target: str | None = None) -> tuple[list[dict], int]:
        """Newest first. With `target`, only the entries about that one thing."""
        where, params = ("WHERE target = ?", [target]) if target else ("", [])
        with self._lock:
            total = int(self._x(f"SELECT count(*) FROM activity {where}", params).fetchone()[0])
            rows = self._x(
                f"""SELECT id, happened_at, actor, action, target, detail FROM activity {where}
                   ORDER BY happened_at DESC, id LIMIT ? OFFSET ?""",
                [*params, limit, offset]).fetchall()
        return [{"id": r[0], "at": r[1], "actor": r[2], "action": r[3], "target": r[4],
                 "detail": _u(r[5], {})} for r in rows], total

    # ── erasure tombstones ───────────────────────────────────────────────

    def add_erasure(self, erasure_id: str, reason: str | None, signal_ids: list[str],
                    report: dict[str, Any]) -> None:
        """Record an erasure. Holds signal ids (content hashes) and counts, never
        the erased text or the subject's name."""
        with self._lock:
            self._x(
                "INSERT INTO erasures (id, created_at, reason, signal_ids, report) "
                "VALUES (?, ?, ?, ?, ?)",
                [erasure_id, time.time(), reason, _j(sorted(set(signal_ids))), _j(report)])

    def is_erased(self, signal_id: str) -> bool:
        """Whether this exact signal was erased before (so it is not re-ingested)."""
        with self._lock:
            row = self._x(
                "SELECT 1 FROM erasures WHERE signal_ids LIKE '%' || ? || '%' LIMIT 1",
                [json.dumps(signal_id)]).fetchone()
        return row is not None

    def erasures(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._x(
                "SELECT id, created_at, reason, report FROM erasures ORDER BY created_at"
            ).fetchall()
        return [{"id": r[0], "created_at": r[1], "reason": r[2], "report": _u(r[3], {})}
                for r in rows]

    # ── row mappers ──────────────────────────────────────────────────────

    @staticmethod
    def _row_to_version(r) -> dict[str, Any]:
        return {"version": r[0], "current_value": r[1], "status": r[2],
                "confidence": r[3], "narrative": r[4], "triggered_by": _u(r[5], []),
                "created_at": r[6], "event_at": r[7], "details": _u(r[8], []),
                "evidence": _u(r[9], {}), "values": _u(r[10], [])}

    @staticmethod
    def _row_to_entity(r) -> Entity:
        return Entity(id=r[0], name=r[1], type=r[2], aliases=_u(r[3], []), scope=r[4],
                      created_at=r[5], updated_at=r[6], embedding=_vec(r[7]))

    @staticmethod
    def _row_to_etch(r) -> Etch:
        return Etch(id=r[0], entity_id=r[1], entity_name=r[2], property=r[3],
                    current_value=r[4], status=r[5], confidence=r[6], narrative=r[7],
                    version=r[8], scope=r[9], source=r[10], claim_ids=_u(r[11], []),
                    source_ids=_u(r[12], []), created_at=r[13], updated_at=r[14],
                    embedding=_vec(r[15]), value_entity_id=r[16], details=_u(r[17], []),
                    evidence=_u(r[18], {}), values=_u(r[19], []),
                    state=r[20] or E_APPROVED, parent_id=r[21], item_key=r[22],
                    item_name=r[23], occurred_at=r[24] or 0.0,
                    last_occurred_at=r[25] or 0.0, dated_at=r[26] or 0.0,
                    last_dated_at=r[27] or 0.0)


    # ── values compared by meaning ──────────────────────────────────────────
    # One row per value a subject holds for a `match: meaning` property, with
    # the embedding of its wording. A search never leaves one (subject,
    # property) when matching, so it cannot cross scopes.

    _VALUE_COLS = ("id, entity_id, property, scope, value, value_norm, text, checked, "
                   "created_at")

    @staticmethod
    def _row_to_value(r) -> dict:
        return {"id": r[0], "entity_id": r[1], "property": r[2], "scope": r[3],
                "value": r[4], "value_norm": r[5], "text": r[6], "checked": r[7],
                "created_at": r[8]}

    def add_value(self, *, entity_id: str, prop: str, scope: str | None, value: str,
                  value_norm: str, text: str, vec) -> str:
        """Index a value (once). A new row is not `checked`: nothing has compared
        it with its neighbours yet. The caller marks it once that is done."""
        vid = value_id(entity_id, prop, value_norm)
        with self._lock:
            if self._x("SELECT 1 FROM value_index WHERE id = ?", [vid]).fetchone() is None:
                self._x(
                    f"""INSERT INTO value_index ({self._VALUE_COLS}, embedding)
                        VALUES (?,?,?,?,?,?,?,NULL,?,{{VEC}})""",
                    [vid, entity_id, prop, scope, value, value_norm, text, time.time(),
                     self._db.vec(vec)])
        return vid

    def get_value(self, vid: str) -> dict | None:
        with self._lock:
            r = self._x(f"SELECT {self._VALUE_COLS} FROM value_index WHERE id = ?",
                        [vid]).fetchone()
        return self._row_to_value(r) if r else None

    def values_by_ids(self, ids: Sequence[str]) -> list[dict]:
        if not ids:
            return []
        clause, params = _in("id", list(ids))
        with self._lock:
            rows = self._x(f"SELECT {self._VALUE_COLS} FROM value_index WHERE {clause}",
                           params).fetchall()
        return [self._row_to_value(r) for r in rows]

    def search_values(self, qvec, *, entity_id: str, prop: str,
                      top_k: int = 8) -> list[tuple[dict, float]]:
        """Values of ONE subject and property nearest to a wording."""
        with self._lock:
            rows = self._x(
                f"""SELECT {self._VALUE_COLS}, {{DIST:embedding}} AS dist FROM value_index
                    WHERE embedding IS NOT NULL AND entity_id = ? AND property = ?
                    ORDER BY dist LIMIT ?""",
                [self._db.vec(qvec), entity_id, prop, top_k]).fetchall()
        return [(self._row_to_value(r), 1.0 - float(r[9])) for r in rows]

    def find_values(self, *, scope: str | Sequence[str] | None = None,
                    properties: list[str] | None = None, entity_id: str | None = None,
                    qvec=None, limit: int = 100, offset: int = 0,
                    ) -> tuple[list[tuple[dict, float | None]], int]:
        """Values matching plain filters: nearest to `qvec` first when given,
        else newest first. Returns one page and the total match count."""
        clauses, params = ["1 = 1"], []
        sc, sp = scope_clause("scope", scope)
        if sc:
            clauses.append(sc); params.extend(sp)
        if properties:
            c, p = _in("property", properties)
            clauses.append(c); params.extend(p)
        if entity_id:
            clauses.append("entity_id = ?"); params.append(entity_id)
        where = " AND ".join(clauses)
        with self._lock:
            total = int(self._x(f"SELECT count(*) FROM value_index WHERE {where}",
                                params).fetchone()[0])
            if qvec is None:
                rows = self._x(
                    f"""SELECT {self._VALUE_COLS}, NULL FROM value_index WHERE {where}
                        ORDER BY created_at DESC, id LIMIT ? OFFSET ?""",
                    [*params, limit, offset]).fetchall()
            else:
                rows = self._x(
                    f"""SELECT {self._VALUE_COLS}, {{DIST:embedding}} AS dist
                        FROM value_index WHERE embedding IS NOT NULL AND {where}
                        ORDER BY dist LIMIT ? OFFSET ?""",
                    [self._db.vec(qvec), *params, limit, offset]).fetchall()
        return [(self._row_to_value(r), None if r[9] is None else 1.0 - float(r[9]))
                for r in rows], total

    def values_page(self, entity_id: str, prop: str, *, after: str = "", limit: int = 200,
                    due_only: bool = False) -> list[tuple[dict, list[float] | None]]:
        """One page of a (subject, property)'s values, by id (keyset paging)."""
        due = "AND checked IS NULL" if due_only else ""
        with self._lock:
            rows = self._x(
                f"""SELECT {self._VALUE_COLS}, embedding FROM value_index
                    WHERE entity_id = ? AND property = ? AND id > ? {due}
                    ORDER BY id LIMIT ?""", [entity_id, prop, after, limit]).fetchall()
        return [(self._row_to_value(r), _vec(r[9])) for r in rows]

    def value_sets(self, properties: Sequence[str],
                   scope: str | Sequence[str] | None = None, *,
                   due_only: bool = False) -> list[tuple[str, str, str | None, int]]:
        """(entity_id, property, scope, values) for every set of two or more
        values; with `due_only`, only sets holding a value not yet checked."""
        if not properties:
            return []
        clause, params = _in("property", list(properties))
        sc, sp = scope_clause("scope", scope)
        if sc:
            clause += f" AND {sc}"; params.extend(sp)
        having = "HAVING count(*) > 1" + (" AND count(*) > count(checked)" if due_only else "")
        with self._lock:
            rows = self._x(
                f"""SELECT entity_id, property, max(scope), count(*) FROM value_index
                    WHERE {clause} GROUP BY entity_id, property {having}
                    ORDER BY entity_id, property""", params).fetchall()
        return [(r[0], r[1], r[2], int(r[3])) for r in rows]

    def mark_values_checked(self, ids: Sequence[str], checked: bool = True) -> None:
        if not ids:
            return
        clause, params = _in("id", list(ids))
        with self._lock:
            self._x(f"UPDATE value_index SET checked = ? WHERE {clause}",
                    [time.time() if checked else None, *params])

    def delete_values(self, ids: Sequence[str]) -> int:
        """Drop values from the index, with the links that name them."""
        if not ids:
            return 0
        ids = list(ids)
        clause, params = _in("id", ids)
        ca, pa = _in("a_id", ids)
        cb, pb = _in("b_id", ids)
        with self._lock:
            n = int(self._x(f"SELECT count(*) FROM value_index WHERE {clause}",
                            params).fetchone()[0])
            self._x(f"DELETE FROM value_index WHERE {clause}", params)
            self._x(f"DELETE FROM value_links WHERE {ca} OR {cb}", [*pa, *pb])
        return n

    def count_values_of(self, entity_id: str, prop: str) -> int:
        with self._lock:
            return int(self._x(
                "SELECT count(*) FROM value_index WHERE entity_id = ? AND property = ?",
                [entity_id, prop]).fetchone()[0])

    def values_of_entity(self, entity_id: str) -> list[dict]:
        with self._lock:
            rows = self._x(f"SELECT {self._VALUE_COLS} FROM value_index WHERE entity_id = ?",
                           [entity_id]).fetchall()
        return [self._row_to_value(r) for r in rows]

    def count_values(self) -> int:
        with self._lock:
            return int(self._x("SELECT count(*) FROM value_index").fetchone()[0])

    # links between two values of one (subject, property): distinct | conflict |
    # conditional. `sig` fingerprints the two wordings that were judged.

    def upsert_value_link(self, a_id: str, b_id: str, kind: str, *, entity_id: str,
                          prop: str, scope: str | None, condition: str = "",
                          reason: str = "", sig: str = "", run_id: str = "") -> None:
        a, b = sorted((a_id, b_id))
        if a == b:
            return
        with self._lock:
            self._x("DELETE FROM value_links WHERE a_id = ? AND b_id = ?", [a, b])
            self._x("INSERT INTO value_links VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [a, b, entity_id, prop, scope, kind, condition, reason, sig, run_id,
                     time.time()])

    def value_links_for(self, ids: Sequence[str],
                        kinds: Sequence[str] | None = None) -> list[dict]:
        if not ids:
            return []
        ids = list(ids)
        ca, pa = _in("a_id", ids)
        cb, pb = _in("b_id", ids)
        extra, pk = "", []
        if kinds:
            ck, pk = _in("kind", list(kinds))
            extra = f" AND {ck}"
        with self._lock:
            rows = self._x(
                f"""SELECT a_id, b_id, entity_id, property, scope, kind, condition, reason,
                           sig, run_id, created_at FROM value_links
                    WHERE ({ca} OR {cb}){extra}""", [*pa, *pb, *pk]).fetchall()
        return [{"a_id": r[0], "b_id": r[1], "entity_id": r[2], "property": r[3],
                 "scope": r[4], "kind": r[5], "condition": r[6] or "", "reason": r[7] or "",
                 "sig": r[8] or "", "run_id": r[9], "created_at": r[10]} for r in rows]

    def value_links_of(self, entity_id: str, prop: str | None = None,
                       kinds: Sequence[str] | None = None) -> list[dict]:
        """Links between the values of one subject (and property)."""
        clause, params = "entity_id = ?", [entity_id]
        if prop is not None:
            clause += " AND property = ?"; params.append(prop)
        if kinds:
            ck, pk = _in("kind", list(kinds))
            clause += f" AND {ck}"; params.extend(pk)
        with self._lock:
            rows = self._x(
                f"""SELECT a_id, b_id, entity_id, property, scope, kind, condition, reason,
                           sig, run_id, created_at FROM value_links WHERE {clause}
                    ORDER BY created_at""", params).fetchall()
        return [{"a_id": r[0], "b_id": r[1], "entity_id": r[2], "property": r[3],
                 "scope": r[4], "kind": r[5], "condition": r[6] or "", "reason": r[7] or "",
                 "sig": r[8] or "", "run_id": r[9], "created_at": r[10]} for r in rows]

    def list_value_links(self, kinds: Sequence[str], limit: int = 500) -> list[dict]:
        """Every link of these kinds, newest first (for the review inbox)."""
        ck, pk = _in("kind", list(kinds))
        with self._lock:
            rows = self._x(
                f"""SELECT a_id, b_id, entity_id, property, scope, kind, condition, reason,
                           sig, run_id, created_at FROM value_links WHERE {ck}
                    ORDER BY created_at DESC LIMIT ?""", [*pk, limit]).fetchall()
        return [{"a_id": r[0], "b_id": r[1], "entity_id": r[2], "property": r[3],
                 "scope": r[4], "kind": r[5], "condition": r[6] or "", "reason": r[7] or "",
                 "sig": r[8] or "", "run_id": r[9], "created_at": r[10]} for r in rows]

    def count_value_links(self, kinds: Sequence[str]) -> int:
        clause, params = _in("kind", list(kinds))
        with self._lock:
            return int(self._x(f"SELECT count(*) FROM value_links WHERE {clause}",
                               params).fetchone()[0])

    # merges: a wording that was folded into another value of the same set.

    def add_value_merge(self, *, from_id: str, into_id: str, entity_id: str, prop: str,
                        scope: str | None, from_value: str, from_norm: str,
                        from_text: str, signals: list[str], reason: str,
                        run_id: str) -> None:
        with self._lock:
            self._x("DELETE FROM value_merges WHERE from_id = ?", [from_id])
            self._x("INSERT INTO value_merges VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [from_id, into_id, entity_id, prop, scope, from_value, from_norm,
                     from_text, _j(signals), reason, run_id, time.time()])
            # Whatever was merged into the merged-away value now lives on.
            self._x("UPDATE value_merges SET into_id = ? WHERE into_id = ?",
                    [into_id, from_id])

    _MERGE_COLS = ("from_id, into_id, entity_id, property, scope, from_value, from_norm, "
                   "from_text, signals, reason, run_id, merged_at")

    @staticmethod
    def _row_to_merge(r) -> dict:
        return {"from_id": r[0], "into_id": r[1], "entity_id": r[2], "property": r[3],
                "scope": r[4], "from_value": r[5], "from_norm": r[6], "from_text": r[7],
                "signals": _u(r[8], []), "reason": r[9] or "", "run_id": r[10],
                "merged_at": r[11]}

    def value_merged_into(self, vid: str) -> str | None:
        """The value a merged-away wording now stands for, or None."""
        with self._lock:
            r = self._x("SELECT into_id FROM value_merges WHERE from_id = ?",
                        [vid]).fetchone()
        return r[0] if r else None

    def value_merges(self, *, into_ids: Sequence[str] | None = None,
                     entity_id: str | None = None) -> list[dict]:
        if into_ids is not None:
            if not into_ids:
                return []
            clause, params = _in("into_id", list(into_ids))
        elif entity_id is not None:
            clause, params = "entity_id = ?", [entity_id]
        else:
            clause, params = "1 = 1", []
        with self._lock:
            rows = self._x(f"""SELECT {self._MERGE_COLS} FROM value_merges
                               WHERE {clause} ORDER BY merged_at""", params).fetchall()
        return [self._row_to_merge(r) for r in rows]

    def value_merges_citing(self, signal_ids: Sequence[str]) -> list[dict]:
        """Merge records whose wording came from any of these signals."""
        wanted = set(signal_ids)
        if not wanted:
            return []
        return [m for m in self.value_merges() if wanted & set(m["signals"])]

    def set_value_merge_signals(self, from_id: str, signals: list[str]) -> None:
        with self._lock:
            self._x("UPDATE value_merges SET signals = ? WHERE from_id = ?",
                    [_j(signals), from_id])

    def delete_value_merges(self, from_ids: Sequence[str]) -> int:
        if not from_ids:
            return 0
        clause, params = _in("from_id", list(from_ids))
        with self._lock:
            n = int(self._x(f"SELECT count(*) FROM value_merges WHERE {clause}",
                            params).fetchone()[0])
            self._x(f"DELETE FROM value_merges WHERE {clause}", params)
        return n

    def count_value_merges(self) -> int:
        with self._lock:
            return int(self._x("SELECT count(*) FROM value_merges").fetchone()[0])


# ── Container ────────────────────────────────────────────────────────────────

class Stores:
    """Both layers. Postgres when `database_url` is given, else DuckDB files."""

    def __init__(self, data_dir: str, dim: int, *, database_url: str | None = None,
                 schema: str | None = None) -> None:
        if not database_url:
            os.makedirs(data_dir, exist_ok=True)
        self.left = LeftStore(connect(database_url=database_url, schema=schema, dim=dim,
                                      path=os.path.join(data_dir, "left.duckdb")))
        self.right = RightStore(connect(database_url=database_url, schema=schema, dim=dim,
                                        path=os.path.join(data_dir, "right.duckdb")))
        self.dim = dim
        self.engine = self.left._db.engine
        if self.right.occurred_missing:
            self.backfill_occurred()
        if self.right.dated_missing:
            self.backfill_dated()

    def backfill_occurred(self) -> int:
        """Date the beliefs folded before `occurred_at` was kept, from the
        statements each one rests on. Runs once, when the columns are added."""
        right = self.right
        with right._lock:
            rows = right._x(
                """SELECT id, claim_ids, current_value, parent_id, property FROM etches
                   WHERE occurred_at IS NULL""").fetchall()
        lists = {r[3] for r in rows if r[3]}
        done = 0
        for etch_id, claim_ids, value, parent_id, _prop in rows:
            claims = self.left.claims_by_ids(_u(claim_ids, []))
            # An item's statements all name it; a list spans its items; a
            # single belief is dated by the statements of its current value.
            narrow = None if (parent_id or etch_id in lists) else value
            first, last = occurred_span(claims, narrow)
            if not first:
                continue
            with right._lock:
                right._x("UPDATE etches SET occurred_at = ?, last_occurred_at = ? WHERE id = ?",
                         [first, last, etch_id])
            done += 1
        right.occurred_missing = False
        return done

    def backfill_dated(self) -> int:
        """Give the beliefs folded before `dated_at` was kept the dates their
        statements carry. Runs once, when the columns are added; returns how
        many beliefs have a date that was given."""
        right = self.right
        with right._lock:
            rows = right._x(
                "SELECT id, claim_ids, current_value, parent_id FROM etches").fetchall()
        lists = {r[3] for r in rows if r[3]}
        done = 0
        for etch_id, claim_ids, value, parent_id in rows:
            claims = self.left.claims_by_ids(_u(claim_ids, []))
            narrow = None if (parent_id or etch_id in lists) else value
            first, last = dated_span(claims, narrow)
            with right._lock:
                right._x("UPDATE etches SET dated_at = ?, last_dated_at = ? WHERE id = ?",
                         [first or None, last or None, etch_id])
            done += bool(first)
        right.dated_missing = False
        return done
