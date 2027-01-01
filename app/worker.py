"""
The pipeline + the in-process background worker (no external broker).

Three passes, driven by the signal/claim status lifecycle which IS the queue:

  batch_pass   : new signals      → dedup-grouped, canonical_id set → batched
  extract_pass : batched signals  → claims (LLM stage 2) → extracted
  fold_pass    : new claims       → etches + versions (gate + LLM stage 3)

`run_once()` runs one full tick and is what POST /sleep calls. `WorkerLoop`
runs `run_once()` forever on a cadence inside the API process.

Crash-safety: a row's status advances only after its work commits, so a crash
mid-tick just reprocesses cleanly; hashes make every step idempotent.

Locking: `write_lock` is held while something is written and never while a pass
waits for a model to read signals. A pass reads a step of signals without it,
then writes and folds that step, then reads the next. So memory stays writable
during a long pass, what was read is kept if the process stops, and beliefs
appear while the rest is still being read. `_pass_lock` keeps two passes (the
worker's tick and POST /sleep) from reading the same signals.
"""
from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
from collections import deque
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime

from app.agents import (ClaimExtractor, ConflictResolver, ConversationView, ExtractionResult,
                        Resolution, SignalInput, SubjectCandidate)
from app.anonymize import ANON_ENTITY_LABELS, scrub
from app.config import settings
from app.dedup import group_duplicates
from app.entities import EntityResolver
from app.embeddings import EmbeddingProvider
from app.gate import ROUTE_CONTESTED, route_and_resolve, select_details
from app.hashing import claim_hash
from app.stores import (
    C_NEW, C_CONSOLIDATED, S_BATCHED, S_EXTRACTED, S_NEW,
    Claim, Etch, Stores, content_key, dated_span, item_id, occurred_span, pair_sig, value_id,
    E_APPROVED, E_DEPRECATED, NAME_ONLY, R_APPROVED, R_CANDIDATE, R_REJECTED,
    WAIT_DISPUTED, WAIT_EVIDENCE, WAIT_PERSON, WAIT_REOPENED,
)
from app.text import clamp_text, normalize_entity_name, normalize_value, value_wording
from app.ext import REVIEW_AUTO, REVIEW_REQUIRED

log = logging.getLogger("etchmem.worker")


@dataclass
class TickSummary:
    batched: int = 0
    extracted_signals: int = 0
    claims_written: int = 0
    pairs_folded: int = 0
    etches_formed: int = 0
    etches_updated: int = 0
    contested: int = 0
    claims_dropped: int = 0          # subjects declared `ignore: true` in ext/
    claims_unsupported: int = 0      # claims the verify step found the signal not to state
    subject_retries: int = 0         # signals re-read after a compound entity_name
    relations_resolved: int = 0      # claim values resolved to an entity (edges)
    values_matched: int = 0          # values found by meaning to restate a known one
    claims_not_reinforcing: int = 0  # reinforce-only source, no known value to add to
    reverse_retired: int = 0         # reverse beliefs retired when their fact changed
    claims_held: int = 0             # values held as drafts instead of being used
    claims_disputed: int = 0         # changes validation could not settle; what is published stays
    claims_reopened: int = 0         # discarded values put in front of a person again
    items_changed: int = 0           # items of lists formed or changed
    # How subjects were identified this tick — see entities.ResolutionStats.
    entities: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _parse_event_time(iso: str | None, default: float) -> float:
    if not iso:
        return default
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except Exception:
        return default


def resolve_event_time(extracted_iso: str | None, signal) -> float:
    """When did this claim's fact become true?

    Three sources, most specific first:
      1. a date the extractor read out of the signal text — a 2014 record may
         state that something became true in 2009, and that is the truth the
         gate's recency policy needs;
      2. `occurred_at` declared by the caller on the signal;
      3. ingest time.

    Set ETCHMEM_OCCURRED_AT_PRECEDENCE=declared to invert 1 and 2 whenever the
    signal carries a declared time: for a bulk backfill the record date is
    authoritative, and an extractor misreading a date corrupts the timeline
    silently, which is worse than losing the finer-grained date.
    """
    return resolve_dated_time(extracted_iso, signal) or signal.event_at


def resolve_dated_time(extracted_iso: str | None, signal) -> float:
    """The date that was given for this claim's fact: sources 1 and 2 of
    `resolve_event_time`, in the same order of precedence. 0.0 when the text
    stated none and the signal declared none: all that is known then is when
    the signal arrived, which is not when the fact became true."""
    declared = signal.occurred_at or 0.0
    if declared and settings.occurred_at_precedence == "declared":
        return declared
    return _parse_event_time(extracted_iso, declared)


def _with_retry(fn):
    """Run an LLM call with exponential backoff + jitter (429 gets longer waits)."""
    last: Exception | None = None
    for attempt in range(settings.llm_max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last = e
            if attempt >= settings.llm_max_retries:
                break
            msg = str(e).lower()
            rate_limited = "429" in msg or "rate limit" in msg or "rate_limit" in msg
            base = 5.0 if rate_limited else 1.5
            delay = min(base * (2 ** attempt), 45.0) * (0.5 + random.random())
            log.warning("LLM call failed (%s); retry %d/%d in %.1fs",
                        e, attempt + 1, settings.llm_max_retries, delay)
            time.sleep(delay)
    raise last  # type: ignore[misc]


# How often one claim may ask for a model's judgement outside the write lock. After
# that it is asked while the lock is held: the values it is compared with changed
# every time, and the claim has to be written at some point.
_MAX_ASKS = 3


class _AskJudge(Exception):
    """A value has to be compared by a model before its claim can be written.

    Raised while the write lock is held, so that the question is asked without it:
    the pass lets go of the lock, asks, and writes the claim again with the answer."""

    def __init__(self, key: tuple) -> None:
        super().__init__("a value judgement is needed")
        self.key = key


def _add(total: TickSummary, part: TickSummary) -> None:
    """Add the counters of one piece of work to the tick's."""
    for name, value in part.__dict__.items():
        if isinstance(value, int) and value:
            setattr(total, name, getattr(total, name) + value)


def _ago(seconds: float) -> str:
    """'5 min earlier', '3 h earlier', '2 days earlier'."""
    seconds = max(0.0, seconds)
    if seconds < 3600:
        return f"{max(1, int(seconds // 60))} min earlier"
    if seconds < 2 * 86400:
        return f"{int(seconds // 3600)} h earlier"
    return f"{int(seconds // 86400)} days earlier"


@dataclass
class _Target:
    """What one statement is aimed at: a single belief, or one item of a list.

    `published` holds the keys in force now: values for a single belief, content
    keys for an item. `before` holds the claims the belief was built from."""
    key: str | None                       # the item's key; None for a single belief
    claims: list[Claim]
    exists: bool = False                  # something was published for it
    published: set[str] = field(default_factory=set)
    before: set[str] = field(default_factory=set)
    etch: Etch | None = None

    def key_of(self, c: Claim) -> str:
        return c.value_norm if self.key is None else content_key(c.value, c.detail)

    def challenges(self, c: Claim) -> bool:
        """Would this statement change what is published?"""
        if c.polarity == "asserted":
            return self.key_of(c) not in self.published
        if self.key is None:
            return c.value_norm in self.published          # denies the published value
        return bool(self.published)                        # denies the item

    def views(self, claims: list[Claim]) -> list[Claim]:
        """The claims as the gate reads them. For an item the content is the
        value, and a denial of the item denies every content of it."""
        if self.key is None:
            return claims
        asserted = [replace(c, value=c.detail or c.value, value_norm=self.key_of(c))
                    for c in claims if c.polarity == "asserted"]
        keys = {c.value_norm for c in asserted} or {NAME_ONLY}
        denied = [replace(c, value_norm=k) for c in claims if c.polarity != "asserted"
                  for k in sorted(keys)]
        return asserted + denied


def _align_labels(result: ExtractionResult, checks, labels) -> ExtractionResult:
    """Use the existing label the verify step named, when it is one that exists for
    that subject and property; otherwise keep the extracted value."""
    claims = []
    for c, check, known in zip(result.claims, checks, labels):
        if check.same_as and check.same_as in known and check.same_as != c.value:
            c = c.model_copy(update={"value": check.same_as})
        claims.append(c)
    return ExtractionResult(claims=claims)


class Pipeline:
    def __init__(
        self,
        stores: Stores,
        embedder: EmbeddingProvider,
        extractor: ClaimExtractor,
        resolver: ConflictResolver,
        judge=None,
        extractor_factory=None,
    ) -> None:
        self._s = stores
        self._embed = embedder
        self._extractor = extractor
        self._resolver = resolver
        from app.ext import load_extensions
        self._registry = load_extensions()
        self._entities = EntityResolver(stores.right, embedder, self._registry)
        self._judge = judge
        self._judge_injected = judge is not None
        self._direct = False          # True while `teach` writes a claim
        # Rebuilds the extractor when the vocabulary changes (its prompt carries
        # the declared properties). None = the extractor was given, keep it.
        self._extractor_factory = extractor_factory
        # One writer at a time: a tick and a consolidation run never interleave.
        # Held while writing only; a pass reads its signals without it (see run_once).
        self.write_lock = threading.RLock()
        # One pass at a time: the worker's tick and POST /sleep never read the same
        # signals twice. Held for a whole pass, model calls included, and taken by
        # nothing else, so it keeps nobody from writing.
        self._pass_lock = threading.Lock()
        # The judgements a pass asked for outside the write lock, per thread.
        self._asked = threading.local()
        # Scope versions: beliefs that change in one action are published
        # together, under the name of whoever published them.
        stores.right.journal = []
        self._publisher: tuple[str, str, str | None] = ("auto", "consolidation", None)
        self._publishing = 0

    def sync_config(self) -> bool:
        """Take over a changed vocabulary (the configuration stream reloaded).
        True when something changed."""
        from app.configstream import stream
        registry = stream.current().registry
        if registry is self._registry:
            return False
        with self.write_lock:
            self._registry = registry
            settings.ext_multi_values = frozenset(registry.multi_properties())
            self._entities = EntityResolver(self._s.right, self._embed, registry)
            if not self._judge_injected:
                self._judge = None
            if self._extractor_factory is not None:
                try:
                    self._extractor = self._extractor_factory()
                except Exception:
                    log.exception("could not rebuild the extractor for the new vocabulary")
        log.info("vocabulary reloaded: %d properties, %d subject types, %d sources",
                 len(registry.specs), len(registry.entities), len(registry.sources))
        return True

    @property
    def registry(self):
        return self._registry

    @property
    def stores(self) -> Stores:
        return self._s

    @property
    def embedder(self) -> EmbeddingProvider:
        return self._embed

    def value_judge(self):
        """The model that compares values by meaning; built on first use, and
        only when a property declares `match: meaning`."""
        if self._judge is None and self._registry.meaning_properties():
            from app.agents import build_value_judge
            self._judge = build_value_judge(self._registry)
        return self._judge

    # ── one full tick ──────────────────────────────────────────────────────

    def run_once(self) -> TickSummary:
        """One tick. The write lock is taken for each write, not for the tick:
        reading signals is model calls, which take minutes on a backlog, and
        nothing else could be written (or taught) for as long as they ran."""
        summary = TickSummary()
        self.sync_config()
        with self._pass_lock:
            with self.write_lock:
                self.batch_pass(summary)
            self.extract_pass(summary)
            with self.write_lock:
                self.fold_pass(summary)
                self._s.left.expire()
        return summary

    # ── Stage 1: batch / dedup ───────────────────────────────────────────────

    def batch_pass(self, summary: TickSummary) -> None:
        new = self._s.left.signals_by_status(S_NEW)
        if not new:
            return
        # Never across scopes: a signal of one scope must not become evidence for a claim filed
        # under another.
        by_scope: dict[str, list] = {}
        for sig in new:
            by_scope.setdefault(sig.scope or "", []).append(sig)
        groups = [g for sigs in by_scope.values()
                  for g in group_duplicates(sigs, settings.signal_dedup_distance,
                                            settings.dedup_max_time_gap_seconds)]
        for group in groups:
            # Earliest event, not earliest insertion: in a backfill the load
            # order says nothing about which record came first.
            canonical = min(group, key=lambda s: (s.event_at, s.created_at))
            for sig in group:
                self._s.left.set_canonical(sig.id, canonical.id, S_BATCHED)
            summary.batched += len(group)

    # ── Stage 2: extract claims ──────────────────────────────────────────────

    def extract_pass(self, summary: TickSummary) -> None:
        batched = self._s.left.signals_by_status(S_BATCHED)
        if not batched:
            return
        self._entities.stats.reset()
        representatives = [s for s in batched if s.canonical_id == s.id]

        now = time.time()
        eligible_all = (
            len(representatives) >= settings.extract_min_batch
            or any(s.extract_mode == "immediate" for s in representatives)
            or any((now - s.created_at) >= settings.extract_max_wait_seconds
                   for s in representatives)
        )
        if not eligible_all:
            return

        # ── What is read together ─────────────────────────────────────────
        # Signals without a conversation go a few to a model call. Signals said in
        # a conversation form one lane per conversation and are read one by one, in
        # the order they were said, each seeing the ones before it.
        size = max(1, settings.extract_llm_batch_size)
        loose: dict[str, list] = {}
        lanes: dict[tuple, list] = {}
        for s in representatives:
            conv = s.context_parent or s.context_id
            if conv:
                lanes.setdefault((s.scope, conv), []).append(s)
            else:
                loose.setdefault(s.scope, []).append(s)
        work: deque[tuple[list, bool]] = deque(
            (group[i:i + size], False) for group in loose.values()
            for i in range(0, len(group), size))
        work.extend((sorted(group, key=lambda x: (x.event_at, x.created_at)), True)
                    for group in lanes.values())

        # ── Read a step, write it, fold it, then the next ─────────────────
        # A step is as many units as are read in parallel. Of a conversation it
        # takes the next few signals; the rest waits its turn behind the other
        # work, and is read seeing what the step before it wrote. The models are
        # asked without the write lock; it is held from a step's first write to
        # its fold, so nothing a pass wrote is left unfolded for someone else's
        # action to publish under their name.
        width = max(1, settings.extract_concurrency)
        pool = ThreadPoolExecutor(max_workers=width) if width > 1 and len(work) > 1 else None
        try:
            while work:
                step = []
                for _ in range(min(width, len(work))):
                    sigs, conversational = work.popleft()
                    cut = size if conversational else len(sigs)
                    step.append((sigs[:cut], conversational, sigs[cut:]))
                read = self._read_step(step, pool)
                with self.write_lock:
                    for (sigs, _conversational, rest), (rows, complete) in zip(step, read):
                        for rep, row in zip(sigs, rows):
                            self._write_signal(rep, row, summary)
                        if rest and complete:
                            work.append((rest, True))
                    self._fold_pass(summary)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        summary.entities = self._entities.stats.to_dict()

    def _read_step(self, step: list[tuple], pool) -> list[tuple[list, bool]]:
        """Read the units of one step, in parallel where there are several.

        Nothing is written and the write lock is not held. Per unit: what was read
        of its signals, in order, and whether that is all of them. A unit a model
        failed on keeps what it had read; its other signals stay 'batched' and are
        read at the next tick (of a conversation, from the first one not read, so
        the order holds)."""
        def run(unit) -> tuple[list, bool]:
            sigs, conversational, _rest = unit
            rows: list = []
            try:
                if not conversational:
                    return [self._prepare(s, row)
                            for s, row in zip(sigs, self._read(sigs, None, None))], True
                earlier: list = []
                for sig in sigs:
                    view, focus = self._conversation(sig, earlier)
                    (row,) = self._read([sig], [view], [focus])
                    rows.append(self._prepare(sig, row))
                    earlier.append((sig, row[1], row[0], row[2]))
            except Exception:
                log.exception("extraction failed; %d signals stay 'batched' and retry "
                              "next tick", len(sigs) - len(rows))
                return rows, False
            return rows, True

        if pool is None or len(step) == 1:
            return [run(unit) for unit in step]
        return list(pool.map(run, step))

    def _prepare(self, rep, row) -> tuple:
        """What is left to write of a signal that was read: the claims its text
        supports, a compound subject sent back to the model once. Part of reading:
        no write, no lock. Returns (claims, resolution, view, counters)."""
        result, resolution, keep, view = row
        counts = TickSummary()
        kept = []
        for j, ec in enumerate(result.claims):
            if keep is not None and not (j < len(keep) and keep[j]):
                log.info("dropping unsupported claim %s · %s (signal %s)",
                         ec.entity_name, ec.property, rep.id[:12])
                counts.claims_unsupported += 1
                continue
            kept.append(ec)
        return self._repair_compound_subjects(rep, kept, counts), resolution, view, counts

    def _write_signal(self, rep, row, summary: TickSummary) -> None:
        """Write what one signal was read to say. Called with the write lock held."""
        claims, resolution, view, counts = row
        current = self._s.left.get_signal(rep.id)
        if current is None or current.status != S_BATCHED:
            # Erased, expired or already written while a model was reading it:
            # nothing of it is written now.
            return
        _add(summary, counts)
        members = self._s.left.signals_with_canonical(rep.id)
        sources = sorted({m.source for m in members})
        evidence_ids = sorted({m.id for m in members})
        if resolution is not None or view is not None:
            # What the signal was found to be about, in which conversation, and
            # what it brought to mind: part of the record.
            meta = dict(current.metadata or {})
            if resolution is not None:
                meta["subjects"] = [r.model_dump() for r in resolution.subjects]
                meta["associations"] = [a.model_dump() for a in resolution.associations]
                if resolution.meaning:
                    meta["meaning"] = resolution.meaning
            if view is not None:
                meta["focus"] = list(view.focus)
            self._s.left.update_signal_metadata(rep.id, meta)

        now = time.time()
        touched: list[str] = []
        for ec in claims:
            subjects = self._subjects_for(ec, rep.scope)
            if not subjects:
                # Ignored subject type, or a name we could not attach a fact
                # to safely. Unattached beats attached to the wrong thing.
                summary.claims_dropped += 1
                continue
            for entity in subjects:
                self._write_claim_asking(ec, entity, rep, sources, evidence_ids, now, summary)
                touched.append(entity.id)
        if resolution is not None:
            for r in resolution.subjects:
                found = self._entities.find(r.name, r.entity_type, rep.scope)
                if found is not None:
                    touched.append(found.id)
        for conv in (rep.context_id, rep.context_parent):
            self._s.right.touch_context(conv, touched, rep.event_at)

        self._s.left.set_signal_status([m.id for m in members], S_EXTRACTED)
        summary.extracted_signals += len(members)

    def _write_claim_asking(self, ec, entity, rep, sources, evidence_ids, now,
                            summary: TickSummary) -> None:
        """Write one claim of a pass. Called with the write lock held once.

        A value compared by meaning needs a model's judgement first. That is not
        asked while holding the lock: what the pass wrote so far is folded, the lock
        is let go, the model is asked, and the claim is written again with the
        answer. Writing a claim changes nothing before the point it asks at, so
        writing it again is safe."""
        answers: dict = {}
        self._asked.answers = answers
        try:
            for attempt in range(_MAX_ASKS + 1):
                if attempt == _MAX_ASKS:
                    self._asked.answers = None           # ask while writing: see _MAX_ASKS
                counts = TickSummary()
                try:
                    self._write_claim(ec, entity, rep, sources, evidence_ids, now, counts)
                except _AskJudge as ask:
                    self._fold_pass(summary)
                    self.write_lock.release()
                    try:
                        answers[ask.key] = self._ask_judge(ask.key)
                    finally:
                        self.write_lock.acquire()
                    continue
                _add(summary, counts)
                return
        finally:
            self._asked.answers = None

    def _ask_judge(self, key: tuple):
        """The model's answer to one question of `_judged`, or the error it ended in."""
        prop, text, candidates = key
        try:
            judge = self.value_judge()
            if judge is None:
                return None
            return _with_retry(lambda: judge.same_value(prop, text, list(candidates)))
        except Exception as e:
            return e

    def _judged(self, prop: str, text: str, candidates: list[str]):
        """A model's verdict on whether `text` restates one of `candidates`; None
        without a judge.

        A pass writes under the lock and asks without it: the first time a question
        comes up this raises `_AskJudge`, and the claim is written again once the
        answer is there (see `_write_claim_asking`). Anyone else is answered here."""
        answers = getattr(self._asked, "answers", None)
        if answers is None:
            judge = self.value_judge()
            if judge is None:
                return None
            return _with_retry(lambda: judge.same_value(prop, text, candidates))
        key = (prop, text, tuple(candidates))
        if key not in answers:
            raise _AskJudge(key)
        answer = answers[key]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _read(self, sigs, views, focus) -> list[tuple]:
        """Resolve, extract and verify a few signals in one go.
        Returns per signal: (result, resolution | None, keep | None, view | None)."""
        cands = [self._candidates(s, focus[k] if focus else []) for k, s in enumerate(sigs)]
        inputs = [SignalInput(text=s.content, sent_at=s.event_at, source=s.source) for s in sigs]
        candidates = [[c for c, _ in per] for per in cands]
        known = {(c.name, prop): vals for per in cands for c, by_prop in per
                 for prop, vals in by_prop.items()}
        if views:
            raw = _with_retry(lambda: self._extractor.resolve_subjects(inputs, candidates, views))
        else:
            raw = _with_retry(lambda: self._extractor.resolve_subjects(inputs, candidates))
        resolved = None if raw is None else [
            r if isinstance(r, Resolution) else Resolution(subjects=list(r)) for r in raw]
        if resolved is None:
            # No resolve step (stubs, simple backends): the candidates are hints.
            names = list(dict.fromkeys(c.name for per in candidates for c in per))
            labels = [f"{name} · {prop}: " + ", ".join(vals)
                      for (name, prop), vals in known.items() if name in names]
        else:
            # Extraction sees the message and its subjects only. Existing labels
            # are matched afterwards, by the verify step: shown to the extractor
            # they get restated instead of the message's own facts.
            inputs = [replace(inp, subjects=tuple(
                              f"{r.name} ({r.entity_type})"
                              + (" [wrongly recorded]" if getattr(r, "wrongly_recorded", False) else "")
                              for r in rs.subjects),
                              meaning=(rs.meaning or "").strip())
                      for inp, rs in zip(inputs, resolved)]
            names, labels = [], []
        results = _with_retry(lambda: self._extractor.extract_signals(
            inputs, names or None, labels or None))
        checks = None
        if settings.verify_claims:
            claim_labels = [[known.get((c.entity_name, c.property), []) for c in r.claims]
                            for r in results]
            checks = _with_retry(lambda: self._extractor.verify_claims(
                inputs, results, claim_labels))
            if checks is not None:
                results = [_align_labels(r, row, lab)
                           for r, row, lab in zip(results, checks, claim_labels)]
        keep = None if checks is None else [[c.supported for c in row] for row in checks]
        return [(results[k], resolved[k] if resolved is not None else None,
                 keep[k] if keep is not None else None, views[k] if views else None)
                for k in range(len(sigs))]

    def _conversation(self, sig, earlier) -> tuple[ConversationView, list]:
        """What the conversation this signal was said in has been about, and its
        last messages, as of when it was said. `earlier`: (signal, resolution) read
        just before it in the same lane, not yet written.

        Returns the view and the focus subjects as Entities (or (name, type) for
        subjects only this lane has seen so far).
        """
        window = max(0.0, settings.context_window_seconds)
        at = sig.event_at
        left, right = self._s.left, self._s.right
        recent = left.signals_in_context(context_id=sig.context_id, before=at, limit=4) \
            if sig.context_id else []
        if sig.context_parent:
            # The last messages around the thread, however old: how long ago they were
            # said is shown, and the model judges whether they still matter.
            ids = {x.id for x in recent}
            around = [x for x in left.signals_in_context(
                context_parent=sig.context_parent, before=at, limit=3)
                if x.id not in ids]
            recent = sorted(recent + around, key=lambda x: x.event_at)
        focus: list = []
        seen: set = set()
        for prev, res, *_ in reversed(earlier):      # newest first
            same = (sig.context_id and prev.context_id == sig.context_id) or (
                sig.context_parent and prev.context_parent == sig.context_parent
                and at - prev.event_at <= window)
            if not same or res is None:
                continue
            for r in res.subjects:
                ent = self._entities.find(r.name, r.entity_type, sig.scope)
                key = ent.id if ent else (r.name, r.entity_type)
                if key not in seen:
                    seen.add(key)
                    focus.append(ent or (r.name, r.entity_type))
        for conv, since in ((sig.context_id, 0.0), (sig.context_parent, at - window)):
            for ent, _n, _last in right.context_focus(conv, since=since, before=at):
                if ent.id not in seen:
                    seen.add(ent.id)
                    focus.append(ent)
        focus = focus[:5]
        names = tuple(f"{f.name} ({f.type})" if hasattr(f, "id") else f"{f[0]} ({f[1]})"
                      for f in focus)
        # Each earlier message with what was recorded from it. Messages read earlier
        # in this lane are not written yet: their kept claims come from memory.
        in_lane = {}
        for prev, _res, result, keep in earlier:
            if result is not None:
                in_lane[prev.id] = [c for j, c in enumerate(result.claims)
                                    if keep is None or (j < len(keep) and keep[j])]

        def recorded(x) -> str:
            if x.id in in_lane:
                facts = [f"{c.entity_name} · {c.property} = {c.value}" for c in in_lane[x.id]]
            else:
                facts = [f"{c.entity_name} · {c.property} = {c.value}"
                         for c in left.claims_for_signal(x.id)]
            return f" (recorded: {'; '.join(facts[:4])})" if facts else ""

        lines = tuple(f"[{_ago(at - x.event_at)}] " + x.content.replace("\n", " ")[:300]
                      + recorded(x) for x in recent[-5:])
        return ConversationView(focus=names, recent=lines), focus

    def _candidates(self, sig, focus=()) -> list[tuple[SubjectCandidate, dict[str, list[str]]]]:
        """Subjects offered to the resolve step, with what is known about them and
        their labels (for reusing a label, or retracting it):

          focus    what the signal's conversation has been about
          linked   tied to a focus subject by a declared relation, either way
                   (the ticket that tracks a feature)
          similar  beliefs and names that look like the signal (embedding search)

        Nothing here decides; the resolve step reads the signal and chooses.
        """
        n = max(0, settings.subject_candidates)
        if n == 0:
            return []
        right = self._s.right
        label_props = set(settings.multi_value_set) | {
            name for name, spec in self._registry.by_name.items() if spec.detail}
        per_label = max(0, settings.extract_known_labels)
        out: list[tuple[SubjectCandidate, dict[str, list[str]]]] = []
        seen: set = set()

        def add(ent, role) -> None:
            if ent is None or ent.id in seen or self._registry.is_ignored(ent.type):
                return
            if ent.scope != sig.scope:
                return
            seen.add(ent.id)
            etches = right.etches_for_entity(ent.id)
            # What identifies the work first: its title, then what it is about.
            first = ["title", "decision_state", "work_state", "tracked_in"] + sorted(label_props)
            ranked = sorted(etches, key=lambda e: first.index(e.property)
                            if e.property in first else len(first))
            facts = tuple(f"{e.property}: {e.current_value[:80]}" for e in ranked[:6])
            labels: dict[str, list[str]] = {}
            for e in etches:
                if e.property not in label_props or per_label == 0:
                    continue
                vals = [v["value"] for v in e.values] or \
                    [x.strip() for x in (e.current_value or "").split(",") if x.strip()]
                if vals:
                    labels[e.property] = vals[:per_label]
            out.append((SubjectCandidate(ent.name, ent.type, facts, role), labels))

        focus_entities = [f for f in focus if hasattr(f, "id")]
        for f in focus:
            if hasattr(f, "id"):
                add(f, "focus")
            elif (f[0], f[1]) not in seen:
                seen.add((f[0], f[1]))
                out.append((SubjectCandidate(f[0], f[1], (), "focus"), {}))
        for ent in focus_entities:
            for e in right.etches_for_entity(ent.id):
                if e.value_entity_id:
                    add(right.get_entity(e.value_entity_id), "linked")
            for e in right.etches_referencing(ent.id):
                add(right.get_entity(e.entity_id), "linked")
        fixed = len(out)
        if sig.embedding:
            # Earlier messages like this one, and what they turned out to be about.
            for other, _sim in self._s.left.similar_signals(sig.embedding, scope=sig.scope,
                                                            top_k=n, exclude=sig.id):
                for c in self._s.left.claims_for_signal(other.id):
                    if len(out) - fixed >= n:
                        break
                    add(right.get_entity(c.entity_id), "similar")
            for hit in right.search_etches(sig.embedding, top_k=n * 3, scope=sig.scope):
                if len(out) - fixed >= n:
                    break
                add(right.get_entity(hit.row.get("entity_id")), "similar")
            for ent, _sim in right.search_entities(sig.embedding, top_k=n * 4,
                                                   scope=sig.scope):
                if len(out) - fixed >= n:
                    break
                add(ent, "similar")
        return out

    def _compound(self, ec) -> bool:
        """Does this claim name more than one subject? A count, not a judgement."""
        return self._registry.subject_count(ec.entity_type, ec.entity_name) > 1

    def _repair_compound_subjects(self, rep, claims, summary):
        """Send a signal back to the model when it named several subjects at once.

        Whether "A und B" is a list and "A für B" is a relation is a reading of
        the original sentence. Inspecting the mangled entity_name with a word
        list would decide that question with strictly less information than the
        model already had, in one language at a time, and would need extending
        forever. So the model is asked again, with the sentence and with what it
        got wrong.

        One retry. If the answer is still compound, the claim is dropped and
        counted: unattached beats attached to the wrong subject.
        """
        bad = [c for c in claims if self._compound(c)]
        if not bad or not settings.subject_retry_enabled:
            return claims
        try:
            summary.subject_retries += 1
            multi = sorted(n for n, sp in self._registry.by_name.items()
                           if sp.distributive)
            fixed = _with_retry(lambda: self._extractor.re_extract_subjects(
                rep.content, [c.entity_name for c in bad], multi_subject_properties=multi))
        except Exception:
            log.exception("subject re-extraction failed; dropping compound claims")
            return [c for c in claims if not self._compound(c)]
        good = [c for c in claims if not self._compound(c)]
        return good + [c for c in fixed.claims if not self._compound(c)]

    def _subjects_for(self, ec, scope):
        """The single subject one claim is about, or nothing.

        There is no distribution step here by design. Whether a compound name
        is a list ("A und B both leak") or a relation ("A for B") is a reading
        of the original sentence, so the model decides it by emitting one claim
        per subject. A name still carrying several identifiers after the retry
        is malformed, and a malformed claim is dropped: unattached beats
        attached to the wrong subject.
        """
        if self._compound(ec):
            return []
        one = self._entities.resolve(ec.entity_name, ec.entity_type, scope)
        return [one] if one is not None else []

    def _resolve_object(self, ec, scope):
        """Resolve the VALUE of a declared relation into an entity.

        Two things follow from this. The edge becomes followable in both
        directions, and the value stops being a spelling: "NT 2405" and
        "NT-2405" normalise to one entity id, so the gate sees one value rather
        than a conflict between two.
        """
        rel_type = self._registry.relation_type(ec.property)
        if not rel_type:
            return None
        if self._registry.subject_count(rel_type, ec.value) > 1:
            return None          # several identifiers in one value: no safe edge
        return self._entities.resolve(ec.value, rel_type, scope)

    def _write_claim(self, ec, entity, rep, sources, evidence_ids, now, summary) -> None:
        display_name, value = entity.name, ec.value
        obj = self._resolve_object(ec, rep.scope)
        if settings.claims_anonymization:
            label = ANON_ENTITY_LABELS.get(entity.type)
            if label:
                display_name = self._s.right.get_or_assign_anon_token(entity.id, label)
            value = scrub(value)
        # A resolved object IS the normalised value: equality is entity identity.
        value_norm = obj.id if obj is not None else normalize_value(value)
        # The full wording rides next to the label (on every property by default,
        # else only where the property declares it); it never takes part in the
        # claim's identity.
        detail = (ec.detail or "").strip() or None
        if detail and not (settings.detail_default or self._registry.has_detail(ec.property)):
            detail = None
        if detail and settings.claims_anonymization:
            detail = scrub(detail)
        if detail:
            # The prompt asks for a condensed wording; this is the hard stop, so a
            # model that copies a whole document never floods recall with it.
            detail = clamp_text(detail, settings.detail_max_chars) or None
        if obj is not None:
            summary.relations_resolved += 1
        elif self._registry.matches_by_meaning(ec.property):
            known = self._known_value(entity, ec, value, detail, rep, sources, summary)
            if known is None:
                return
            value, detail = known
            value_norm = normalize_value(value)
        if (ec.polarity == "asserted" and obj is None
                and ec.property in settings.multi_value_set):
            cid, detail = self._item_statement(entity, ec.property, value, value_norm,
                                               detail, summary)
        else:
            cid = claim_hash(entity.id, ec.property, value_norm, ec.polarity)
        dated = resolve_dated_time(ec.event_time, rep)
        claim = Claim(
            id=cid,
            entity_id=entity.id,
            entity_name=display_name,
            property=ec.property,
            value=value,
            value_norm=value_norm,
            polarity=ec.polarity,
            event_time=dated or rep.event_at,
            dated_time=dated,
            first_dated_time=dated,
            ingest_time=now,
            sources=sources,
            evidence_signal_ids=evidence_ids,
            corroboration_count=len(evidence_ids),
            confidence=ec.confidence,
            value_entity_id=obj.id if obj is not None else None,
            detail=detail,
            scope=rep.scope,
            status=C_NEW,
            created_at=now,
            updated_at=now,
        )
        self._s.left.upsert_claim(claim)
        summary.claims_written += 1

    def _item_statement(self, entity, prop: str, value: str, value_norm: str,
                        detail: str | None, summary) -> tuple[str, str | None]:
        """Which statement of a list item this is: (claim id, wording to keep).

        An item is named by its label; what it says is its content. The first
        statement of an item, one that names it only, and one whose content the
        item already carries (word for word, or by meaning where the property
        compares by meaning) are evidence for a statement that exists. Another
        content is a statement of its own, so it can wait as a draft while the
        published content stays."""
        base = claim_hash(entity.id, prop, value_norm, "asserted")
        known = [c for c in self._s.left.claims_for_pair(entity.id, prop)
                 if c.polarity == "asserted" and c.value_norm == value_norm]
        if not known:
            return base, detail
        key = content_key(value, detail)
        if key == NAME_ONLY:
            item = self._s.right.get_etch(item_id(f"{entity.id}::{prop}", value_norm))
            published = None if item is None else content_key(
                item.item_name or value, item.details[0]["detail"] if item.details else None)
            target = (next((c for c in known
                            if content_key(c.value, c.detail) == published), None)
                      or next((c for c in known if c.id == base), known[0]))
            return target.id, None
        for c in known:
            if content_key(c.value, c.detail) == key:
                return c.id, None                    # the wording it has stays
        worded = [c for c in known if content_key(c.value, c.detail) != NAME_ONLY]
        if worded and not self._direct and self._registry.matches_by_meaning(prop):
            verdict = None
            try:
                verdict = self._judged(prop, value_wording(value, detail),
                                       [value_wording(c.value, c.detail) for c in worded])
            except _AskJudge:
                raise
            except Exception:
                log.exception("content judgement failed; %r is kept as another content", value)
            if verdict is not None and verdict.match is not None:
                summary.values_matched += 1
                return worded[verdict.match].id, None
        return claim_hash(entity.id, prop, value_norm, "asserted", key), detail

    def _known_value(self, entity, ec, value, detail, rep, sources, summary):
        """A `match: meaning` value: the value memory already holds that this one
        restates, else the value itself (now known). None = drop the claim.

        Exact text, then a wording merged away earlier, then the nearest values
        of this subject and property with one model call. Never looks outside
        the (subject, property), so never outside the scope."""
        right, prop = self._s.right, ec.property
        vid = value_id(entity.id, prop, normalize_value(value))
        if right.get_value(vid) is not None:
            return value, detail
        seen: set[str] = set()
        into = right.value_merged_into(vid)
        while into and into not in seen:
            seen.add(into)
            row = right.get_value(into)
            if row is not None:
                summary.values_matched += 1
                return row["value"], None
            into = right.value_merged_into(into)

        text = value_wording(value, detail)
        # A claim written again after a judgement does not embed its value twice.
        asked = getattr(self._asked, "answers", None)
        vec = asked.get(("vec", text)) if asked is not None else None
        if vec is None:
            vec = self._embed.embed([text])[0]
            if asked is not None:
                asked[("vec", text)] = vec
        near = [(row, sim) for row, sim in right.search_values(
                    vec, entity_id=entity.id, prop=prop,
                    top_k=max(1, settings.value_candidates))
                if sim >= settings.value_sim]
        verdict = None
        # Direct training stores what a person wrote without asking a model;
        # the consolidation job compares it with its neighbours later.
        direct = self._direct
        if near and not direct:
            try:
                verdict = self._judged(prop, text, [row["text"] for row, _ in near])
            except _AskJudge:
                raise
            except Exception:
                log.exception("value judgement failed; %r is kept as a new value", value)
        def link(this: dict) -> None:
            for i, kind, condition, reason in (verdict.contradicts if verdict else ()):
                other = near[i][0]
                if other["id"] != this["id"]:
                    right.upsert_value_link(
                        this["id"], other["id"], kind, entity_id=entity.id, prop=prop,
                        scope=rep.scope, condition=condition, reason=reason,
                        sig=pair_sig(this["text"], other["text"]))

        if verdict is not None and verdict.match is not None:
            summary.values_matched += 1
            # The known value's own wording stays; this signal is its evidence.
            known = near[verdict.match][0]
            link(known)
            return known["value"], None
        if sources and all(self._registry.reinforce_only(s) for s in sources):
            summary.claims_not_reinforcing += 1
            return None
        if ec.polarity != "asserted":
            return value, detail          # a denial of something never held
        right.add_value(entity_id=entity.id, prop=prop, scope=rep.scope, value=value,
                        value_norm=normalize_value(value), text=text, vec=vec)
        link({"id": vid, "text": text})
        if (not near and not direct) or (
                verdict is not None and not settings.consolidate_recheck_new):
            # Already compared with its neighbours here: the consolidation job
            # does not judge it again. A failed judgement leaves it for the job,
            # and so does a NEW verdict when consolidate_recheck_new is on.
            right.mark_values_checked([vid])
        return value, detail

    # ── Stage 3: fold claims → etches ────────────────────────────────────────

    def source_trust(self) -> dict[str, float]:
        """Declared trust per source: the ext `sources:` block, env on top."""
        return {**self._registry.source_trust, **settings.source_trust}

    def _signal_sources(self, claims) -> dict[str, str]:
        """signal id → source for the evidence behind these claims.

        Lets the gate tell ten signals from one source (one witness, repeated)
        from ten sources. Signals purged by TTL are simply absent; the gate
        still counts each claim's recorded sources once.
        """
        ids = sorted({sid for c in claims for sid in c.evidence_signal_ids})
        return {s.id: s.source for s in self._s.left.signals_by_ids(ids)}

    def fold_pass(self, summary: TickSummary) -> None:
        with self.write_lock:
            self._fold_pass(summary)

    # ── validation: which statements are in force ────────────────────────────

    def _single_target(self, claims: list[Claim], existing: Etch | None) -> _Target:
        t = _Target(None, claims, etch=existing)
        if existing is None or existing.state == E_DEPRECATED:
            return t
        t.exists, t.before = True, set(existing.claim_ids)
        current = normalize_value(existing.current_value or "")
        retracted = bool(existing.values) and not any(
            v.get("active", True) for v in existing.values
            if normalize_value(v.get("value", "")) == current)
        if retracted:
            return t
        t.published = {c.value_norm for c in claims if c.polarity == "asserted"
                       and current in (c.value_norm, normalize_value(c.value))}
        if not t.published:
            # A value no statement carries word for word (a model wrote it):
            # every statement the belief rests on counts as supporting it.
            t.published = {c.value_norm for c in claims
                           if c.polarity == "asserted" and c.id in t.before}
        return t

    def _item_target(self, key: str, claims: list[Claim], parent: Etch | None,
                     item: Etch | None) -> _Target:
        t = _Target(key, claims, etch=item)
        if item is not None:
            if item.state == E_DEPRECATED:
                return t
            t.exists, t.before = True, set(item.claim_ids)
            if not item.values or any(v.get("active", True) for v in item.values):
                content = item.details[0]["detail"] if item.details else None
                t.published = {content_key(item.item_name or "", content)}
            return t
        if parent is None or parent.state == E_DEPRECATED:
            return t
        # A list from before items were beliefs: what it holds is published.
        names = {key} | {normalize_value(c.value) for c in claims}
        mine = set(parent.claim_ids) & {c.id for c in claims}
        held = [v for v in parent.values if normalize_value(v.get("value", "")) in names]
        listed = bool(held) or bool(
            names & {normalize_value(v) for v in (parent.current_value or "").split(", ")})
        if not mine and not listed:
            return t
        t.exists, t.before = True, mine
        if held and not any(v.get("active", True) for v in held):
            return t                                 # retracted
        wording = next((d.get("detail") for d in parent.details
                        if normalize_value(d.get("value", "")) in names), None)
        if wording or listed:
            t.published = {content_key(claims[0].value, wording)}
        else:
            t.published = {t.key_of(c) for c in claims
                           if c.polarity == "asserted" and c.id in mine}
        return t

    def _enough(self, c: Claim, policy, recorded: set[str]) -> bool:
        return (c.id not in recorded and len(set(c.sources)) >= policy.min_sources
                and len(c.evidence_signal_ids) >= policy.min_signals)

    def _reopens(self, c: Claim, review: dict, policy) -> bool:
        """Was a discarded value stated often enough since to show it again?"""
        if policy.reopen_after <= 0 or c.status != C_NEW:
            return False
        since = review.get("decided_at") or review.get("created_at") or 0.0
        fresh = sum(1 for sig in self._s.left.signals_by_ids(c.evidence_signal_ids)
                    if sig.created_at > since)
        return fresh >= policy.reopen_after

    def _validate(self, t: _Target, prop: str, entity_name: str, policy, reviews: dict,
                  recorded: set[str], summary: TickSummary):
        """The claims one belief (or one item of a list) is built from.

        Each statement is compared with what is published for its target:

          confirms   states what is published             -> evidence, always
          new        nothing is published for the target  -> automatic, unless
                                                             `review: required`
          change     differs from, or denies, what is     -> automatic with
                     published                               `review: auto`

        Automatic validation needs the evidence threshold and, for a change, a
        verdict: the gate, then the conflict model. A change nobody could settle
        stays a draft and what is published stays as it was. A statement a
        person (or a source that may approve) made is in force. A discarded one
        stays out, until it was stated often enough since to be shown again.

        Returns the claims in force and, when a change was settled here, the
        decision it was settled with (so the fold does not ask again).
        """
        right = self._s.right
        base: list[Claim] = []
        challengers: list[Claim] = []

        def mark(c: Claim, state: str, **kw) -> None:
            right.set_review(c.id, entity_id=c.entity_id, prop=prop, scope=c.scope,
                             state=state, **kw)

        def hold(c: Claim, reason: str) -> None:
            r = reviews.get(c.id)
            held = r is not None and r["state"] == R_CANDIDATE
            if not held:
                summary.claims_held += 1
            if not held or r.get("reason") != reason:
                mark(c, R_CANDIDATE, reason=reason)

        def accept(c: Claim) -> None:
            r = reviews.get(c.id)
            if r is not None and r["state"] != R_APPROVED:
                mark(c, R_APPROVED, decided_by="auto")
            base.append(c)

        for c in t.claims:
            r = reviews.get(c.id)
            state = r["state"] if r else None
            if state == R_REJECTED:
                if self._reopens(c, r, policy):
                    # Who discarded it, when and why stays on the draft.
                    mark(c, R_CANDIDATE, reason=WAIT_REOPENED, note=r.get("note"),
                         decided_by=r.get("decided_by"), decided_at=r.get("decided_at"))
                    summary.claims_held += 1
                    summary.claims_reopened += 1
                continue
            if any(self._registry.approves(src) for src in c.sources):
                accept(c)
                continue
            if state == R_APPROVED and r.get("decided_by") != "auto":
                base.append(c)                       # a person published it
                continue
            if state == R_CANDIDATE:
                reason = r.get("reason") or (
                    WAIT_PERSON if policy.mode == REVIEW_REQUIRED else WAIT_EVIDENCE)
                if reason in (WAIT_PERSON, WAIT_REOPENED):
                    continue                         # only a person moves it
            established = state == R_APPROVED or (state is None and c.id in t.before)
            challenge = t.exists and t.challenges(c)
            if established and not (challenge and c.status == C_NEW):
                base.append(c)
                continue
            # A new statement, a draft to look at again, or a known statement
            # against what is published that gained evidence.
            person = policy.mode == REVIEW_REQUIRED or (challenge and policy.mode != REVIEW_AUTO)
            if person:
                hold(c, WAIT_PERSON)
            elif not self._enough(c, policy, recorded):
                hold(c, WAIT_EVIDENCE)
            elif challenge:
                challengers.append(c)
            else:
                accept(c)

        if not challengers:
            return base, None
        pool = base + challengers
        decision = route_and_resolve(
            prop, t.views(pool), trust=self.source_trust(),
            signal_sources=self._signal_sources(pool),
            multi=None if t.key is None else False)
        resolution = None
        settled = decision.route != ROUTE_CONTESTED
        if not settled:
            try:
                resolution = self._resolver.resolve(entity_name, prop, decision.competing)
                settled = resolution.status == "settled"
            except Exception:
                log.exception("conflict resolution failed; the change to %s · %s stays a draft",
                              entity_name, prop)
        if not settled:
            for c in challengers:
                hold(c, WAIT_DISPUTED)
            summary.claims_disputed += len(challengers)
            return base, None
        for c in challengers:
            accept(c)
        return base, (decision, resolution)

    def _fold_items(self, entity_id: str, prop: str, held: list[Claim], parent: Etch | None,
                    policy, reviews: dict, recorded: set[str], summary: TickSummary):
        """Fold a list: every item is a belief of its own.

        Statements are grouped by the item they name. Each item is validated and
        folded like a single belief whose value is its content, and written as
        its own row with its own history. Returns the claims in force for the
        whole list and the wording of each published item.
        """
        right = self._s.right
        parent_id = f"{entity_id}::{prop}"
        groups: dict[str, list[Claim]] = {}
        for c in held:
            groups.setdefault(c.value_norm, []).append(c)
        in_force: list[Claim] = []
        details: list[dict] = []
        trust = self.source_trust()
        for key, group in groups.items():
            iid = item_id(parent_id, key)
            item = right.get_etch(iid)
            t = self._item_target(key, group, parent, item)
            claims, pre = self._validate(t, prop, group[0].entity_name, policy, reviews,
                                         recorded, summary)
            if not claims:
                if item is not None and item.state != E_DEPRECATED:
                    self._deprecate(item)
                continue
            entity_name, scope = claims[0].entity_name, claims[0].scope
            if pre is not None:
                decision, res = pre
            else:
                decision = route_and_resolve(prop, t.views(claims), trust=trust,
                                             signal_sources=self._signal_sources(claims),
                                             multi=False)
                res = None
                if decision.route == ROUTE_CONTESTED:
                    res = self._resolver.resolve(entity_name, prop, decision.competing)
            if res is not None:
                value, status, confidence = res.current_value, res.status, res.confidence
                if settings.claims_anonymization:
                    value = scrub(value)
            else:
                value, status, confidence = decision.value, decision.status, decision.confidence
            asserted = [c for c in claims if c.polarity == "asserted"]
            if not asserted:                         # only denials are left in force
                if item is not None and item.state != E_DEPRECATED:
                    self._deprecate(item)
                continue
            wanted = normalize_value(value)
            winner = next((c for c in asserted
                           if normalize_value(c.detail or c.value) == wanted), asserted[0])
            name = winner.value
            content = value if content_key(name, value) != NAME_ONLY else None
            retracted = decision.policy == "retracted"
            label = prop.replace("_", " ")
            narrative = (f"{entity_name} — {label} — {name}: {content}." if content
                         else f"{entity_name} — {label}: {name}.")
            if retracted:
                narrative += " No longer valid: retracted."
            item_details = [{"value": name, "detail": content}] if content else []
            now = time.time()
            if item is None:
                version, created_at, changed = 1, now, True
            else:
                changed = (item.current_value != (content or name) or item.status != status
                           or item.state == E_DEPRECATED
                           or _active(item.values) != _active(decision.values))
                version = item.version + 1 if changed else item.version
                created_at = item.created_at
            occurred, dated = occurred_span(claims), dated_span(claims)
            right.upsert_etch(Etch(
                id=iid, entity_id=entity_id, entity_name=entity_name, property=prop,
                current_value=content or name, status=status, confidence=confidence,
                narrative=narrative, version=version, scope=scope,
                source=", ".join(sorted({s for c in claims for s in c.sources})) or None,
                claim_ids=[c.id for c in claims],
                source_ids=sorted({sid for c in claims for sid in c.evidence_signal_ids}),
                created_at=created_at, updated_at=now, details=item_details,
                evidence=decision.evidence, values=decision.values, state=E_APPROVED,
                parent_id=parent_id, item_key=key, item_name=name,
                occurred_at=occurred[0], last_occurred_at=occurred[1],
                dated_at=dated[0], last_dated_at=dated[1]))
            if changed:
                event_at = max((c.event_time for c in claims if c.event_time), default=now)
                right.add_version(iid, version, content or name, status, confidence, narrative,
                                  [c.id for c in claims if c.status == C_NEW], now, event_at,
                                  item_details, decision.evidence, decision.values)
                summary.items_changed += 1
            in_force.extend(claims)
            if content and not retracted:
                details.append({"value": name, "detail": content})
        for item in right.items_of(parent_id, include_deprecated=False):
            if item.item_key not in groups:          # merged away or erased
                self._deprecate(item)
        details.sort(key=lambda d: d["value"])
        return in_force, details

    def _recorded_only(self, claims: list[Claim]) -> set[str]:
        """Claims that rest only on passively recorded signals, and on fewer of
        them than `record_min_signals`: nobody asked for these to be remembered."""
        need = settings.record_min_signals
        if need <= 1:
            return set()
        short = [c for c in claims if 0 < len(c.evidence_signal_ids) < need]
        if not short:
            return set()
        signals = {s.id: s for s in self._s.left.signals_by_ids(
            sorted({sid for c in short for sid in c.evidence_signal_ids}))}
        out: set[str] = set()
        for c in short:
            found = [signals[sid] for sid in c.evidence_signal_ids if sid in signals]
            if found and all((s.metadata or {}).get("capture") == "record" for s in found):
                out.add(c.id)
        return out

    def _deprecate(self, etch: Etch) -> None:
        """No value of this belief is in force any more. It leaves recall and
        every read, and keeps its history."""
        now = time.time()
        etch.state = E_DEPRECATED
        etch.embedding = None
        etch.version += 1
        etch.updated_at = now
        etch.values = [{**v, "active": False} for v in etch.values]
        etch.narrative = (f"{etch.entity_name} — {etch.property.replace('_', ' ')}: "
                          "no approved value.")
        self._s.right.upsert_etch(etch)
        self._s.right.add_version(etch.id, etch.version, etch.current_value, etch.status,
                                  etch.confidence, etch.narrative, [], now, now,
                                  etch.details, etch.evidence, etch.values)

    # ── training: a person writes knowledge directly ─────────────────────────

    def teach(self, *, scope: str, subject: str, subject_type: str, prop: str,
              value: str, detail: str | None, source: str, actor: dict | None = None,
              polarity: str = "asserted") -> dict:
        """Write one value as stated, without an extraction model, and fold it.

        The text is kept as a signal (so the belief has a quote and a provenance
        like any other), the claim goes through the same identity, meaning
        matching and gate as extracted ones, and `source` decides whether it is
        in force at once (a maintainer is).
        """
        from app.agents import ExtractedClaim
        from app.hashing import content_hash
        from app.stores import Signal
        self.sync_config()
        with self.write_lock:
            entity = self._entities.resolve(subject, subject_type, scope)
            if entity is None:
                raise ValueError(f"subject type {subject_type!r} is declared `ignore`")
            now = time.time()
            text = (detail or value).strip()
            sig_id = content_hash("\x00".join((source, "train", scope, entity.id, prop, text)))
            if self._s.right.is_erased(sig_id):
                raise ValueError("this text was erased before and is refused")
            self._s.left.add_signal(Signal(
                id=sig_id, content=text, source=source, scope=scope,
                metadata={"capture": "train", "property": prop, "label": value},
                embedding=self._embed.embed_one(text), created_at=now, occurred_at=now,
                status=S_EXTRACTED, canonical_id=sig_id, actor=dict(actor or {})))
            rep = self._s.left.get_signal(sig_id)
            summary = TickSummary()
            ec = ExtractedClaim(entity_name=subject, entity_type=subject_type, property=prop,
                                value=value, detail=detail or None, polarity=polarity,
                                confidence=1.0)
            self._direct = True
            try:
                self._write_claim(ec, entity, rep, [source], [sig_id], now, summary)
            finally:
                self._direct = False
            if self._registry.approves(source):
                # Said again by someone who may approve: an earlier rejection or
                # retirement of this very value no longer stands.
                reviews = self._s.right.reviews_for_pair(entity.id, prop)
                for c in self._s.left.claims_for_pair(entity.id, prop):
                    if (c.status == C_NEW and source in c.sources
                            and reviews.get(c.id, {}).get("state") == R_REJECTED):
                        self._s.right.set_review(
                            c.id, entity_id=entity.id, prop=prop, scope=c.scope,
                            state=R_APPROVED, decided_by=source)
                for c in self._s.left.claims_for_pair(entity.id, prop):
                    if c.polarity == "asserted" and sig_id in c.evidence_signal_ids:
                        supersede(self._s, c, by=source)
            self._fold_pass(summary)
        return {"signal_id": sig_id, "entity_id": entity.id, "etch_id": f"{entity.id}::{prop}",
                "claims_written": summary.claims_written, "held": summary.claims_held}

    @contextmanager
    def publishing(self, actor: str, action: str, note: str | None = None):
        """Everything that changes inside is one version of each scope it
        touches, published by `actor` (a person's name; "auto" for the worker)."""
        with self.write_lock:
            previous = self._publisher
            self._publisher = (actor, action, note)
            self._publishing += 1
            try:
                yield
            finally:
                self._publishing -= 1
                try:
                    self._flush_versions()
                finally:
                    self._publisher = previous

    def _flush_versions(self) -> dict[str, int]:
        """Turn the beliefs that changed since the last flush into one new
        version per scope. Returns {scope: version} for what was written."""
        right = self._s.right
        if self._publishing or not right.journal:
            return {}
        ids = list(dict.fromkeys(right.journal))
        right.journal.clear()
        by_scope: dict[str, list[dict]] = {}
        for eid in ids:
            e = right.get_etch(eid)
            if e is None:
                continue
            if e.parent_id is None and e.property in settings.multi_value_set:
                continue                             # a list: its items carry the change
            by_scope.setdefault(e.scope or "", []).append({
                "etch_id": eid, "version": e.version,
                "previous": e.version - 1 if e.version > 1 else None,
                "out": e.state == E_DEPRECATED})
        actor, action, note = self._publisher
        return {scope: right.add_scope_version(scope, actor, action, note, changes)
                for scope, changes in sorted(by_scope.items())}

    def _fold_pass(self, summary: TickSummary) -> None:
        try:
            self._fold_pairs(summary)
        finally:
            self._flush_versions()

    def _fold_pairs(self, summary: TickSummary) -> None:
        pairs = list(self._s.left.pairs_with_new_claims())
        seen_pairs = set(pairs)
        i = 0
        while i < len(pairs):
            entity_id, prop = pairs[i]
            i += 1
            held = self._s.left.claims_for_pair(entity_id, prop)
            if not held:
                continue
            summary.pairs_folded += 1
            etch_id = f"{entity_id}::{prop}"
            existing = self._s.right.get_etch(etch_id)
            # Only statements in force are folded. The rest wait as drafts (or
            # were discarded), and what agents read stays as it was.
            policy = self._registry.review_policy(prop, held[0].scope)
            reviews = self._s.right.reviews_for_pair(entity_id, prop)
            recorded = self._recorded_only(held)
            is_list = prop in settings.multi_value_set
            pre, item_details = None, []
            if is_list:
                claims, item_details = self._fold_items(
                    entity_id, prop, held, existing, policy, reviews, recorded, summary)
            else:
                claims, pre = self._validate(
                    self._single_target(held, existing), prop, held[0].entity_name,
                    policy, reviews, recorded, summary)
            if not claims:
                self._s.left.set_claims_status([c.id for c in held], C_CONSOLIDATED)
                if existing is not None and existing.state != E_DEPRECATED:
                    self._deprecate(existing)
                    summary.etches_updated += 1
                continue
            entity_name = claims[0].entity_name
            scope = claims[0].scope
            res = None
            if pre is not None:
                decision, res = pre                 # the change was settled in validation
            else:
                decision = route_and_resolve(
                    prop, claims, trust=self.source_trust(),
                    signal_sources=self._signal_sources(claims))

            if decision.route == ROUTE_CONTESTED:
                if res is None:
                    res = self._resolver.resolve(entity_name, prop, decision.competing)
                value, status = res.current_value, res.status
                confidence, narrative = res.confidence, res.narrative
                if settings.claims_anonymization:  # safety net over LLM output
                    value, narrative = scrub(value), scrub(narrative)
                summary.contested += 1
            else:
                value, status = decision.value, decision.status
                confidence = decision.confidence
                narrative = f"{entity_name} — {prop.replace('_', ' ')}: {value}."

            evidence = decision.evidence
            values = decision.values
            details = item_details if is_list else select_details(prop, claims, value)
            if details:
                # The narrative is what recall embeds and returns, so it carries
                # the wording, not just the labels.
                narrative = (f"{entity_name} — {prop.replace('_', ' ')}: "
                             + "; ".join(f"{d['value']} — {d['detail']}" for d in details) + ".")
            if decision.policy == "retracted":
                narrative += " No longer valid: retracted."

            now = time.time()

            if existing is None:
                version, created_at, changed = 1, now, True
            elif (existing.current_value != value or existing.status != status
                  or existing.state == E_DEPRECATED
                  or existing.details != details
                  or (existing.values and _active(existing.values) != _active(values))):
                version, created_at, changed = existing.version + 1, existing.created_at, True
            else:
                version, created_at, changed = existing.version, existing.created_at, False

            object_ids = {c.value_entity_id for c in claims if c.value_entity_id}
            value_entity_id = object_ids.pop() if len(object_ids) == 1 else None
            source_ids = sorted({sid for c in claims for sid in c.evidence_signal_ids})
            sources = sorted({s for c in claims for s in c.sources})
            new_claim_ids = [c.id for c in claims if c.status == C_NEW]

            # A list spans its items; a single belief is dated by the
            # statements of the value now in force.
            occurred = occurred_span(claims, None if is_list else value)
            dated = dated_span(claims, None if is_list else value)
            etch = Etch(
                id=etch_id, entity_id=entity_id, entity_name=entity_name, property=prop,
                current_value=value, status=status, confidence=confidence,
                narrative=narrative, version=version, scope=scope,
                source=", ".join(sources) if sources else None,
                claim_ids=[c.id for c in claims], source_ids=source_ids,
                created_at=created_at, updated_at=now,
                embedding=self._embed.embed_one(narrative),
                value_entity_id=value_entity_id, details=details,
                evidence=evidence, values=values,
                occurred_at=occurred[0], last_occurred_at=occurred[1],
                dated_at=dated[0], last_dated_at=dated[1],
            )
            self._s.right.upsert_etch(etch)

            if changed:
                # When the newest fact behind this belief became true. Claims
                # carry occurred_at / an extracted date, so this is the real
                # timeline even when the records arrived late or out of order.
                event_at = max((c.event_time for c in claims if c.event_time), default=now)
                self._s.right.add_version(etch_id, version, value, status, confidence,
                                          narrative, new_claim_ids, now, event_at, details,
                                          evidence, values)
                if existing is None:
                    summary.etches_formed += 1
                else:
                    summary.etches_updated += 1

            self._s.left.set_claims_status([c.id for c in held], C_CONSOLIDATED)

            if (existing is not None and changed and existing.current_value
                    and normalize_value(existing.current_value) != normalize_value(value)
                    and prop not in settings.multi_value_set):
                for pair in self._retire_reverse(entity_id, entity_name, scope,
                                                 existing.current_value, claims, summary):
                    if pair not in seen_pairs:          # fold the retraction this tick
                        seen_pairs.add(pair)
                        pairs.append(pair)

    def _retire_reverse(self, entity_id: str, entity_name: str, scope: str | None,
                        old_value: str, claims: list[Claim],
                        summary: TickSummary) -> list[tuple[str, str]]:
        """Retire the beliefs that state a replaced fact from the other side.

        "Acme · account_manager = Lisa" often comes with "Lisa · account_manager_for
        = Acme" from the same record. When Acme's account manager becomes Tom, the
        reverse belief would stay current and keep answering "Lisa" to anyone who
        searches for it. So: on the entity named by the old value, every belief
        whose value names this subject, and which rests only on the evidence of the
        replaced value, gets a negation from the evidence of the new one. The gate
        then marks it retracted ("No longer valid"), with its history intact.
        Returns the (entity, property) pairs that now need folding.
        """
        old_norm = normalize_value(old_value)
        old_evidence = {sid for c in claims if c.polarity == "asserted"
                        and (c.value_norm == old_norm or normalize_value(c.value) == old_norm)
                        for sid in c.evidence_signal_ids}
        newer = [c for c in claims if c.status == C_NEW and c.polarity == "asserted"
                 and normalize_value(c.value) != old_norm]
        if not old_evidence or not newer:
            return []
        subject_names = {normalize_entity_name(entity_name), normalize_entity_name(entity_name, "person")}
        right = self._s.right
        others = {e.id: e for name in {normalize_entity_name(old_value),
                                       normalize_entity_name(old_value, "person")}
                  for e in right.find_entities_by_alias(name, scope) if e.id != entity_id}
        evidence = sorted({sid for c in newer for sid in c.evidence_signal_ids})
        sources = sorted({src for c in newer for src in c.sources})
        when = max((c.event_time for c in newer), default=time.time())
        touched: list[tuple[str, str]] = []
        for other in others.values():
            for etch in right.etches_for_entity(other.id, scope=scope):
                if etch.property in settings.multi_value_set:
                    continue
                names_subject = (etch.value_entity_id == entity_id or
                                 normalize_entity_name(etch.current_value) in subject_names or
                                 normalize_entity_name(etch.current_value, "person") in subject_names)
                if not names_subject or not set(etch.source_ids) <= old_evidence:
                    continue
                asserted = [c for c in self._s.left.claims_for_pair(other.id, etch.property)
                            if c.polarity == "asserted"
                            and normalize_value(c.value) == normalize_value(etch.current_value)]
                if not asserted or all(c.event_time >= when for c in asserted):
                    continue                            # nothing older to retire
                ref = asserted[0]
                now = time.time()
                self._s.left.upsert_claim(Claim(
                    id=claim_hash(other.id, etch.property, ref.value_norm, "negated"),
                    entity_id=other.id, entity_name=etch.entity_name, property=etch.property,
                    value=ref.value, value_norm=ref.value_norm, polarity="negated",
                    event_time=when, ingest_time=now, sources=sources,
                    evidence_signal_ids=evidence, corroboration_count=len(evidence),
                    confidence=max(c.confidence for c in newer),
                    value_entity_id=ref.value_entity_id, scope=etch.scope, status=C_NEW,
                    created_at=now, updated_at=now))
                summary.reverse_retired += 1
                touched.append((other.id, etch.property))
        return touched


def supersede(stores: Stores, claim: Claim, *, by: str) -> int:
    """A person put this statement in force: what it competes with goes out.

    For a single belief those are the other values; for an item of a list, its
    other contents (other items stand side by side and are untouched). They are
    discarded as replaced, so the person's decision holds whatever the gate
    would make of the evidence, and they can be reopened like any discard.
    Returns the statements replaced."""
    if claim.polarity != "asserted":
        return 0
    is_list = claim.property in settings.multi_value_set
    reviews = stores.right.reviews_for_pair(claim.entity_id, claim.property)
    out = []
    for c in stores.left.claims_for_pair(claim.entity_id, claim.property):
        if c.id == claim.id or c.polarity != "asserted":
            continue
        if is_list != (c.value_norm == claim.value_norm):
            continue                     # list: same item only; single: other values only
        if reviews.get(c.id, {}).get("state") in (R_REJECTED, R_CANDIDATE):
            continue
        stores.right.set_review(c.id, entity_id=c.entity_id, prop=c.property, scope=c.scope,
                                state=R_REJECTED, decided_by=by, note="replaced")
        out.append(c.id)
    if out:
        stores.left.set_claims_status(out, C_NEW)
    return len(out)


def _active(values: list[dict]) -> set[tuple[str, bool]]:
    """Which values are in force — what a new version must be written for."""
    return {(v.get("value", ""), bool(v.get("active", True))) for v in values}


# ── Background loop ──────────────────────────────────────────────────────────

class WorkerLoop:
    def __init__(self, pipeline: Pipeline) -> None:
        self._pipeline = pipeline
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._last_consolidation = time.time()

    def _consolidate_due(self) -> bool:
        every = settings.consolidate_interval_seconds
        return (every > 0 and time.time() - self._last_consolidation >= every
                and bool(self._pipeline.registry.meaning_properties()))

    def _consolidate(self) -> None:
        from app.consolidate import Consolidator
        self._last_consolidation = time.time()
        report = Consolidator(self._pipeline).run(dry_run=False)
        totals = report.to_dict()["totals"]
        if totals["model_calls"]:
            log.info("value consolidation: %s", totals)

    def start(self) -> None:
        if self._task is None:
            self._stop.clear()
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await self._task
            self._task = None

    async def _run(self) -> None:
        log.info("etchmem worker loop started (interval=%ss)", settings.worker_interval_seconds)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._pipeline.run_once)
            except Exception:  # never let the loop die
                log.exception("worker tick failed")
            if self._consolidate_due():
                try:
                    await asyncio.to_thread(self._consolidate)
                except Exception:
                    log.exception("value consolidation failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=settings.worker_interval_seconds)
            except asyncio.TimeoutError:
                pass
