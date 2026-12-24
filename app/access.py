"""
Who is calling, and what they may read and write.

Three kinds of caller, all identified by a key sent as `Authorization: Bearer
<key>` or `X-API-Key: <key>`:

  admin     ETCHMEM_API_KEY (comma-separated to rotate). Everything.
  operator  ETCHMEM_UI_TOKEN__<NAME>. The same rights as admin, with a name:
            what this person approves or writes in the UI is recorded as theirs.
            Tokens, not accounts: no passwords, roles or groups.
  agent     ETCHMEM_AGENT__<NAME>__KEY, with permissions from agents.yaml in
            the configuration folder. An agent reads only the collections it
            is granted, sees only approved knowledge, and its deposits are
            stamped with its own scope and writer name, whatever it sends.

Keys live in the environment (or `.env`), never in the configuration folder,
so that folder can sit in Git. With no key of any kind set, etchmem is open:
local use only.

An admin or operator may add `X-Etchmem-As-Agent: <name>` to a read: the call
is then answered exactly as that agent would get it ("preview as this agent").
"""
from __future__ import annotations

import hmac
import os
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable

from app.config import settings
from app.configstream import ALL, ALL_COLLECTION, AgentSpec, Collection, Snapshot, agent_key, stream

ADMIN, OPERATOR, AGENT, OPEN = "admin", "operator", "agent", "open"
_AGENT_PREFIX, _AGENT_SUFFIX = "ETCHMEM_AGENT__", "__KEY"
_UI_PREFIX = "ETCHMEM_UI_TOKEN__"


@dataclass(frozen=True)
class Principal:
    kind: str = OPEN
    name: str = "anonymous"
    agent: AgentSpec | None = None
    preview: bool = False                     # an admin looking through an agent's eyes

    @property
    def is_admin(self) -> bool:
        return self.kind in (ADMIN, OPERATOR, OPEN)

    @property
    def is_agent(self) -> bool:
        return self.kind == AGENT

    @property
    def actor(self) -> str:
        """The name recorded on what this caller does."""
        return self.name


_current: ContextVar[Principal | None] = ContextVar("etchmem_principal", default=None)


def current() -> Principal:
    """The caller of the request being served. Outside a request (tests calling
    the service directly, the worker): open."""
    return _current.get() or Principal()


def set_current(principal: Principal | None):
    return _current.set(principal)


def reset_current(token) -> None:
    _current.reset(token)


# ── keys ─────────────────────────────────────────────────────────────────────

_dotenv_cache: tuple[float, dict[str, str]] = (-1.0, {})


def _dotenv() -> dict[str, str]:
    """`.env` in the working folder, re-read when the file changes."""
    global _dotenv_cache
    try:
        mtime = os.stat(".env").st_mtime
    except OSError:
        return {}
    if mtime != _dotenv_cache[0]:
        try:
            from dotenv import dotenv_values
            _dotenv_cache = (mtime, {k: v for k, v in dotenv_values(".env").items() if v})
        except Exception:
            _dotenv_cache = (mtime, {})
    return _dotenv_cache[1]


def _environment() -> dict[str, str]:
    """os.environ, plus `.env` for the per-agent and per-operator keys (the
    Settings class only reads the names it declares)."""
    return {**_dotenv(), **os.environ}


def agent_keys() -> dict[str, str]:
    """agent (normalised name) → key, from ETCHMEM_AGENT__<NAME>__KEY."""
    out: dict[str, str] = {}
    for name, value in _environment().items():
        if name.startswith(_AGENT_PREFIX) and name.endswith(_AGENT_SUFFIX) and value.strip():
            out[agent_key(name[len(_AGENT_PREFIX):-len(_AGENT_SUFFIX)])] = value.strip()
    return out


def ui_tokens() -> dict[str, str]:
    """operator name → token, from ETCHMEM_UI_TOKEN__<NAME>."""
    out: dict[str, str] = {}
    for name, value in _environment().items():
        if name.startswith(_UI_PREFIX) and value.strip():
            out[name[len(_UI_PREFIX):].lower()] = value.strip()
    return out


def auth_required() -> bool:
    return bool(settings.api_keys or agent_keys() or ui_tokens())


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def authenticate(given: str | None, as_agent: str | None = None) -> Principal | None:
    """The caller behind a key, or None when the key is missing or unknown."""
    snap = stream.current()
    principal: Principal | None = None
    if not auth_required():
        principal = Principal()
    elif given:
        if any(_same(given, k) for k in settings.api_keys):
            principal = Principal(ADMIN, "admin")
        if principal is None:
            for name, token in ui_tokens().items():
                if _same(given, token):
                    principal = Principal(OPERATOR, name)
                    break
        if principal is None:
            for name, key in agent_keys().items():
                if _same(given, key):
                    spec = snap.agents.get(name)
                    if spec is None:
                        return None       # a key for an agent the configuration does not know
                    principal = Principal(AGENT, spec.name, spec)
                    break
    if principal is None:
        return None
    if as_agent and principal.is_admin:
        spec = snap.agent(as_agent)
        if spec is None:
            return None
        return Principal(AGENT, spec.name, spec, preview=True)
    return principal


def agents_overview(snap: Snapshot) -> list[dict]:
    keys = agent_keys()
    out = [{**a.to_dict(), "has_key": k in keys} for k, a in sorted(snap.agents.items())]
    out += [{"name": k, "description": "", "reads": [], "writes": None, "has_key": True,
             "unknown": True} for k in sorted(keys) if k not in snap.agents]
    return out


# ── what may be read ─────────────────────────────────────────────────────────

class Access:
    """A read filter: the union of some collections, optionally narrowed to
    kinds. `None` collections = no limit."""

    def __init__(self, snap: Snapshot, collections: list[Collection] | None,
                 kinds: tuple[str, ...] = (), own_source: str | None = None,
                 signals: bool = True, candidates: bool = False) -> None:
        self._snap = snap
        self.collections = collections
        self.kinds = tuple(kinds)
        self.own_source = own_source
        self._signals = signals
        self.candidates = candidates          # may see knowledge that is not approved

    @property
    def unrestricted(self) -> bool:
        return (self.collections is None or any(c.name == ALL for c in self.collections)) \
            and not self.kinds

    def allows(self, scope: str | None, prop: str | None,
               entity_type: Callable[[], str | None] | None = None) -> bool:
        kind = self._snap.registry.kind_of(prop or "")
        if self.kinds and kind not in self.kinds:
            return False
        if self.collections is None:
            return True
        return any(c.matches(scope, prop, kind, entity_type) for c in self.collections)

    def signal_ok(self, scope: str | None, source: str | None, metadata: dict | None) -> bool:
        """May a RAW signal be shown? Raw text is not reviewed and has no kind
        yet. An agent gets only what it deposited itself. An admin narrowing to
        a collection gets signals where that collection covers the whole scope,
        and never passively recorded ones."""
        if not self._signals:
            return False
        if self.own_source is not None:
            return source == self.own_source
        if self.unrestricted:
            return True
        if (metadata or {}).get("capture") == "record":
            return False
        if self.kinds:
            return False
        if self.collections is None:
            return True
        return any(c.whole_scopes and c.covers_scope(scope) for c in self.collections)

    def scope_hint(self) -> list[str] | None:
        """The exact scopes this filter can ever match, when that is knowable."""
        if self.collections is None:
            return None
        out: set[str] = set()
        for c in self.collections:
            if not c.scopes or any(ch in s for s in c.scopes for ch in "*?["):
                return None
            out.update(c.scopes)
        return sorted(out)

    def narrow(self, scope):
        """A scope filter, cut down to what this access can match at all."""
        hint = self.scope_hint()
        if hint is None:
            return scope
        if scope is None:
            return hint
        asked = [scope] if isinstance(scope, str) else list(scope)
        return [s for s in asked if s in hint]


def access_for(principal: Principal, collection: str | list[str] | None = None,
               kinds: str | list[str] | tuple[str, ...] | None = None) -> Access:
    """The read filter for this caller, optionally narrowed to named collections
    and kinds. An agent can only narrow what it was granted, never widen it."""
    snap = stream.current()
    wanted = _names(collection)
    kind_filter = tuple(_names(kinds) or ())
    if principal.is_agent:
        granted = list(principal.agent.reads)
        names = [c for c in wanted if c in granted] if wanted is not None else granted
        cols = [c for c in (snap.collection(n) for n in names) if c is not None]
        return Access(snap, cols, kind_filter, own_source=principal.agent.write_source)
    if wanted is None:
        return Access(snap, None, kind_filter, candidates=True)
    cols = [c for c in (snap.collection(n) for n in wanted) if c is not None]
    return Access(snap, cols, kind_filter, candidates=True)


def _names(value) -> list[str] | None:
    if value is None:
        return None
    items = [value] if isinstance(value, str) else list(value)
    out = [p.strip() for v in items for p in str(v).split(",") if p.strip()]
    return out or None


__all__ = ["Access", "Principal", "access_for", "authenticate", "auth_required", "current",
           "set_current", "reset_current", "agent_keys", "ui_tokens", "agents_overview",
           "ALL_COLLECTION"]
