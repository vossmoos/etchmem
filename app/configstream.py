"""
The configuration stream: what changes day to day, kept outside the image.

etchmem follows one folder and reloads it without a restart:

    <config_dir>/
      ext/*.yaml          vocabulary: properties and their kind, entities, source trust
      collections.yaml    saved views of knowledge: scopes x kinds (x properties, types)
      agents.yaml         per agent: which collections it reads, where its writes go

The folder is the contract (ETCHMEM_CONFIG_DIR, default ./config). It can be a
mounted volume, or etchmem fills it itself from a Git repository
(ETCHMEM_CONFIG_REPO, e.g. a GitHub repo) that it pulls on a cadence, the way
Argo CD follows a repository. Without the folder, only ETCHMEM_EXT_DIR is read,
as before 0.6, and there are no collections or agents.

A change is checked as a whole. If it is invalid, the last good configuration
stays in force and the problem is reported in /health, GET /v1/config and the
UI. `python -m app.cli validate <dir>` runs the same check in CI.

The version of a configuration is the Git commit when it comes from a
repository, else a hash of the files. It is stamped on /health, on activity
entries and on every `brief`, so it is known which rules an agent ran with.

Agent keys are NOT here: they come from the environment
(ETCHMEM_AGENT__<NAME>__KEY), so the folder holds nothing secret.
"""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import yaml

from app.ext import (KINDS, REVIEW_MODES, ExtRegistry, ReviewRules, ScopeReview,
                     read_extensions)

log = logging.getLogger("etchmem.config")

ALL = "all"                                   # the built-in collection: everything
_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
MODE_FOLDER, MODE_GIT, MODE_LEGACY = "folder", "git", "ext-only"


def _tuple(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(p.strip() for p in value.split(",") if p.strip())
    return tuple(str(v).strip() for v in value if str(v).strip())


@dataclass(frozen=True)
class Collection:
    """A saved view over the one pool of knowledge. Empty filter = no limit."""
    name: str
    description: str = ""
    scopes: tuple[str, ...] = ()              # exact names or globs ("ebdr/*")
    kinds: tuple[str, ...] = ()
    properties: tuple[str, ...] = ()
    entity_types: tuple[str, ...] = ()

    def matches(self, scope: str | None, prop: str | None, kind: str,
                entity_type: Callable[[], str | None] | None = None) -> bool:
        if self.scopes and not any(fnmatch.fnmatchcase(scope or "", p) for p in self.scopes):
            return False
        if self.kinds and kind not in self.kinds:
            return False
        if self.properties and prop not in self.properties:
            return False
        if self.entity_types:
            etype = entity_type() if entity_type else None
            if etype not in self.entity_types:
                return False
        return True

    @property
    def whole_scopes(self) -> bool:
        """Does it cover its scopes entirely (no kind, property or type filter)?"""
        return not (self.kinds or self.properties or self.entity_types)

    def covers_scope(self, scope: str | None) -> bool:
        return not self.scopes or any(fnmatch.fnmatchcase(scope or "", p) for p in self.scopes)

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description,
                "scopes": list(self.scopes), "kinds": list(self.kinds),
                "properties": list(self.properties), "entity_types": list(self.entity_types)}


ALL_COLLECTION = Collection(name=ALL, description="Everything in memory.")


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str = ""
    reads: tuple[str, ...] = ()               # collection names; () = reads nothing
    write_scope: str | None = None            # deposits are pinned to this scope ...
    write_scopes: tuple[str, ...] = ()        # ... unless it names one of these
    write_source: str = ""                    # the writer its deposits are stamped with

    @property
    def can_write(self) -> bool:
        return bool(self.write_scope)

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description,
                "reads": list(self.reads),
                "writes": ({"scope": self.write_scope, "scopes": list(self.write_scopes),
                            "source": self.write_source} if self.can_write else None)}


@dataclass
class Snapshot:
    version: str = "none"
    mode: str = MODE_LEGACY
    dir: str = ""
    ext_dir: str = ""
    registry: ExtRegistry = field(default_factory=lambda: ExtRegistry([], [], []))
    collections: dict[str, Collection] = field(default_factory=dict)
    agents: dict[str, AgentSpec] = field(default_factory=dict)
    loaded_at: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def collection(self, name: str) -> Collection | None:
        return ALL_COLLECTION if name == ALL else self.collections.get(name)

    def agent(self, name: str) -> AgentSpec | None:
        return self.agents.get(agent_key(name))


class ConfigError(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def agent_key(name: str) -> str:
    """How an agent is matched between agents.yaml and the environment:
    `sales-bot`, `sales_bot` and ETCHMEM_AGENT__SALES_BOT__KEY are one agent."""
    return name.strip().lower().replace("-", "_")


# ── reading a folder ─────────────────────────────────────────────────────────

def _read_yaml(path: str, label: str, problems: list[str]) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
    except (yaml.YAMLError, OSError) as exc:
        problems.append(f"{label}: cannot be read: {str(exc).splitlines()[0]}")
        return {}
    if not isinstance(doc, dict):
        problems.append(f"{label}: must be a mapping")
        return {}
    return doc


def _first(folder: str, stem: str) -> str:
    for ext in (".yaml", ".yml"):
        if os.path.isfile(os.path.join(folder, stem + ext)):
            return os.path.join(folder, stem + ext)
    return os.path.join(folder, stem + ".yaml")


def _collections(doc: dict, problems: list[str]) -> dict[str, Collection]:
    raw = doc.get("collections", doc) or {}
    out: dict[str, Collection] = {}
    if not isinstance(raw, dict):
        problems.append("collections.yaml: `collections` must be a mapping of name to filter")
        return out
    for name, body in raw.items():
        name = str(name).strip()
        if not _NAME.match(name):
            problems.append(f"collections.yaml: {name!r}: use lowercase letters, digits, - _ .")
            continue
        if name == ALL:
            problems.append("collections.yaml: `all` is built in and cannot be redefined")
            continue
        body = body or {}
        if not isinstance(body, dict):
            problems.append(f"collections.yaml: {name}: must be a mapping")
            continue
        unknown = set(body) - {"description", "scopes", "scope", "kinds", "kind",
                               "properties", "entity_types"}
        if unknown:
            problems.append(f"collections.yaml: {name}: unknown key(s) {', '.join(sorted(unknown))}")
        kinds = _tuple(body.get("kinds", body.get("kind")))
        wrong = [k for k in kinds if k not in KINDS]
        if wrong:
            problems.append(f"collections.yaml: {name}: unknown kind(s) {', '.join(wrong)} "
                            f"(use {', '.join(KINDS)})")
        out[name] = Collection(
            name=name, description=str(body.get("description", "") or "").strip(),
            scopes=_tuple(body.get("scopes", body.get("scope"))), kinds=kinds,
            properties=_tuple(body.get("properties")),
            entity_types=_tuple(body.get("entity_types")))
    return out


def _agents(doc: dict, collections: dict[str, Collection],
            problems: list[str]) -> dict[str, AgentSpec]:
    raw = doc.get("agents", doc) or {}
    out: dict[str, AgentSpec] = {}
    if not isinstance(raw, dict):
        problems.append("agents.yaml: `agents` must be a mapping of name to permissions")
        return out
    for name, body in raw.items():
        name = str(name).strip()
        if not _NAME.match(name):
            problems.append(f"agents.yaml: {name!r}: use lowercase letters, digits, - _ .")
            continue
        body = body or {}
        if not isinstance(body, dict):
            problems.append(f"agents.yaml: {name}: must be a mapping")
            continue
        unknown = set(body) - {"description", "reads", "writes"}
        if unknown:
            problems.append(f"agents.yaml: {name}: unknown key(s) {', '.join(sorted(unknown))}")
        if any(k in body for k in ("key", "key_sha256", "token")):
            problems.append(f"agents.yaml: {name}: keys do not belong in this file; set "
                            f"ETCHMEM_AGENT__{agent_key(name).upper()}__KEY in the environment")
        reads = _tuple(body.get("reads"))
        for c in reads:
            if c != ALL and c not in collections:
                problems.append(f"agents.yaml: {name}: reads unknown collection {c!r}")
        writes = body.get("writes") or {}
        if isinstance(writes, str):
            writes = {"scope": writes}
        if not isinstance(writes, dict):
            problems.append(f"agents.yaml: {name}: `writes` must be a mapping with `scope`")
            writes = {}
        scope = str(writes.get("scope", "") or "").strip() or None
        scopes = _tuple(writes.get("scopes"))
        if scopes and not scope:
            scope = scopes[0]
        key = agent_key(name)
        if key in out:
            problems.append(f"agents.yaml: {name}: same agent as {out[key].name}")
        out[key] = AgentSpec(
            name=name, description=str(body.get("description", "") or "").strip(),
            reads=reads, write_scope=scope, write_scopes=scopes,
            write_source=str(writes.get("source", "") or "").strip() or name)
    return out


def _mode(value, where: str, problems: list[str]) -> str | None:
    mode = str(value or "").strip().lower()
    if mode in REVIEW_MODES:
        return mode
    problems.append(f"review.yaml: {where}: must be one of {', '.join(REVIEW_MODES)}")
    return None


def _count(value, where: str, problems: list[str]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        problems.append(f"review.yaml: {where}: must be a whole number, 0 or more")
        return None
    return value


def _review(doc: dict, registry: ExtRegistry, problems: list[str]) -> ReviewRules:
    """review.yaml: `defaults` per kind, and `scopes` with a kind (or `*`) and
    `properties` each. Optional; without it the vocabulary decides alone."""
    known = {s.name for s in registry.specs}
    defaults: dict[str, str] = {}
    raw = doc.get("defaults") or {}
    if not isinstance(raw, dict):
        problems.append("review.yaml: `defaults` must be a mapping")
        raw = {}
    reopen = _count(raw.get("reopen_after_signals"), "defaults.reopen_after_signals", problems)
    for key, value in raw.items():
        if key == "reopen_after_signals":
            continue
        if key not in KINDS:
            problems.append(f"review.yaml: defaults: unknown kind {key!r} "
                            f"(use {', '.join(KINDS)})")
            continue
        mode = _mode(value, f"defaults.{key}", problems)
        if mode:
            defaults[key] = mode
    scopes: list[ScopeReview] = []
    raw = doc.get("scopes") or {}
    if not isinstance(raw, dict):
        problems.append("review.yaml: `scopes` must be a mapping of scope to settings")
        raw = {}
    for pattern, body in raw.items():
        pattern = str(pattern)
        if not isinstance(body, dict):
            problems.append(f"review.yaml: scopes.{pattern}: must be a mapping")
            continue
        kinds: dict[str, str] = {}
        props: dict[str, str] = {}
        for key, value in body.items():
            where = f"scopes.{pattern}.{key}"
            if key == "reopen_after_signals":
                continue
            if key == "properties":
                if not isinstance(value, dict):
                    problems.append(f"review.yaml: {where}: must be a mapping")
                    continue
                for prop, m in value.items():
                    if known and str(prop) not in known:
                        problems.append(f"review.yaml: {where}: property {prop!r} is not "
                                        "declared in ext/")
                    mode = _mode(m, f"{where}.{prop}", problems)
                    if mode:
                        props[str(prop)] = mode
                continue
            if key != "*" and key not in KINDS:
                problems.append(f"review.yaml: {where}: unknown kind "
                                f"(use {', '.join(KINDS)} or \"*\")")
                continue
            mode = _mode(value, where, problems)
            if mode:
                kinds[str(key)] = mode
        scopes.append(ScopeReview(
            pattern=pattern, kinds=kinds, properties=props,
            reopen_after_signals=_count(body.get("reopen_after_signals"),
                                        f"scopes.{pattern}.reopen_after_signals", problems)))
    return ReviewRules(defaults=defaults, reopen_after_signals=reopen, scopes=tuple(scopes))


def read_folder(config_dir: str | None, ext_dir: str | None,
                mode: str = MODE_FOLDER) -> tuple[Snapshot, list[str]]:
    """Everything a configuration folder declares, and what is wrong with it."""
    problems: list[str] = []
    registry = read_extensions(ext_dir, problems)
    collections: dict[str, Collection] = {}
    agents: dict[str, AgentSpec] = {}
    if config_dir and os.path.isdir(config_dir):
        collections = _collections(
            _read_yaml(_first(config_dir, "collections"), "collections.yaml", problems), problems)
        agents = _agents(
            _read_yaml(_first(config_dir, "agents"), "agents.yaml", problems),
            collections, problems)
        registry.rules = _review(
            _read_yaml(_first(config_dir, "review"), "review.yaml", problems),
            registry, problems)
        known = {s.name for s in registry.specs}
        for c in collections.values():
            for p in c.properties:
                if p not in known:
                    problems.append(f"collections.yaml: {c.name}: property {p!r} is not "
                                    "declared in ext/")
    snap = Snapshot(mode=mode, dir=config_dir or "", ext_dir=ext_dir or "", registry=registry,
                    collections=collections, agents=agents, loaded_at=time.time())
    return snap, problems


def _files(config_dir: str | None, ext_dir: str | None) -> list[str]:
    out: list[str] = []
    if ext_dir and os.path.isdir(ext_dir):
        out += [os.path.join(ext_dir, n) for n in os.listdir(ext_dir)
                if n.endswith((".yaml", ".yml"))]
    if config_dir and os.path.isdir(config_dir):
        out += [os.path.join(config_dir, n) for n in os.listdir(config_dir)
                if n.endswith((".yaml", ".yml"))]
    return sorted(out)


def _stat_print(config_dir: str | None, ext_dir: str | None) -> tuple:
    """Changes when any configuration file was added, removed or rewritten."""
    out = [config_dir or "", ext_dir or ""]
    for fp in _files(config_dir, ext_dir):
        try:
            st = os.stat(fp)
            out.append((fp, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((fp, 0, 0))
    return tuple(out)


def _content_version(config_dir: str | None, ext_dir: str | None) -> str:
    h = hashlib.sha256()
    for fp in _files(config_dir, ext_dir):
        try:
            with open(fp, "rb") as f:
                h.update(os.path.basename(fp).encode() + b"\x00" + f.read() + b"\x00")
        except OSError:
            continue
    return h.hexdigest()[:12]


# ── Git ──────────────────────────────────────────────────────────────────────

class GitSync:
    """Keeps a read-only checkout of the configuration repository up to date."""

    def __init__(self, repo: str, ref: str, token: str, dest: str) -> None:
        self.repo, self.ref, self.token, self.dest = repo, ref or "main", token, dest
        self.commit = ""
        self.synced_at = 0.0
        self.error = ""

    def _git(self, *args: str, cwd: str | None = None) -> str:
        cmd = ["git"]
        if self.token and self.repo.startswith("http"):
            basic = base64.b64encode(f"x-access-token:{self.token}".encode()).decode()
            cmd += ["-c", f"http.extraheader=AUTHORIZATION: basic {basic}"]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        done = subprocess.run([*cmd, *args], cwd=cwd, env=env, capture_output=True,
                              text=True, timeout=120)
        if done.returncode != 0:
            raise RuntimeError((done.stderr or done.stdout).strip().splitlines()[-1]
                               if (done.stderr or done.stdout).strip() else "git failed")
        return done.stdout.strip()

    def sync(self) -> bool:
        """Clone or pull. True when the checkout moved to another commit."""
        before = self.commit
        try:
            if not os.path.isdir(os.path.join(self.dest, ".git")):
                os.makedirs(os.path.dirname(self.dest) or ".", exist_ok=True)
                self._git("clone", "--depth", "1", "--branch", self.ref, self.repo, self.dest)
            else:
                self._git("fetch", "--depth", "1", "origin", self.ref, cwd=self.dest)
                self._git("reset", "--hard", "FETCH_HEAD", cwd=self.dest)
            self.commit = self._git("rev-parse", "--short=12", "HEAD", cwd=self.dest)
            self.error = ""
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            self.error = str(exc)
            log.warning("config repository sync failed: %s", self.error)
        self.synced_at = time.time()
        return bool(self.commit) and self.commit != before


# ── the stream ───────────────────────────────────────────────────────────────

class ConfigStream:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snap: Snapshot | None = None
        self._print: tuple | None = None
        self.error: list[str] = []            # why the newest change was refused
        self.error_at = 0.0
        self._git: GitSync | None = None
        # Called with ("loaded" | "refused", version, problems).
        self._listeners: list[Callable[[str, str, list[str]], None]] = []

    # -- where the configuration is -------------------------------------------
    def _git_sync(self) -> GitSync | None:
        from app.config import settings
        if not settings.config_repo:
            self._git = None
            return None
        dest = os.path.join(settings.data_dir, "config-repo")
        g = self._git
        if g is None or (g.repo, g.ref, g.dest) != (settings.config_repo,
                                                    settings.config_ref or "main", dest):
            g = self._git = GitSync(settings.config_repo, settings.config_ref,
                                    settings.config_token, dest)
        g.token = settings.config_token
        return g

    def _where(self) -> tuple[str | None, str | None, str]:
        from app.config import settings
        git = self._git_sync()
        if git is not None:
            root = os.path.join(git.dest, settings.config_repo_path.strip("/"))
            return root, os.path.join(root, "ext"), MODE_GIT
        if settings.config_dir and os.path.isdir(settings.config_dir):
            return settings.config_dir, os.path.join(settings.config_dir, "ext"), MODE_FOLDER
        return None, settings.ext_dir, MODE_LEGACY

    # -- reading ----------------------------------------------------------------
    def current(self) -> Snapshot:
        """The configuration in force. Re-read only when a file changed."""
        config_dir, ext_dir, mode = self._where()
        fp = (mode, *_stat_print(config_dir, ext_dir))
        with self._lock:
            if self._snap is None or fp != self._print:
                self._load(config_dir, ext_dir, mode, fp)
            return self._snap

    def reload(self) -> Snapshot:
        with self._lock:
            self._print = None
        return self.current()

    def _load(self, config_dir, ext_dir, mode, fp) -> None:
        snap, problems = read_folder(config_dir, ext_dir, mode)
        previous = self._snap
        self._print = fp
        if mode == MODE_LEGACY:
            # Before 0.6 an unusable entry was skipped silently; keep that.
            snap.warnings, problems = problems, []
        if problems:
            self.error, self.error_at = problems, time.time()
            log.error("configuration refused, the last good one stays in force: %s",
                      "; ".join(problems))
            self._tell("refused", previous.version if previous else "none", problems)
            if previous is None:
                # Nothing good to fall back on: run with what could be read, no agents.
                snap.agents, snap.warnings = {}, problems
                snap.version = "invalid"
                self._snap = snap
            return
        self.error = []
        git = self._git if mode == MODE_GIT else None
        snap.version = (git.commit if git is not None and git.commit
                        else _content_version(config_dir, ext_dir))
        self._snap = snap
        if previous is None or previous.version != snap.version:
            log.info("configuration %s loaded (%s)", snap.version, mode)
            self._tell("loaded", snap.version, [])

    def _tell(self, event: str, version: str, problems: list[str]) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, version, problems)
            except Exception:
                log.exception("configuration listener failed")

    def on_change(self, listener: Callable[[str, str, list[str]], None]) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    # -- Git --------------------------------------------------------------------
    def sync_git(self) -> bool:
        """Pull the configuration repository, if one is set. Safe to call from a thread."""
        git = self._git_sync()
        if git is None:
            return False
        moved = git.sync()
        self.current()
        return moved

    def status(self) -> dict:
        from app.config import settings
        snap = self.current()
        git = self._git
        return {
            "version": snap.version, "mode": snap.mode, "dir": snap.dir,
            "loaded_at": snap.loaded_at, "error": list(self.error),
            "error_at": self.error_at if self.error else None,
            "warnings": list(snap.warnings),
            "repo": ({"url": _redact(settings.config_repo), "ref": git.ref,
                      "path": settings.config_repo_path, "commit": git.commit,
                      "synced_at": git.synced_at or None, "error": git.error or None,
                      "every_seconds": settings.config_sync_seconds}
                     if git is not None else None),
        }


def _redact(url: str) -> str:
    """A repository URL without credentials someone put in it."""
    return re.sub(r"//[^/@]+@", "//", url)


stream = ConfigStream()
