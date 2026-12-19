"""
Entity resolution — find-or-create canonical entities.

Order:
  0. declared-identifier match — when an `entities:` extension gives this
     subject type an `identifier_pattern` and the surface name carries one,
     that identifier IS the identity. Resolution is string equality and the
     fuzzy step is skipped entirely;
  1. normalized-name match against stored aliases (deterministic);
  2. embedding fuzzy match against existing entities (>= sim threshold),
     unless the type is declared `match: exact`;
  3. for types declared `resolve_by: meaning`: the new subject's meaning (its
     name plus the claim's value for the type's identity property) is compared
     with the nearest subjects of its type in its scope, and a model decides
     "same as one of these, or new";
  4. otherwise create a new entity (unless the caller may only reinforce).

Step 0 exists because embedding similarity is the wrong tool for catalogue
identifiers. "MSM-0808" and "MSM-0809" are different products and nearly
identical strings; any threshold loose enough to unify real name variants is
also loose enough to merge two distinct article numbers, and a merged entity
cross-contaminates two histories into confident, plausible, wrong answers.
Declared identifiers remove the guess.

`ignore: true` types resolve to None — the caller drops the claim. Use it for
identifiers that address a record rather than describe a thing (ticket numbers,
message ids), which would otherwise accumulate as thousands of junk entities.

Runs during extraction; the authoritative cross-batch merge also runs here
because the worker is single-process and owns all writes to the right DB.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from app.config import settings
from app.embeddings import EmbeddingProvider
from app.stores import Entity, RightStore
from app.text import normalize_entity_name, slugify

if TYPE_CHECKING:
    from app.agents import SubjectJudge
    from app.ext import ExtRegistry

log = logging.getLogger("etchmem.entities")


def meaning_text(name: str, value: str | None) -> str:
    """What a subject's meaning vector embeds: its name and its identity value."""
    value = (value or "").strip()
    return f"{name} — {value}" if value else name


@dataclass
class ResolutionStats:
    """How each subject was identified during one tick.

    Worth surfacing rather than keeping internal: `by_fuzzy` climbing on a type
    you declared with an identifier means the declaration is not matching real
    names, and that goes wrong silently. `ambiguous` counts names carrying two
    identifiers, which is a prompt or pattern problem, not a data problem.
    """
    by_key: int = 0          # declared identifier, string equality
    by_alias: int = 0        # exact normalized-name match
    by_fuzzy: int = 0        # embedding similarity — the guess
    created: int = 0         # new entity
    ignored: int = 0         # declared `ignore: true`
    ambiguous: int = 0       # two identifiers in one name, no safe key
    unmatched: int = 0       # pattern declared but name carries no identifier
    by_meaning: int = 0      # a model found it to be an existing subject by meaning
    not_created: int = 0     # new subject from a reinforce-only source: dropped

    def reset(self) -> None:
        for f in self.__dataclass_fields__:
            setattr(self, f, 0)

    def to_dict(self) -> dict[str, int]:
        return {f"entities_{k}": v for k, v in self.__dict__.items()}


class EntityResolver:
    def __init__(
        self,
        store: RightStore,
        embedder: EmbeddingProvider,
        registry: "ExtRegistry | None" = None,
        judge: "Callable[[], SubjectJudge | None] | None" = None,
    ) -> None:
        self._store = store
        self._embed = embedder
        self._judge = judge
        if registry is None:
            from app.ext import load_extensions
            registry = load_extensions()
        self._registry = registry
        self.stats = ResolutionStats()

    def resolve(self, name: str, entity_type: str, scope: str | None, *,
                meaning: str | None = None, create: bool = True) -> Entity | None:
        """Canonical entity for this surface name, or None when the declared
        subject type is ignored, or when it would be new and `create` is False.

        `meaning`: the claim's value for the type's identity property. Used only
        by types declared `resolve_by: meaning`."""
        if self._registry.is_ignored(entity_type):
            self.stats.ignored += 1
            return None

        key, reason = self._registry.canonical_key_detail(entity_type, name)
        if reason == "ambiguous":
            self.stats.ambiguous += 1
        elif reason == "no_match":
            self.stats.unmatched += 1
        norm = key or normalize_entity_name(name, entity_type)

        # Subjects are resolved within the signal's scope: "Acme" in sales and
        # "Acme" in hr are two entities, so beliefs never fold across scopes.
        # 1. exact normalized-alias match
        existing = self._store.find_entity_by_alias(norm, scope)
        if existing:
            if key is not None:
                self.stats.by_key += 1
            else:
                self.stats.by_alias += 1
            return self._maybe_add_alias(existing, norm)

        # 2. embedding fuzzy match — skipped for declared identifiers and for
        #    types declared `match: exact`, where similarity must not decide.
        vec = self._embed.embed_one(norm)
        if key is None and not self._registry.is_exact_match(entity_type):
            threshold = self._registry.sim_threshold(
                entity_type, settings.entity_sim_threshold)
            for entity, sim in self._store.search_entities(vec, top_k=3, scope=scope):
                if sim >= threshold:
                    self.stats.by_fuzzy += 1
                    return self._maybe_add_alias(entity, norm)

        # 3. by meaning, for types that opt in: one small model call per new subject
        by_meaning = key is None and self._registry.resolves_by_meaning(entity_type)
        meaning_vec = None
        if by_meaning:
            meaning_vec = self._embed.embed_one(meaning_text(name, meaning))
            found = self._match_meaning(name, entity_type, scope, meaning, meaning_vec)
            if found is not None:
                self.stats.by_meaning += 1
                return self._maybe_add_alias(found, norm)

        if not create:
            self.stats.not_created += 1
            return None

        # 4. create new
        self.stats.created += 1
        now = time.time()
        entity = Entity(
            id=self._new_id(slugify(f"{entity_type}:{norm}"), scope),
            name=name,
            type=entity_type,
            aliases=[norm],
            scope=scope,
            created_at=now,
            updated_at=now,
            embedding=vec,
        )
        self._store.upsert_entity(entity)
        if by_meaning:
            self._store.set_meaning(entity.id, (meaning or "").strip(), meaning_vec)
        return entity

    def _match_meaning(self, name: str, entity_type: str, scope: str | None,
                       meaning: str | None, vec) -> Entity | None:
        """The existing subject of this type and scope that means the same, as a
        model judges it among the nearest few; None when none does or no model
        is reachable (then a new subject is created, as before)."""
        from app.agents import SubjectView
        from app.config import settings

        k = max(0, settings.subject_meaning_candidates)
        judge = self._judge() if self._judge else None
        if k == 0 or judge is None:
            return None
        near = self._store.search_meaning(vec, scope=scope, entity_type=entity_type, top_k=k)
        if not near:
            return None
        views = [SubjectView(e.name, m or "") for e, m, _sim in near]
        try:
            idx = judge.same_subject(entity_type, SubjectView(name, (meaning or "").strip()),
                                     views)
        except Exception:
            log.exception("same-subject judgement failed for %r; creating a new subject",
                          name)
            return None
        if idx is None or not 0 <= idx < len(near):
            return None
        return near[idx][0]

    def find(self, name: str, entity_type: str, scope: str | None = None) -> Entity | None:
        """An existing entity for this name, by key or alias; never creates one.
        For bookkeeping (what a conversation was about), not for attaching facts."""
        if self._registry.is_ignored(entity_type):
            return None
        key, _ = self._registry.canonical_key_detail(entity_type, name)
        return self._store.find_entity_by_alias(
            key or normalize_entity_name(name, entity_type), scope)

    def _new_id(self, base: str, scope: str | None) -> str:
        """The plain slug, unless another scope already holds it: then the
        scope is appended, so existing ids keep meaning what they meant."""
        taken = self._store.get_entity(base)
        if taken is None or taken.scope == scope or not scope:
            return base
        return f"{base}__{slugify(scope)}"

    def resolve_key(self, key: str, entity_type: str, scope: str | None) -> Entity | None:
        """Resolve a subject from an already-extracted identifier key.

        Used when one claim named several subjects and the registry split it:
        the keys are known, so the pattern must not be re-applied (the key is
        lowercase and would no longer match an upper-case pattern).
        """
        if self._registry.is_ignored(entity_type):
            self.stats.ignored += 1
            return None
        existing = self._store.find_entity_by_alias(key, scope)
        if existing:
            self.stats.by_key += 1
            return self._maybe_add_alias(existing, key)
        self.stats.created += 1
        now = time.time()
        entity = Entity(
            id=self._new_id(slugify(f"{entity_type}:{key}"), scope), name=key.upper(),
            type=entity_type,
            aliases=[key], scope=scope, created_at=now, updated_at=now,
            embedding=self._embed.embed_one(key),
        )
        self._store.upsert_entity(entity)
        return entity

    def _maybe_add_alias(self, entity: Entity, norm: str) -> Entity:
        if norm not in entity.aliases:
            entity.aliases.append(norm)
            entity.updated_at = time.time()
            self._store.upsert_entity(entity)
        return entity
