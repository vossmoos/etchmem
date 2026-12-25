"""Content-addressed identity helpers (SHA-256)."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable


def content_hash(text: str) -> str:
    """Deterministic id for a single raw signal (idempotent intake)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_set_hash(source_ids: Iterable[str]) -> str:
    """Order-independent id for a set of source ids."""
    combined = "|".join(sorted(set(source_ids)))
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def claim_hash(entity_id: str, prop: str, value_norm: str, polarity: str,
               content: str = "") -> str:
    """
    Identity of a claim = (entity, property, normalized value, polarity).

    Two signals asserting the same thing produce the SAME claim id, so they
    are recorded as corroboration (counted), not duplicated.

    `content` is set for an item of a list that is stated with a content other
    than the one it was first stated with: the same item, another statement.
    """
    key = f"{entity_id}|{prop}|{value_norm}|{polarity}"
    if content:
        key += f"|{content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
