r"""
Declarative claim/etch extensions.

Drop YAML files into the ext dir (default ./ext) to teach the claim extractor
your domain vocabulary — WITHOUT touching core types or the DuckDB schema.

Two declaration blocks, both additive:

`properties:` — extra *properties* to look for. Each declared property still
becomes a plain (entity, property, value) claim, and therefore a plain etch
(i.e. `entity.<property>`). Declared enums and entity_types are enforced on the
way back; undeclared properties still pass, so the core stays open-vocabulary.

`entities:` — which *subjects* matter, and how strictly to identify them. This
is how a corpus whose entities are catalogue identifiers (article numbers, SKUs,
part numbers, case ids) stops relying on embedding similarity for identity:

    domain: catalogue-support
    properties:
      - name: lifecycle_status
        description: Whether the article can still be ordered.
        values: [active, superseded, discontinued, recalled]
        entity_types: [product, part]
    entities:
      - type: product
        description: A module identified by its article number.
        match: exact                       # never fuzzy-merge two products
        identifier_pattern: '[A-Z]{2,4}[-\s]?\d{3,5}[A-Z]?'
      - type: ticket
        ignore: true                       # ticket numbers are not knowledge

`identifier_pattern` is the important one. When it matches inside the surface
name, the normalized match becomes the entity's canonical key, so
"INNOXEL Modul MSM-0808", "MSM 0808" and "msm-0808" resolve to ONE entity by
string equality — and `MSM-0809` can never be merged into it, which embedding
similarity at any threshold cannot guarantee.

A property may also declare `distributive: true`, meaning a fact the model
reads as being about several subjects may be written to each of them. It is a
ceiling on what the model is allowed to spread, never a way of detecting it:
deciding whether a sentence names a list or a relation is language
understanding, and it belongs to the extractor that read the sentence.

A property may declare `detail: true`. Its claims then carry two texts: the
`value` is a short LABEL (the claim's identity: dedup, corroboration, the gate
and confidence all work on it) and `detail` is the author's full wording. The
detail is not part of identity; when a label is asserted again the detail with
the latest event time wins. `label_hint` / `detail_hint` steer the extractor
for that property. Without `detail: true` nothing changes.

A property may declare `multi: true`: it then holds several values side by
side (each with its own evidence) instead of one value that wins. And it may
declare `match: meaning`: a new value is compared BY MEANING with the values
this subject already holds for the property, and a model decides whether it
restates one of them or is new. A restatement is recorded as evidence for the
existing value; values that contradict each other are marked as a conflict.

    properties:
      - name: guideline
        multi: true                # many values, none wins
        match: meaning             # text (default) | meaning
        detail: true               # short label + full wording
        # judge_model: openai:...  # optional: model for the same/new judgement

Both are off by default. A source may declare `reinforce_only: true`: on
`match: meaning` properties its claims may add evidence to a value memory
already holds, never bring in a new one.

A top-level `sources:` block declares how far each deposit source is believed
(`name: {trust: 0..1, description}` or `name: 0.9`). Confidence is built from it,
see README "Confidence". It is declared here, by the domain owner, and never
accepted from the depositing caller.

`kind: attribute` is reserved for non-belief annotations (a sidecar that should
NOT go through conflict resolution). It is parsed and surfaced in the registry
but, until a generic `attributes` column exists, is not yet persisted — only
`kind: property` (the default) flows end-to-end today.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import yaml

MATCH_EXACT = "exact"
MATCH_FUZZY = "fuzzy"

_IDENT_PUNCT = re.compile(r"[\s_]+")

MATCH_TEXT = "text"
MATCH_MEANING = "meaning"

# What sort of knowledge a property holds. Declared, never guessed per signal.
KIND_FACT = "fact"                # what is true about a subject (the default)
KIND_INSTRUCTION = "instruction"  # how to act: rules from a maintainer or learned
KIND_EXPERIENCE = "experience"    # what worked or failed, from outcomes
KINDS = (KIND_FACT, KIND_INSTRUCTION, KIND_EXPERIENCE)

REVIEW_AUTO = "auto"              # validated automatically
REVIEW_CHANGES = "changes"        # new knowledge automatically; a change to what is published waits for a person
REVIEW_REQUIRED = "required"      # everything waits until someone publishes it
REVIEW_MODES = (REVIEW_AUTO, REVIEW_CHANGES, REVIEW_REQUIRED)

# Statements that must arrive after a discard before the value is put in front
# of a person again. 0 = a discard is final.
REOPEN_AFTER_DEFAULT = 3

# A deposit source with this prefix is a person training the memory in the UI:
# what it states needs no further approval.
MAINTAINER_PREFIX = "maintainer:"


@dataclass(frozen=True)
class PropSpec:
    name: str
    description: str = ""
    kind: str = "property"                       # "property" (→ etch) | "attribute"
    values: tuple[str, ...] | None = None        # allowed enum, lowercased
    entity_types: tuple[str, ...] | None = None  # restrict to these subject types
    # True when a claim naming SEVERAL subjects is genuinely true of each, so it
    # may be split into one claim per subject. Opt-in and declared, never
    # inferred: `known_fault` distributes, `lifecycle_status` must not — the
    # source said one of them is discontinued, not both.
    distributive: bool = False
    # When set, this property's VALUE is another entity of that type, not a
    # literal. The value is resolved through the same rules as a subject, so
    # "NT 2405" and "NT-2405" stop being two values of one belief, and the edge
    # can be followed in both directions.
    relation: str | None = None
    # True when the VALUE is only a short label and the full wording travels in
    # `detail` (see module docstring). Identity stays on the label.
    detail: bool = False
    # True when the property holds several values side by side, none winning.
    multi: bool = False
    # "text" (values are the same when their normalised text is) or "meaning"
    # (a model decides whether a new value restates one the subject holds).
    match: str = MATCH_TEXT
    judge_model: str = ""
    label_hint: str = ""
    detail_hint: str = ""
    domain: str = ""
    # fact | instruction | experience. Decides which collections the property's
    # beliefs belong to, and (for instruction, experience) its defaults.
    knowledge: str = KIND_FACT
    # auto | required. `required`: a new or changed value is held as a proposal
    # until approved; what agents read stays the approved version.
    review: str = REVIEW_AUTO
    # True when the file names `review` itself (else it is the kind's default,
    # which review.yaml may replace).
    review_set: bool = False
    # Signals after a discard that reopen the value as a draft. None = the
    # default of review.yaml (or the built-in one); 0 = never.
    reopen_after_signals: int | None = None
    # With `review: auto`: a value is used once this many independent sources
    # and this many signals state it. 1 and 1 = at once.
    auto_min_sources: int = 1
    auto_min_signals: int = 1
    # Days after which an unchanged belief is listed for re-review. 0 = never.
    stale_after_days: float = 0.0


@dataclass(frozen=True)
class ReviewPolicy:
    mode: str = REVIEW_AUTO
    min_sources: int = 1
    min_signals: int = 1
    reopen_after: int = REOPEN_AFTER_DEFAULT

    @property
    def gated(self) -> bool:
        return self.mode != REVIEW_AUTO or self.min_sources > 1 or self.min_signals > 1


@dataclass(frozen=True)
class ScopeReview:
    """Review settings of the scopes a pattern matches (review.yaml)."""
    pattern: str
    kinds: dict[str, str] = field(default_factory=dict)        # kind or "*" -> mode
    properties: dict[str, str] = field(default_factory=dict)   # property -> mode
    reopen_after_signals: int | None = None


@dataclass(frozen=True)
class ReviewRules:
    """review.yaml: how knowledge is validated, per kind and per scope.

    The most specific setting applies: a property within a scope, a kind within
    a scope, the property in the vocabulary, the default for the kind.
    """
    defaults: dict[str, str] = field(default_factory=dict)     # kind -> mode
    reopen_after_signals: int | None = None
    scopes: tuple[ScopeReview, ...] = ()

    def scope_rule(self, scope: str | None) -> ScopeReview | None:
        if not scope:
            return None
        import fnmatch
        for rule in self.scopes:                 # file order; the first match applies
            if fnmatch.fnmatchcase(scope, rule.pattern):
                return rule
        return None


@dataclass(frozen=True)
class EntitySpec:
    """How to recognise and identify one kind of subject.

    match               "fuzzy" (default, embedding fallback) or "exact"
                        (normalized-name equality only — never merge by
                        similarity).
    identifier_pattern  Regex for the stable identifier carried inside the
                        surface name (an article number, SKU, part number).
                        When it matches, the normalized match becomes the
                        canonical key AND resolution is exact by construction.
    sim_threshold       Per-type override of settings.entity_sim_threshold,
                        used only when this type still resolves fuzzily.
    ignore              Drop claims about this subject type entirely. For
                        identifiers that are addressing, not knowledge —
                        ticket numbers, message ids, order references.
    """
    type: str
    description: str = ""
    match: str = MATCH_FUZZY
    identifier_pattern: str | None = None
    sim_threshold: float | None = None
    ignore: bool = False
    domain: str = ""

    @property
    def regex(self) -> re.Pattern[str] | None:
        if not self.identifier_pattern:
            return None
        try:
            return re.compile(self.identifier_pattern)
        except re.error:
            return None


def normalize_identifier(raw: str) -> str:
    """Canonical form of an extracted identifier: lowercase, separators unified.

    'MSM 0808' / 'msm_0808' / 'MSM-0808'  ->  'msm-0808'
    Digits and letters are never dropped, so MSM-0808 and MSM-0809 stay apart.
    """
    return _IDENT_PUNCT.sub("-", raw.strip()).replace("--", "-").lower()


@dataclass(frozen=True)
class SourceSpec:
    """How far a deposit source is believed (0..1), declared by the domain owner.

    The `source` string is whatever the depositor sends with `remember`. Trust
    is decided here, server-side, never by the caller and never by the model:
    a caller that could state its own trust would state 0.99.
    """
    name: str
    trust: float
    description: str = ""
    domain: str = ""
    # On `match: meaning` properties: add evidence to known values only.
    reinforce_only: bool = False
    # What this source states counts as approved, also where review is required.
    approves: bool = False


@dataclass
class ExtRegistry:
    specs: list[PropSpec] = field(default_factory=list)
    entities: list[EntitySpec] = field(default_factory=list)
    sources: list[SourceSpec] = field(default_factory=list)
    rules: ReviewRules = field(default_factory=ReviewRules)

    # ── sources ────────────────────────────────────────────────────────────

    @property
    def source_trust(self) -> dict[str, float]:
        return {s.name: s.trust for s in self.sources}

    # ── properties ─────────────────────────────────────────────────────────

    @property
    def by_name(self) -> dict[str, PropSpec]:
        return {s.name: s for s in self.specs}

    def prompt_block(self) -> str:
        """System-prompt fragment appended to the extractor's instructions."""
        return self._property_block() + self._entity_block()

    def _property_block(self) -> str:
        props = [s for s in self.specs if s.kind == "property"]
        if not props:
            return ""
        lines = []
        for s in props:
            line = f"- {s.name}: {s.description}".rstrip()
            if s.values:
                line += f" Allowed values: {', '.join(s.values)}."
            if s.entity_types:
                line += f" (only for entity_type: {', '.join(s.entity_types)})"
            if s.relation:
                line += (f" The VALUE is another {s.relation}: give its"
                         " identifier alone, no surrounding words.")
            if s.detail:
                line += (" WITH DETAIL: `value` is a short LABEL naming the fact"
                         " (2-5 words, canonical, the same label every time the"
                         " same fact comes up)"
                         + (f" — {s.label_hint}" if s.label_hint else "")
                         + "; `detail` is the fact in the author's own words,"
                         " condensed as the `detail` rules say, keeping the"
                         " correct facts and conditions"
                         + (f" — {s.detail_hint}" if s.detail_hint else "") + ".")
            lines.append(line)
        return (
            "\n\nExtended properties — when the signal supports them, extract "
            "claims using these EXACT property names and, where listed, only the "
            "allowed values:\n" + "\n".join(lines)
        )

    def accept(self, *, property: str, value: str, entity_type: str | None = None) -> bool:
        """Is this (property, value) admissible?

        Unknown properties always pass — the core stays open-vocabulary. A
        *declared* property enforces its enum and entity_types so extraction
        stays consistent (no sales_intent='very high' drifting in).
        """
        spec = self.by_name.get(property)
        if spec is None:
            return True
        if spec.entity_types and entity_type and entity_type not in spec.entity_types:
            return False
        if spec.values and value.strip().lower() not in spec.values:
            return False
        return True

    # ── entities ───────────────────────────────────────────────────────────

    @property
    def by_entity_type(self) -> dict[str, EntitySpec]:
        return {e.type: e for e in self.entities}

    def _entity_block(self) -> str:
        if not self.entities:
            return ""
        kept = [e for e in self.entities if not e.ignore]
        dropped = [e for e in self.entities if e.ignore]
        lines = []
        for e in kept:
            line = f"- {e.type}: {e.description}".rstrip()
            if e.identifier_pattern:
                line += (" Name this subject by its identifier exactly as it "
                         "appears in the text, without surrounding words, and "
                         "with EXACTLY ONE identifier per claim.")
            lines.append(line)
        block = ""
        if lines:
            block += (
                "\n\nSubject types — prefer these EXACT entity_type values when "
                "the signal is about one of them:\n" + "\n".join(lines)
                + "\n\nONE SUBJECT PER CLAIM. When a sentence states something "
                "about several subjects, emit one claim per subject, each named "
                "on its own. Never put two identifiers in one entity_name: "
                "'MSM-0808 und MSM-0810' must become two claims, and "
                "'NT-2405 for MSM-0808' names ONE subject with the other as "
                "context — decide which one the fact is about."
            )
        if dropped:
            block += (
                "\n\nNever create claims whose subject is one of these; they "
                "identify a record, not a thing worth remembering: "
                + ", ".join(e.type for e in dropped) + "."
            )
        return block

    def entity_spec(self, entity_type: str | None) -> EntitySpec | None:
        if not entity_type:
            return None
        return self.by_entity_type.get(entity_type)

    def is_ignored(self, entity_type: str | None) -> bool:
        spec = self.entity_spec(entity_type)
        return bool(spec and spec.ignore)

    def canonical_key(self, entity_type: str | None, name: str) -> str | None:
        """The stable identifier inside `name`, normalized — or None.

        A hit means identity is decided by string equality and the caller must
        NOT fall back to embedding similarity.
        """
        return self.canonical_key_detail(entity_type, name)[0]

    def canonical_key_detail(
        self, entity_type: str | None, name: str
    ) -> tuple[str | None, str]:
        """`(key, reason)` — the key, plus why there isn't one.

        reason: ok | not_declared | no_pattern | no_match | ambiguous

        AMBIGUOUS is the interesting one. A surface name carrying two distinct
        identifiers ("NT-2405 for MSM-0808") does not say which one the claim
        is about, and taking the first match silently attaches the fact to the
        wrong subject. There is no safe guess here, so there is no key: the
        caller counts it and the fact stays unattached rather than wrong.
        """
        spec = self.entity_spec(entity_type)
        if spec is None:
            return None, "not_declared"
        rx = spec.regex
        if rx is None:
            return None, "no_pattern"
        found = rx.findall(name)
        # findall returns tuples when the pattern has groups; re-run for spans.
        matches = [m.group(0) for m in rx.finditer(name)]
        if not matches:
            return None, "no_match"
        keys = {normalize_identifier(m) for m in matches}
        if len(keys) > 1:
            return None, "ambiguous"
        return keys.pop(), "ok"

    def identifier_candidates(self, entity_type: str | None, name: str) -> list[str]:
        """Every distinct identifier found in `name` — for diagnostics."""
        spec = self.entity_spec(entity_type)
        rx = spec.regex if spec else None
        if rx is None:
            return []
        seen, out = set(), []
        for m in rx.finditer(name):
            k = normalize_identifier(m.group(0))
            if k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def subject_count(self, entity_type: str | None, name: str) -> int:
        """How many distinct identifiers `entity_name` carries.

        A COUNT, not a language judgement: it behaves identically in German,
        French, Italian and Romansh with nothing to configure. More than one
        means the extractor produced a malformed claim — which subject the fact
        belongs to is a reading of the original sentence, and that sentence is
        not available here. The model that read it decides; see
        `Pipeline._subjects_for`.
        """
        return len(self.identifier_candidates(entity_type, name))

    def relation_type(self, property: str) -> str | None:
        """The entity type this property's value points at, or None (a literal)."""
        spec = self.by_name.get(property)
        return spec.relation if spec else None

    def matches_by_meaning(self, property: str) -> bool:
        """Are this property's values compared by meaning, not by text?"""
        spec = self.by_name.get(property)
        return bool(spec and spec.match == MATCH_MEANING and not spec.relation)

    def meaning_properties(self) -> list[str]:
        return sorted(s.name for s in self.specs
                      if s.match == MATCH_MEANING and not s.relation)

    def multi_properties(self) -> set[str]:
        return {s.name for s in self.specs if s.multi}

    def judge_model(self, property: str) -> str:
        spec = self.by_name.get(property)
        return spec.judge_model if spec else ""

    def reinforce_only(self, source: str | None) -> bool:
        return any(s.name == source and s.reinforce_only for s in self.sources)

    # ── kinds and review ───────────────────────────────────────────────────

    def kind_of(self, property: str) -> str:
        """fact | instruction | experience. Undeclared properties are facts."""
        spec = self.by_name.get(property)
        return spec.knowledge if spec else KIND_FACT

    def properties_of_kind(self, kind: str) -> list[str]:
        return sorted(s.name for s in self.specs if s.knowledge == kind)

    def review_policy(self, property: str, scope: str | None = None) -> ReviewPolicy:
        """How a value of this property is validated in this scope."""
        spec = self.by_name.get(property)
        kind = spec.knowledge if spec else KIND_FACT
        rules, rule = self.rules, self.rules.scope_rule(scope)
        if rule is not None and property in rule.properties:
            mode = rule.properties[property]
        elif rule is not None and (kind in rule.kinds or "*" in rule.kinds):
            mode = rule.kinds.get(kind) or rule.kinds["*"]
        elif spec is not None and spec.review_set:
            mode = spec.review
        elif kind in rules.defaults:
            mode = rules.defaults[kind]
        else:
            mode = spec.review if spec else REVIEW_AUTO
        if rule is not None and rule.reopen_after_signals is not None:
            reopen = rule.reopen_after_signals
        elif spec is not None and spec.reopen_after_signals is not None:
            reopen = spec.reopen_after_signals
        elif rules.reopen_after_signals is not None:
            reopen = rules.reopen_after_signals
        else:
            reopen = REOPEN_AFTER_DEFAULT
        return ReviewPolicy(mode, max(1, spec.auto_min_sources) if spec else 1,
                            max(1, spec.auto_min_signals) if spec else 1, max(0, reopen))

    def approves(self, source: str | None) -> bool:
        """May this source put a value in force without review?"""
        if not source:
            return False
        if source.startswith(MAINTAINER_PREFIX):
            return True
        return any(s.name == source and s.approves for s in self.sources)

    def stale_after(self, property: str) -> float:
        spec = self.by_name.get(property)
        return spec.stale_after_days if spec else 0.0

    def has_detail(self, property: str) -> bool:
        """Does this property carry a full-wording `detail` next to its label?"""
        spec = self.by_name.get(property)
        return bool(spec and spec.detail)

    def distributes(self, property: str) -> bool:
        """May a fact about several subjects be written to each of them?

        A declared ceiling, not a detector. Even when the model reads a
        sentence as naming several subjects, `lifecycle_status` must not be
        spread across them: "MSM-0808 or MSM-0810 is discontinued" says one of
        them is. Same principle as a declared enum — the model proposes, the
        declaration constrains.
        """
        spec = self.by_name.get(property)
        return bool(spec and spec.distributive)

    def is_exact_match(self, entity_type: str | None) -> bool:
        spec = self.entity_spec(entity_type)
        return bool(spec and spec.match == MATCH_EXACT)

    def sim_threshold(self, entity_type: str | None, default: float) -> float:
        spec = self.entity_spec(entity_type)
        if spec and spec.sim_threshold is not None:
            return spec.sim_threshold
        return default


def _coerce_spec(raw: dict, domain: str) -> PropSpec:
    vals = raw.get("values")
    ents = raw.get("entity_types")
    kind = str(raw.get("kind", "property")).strip().lower()
    knowledge = kind if kind in KINDS else KIND_FACT
    # instruction and experience hold many values side by side, compared by
    # meaning, each with its full wording. A key written out in the file wins.
    preset = knowledge in (KIND_INSTRUCTION, KIND_EXPERIENCE) and not raw.get("relation")
    match = str(raw.get("match", MATCH_MEANING if preset else "")).strip().lower()
    review = str(raw.get("review", "") or "").strip().lower()
    review_set = review in REVIEW_MODES
    if not review_set:
        review = REVIEW_REQUIRED if knowledge == KIND_INSTRUCTION else REVIEW_AUTO
    reopen = raw.get("reopen_after_signals")
    return PropSpec(
        name=str(raw["name"]).strip(),
        description=str(raw.get("description", "")).strip(),
        kind="property" if kind in KINDS else kind,
        knowledge=knowledge,
        review=review,
        review_set=review_set,
        reopen_after_signals=None if reopen is None else max(0, _int(reopen, 0)),
        auto_min_sources=_int(raw.get("auto_min_sources"), 1),
        auto_min_signals=_int(raw.get("auto_min_signals"), 1),
        stale_after_days=_float(raw.get("stale_after_days"), 0.0),
        distributive=bool(raw.get("distributive", False)),
        detail=bool(raw.get("detail", preset)),
        multi=bool(raw.get("multi", preset)),
        match=MATCH_MEANING if match == MATCH_MEANING else MATCH_TEXT,
        judge_model=str(raw.get("judge_model", "") or "").strip(),
        label_hint=str(raw.get("label_hint", "")).strip(),
        detail_hint=str(raw.get("detail_hint", "")).strip(),
        relation=(str(raw["relation"]).strip() if raw.get("relation") else None),
        values=tuple(str(v).strip().lower() for v in vals) if vals else None,
        entity_types=tuple(str(v).strip() for v in ents) if ents else None,
        domain=domain,
    )


def _int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_entity(raw: dict, domain: str) -> EntitySpec:
    thresh = raw.get("sim_threshold")
    match = str(raw.get("match", MATCH_FUZZY)).strip().lower()
    if match not in (MATCH_EXACT, MATCH_FUZZY):
        match = MATCH_FUZZY
    pattern = raw.get("identifier_pattern")
    return EntitySpec(
        type=str(raw["type"]).strip(),
        description=str(raw.get("description", "")).strip(),
        match=match,
        identifier_pattern=str(pattern) if pattern else None,
        sim_threshold=float(thresh) if thresh is not None else None,
        ignore=bool(raw.get("ignore", False)),
        domain=domain,
    )


def _coerce_source(name: str, raw, domain: str) -> SourceSpec | None:
    """`name: {trust: 0.9, description: ...}` or the short form `name: 0.9`."""
    name = name.strip()
    reinforce = approves = False
    if isinstance(raw, dict):
        value, desc = raw.get("trust"), str(raw.get("description", "")).strip()
        reinforce = bool(raw.get("reinforce_only", False))
        approves = bool(raw.get("approves", False))
    else:
        value, desc = raw, ""
    try:
        trust = float(value)
    except (TypeError, ValueError):
        return None
    if not name or not 0.0 <= trust <= 1.0:
        return None
    return SourceSpec(name=name, trust=trust, description=desc, domain=domain,
                      reinforce_only=reinforce, approves=approves)


def load_extensions(path: str | None = None) -> ExtRegistry:
    """The vocabulary in force. Without `path`: the one the configuration stream
    holds (`<config_dir>/ext`, or ETCHMEM_EXT_DIR when there is no config
    folder), re-read only when a file changed. With `path`: that folder, read now."""
    from app.config import settings as _settings
    if path is None:
        from app.configstream import stream
        reg = stream.current().registry
    else:
        reg = read_extensions(path)
    # The gate reads multi-valued properties from settings: declared ones join
    # those named in ETCHMEM_MULTI_VALUE_PROPERTIES.
    _settings.ext_multi_values = frozenset(reg.multi_properties())
    return reg


def read_extensions(path: str | None, problems: list[str] | None = None) -> ExtRegistry:
    """Read every *.yaml / *.yml in `path` into a registry. Last file wins on
    duplicate property / entity-type names. Missing folder → empty registry.

    Entries that cannot be used are skipped; when `problems` is given, each one
    is described there, so a configuration check can refuse the change."""
    def bad(msg: str) -> None:
        if problems is not None:
            problems.append(msg)

    if not path or not os.path.isdir(path):
        return ExtRegistry([], [], [])

    props: dict[str, PropSpec] = {}
    ents: dict[str, EntitySpec] = {}
    srcs: dict[str, SourceSpec] = {}
    for fp in sorted(glob.glob(os.path.join(path, "*.yml"))
                     + glob.glob(os.path.join(path, "*.yaml"))):
        name = os.path.basename(fp)
        try:
            with open(fp, "r", encoding="utf-8") as f:
                doc = yaml.safe_load(f) or {}
        except (yaml.YAMLError, OSError) as exc:
            if problems is None:
                raise
            bad(f"ext/{name}: cannot be read: {str(exc).splitlines()[0]}")
            continue
        if not isinstance(doc, dict):
            bad(f"ext/{name}: must be a mapping with `properties`, `entities` or `sources`")
            continue
        domain = str(doc.get("domain") or os.path.splitext(name)[0])
        for raw in doc.get("properties") or []:
            if not isinstance(raw, dict) or not raw.get("name"):
                bad(f"ext/{name}: a property without a `name`")
                continue
            kind = str(raw.get("kind", "property")).strip().lower()
            if kind not in (*KINDS, "property", "attribute"):
                bad(f"ext/{name}: property {raw['name']}: unknown kind {kind!r} "
                    f"(use {', '.join(KINDS)})")
            review = str(raw.get("review", "") or "").strip().lower()
            if review and review not in REVIEW_MODES:
                bad(f"ext/{name}: property {raw['name']}: review must be auto, changes "
                    "or required")
            spec = _coerce_spec(raw, domain)
            props[spec.name] = spec
        for raw in doc.get("entities") or []:
            if not isinstance(raw, dict) or not raw.get("type"):
                bad(f"ext/{name}: an entity without a `type`")
                continue
            espec = _coerce_entity(raw, domain)
            if espec.identifier_pattern and espec.regex is None:
                bad(f"ext/{name}: entity {espec.type}: identifier_pattern is not a valid regex")
            ents[espec.type] = espec
        sources = doc.get("sources") or {}
        if not isinstance(sources, dict):
            bad(f"ext/{name}: `sources` must be a mapping of name to trust")
            sources = {}
        for sname, raw in sources.items():
            sspec = _coerce_source(str(sname), raw, domain)
            if sspec is None:
                bad(f"ext/{name}: source {sname}: trust must be a number from 0 to 1")
                continue
            srcs[sspec.name] = sspec
    return ExtRegistry(list(props.values()), list(ents.values()), list(srcs.values()))
