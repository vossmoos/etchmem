"""
Runtime configuration, loaded from environment / .env.

A single Settings instance (`settings`) is imported across the app.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ── LLM cascade (Pydantic AI model strings; swap freely) ───────────────
    # Stage 2: claim extraction (cheap/mini model).
    claim_model: str = "openai:gpt-5-mini"
    # Stage 3: conflict resolution + narrative (most capable model).
    etch_model: str = "openai:gpt-5.5"
    openai_api_key: str | None = None
    # For `mistral:` models (e.g. "mistral:mistral-5-nano") and EMBEDDING_PROVIDER=mistral.
    mistral_api_key: str | None = None

    # ── Embeddings ─────────────────────────────────────────────────────────
    # The vector size is fixed by the model (openai 1536, mistral 1024, local 384)
    # and stored in the database: changing provider or model needs a new database.
    embedding_provider: str = "openai"          # "openai" | "mistral" | "local" | "fake"
    openai_embedding_model: str = "text-embedding-3-small"
    mistral_embedding_model: str = "mistral-embed"     # 1024 dimensions
    # Multilingual MiniLM via fastembed/ONNX (see requirements-local.txt).
    local_embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # ── Storage ────────────────────────────────────────────────────────────
    # PostgreSQL + pgvector, e.g. "postgresql://etchmem:secret@db:5432/etchmem".
    # Empty = embedded DuckDB files in `data_dir` (zero setup, one process).
    database_url: str = ""
    # Postgres schema for this instance's tables, so several etchmem instances
    # (tenants, environments) can share one database. Empty = the default schema.
    database_schema: str = ""
    # DuckDB files, export dumps and the local embedding model cache live here.
    data_dir: str = "./data"

    # ── Access ─────────────────────────────────────────────────────────────
    # When set, every REST and MCP call must send `Authorization: Bearer <key>`
    # (or `X-API-Key: <key>`). /health stays open for probes. Comma-separate
    # several keys to rotate without downtime. Empty = no authentication, for
    # local use only.
    api_key: str = ""

    # ── Extensions (declarative claim/etch vocabulary) ─────────────────────
    # Folder of YAML files declaring extra *properties* the extractor should
    # look for (e.g. sales_intent). Additive vocabulary only — never overrides
    # the core (entity, property, value) triple. Missing folder = no extensions.
    ext_dir: str = "./ext"

    # ── Configuration stream ───────────────────────────────────────────────
    # Everything that changes day to day lives OUTSIDE the image, in one folder:
    #     <config_dir>/ext/*.yaml        vocabulary: properties, kinds, entities, trust
    #     <config_dir>/collections.yaml  saved views of knowledge (scopes x kinds)
    #     <config_dir>/agents.yaml       per agent: what it reads, where it writes
    # etchmem follows the folder and reloads it without a restart. When the folder
    # does not exist, only `ext_dir` is read (as before 0.6) and there are no
    # collections or agents.
    config_dir: str = "./config"
    # Optional: fill that folder from a Git repository (GitHub or any remote).
    # etchmem clones it into <data_dir>/config-repo and pulls every
    # `config_sync_seconds`. `config_repo_path` is the folder inside the repo,
    # `config_token` a read-only token for a private HTTPS repo.
    config_repo: str = ""
    config_ref: str = "main"
    config_repo_path: str = ""
    config_token: str = ""
    config_sync_seconds: float = 60.0

    # ── Passive capture ────────────────────────────────────────────────────
    # A fact that only `record` deposits support (nobody said "remember this")
    # waits in the review inbox until this many signals state it. 1 = no wait.
    record_min_signals: int = 2

    # ── Stage 1: signal dedup (batch) ──────────────────────────────────────
    # Cosine DISTANCE below which two raw signals are treated as duplicates
    # and collapsed onto one canonical representative (provenance preserved).
    signal_dedup_distance: float = 0.08
    # Max separation in event time for two signals to be considered the same
    # signal at all. 0 = disabled (time is ignored, the original behaviour).
    # Set it when ingesting a historical archive: formulaic records years apart
    # can embed almost identically, and collapsing them merges unrelated
    # histories onto one representative.
    dedup_max_time_gap_seconds: float = 0.0

    # ── Entity resolution ──────────────────────────────────────────────────
    # Cosine SIMILARITY above which two entity names are treated as the same
    # entity (fuzzy fallback after normalized-name match).
    entity_sim_threshold: float = 0.86

    # ── Consolidation / fold ───────────────────────────────────────────────
    # Properties that may hold multiple simultaneous values (union, never a
    # conflict). Comma-separated env, e.g. "tech_stack,integrations".
    multi_value_properties: str = ""
    # Optional source-trust weights as JSON, e.g. {"crm":1.0,"agent-33":0.6}.
    # A gap larger than `trust_gap` lets the gate resolve a conflict by trust.
    source_trust_json: str = "{}"          # overrides the `sources:` block of ext/*.yaml
    trust_gap: float = 0.3
    # ── Evidence-based confidence ──────────────────────────────────────────
    # Trust of a source that nobody declared. 0.5 means "one unknown source
    # is a coin flip", which is also what the old formula gave it.
    default_source_trust: float = 0.5
    # Each further signal from the SAME source counts this much of the previous
    # one: repetition helps, but never like an independent witness.
    evidence_repeat_decay: float = 0.5

    # ── Reconsolidation: how beliefs change over time ──────────────────────
    # A value whose newest negation ("we dropped X") is newer than its newest
    # assertion is RETRACTED: it is kept, but its weight is multiplied by this.
    # 0.1 = one order of magnitude lower priority. 1.0 = retractions ignored.
    retraction_weight: float = 0.1
    # Older claims count less when the gate measures agreement: a claim's weight
    # halves every N days, measured back from the newest claim in the fold (not
    # from "now", so a belief does not drift while nothing happens). 14 = one
    # typical sprint. 0 = every claim counts equally, whatever its age.
    agreement_half_life_days: float = 14.0
    # When a newer value disagrees with an older one, the newer one wins on
    # recency only if its source is "about as trusted" as the older one's. Trust
    # is compared as odds (t / (1 - t)); a ratio above this means "not the same"
    # and the belief goes to conflict resolution instead. 3 is the conventional
    # line below which evidence is "barely worth mentioning" (Jeffreys 1961;
    # Kass & Raftery 1995). A very large value restores pure recency.
    trust_same_odds_ratio: float = 3.0

    # ── Extraction context ─────────────────────────────────────────────────
    # The extractor is told when each signal was sent and by which source, so
    # "by Friday" or "yesterday" become real dates.
    #
    # Subjects are resolved before claims are extracted. Each signal is offered
    # the `subject_candidates` existing subjects most similar to it (embedding
    # search, same scope), and a model decides which of them, if any, the
    # signal refers to. Extraction then sees only those subjects and their
    # labels (`extract_known_labels` per subject and property), so it reuses
    # names and labels without being steered towards unrelated subjects.
    # `verify_claims`: a model checks every extracted claim against its signal
    # and drops the ones the signal does not support. Empty model = claim_model.
    subject_candidates: int = 10

    # ── Values compared by meaning (properties declared `match: meaning`) ──
    # A new value is compared with the `value_candidates` most similar values
    # the same subject already holds for the property (similarity at least
    # `value_sim`); one small model call decides "restates one of these, or
    # new". No candidate above the floor = no model call. Empty model =
    # claim_model.
    #
    # The consolidation job does the same for values stored earlier: per subject
    # and property it pairs each not-yet-checked value with its nearest values,
    # a model confirms or splits each cluster, restatements are merged and
    # contradictions marked. A value is searched once, and again only when it
    # changes. `consolidate_max_clusters` bounds the model calls of one run.
    value_model: str = ""
    # Reasoning effort of the value judge (same/new on arrival, clusters in consolidation), for
    # OpenAI-compatible models: "" leaves the model's default. A reasoning model at its default
    # can stall on a short judgement until the request timeout; a low effort such as "minimal"
    # keeps these yes/no calls fast.
    value_reasoning_effort: str = ""
    value_candidates: int = 8
    value_sim: float = 0.5
    consolidate_interval_seconds: float = 0.0
    consolidate_neighbors: int = 40
    consolidate_cluster_max: int = 40
    consolidate_page_size: int = 200
    consolidate_max_passes: int = 30
    consolidate_max_clusters: int = 200
    consolidate_concurrency: int = 4
    # A value the arrival judgement called NEW is normally marked checked, so the
    # job never looks at it. The arrival judge is strict (one value against its
    # nearest, "when in doubt, new"); the job's cluster judge sees the group at
    # once and folds restatements the pair check kept apart. On: such a value
    # stays unchecked and the job judges it once. Matched values are unaffected.
    consolidate_recheck_new: bool = False
    ext_multi_values: frozenset = frozenset()
    # Conversations: a signal's context_id (a thread) and context_parent (the channel)
    # come from the client. The resolve step reads the signal in its conversation:
    # its focus so far and its last messages. Around the thread, only messages of
    # the parent within this window count.
    context_window_seconds: float = 7200.0
    extract_known_labels: int = 10             # labels per (subject, property)
    resolve_model: str = ""
    verify_claims: bool = True
    verify_model: str = ""

    # ── Event time ─────────────────────────────────────────────────────────
    # Which wins when a signal declares `occurred_at` AND the extractor reads a
    # date out of the text:
    #   "extracted" (default) — the in-text date wins. It is the more specific
    #       claim: a 2014 ticket may state that a part was discontinued in 2009.
    #   "declared" — the caller's occurred_at always wins. Use it for a bulk
    #       backfill where the record date is authoritative and an extractor
    #       misreading a date would silently corrupt the timeline.
    occurred_at_precedence: str = "extracted"      # "extracted" | "declared"

    # ── Malformed subjects ─────────────────────────────────────────────────
    # A claim whose entity_name carries several identifiers cannot be attached
    # to one subject. When true, that ONE signal is re-read by the model with a
    # correction naming what went wrong — the sentence is the only place the
    # answer exists. When false, or when the retry still comes back compound,
    # the claim is dropped and counted rather than guessed at.
    subject_retry_enabled: bool = True

    # ── Privacy: claims anonymization ──────────────────────────────────────
    # When true, personal data is anonymized as signals are folded into
    # claims/etches: person/company names become consistent numbered tokens
    # ([PERSON_1], [COMPANY_2]); addresses, bank cards, IBANs, emails and
    # phone numbers become generic tokens ([ADDRESS], [BANK_CARD], ...).
    # Recall then returns etches only (raw signals, which keep the original
    # text for provenance, are never surfaced).
    claims_anonymization: bool = False

    # ── Full wording ───────────────────────────────────────────────────────
    # True: every claim may carry the author's full wording (`detail`) next to
    # its short value, whenever the value alone loses what was said. False:
    # only properties declared `detail: true` in ext/*.yaml keep a wording.
    detail_default: bool = True
    # Longest wording kept per claim, in characters (~6 per word). The extractor
    # is asked to condense to this in the author's own words; a longer one is
    # cut at a sentence end when stored. 0 = no limit.
    detail_max_chars: int = 400

    # ── Recall ─────────────────────────────────────────────────────────────
    recall_signal_weight: float = 0.6           # left-DB freshness enrichment
    # Each belief returned by recall and know carries a `quote`: the newest
    # signal behind its current value (excerpt, author, source record, time).
    # Characters of excerpt; 0 turns quotes off.
    quote_chars: int = 300

    # ── Worker (in-process; no external broker) ────────────────────────────
    worker_enabled: bool = True
    worker_interval_seconds: float = 5.0        # base tick
    extract_min_batch: int = 1                  # min batched signals to extract
    extract_max_wait_seconds: float = 30.0      # ...or extract anyway after this

    # ── Stage-2 throughput (batched prompts + bounded parallelism) ─────────
    extract_llm_batch_size: int = 6             # signals per extraction LLM call
    extract_concurrency: int = 4                # parallel extraction LLM calls
    llm_max_retries: int = 4                    # backoff retries on 429/transient
    # Seconds one model request may take before it is abandoned and retried. A normal
    # call takes seconds; a hung one otherwise waits for the HTTP client's default
    # (minutes) and stalls the worker. 0 = no limit beyond the client's default.
    llm_timeout_seconds: float = 60.0
    # OpenAI-compatible gateways sometimes add a chat ``metadata`` object the OpenAI
    # SDK rejects (values must be strings; a list fails the whole reply). When true,
    # every ``openai:`` model drops a metadata object that is not a string map, and
    # leaves a real one alone. One switch for resolve, extract, etch and verify.
    # Other providers are unchanged. Off keeps Pydantic AI's own client.
    relax_chat_metadata: bool = False

    # ── Signal TTL ─────────────────────────────────────────────────────────
    signal_ttl_seconds: int = 0                 # 0 = never expire

    # ── Server ─────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000

    # ── UI: Etchmem Beliefs Explorer at GET /ui ────────────────────────────
    ui_enabled: bool = True

    # ── Derived helpers ────────────────────────────────────────────────────
    @property
    def api_keys(self) -> list[str]:
        return [k.strip() for k in self.api_key.split(",") if k.strip()]

    @property
    def multi_value_set(self) -> set[str]:
        """ETCHMEM_MULTI_VALUE_PROPERTIES plus properties declared `multi: true`."""
        return ({p.strip() for p in self.multi_value_properties.split(",") if p.strip()}
                | set(self.ext_multi_values))

    @property
    def source_trust(self) -> dict[str, float]:
        import json

        try:
            return {k: float(v) for k, v in json.loads(self.source_trust_json).items()}
        except Exception:
            return {}


_ENV_ALIASES = {
    "claim_model": "ETCHMEM_CLAIM_MODEL",
    "etch_model": "ETCHMEM_ETCH_MODEL",
    "openai_api_key": "OPENAI_API_KEY",
    "mistral_api_key": "MISTRAL_API_KEY",
    "embedding_provider": "EMBEDDING_PROVIDER",
    "openai_embedding_model": "OPENAI_EMBEDDING_MODEL",
    "mistral_embedding_model": "MISTRAL_EMBEDDING_MODEL",
    "local_embedding_model": "LOCAL_EMBEDDING_MODEL",
    "database_url": "ETCHMEM_DATABASE_URL",
    "database_schema": "ETCHMEM_DATABASE_SCHEMA",
    "api_key": "ETCHMEM_API_KEY",
    "data_dir": "ETCHMEM_DATA_DIR",
    "ext_dir": "ETCHMEM_EXT_DIR",
    "config_dir": "ETCHMEM_CONFIG_DIR",
    "config_repo": "ETCHMEM_CONFIG_REPO",
    "config_ref": "ETCHMEM_CONFIG_REF",
    "config_repo_path": "ETCHMEM_CONFIG_REPO_PATH",
    "config_token": "ETCHMEM_CONFIG_TOKEN",
    "config_sync_seconds": "ETCHMEM_CONFIG_SYNC_SECONDS",
    "record_min_signals": "ETCHMEM_RECORD_MIN_SIGNALS",
    "signal_dedup_distance": "ETCHMEM_SIGNAL_DEDUP_DISTANCE",
    "dedup_max_time_gap_seconds": "ETCHMEM_DEDUP_MAX_TIME_GAP_SECONDS",
    "occurred_at_precedence": "ETCHMEM_OCCURRED_AT_PRECEDENCE",
    "entity_sim_threshold": "ETCHMEM_ENTITY_SIM_THRESHOLD",
    "multi_value_properties": "ETCHMEM_MULTI_VALUE_PROPERTIES",
    "source_trust_json": "ETCHMEM_SOURCE_TRUST_JSON",
    "trust_gap": "ETCHMEM_TRUST_GAP",
    "default_source_trust": "ETCHMEM_DEFAULT_SOURCE_TRUST",
    "evidence_repeat_decay": "ETCHMEM_EVIDENCE_REPEAT_DECAY",
    "retraction_weight": "ETCHMEM_RETRACTION_WEIGHT",
    "agreement_half_life_days": "ETCHMEM_AGREEMENT_HALF_LIFE_DAYS",
    "trust_same_odds_ratio": "ETCHMEM_TRUST_SAME_ODDS_RATIO",
    "subject_candidates": "ETCHMEM_SUBJECT_CANDIDATES",
    "value_model": "ETCHMEM_VALUE_MODEL",
    "value_reasoning_effort": "ETCHMEM_VALUE_REASONING_EFFORT",
    "value_candidates": "ETCHMEM_VALUE_CANDIDATES",
    "value_sim": "ETCHMEM_VALUE_SIM",
    "consolidate_interval_seconds": "ETCHMEM_CONSOLIDATE_INTERVAL_SECONDS",
    "consolidate_neighbors": "ETCHMEM_CONSOLIDATE_NEIGHBORS",
    "consolidate_cluster_max": "ETCHMEM_CONSOLIDATE_CLUSTER_MAX",
    "consolidate_page_size": "ETCHMEM_CONSOLIDATE_PAGE_SIZE",
    "consolidate_max_passes": "ETCHMEM_CONSOLIDATE_MAX_PASSES",
    "consolidate_max_clusters": "ETCHMEM_CONSOLIDATE_MAX_CLUSTERS",
    "consolidate_concurrency": "ETCHMEM_CONSOLIDATE_CONCURRENCY",
    "consolidate_recheck_new": "ETCHMEM_CONSOLIDATE_RECHECK_NEW",
    "context_window_seconds": "ETCHMEM_CONTEXT_WINDOW_SECONDS",
    "extract_known_labels": "ETCHMEM_EXTRACT_KNOWN_LABELS",
    "resolve_model": "ETCHMEM_RESOLVE_MODEL",
    "verify_claims": "ETCHMEM_VERIFY_CLAIMS",
    "verify_model": "ETCHMEM_VERIFY_MODEL",
    "subject_retry_enabled": "ETCHMEM_SUBJECT_RETRY_ENABLED",
    "claims_anonymization": "ETCHMEM_CLAIMS_ANONYMIZATION",
    "detail_default": "ETCHMEM_DETAIL_DEFAULT",
    "detail_max_chars": "ETCHMEM_DETAIL_MAX_CHARS",
    "quote_chars": "ETCHMEM_QUOTE_CHARS",
    "worker_enabled": "ETCHMEM_WORKER_ENABLED",
    "worker_interval_seconds": "ETCHMEM_WORKER_INTERVAL_SECONDS",
    "extract_min_batch": "ETCHMEM_EXTRACT_MIN_BATCH",
    "extract_max_wait_seconds": "ETCHMEM_EXTRACT_MAX_WAIT_SECONDS",
    "extract_llm_batch_size": "ETCHMEM_EXTRACT_LLM_BATCH_SIZE",
    "extract_concurrency": "ETCHMEM_EXTRACT_CONCURRENCY",
    "llm_max_retries": "ETCHMEM_LLM_MAX_RETRIES",
    "llm_timeout_seconds": "ETCHMEM_LLM_TIMEOUT_SECONDS",
    "relax_chat_metadata": "ETCHMEM_RELAX_CHAT_METADATA",
    "signal_ttl_seconds": "ETCHMEM_SIGNAL_TTL_SECONDS",
    "host": "ETCHMEM_HOST",
    "port": "ETCHMEM_PORT",
    "ui_enabled": "ETCHMEM_UI_ENABLED",
}


@lru_cache
def get_settings() -> Settings:
    import os

    overrides: dict[str, str] = {}
    for field, env_name in _ENV_ALIASES.items():
        val = os.environ.get(env_name)
        if val is not None:
            overrides[field] = val
    return Settings(**overrides)


settings = get_settings()
