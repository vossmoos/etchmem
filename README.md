# etchmem

**The shared knowledge layer for your AI agents.**

Agents can read your data. To act the way your company does, they also need
what your people know: the rules, the lessons from what worked and failed, and
the facts about your products and customers. etchmem keeps that knowledge in
one place, for all your agents.

1. **It collects what your company knows.** Send it raw records as plain text:
   tickets, call notes, corrections, decisions, results. It extracts the
   statements, resolves who and what they are about, counts independent
   sources, and keeps **one belief per fact** with its confidence and sources.
2. **It keeps that knowledge under your control.** New and changed knowledge is
   validated before agents use it, automatically by default, by a person where
   you require it. Every change is recorded and can be undone.
3. **It gives it to every agent.** Over MCP and REST, from any framework. Each
   agent reads the collections you granted it, and a correction made once
   reaches all of them.

etchmem sits beside your systems. Prices, stock, orders and customer records
stay where they are; etchmem holds how to work with them.

|                               | Search / RAG                | etchmem                              |
|-------------------------------|-----------------------------|--------------------------------------|
| Returns                       | document chunks             | consolidated beliefs                 |
| Contradicting sources         | all returned, agent guesses | settled by your rules, or held for a person |
| "Why does the agent think that?" | no answer                | narrative and the full chain of sources |
| Knowledge changes over time   | stale chunks accumulate     | versioned, comparable, restorable    |
| Confidence                    | similarity score            | built from independent sources and their trust |
| Duplicate entities            | "Acme" ≠ "ACME Corp"        | one canonical entity                 |
| Before agents use it          | nothing                     | validated; approval where you require it |

Keep your search for documents. Use etchmem for what your agents should know.

**Headless first.** One process, one `docker compose up`, backed by
**PostgreSQL + pgvector** (or embedded **DuckDB** with zero setup) and a
**Pydantic AI** model cascade:

- **REST**: every operation ([API](#api)).
- **MCP**: 27 tools at `/v1/mcp`; it reads everything REST reads
  ([MCP interface](#mcp-interface)). Connect it to Claude, ChatGPT, Cursor,
  Codex or your own agents.
- **A skill** that tells an agent when to use what
  ([`skills/etchmem/SKILL.md`](skills/etchmem/SKILL.md)).
- **A web console** for people, at `/ui` ([Console](#console-built-in-ui)).

This is the **1.0 Community Edition**. It is single-user by design: one key
per agent, no user accounts or roles. See
[Governed knowledge](#governed-knowledge-10-community-edition).

## Pipeline

```
 remember()          batch (dedup)        extract (LLM #2)        fold (gate + LLM #3)
┌────────┐  signals  ┌──────────────┐  claims  ┌──────────┐  etches  ┌──────────────┐
│ agents │ ────────► │  LEFT duckdb │ ───────► │  claims  │ ───────► │ RIGHT duckdb │ ◄── recall
└────────┘           │  signals     │          │ (typed)  │          │ entities     │     (semantic +
                     └──────────────┘          └──────────┘          │ etches+vers. │      time-travel)
                       status: new → batched → extracted → consolidated
```

### Core concepts

- **Signal** — a raw deposit (`source`, `scope`, text, embedding). Immutable.
  Call notes, tool outputs, emails, decisions — nothing to pre-structure.
  Optionally carries `occurred_at`: when the content actually *happened*, as
  distinct from when we received it. Required for historical loads — see
  [Ingesting a historical archive](#ingesting-a-historical-archive).
- **Claim** — one atomic typed assertion `(entity, property, value, polarity)`
  extracted from a signal. Append-only; identical claims merge as
  *corroboration* (counted, never discarded), so confidence reflects how many
  distinct sources agree.
- **Etch** — the current belief for one `(entity, property)`: `current_value`,
  `status` (settled / contested), `confidence`, a one-sentence generated
  `narrative` explaining the belief, an embedding for recall, and a `version`.
  The etch is a *fold over claims*.
- **etch_versions** — an immutable snapshot per belief change. This is what
  makes time-travel and incident forensics possible: replay exactly what the
  system believed when a decision was made.

Entities are canonical (registry + aliases + fuzzy match), so "Acme Corp" and
"ACME Corporation" resolve to one entity and never contaminate each other.

## The consolidation cascade (cheap → expensive)

Consolidation cost stays flat because expensive models only see genuinely
hard cases:

1. **Stage 1 — dedup (no LLM).** Embeddings group near-duplicate signals onto
   a canonical representative, preserving every source for corroboration.
2. **Stage 2 — what is it about, then what does it say.**
   - *Subject resolution (top model by default, `ETCHMEM_RESOLVE_MODEL`).* A
     model decides what the signal is about, reading it in its conversation
     first (see [Conversations](#conversations-context-focus-associations)).
     Candidates are options, not content: the conversation's focus, what is
     linked to it by a declared relation, and the subjects that similar earlier
     signals and beliefs were about. Related knowledge it recalls is recorded
     as *associations*, never as subjects.
   - *Claim extraction.* Typed claims about exactly those subjects. The model
     sees the signal, its subjects and — for a reply that refers back — the
     resolve step's *meaning* (references spelled out); never the raw
     conversation. A question gives no claims.
   - *Verification (mini model).* A second reading drops claims the signal
     does not state, and maps a restated fact onto its existing label.

   Measured on real team chat: run resolution and extraction on your top model
   (`ETCHMEM_RESOLVE_MODEL`, `ETCHMEM_CLAIM_MODEL`); small models invent
   subjects like "the link" and mislabel agreement and requests. Verification
   (`ETCHMEM_VERIFY_MODEL`) is a yes/no check and runs well on a small model.
3. **Routing gate (no LLM).** For each `(entity, property)` the gate inspects
   the claims and decides: **AGREE** (one value), **POLICY** (recency /
   source-trust / multi-value cardinality / retraction resolves it), or
   **CONTESTED**. See [How beliefs change over time](#how-beliefs-change-over-time).
4. **Stage 3 — conflict resolution (top model).** Only CONTESTED folds reach
   `etch_agent`, which resolves the disagreement and writes the narrative.
   When a conflict can't be settled, the belief is marked *contested* — your
   agents know what they know and how well they know it.

Each model is a Pydantic-AI model string, swapped via one env var
(`ETCHMEM_CLAIM_MODEL`, `ETCHMEM_ETCH_MODEL`, `ETCHMEM_RESOLVE_MODEL`,
`ETCHMEM_VERIFY_MODEL`). No vendor lock-in. Every judgement about language —
what a record is about, whether it states a fact, whether two wordings are the
same fact — is a model's; the code only counts and compares identities.

## Governed knowledge (1.0 Community Edition)

### Configuration is a separate stream

Vocabulary, collections and agents live in one folder **outside the etchmem
image**. You change that folder (or the Git repository behind it), never
etchmem itself:

```
config/
  ext/*.yaml          vocabulary: properties with their kind, subject types, sources
  collections.yaml    saved views over the knowledge
  agents.yaml         which agent reads which collections, and where it writes
  review.yaml         optional: who validates new and changed knowledge
```

- **Default: a folder.** `ETCHMEM_CONFIG_DIR` (default `./config`, `/config`
  in the image). Start from [`config.example/`](config.example/).
- **Option: a Git repository.** Set `ETCHMEM_CONFIG_REPO` (plus `_REF`,
  `_REPO_PATH`, `_TOKEN` for a private one). etchmem clones it and pulls every
  `ETCHMEM_CONFIG_SYNC_SECONDS`.
- A changed file takes effect **without a restart**.
- A change is validated **as a whole**. If anything is wrong, all of it is
  refused, the last good configuration stays in force, and `/health`, the
  console and the activity log say why.
- `python -m app.cli validate ./config` runs the same check; use it in the
  configuration repository's CI.
- `/health` reports the version in force (the Git commit, or a hash of the files).

Without a configuration folder etchmem behaves as before 0.6: it reads
`ETCHMEM_EXT_DIR`, has no agents, and the admin key is the only key.

### Kinds: facts, instructions, experience

Every property has a kind, set in `ext/*.yaml`:

```yaml
properties:
  - name: messaging_rule
    kind: instruction          # what agents must do
    description: A rule for how outreach messages are written.
  - name: worked_pattern
    kind: experience           # what worked or failed
    auto_min_signals: 2        # used once two signals state it
  - name: pricing_model        # kind: fact is the default
```

| Kind | Meaning | Default `review` |
|------|---------|------------------|
| `fact` | What is true about a subject. | `auto` |
| `instruction` | What agents must do. | `required`, unless a maintainer wrote it. |
| `experience` | What worked or failed. | `auto`; raise the bar with `auto_min_sources` / `auto_min_signals`. |

`instruction` and `experience` properties are lists, compare items by meaning
and keep the full wording (`multi`, `match: meaning`, `detail`).
`stale_after_days` lists a belief in the inbox when nothing confirmed it for
that long. Kinds add a dimension; the one shared memory stays.

### Two shapes of belief

| Shape | Form | Declared |
|-------|------|----------|
| single | `Subject.property = value` | the default |
| list | `Subject.property = [belief, belief, ...]` | `multi: true` |

An item of a list is a belief of its own: a **name** (its identity in the
list), a **content** (the wording behind the name; the name itself when nothing
more was said), and its own evidence, confidence and history. Its id is
readable: `company_acme::known_fault::wrong_icp`. `GET /v1/etch/{id}/items`
lists the items of a list; an item's id works on `history`, `dossier`, `trace`
and `report`. Reads (`recall`, `know`, `etches`, `brief`) return the list as
before, with the names in `current_value` and the contents in `details`. Depth
stops at two levels; an item that needs properties of its own becomes a subject
linked by a `relation`.

### Validation: confirms, new, change

Every statement is compared with what is **published** for its target (a single
belief, or the item of a list it names):

| Class | The statement | With `review: auto` | `changes` | `required` |
|-------|---------------|---------------------|-----------|------------|
| confirms | states what is published | evidence | evidence | evidence |
| new | has nothing published to compare with | automatic | automatic | person |
| change | differs from what is published, or denies it | automatic | person | person |

- **Automatic validation** needs the evidence threshold (`auto_min_sources`,
  `auto_min_signals`) and, for a change, a verdict: the routing gate (newer and
  about as trusted, or clearly more trusted), then the conflict model. A change
  that cannot be settled **stays a draft** and what is published stays as it
  was (`claims_disputed` on `/sleep`). Only knowledge that disagrees before
  anything was published is published as `contested`.
- **A person** publishes or discards a draft. Publishing a change replaces what
  it competes with: the other value of a single belief, the other content of
  the same item.
- **For a list item**, the same name with another content is a change to that
  item. Naming the item, or repeating its content, confirms it. Two items that
  contradict each other stay linked for a person; neither is changed.
- **A discard is remembered**: the value stated again is evidence only. After
  `reopen_after_signals` new statements (default 3, `0` = never) it is shown to
  a person again as a draft, with when and why it was discarded.
- **A discard can be undone**: `GET /v1/inbox?type=discarded` lists what was
  discarded or retired, newest first. `POST /v1/review/{claim_id}` with
  `approve` publishes it after all; with `reopen` it goes back to the drafts
  and waits for a person.

`review` is set on a property in `ext/*.yaml`, or per scope and kind in
`review.yaml` ([example](config.example/review.yaml)):

```yaml
defaults: {fact: auto, experience: auto, instruction: required}
scopes:
  "support*":
    fact: changes                 # support may add knowledge, not overwrite it
    properties: {known_fault: required}
  policy:
    "*": required
    reopen_after_signals: 0
```

The most specific setting applies: a property within a scope, a kind within a
scope, the property in the vocabulary, the default for the kind.

### Collections and agents

A collection is a saved view: scopes (with `*`), kinds, properties, subject
types. Nothing is copied; a belief is in every collection it matches. `all` is
built in.

```yaml
# collections.yaml
collections:
  outreach-playbook: {scopes: [outreach], kinds: [instruction, experience]}
  product-facts:     {scopes: [products], kinds: [fact]}
```

```yaml
# agents.yaml
agents:
  ebdr:                              # special purpose
    reads: [outreach-playbook, product-facts]
    writes: {scope: outreach}
  assistant:                         # general purpose
    reads: [all]
    writes: {scope: general}
```

**Keys are environment variables on etchmem, never in the configuration:**
`ETCHMEM_AGENT__EBDR__KEY=...` (`python -m app.cli keygen ebdr` prints one). A
call with that key:

- reads only the agent's collections, on every route (`recall`, `know`,
  `associate`, `etches`, `values`, `search`, `brief`). A subject with nothing visible
  does not exist for it;
- sees published knowledge only, and of raw signals only its own;
- writes only to its own scope under its own writer name, whatever it sends;
- cannot run operations, review, train or erase (`403`).

There are no users or groups in this edition: an agent is the unit of access.

### Drafts: what is proposed, what is published

A statement that is not validated yet is held as a **draft** (a candidate).
Agents do not see it and the belief stays as it was. It shows up in the inbox
(`GET /v1/inbox`, or the console) with who proposed it, the source text, what is
in force now, and why it waits (`waiting_for`: `person`, `evidence`, `disputed`
or `reopened`).

- **Approve** puts it in force at once and replaces what it competes with.
  **Reject** keeps it out, also when the same thing is stated again in other
  words, until it is reopened (above).
- **Retire** takes a value that is in force out of force; its history stays.
- A belief with no value left in force is `deprecated`: gone from every read,
  kept for history.
- Knowledge that was in force before a property started to require review
  stays in force.
- The inbox also lists beliefs the gate could not settle, values that
  contradict each other, and beliefs not confirmed for too long.
- `record` (passive capture) is weaker than `remember`: a fact supported only
  by recorded signals waits until `ETCHMEM_RECORD_MIN_SIGNALS` of them state it.
- `GET /v1/changes?since=...` lists what changed; `GET /v1/activity` who
  trained, approved, rejected or retired what and which configuration loaded.

### Training: a person writes it

In the console (**Add knowledge**) or with `POST /v1/train`, a person writes an
instruction for a subject. It is stored exactly as written, without a model,
is in force at once, and carries the writer `maintainer:<name>`.

```bash
curl -X POST localhost:8000/v1/train -H "Authorization: Bearer $UI_TOKEN" \
  -H 'content-type: application/json' -d '{
    "scope": "outreach", "subject": "Cold outreach", "property": "messaging_rule",
    "text": "Keep the first message under 60 words, with one question at the end."}'
```

`"mode": "text"` takes free text instead (notes, a guideline) and lets the
pipeline file it. Instructions learned from experience and instructions from a
maintainer end up in the same belief, each marked with its origin.

### brief: the instructions an agent works from

`GET /v1/brief` (MCP tool `brief`) returns **all** instructions the caller may
use, grouped by subject, as structured items and as text ready for a prompt.
It is exhaustive, not a search, so a rule cannot be missing because it ranked
badly. `version` names the version of each scope it was read from
(`outreach@12`), so an agent can record which knowledge a run was based on;
`digest` changes exactly when the content of this brief does.

### Versions: the numbered change log of a scope

Knowledge is published or it is a draft, for everyone. There are no releases
and no version an agent is pinned to. What exists is a **change log**: each
time the published knowledge of a scope changes, the scope gets its next
number. A version is a point in that log, nothing anyone creates or names. It
serves as a reference (`outreach@10`), a point to compare with and a point to
return to.

- **One step is one version.** What the worker read together, one published
  draft, one thing a person wrote, one restore: whatever changes in it is one
  version, with who published it (`auto` for automatic validation) and, for a
  person, their note. A short worker run is one step; a long one publishes step
  by step, so a backlog becomes several versions, not one at its end.
- A draft, a discard and a confirmation publish nothing: no version.
- `GET /v1/history` lists the current version of every scope;
  `GET /v1/history?scope=sales` that scope's history.
- `GET /v1/history/diff?scope=sales&from=8&to=11` lists what differs: beliefs
  and list items added, changed and retired, each as it stood before and after.
- `GET /v1/history?scope=sales&since=2026-12-25T00:00` keeps the versions from
  that time on and returns `base`, the version that was current just before
  it. A diff from `base` is everything that changed since then; a restore to
  `base` undoes it.
- **Restore** publishes earlier content again as the next version
  (`POST /v1/history/restore` for a scope, `POST /v1/etch/{id}/restore` for one
  belief or one item). Nothing is rewound and nothing in between is lost. What
  a person restored holds like anything a person published: the statements it
  replaces are discarded and can be reopened.

A version names beliefs and their own version numbers, never their text, so
erasure reaches it: the text lives in each belief's history only.

```bash
curl "localhost:8000/v1/history/diff?scope=sales&from=8" -H "Authorization: Bearer $KEY"
curl -X POST localhost:8000/v1/history/restore -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"scope": "sales", "version": 8, "note": "The March import was wrong."}'
```

### Usage: which run worked from which knowledge

A run reports the beliefs it relied on and, when it knows, how it ended. The
version of each scope at that moment is recorded with it.

```bash
curl -X POST localhost:8000/v1/usage -H "Authorization: Bearer $AGENT_KEY" \
  -H 'content-type: application/json' -d '{
    "run_id": "job-1042", "outcome": "failure", "note": "Bounced.",
    "beliefs": ["company_acme::tier", "company_acme::known_fault::wrong_icp"]}'
```

- `run_id` is the agent's own id for the task. The same run may report several
  times: beliefs add up, a later `outcome` replaces. `outcome` is a free word
  (`success`, `failure`, or your own).
- A belief id is `id` in `recall` and `know`, `etch_id` or `item_id` in a brief.
- `GET /v1/brief?run_id=job-1042` records everything the brief handed out as
  used by that run, without a separate report.
- `GET /v1/usage` lists runs with what each used; `?etch_id=` narrows to one
  belief (a list answers for its items, an item for its list) and adds a
  summary by outcome. A belief the run used in an older version than the one
  published now is marked `outdated`.
- MCP tool: `report_usage`.

Only ids, versions, the outcome and the note are stored. The run's own data
stays with the agent, and erasing a subject removes it from this record.

### Upgrading to validated changes and list items

- The database is migrated in place on start (three columns on beliefs, one on
  review records). Nothing published is withdrawn.
- **A change that cannot be settled no longer overwrites a published belief.**
  Before, such a belief took the best-supported value and was marked
  `contested`; now the published value stays and the new statement waits as a
  draft marked `disputed`. Beliefs that are contested today keep their value.
- **Another wording for a known list item is validated.** Before, the newest
  wording replaced the old one silently. With `review: auto` the outcome is the
  same when the newer source is about as trusted; elsewhere it waits.
- **A rejected or retired value is shown again** after three new statements of
  it. Set `reopen_after_signals: 0` to keep discards final.
- **Items of existing lists** get their own row the next time their list is
  folded; their history starts there. The list's own history is unchanged.
- `review: changes` and `review.yaml` are new and optional.
- **`version` of a brief** is now `scope@number` instead of a content hash;
  the hash is still there as `digest`.
- **Scope versions start counting now.** History from before this release is
  in each belief's own versions; a compare reaches back to it.
- The console's Review page is now **Drafts**; *Approve* and *Reject* are
  *Publish* and *Discard*. The API keeps `approve` and `reject`.

### Upgrading from 0.5

- The database is migrated in place on start; existing beliefs stay in force.
- `ETCHMEM_API_KEY` keeps working and is the admin key.
- Without a configuration folder nothing changes in behaviour. To adopt it,
  move your `ext/` into `config/ext/` and add `collections.yaml` and
  `agents.yaml`.
- **MCP tools changed.** `sleep` and `export` are REST-only. `etch_history` is
  now `belief_history`. It and `dossier`, `signal`, `context` and `stats` need
  the admin key or a UI token. See [MCP interface](#mcp-interface).
- The Beliefs Explorer moved from `/ui` to `/explorer`; `/ui` is the console.
- `remember` with an admin key still needs `source` and `scope`; with an agent
  key both are taken from the agent.

## Claim extensions (declarative domain vocabulary)

Out of the box the extractor is open-vocabulary: it invents sensible
snake_case properties as it goes. Extensions let you *steer* it with your
domain's vocabulary — declaratively, without touching code or the DuckDB
schema. Drop YAML files into the configuration folder's `ext/` (without a
configuration folder: `ETCHMEM_EXT_DIR`), one domain per file; `ext/sales.yaml` ships as an example:

```yaml
domain: sales
properties:
  - name: sales_intent
    description: How strongly the subject signals intent to purchase.
    values: [none, low, medium, high]     # optional enum (case-insensitive)
    entity_types: [company, person]       # optional subject filter
  - name: decision_maker
    description: Named person who owns the buying decision.
    entity_types: [company]
```

### Declaring entities

`properties:` says what to extract. `entities:` says which **subjects** matter
and how strictly to identify them — the difference between a corpus that
consolidates and one that quietly merges two things into one:

```yaml
domain: catalogue-support
entities:
  - type: product
    description: A module identified by its article number.
    match: exact                       # never fuzzy-merge two products
    identifier_pattern: '[A-Z]{2,4}[-\s]?\d{3,5}[A-Z]?'
    sim_threshold: 0.97                # optional per-type override
  - type: ticket
    ignore: true                       # record ids are not knowledge
```

| Key | Effect |
|-----|--------|
| `identifier_pattern` | When it matches inside the surface name, the normalized match becomes the entity's **canonical key** and resolution is string equality. Fuzzy matching is skipped entirely. |
| `match: exact` | Never resolve this type by embedding similarity, pattern or not. |
| `sim_threshold` | Per-type override of `ETCHMEM_ENTITY_SIM_THRESHOLD`, for types that still resolve fuzzily. |
| `ignore: true` | Drop claims about this subject type. The extractor is also told not to produce them. |

### One subject per claim

A claim has exactly one subject, and the extractor is told so: "A and B both
fail" arrives as two claims, not one claim named `A und B`. That instruction is
where the language understanding belongs — the extractor reads the whole
sentence, with its grammar and its verb.

When a claim arrives compound anyway, the engine does **not** try to take it
apart. Whether `MSM-0808 und MSM-0810` is a list and `NT-2405 für MSM-0808` is a
relation is a reading of the original sentence, and by the time a claim exists
that sentence is gone. Inspecting the mangled name with a word list would decide
a language question with strictly less information than the model already had,
in one language at a time, and would need extending forever.

So instead:

1. **Detect structurally.** "Does `entity_name` carry more than one identifier?"
   is a count. It behaves identically in German, French, Italian and Romansh,
   with nothing to configure.
2. **Ask the model again.** That one signal is re-read with a correction naming
   exactly what went wrong, and the original sentence attached. Cheap, and only
   for the rare malformed case — the same escalate-the-hard-ones principle as
   the routing gate. `ETCHMEM_SUBJECT_RETRY_ENABLED=false` turns it off.
3. **Drop what is still compound.** One retry, then the claim is dropped and
   counted. Unattached beats attached to the wrong subject.

`subject_retries` on every `/sleep` shows how often the extractor is producing
malformed subjects; a rising number is a prompt problem, not a data problem.

`distributive: true` marks a property that can legitimately hold for several
subjects at once:

```yaml
properties:
  - name: known_fault
    distributive: true          # "A and B both leak" is two facts
  - name: lifecycle_status
    # absent: "A or B is discontinued" says ONE of them
```

It is passed to the model as guidance during the correction, never applied
afterwards as a rule. The engine has no distribution step: several subjects
means several claims *from the model*, or nothing.

Declared properties are injected into the extractor's system prompt (so it
actively looks for them) and **enforced on the way back**: a declared enum
rejects drifting values (no `sales_intent: "very high"`), and `entity_types`
rejects claims about the wrong kind of subject. Undeclared properties still
pass — the core stays open-vocabulary. Each declared property becomes a plain
`(entity, property, value)` claim and therefore a plain etch
(`entity.sales_intent`), flowing through the same corroboration, gate and
versioning as everything else. Extensions are additive vocabulary only; they
never override the core triple. Edit or add files in the configuration folder
and they take effect without a restart (with `ETCHMEM_EXT_DIR` alone, restart
the server).

### Label + detail: a short name with the author's full wording

A fact's `value` has to stay short: it is the claim's identity, so dedup,
corroboration, the gate and confidence all work on it. But many facts are
useless without the author's full wording ("avoid the core-product framing —
this campaign is about CAST Radar, the new product").

**By default every claim may carry it.** The extractor fills `detail` whenever
the short value loses what was said (a message, a complaint, a problem and its
cause, a decision with its reasons), and leaves it empty when the value says
everything (a status, a tier, a date). The `value` of such a claim becomes a
2-5 word label. Nothing has to be declared. `ETCHMEM_DETAIL_DEFAULT=false`
restores the opt-in behaviour: only properties declared `detail: true` keep a
wording.

Declaring a property with `detail: true` still helps: its hints steer the label
and the wording.

**Long sources stay short.** A wording is a condensed version in the author's
own words: the extractor keeps their exact terms, names, numbers, dates and
conditions, and drops greetings, signatures, quoted history, repetition and
other facts (which get claims of their own). It never paraphrases into its own
vocabulary. It is asked for at most `ETCHMEM_DETAIL_MAX_CHARS` / 6 words (400
characters, about 66 words), and a longer wording is cut at a sentence end when
it is stored, so a model that copies a whole document cannot flood recall. The
full text stays in the signal, one dossier call away.

```yaml
properties:
  - name: known_fault            # customer-care tickets
    detail: true
    label_hint:  "short fault name, e.g. 'overnight battery drain'"
    detail_hint: "the symptom as the customer described it plus the confirmed cause"
  - name: resolution
    detail: true
    label_hint:  "the fix in a few words, e.g. 'firmware 2.3.1 update'"
    detail_hint: "the exact steps that worked, with conditions and caveats"
```

The extractor then returns a 2-5 word **label** as `value` and the full wording
as `detail`. The label decides identity: the same label from a second ticket
is corroboration (confidence rises), not a new claim. The detail is not part of
the claim hash. When a label of a single belief is asserted again, the detail
with the **latest event time** wins, and older wordings stay in the version
history. An older signal arriving late never overwrites a newer wording. For an
item of a list, another wording is a statement of its own and is validated as a
change to that item (see [Validation](#validation-confirms-new-change)).

`current_value` keeps the label(s). The wording is in `details`
(`[{"value": label, "detail": wording}]`) on recall, `know`, `export`,
the belief's history and the dossier, one entry per label for multi-value properties,
and in the etch's narrative so recall matches on it. With
`ETCHMEM_DETAIL_DEFAULT=false`, a `detail` the model emits for an undeclared
property is dropped.

### Quotes: who said it, where, when, in their words

Each belief returned by `recall` and `know` carries a `quote`: the newest signal
behind its current value, so an agent can cite the fact, judge how fresh it is,
check the wording against the original and open the source record, without a
dossier call.

```json
"quote": {
  "signal_id": "sig_…",
  "excerpt": "…the October invoice was charged twice and asks for a credit note before the end of the month…",
  "source": "zendesk",
  "source_record_id": "zendesk:ticket:123",
  "actor": {"agent": "mossy", "user": "maria@acme.com"},
  "occurred_at": 1762509600.0
}
```

The `excerpt` is the original text around the fact, at most `ETCHMEM_QUOTE_CHARS`
characters (300; 0 turns quotes off). `quotes=ref` on `recall` or `know` gives
shorter replies: the excerpt is then kept only for beliefs without a wording (a
status, a tier), since elsewhere it mostly repeats the wording. Useful when an
agent reads many beliefs at once.

With `as_of`, the quote is the newest signal known at that time. With claims
anonymization on, `excerpt` and `actor` are always left out: raw signals keep
personal data. The dossier still returns every signal in full.

## Ingesting a historical archive

Loading years of existing records — support tickets, case notes, order history —
has one failure mode that is silent and fatal, and one configuration answer.

**Declare `occurred_at` on every signal.** A signal's `created_at` is always
ingest time. Without `occurred_at`, a backfill run today gives *every* claim
today's timestamp, the gate's recency policy has nothing to order by, and a 2009
answer competes with a 2022 answer as an equal. The archive consolidates into
nonsense that looks fine.

```bash
curl -X POST localhost:8000/remember -H 'content-type: application/json' -d '{
  "data": "Modul MSM-0808: NT-2405 is the correct supply up to revision C.",
  "source": "ticket-resolved", "scope": "innoxel",
  "occurred_at": "2014-03-17"
}'
# → {"id": "...", "stored": true, "occurred_at": 1395014400.0,
#    "occurred_at_declared": true}
```

The response echoes the parsed value, so a bulk load can assert the date was
understood rather than discovering months later that it was not.

Precedence, when both a declared `occurred_at` and an in-text date exist:

| `ETCHMEM_OCCURRED_AT_PRECEDENCE` | Winner |
|---|---|
| `extracted` (default) | The date the extractor read from the text. More specific — a 2014 record may state something became true in 2009. |
| `declared` | The caller's `occurred_at`, always. For bulk loads where the record date is authoritative and a misread date would corrupt the timeline silently. |

**Guard the dedup.** Stage 1 collapses near-identical signals, which is an asset
here (500 records of the same fault become one belief with corroboration 500) and
a hazard across decades: archived records are formulaic, so two of them years
apart can sit well inside the distance threshold while describing different
things. `ETCHMEM_DEDUP_MAX_TIME_GAP_SECONDS` adds the missing condition — two
signals further apart in event time than this are never the same signal:

```
ETCHMEM_DEDUP_MAX_TIME_GAP_SECONDS=604800     # 7 days; 0 = off (default)
ETCHMEM_SIGNAL_DEDUP_DISTANCE=0.04            # tighter than the 0.08 default
```

**Check the entity declaration before loading anything.** Entity resolution is
the failure that hurts most and shows least: two article numbers merging into
one subject cross-contaminates two histories, and every answer afterwards looks
plausible. `app.validate_entities` runs the declaration against real names and
reports what would happen — exit code 1 gates a load in CI:

```bash
python -m app.validate_entities --names article-numbers.txt --type product
```

```
AMBIGUOUS — two identifiers, no safe key (1)
  - NT-2405 for MSM-0808   candidates: nt-2405, msm-0808
NO MATCH — pattern found nothing (1)
  - das alte Modul
COLLISIONS — one key, several names (1)
  msm-0808: MSM-0808, MSM 0808, INNOXEL Modul MSM-0808
NEAR MISSES — keys one edit apart (1)
  msm-0808  vs  msm-0809
```

Collisions are what you want (spelling variants of one article). Near misses are
the pairs a similarity threshold would have been at risk of merging. Feed it real
entity names from the archive, not just clean article numbers.

**Watch the resolution counters.** Every `/sleep` reports how subjects were
identified:

```json
"entities": {"entities_by_key": 812, "entities_by_fuzzy": 0,
             "entities_created": 44, "entities_ambiguous": 3,
             "entities_unmatched": 17, "entities_ignored": 900}
```

`by_fuzzy` above zero on a type you declared with an `identifier_pattern` means
the pattern is not matching real names and identity has quietly gone back to
guessing. `ambiguous` counts names carrying two identifiers — there is no safe
key for those, so the fact stays unattached rather than attaching to the wrong
subject; it is a prompt problem, not a data problem.

**Validate the timeline before the full run.** Load a few hundred records
spanning the whole period, then check that `claims.event_time` actually spans it
rather than clustering on load day. If it clusters, nothing downstream is
trustworthy and no amount of later tuning fixes it.

## When it happened: dates on beliefs

Every belief and every item of a list says when what it states happened, by the
dates on the statements behind it (a date read from the text, else the signal's
`occurred_at`, else when it arrived):

| Field | Meaning |
|---|---|
| `occurred_at` | The earliest date on the statements of the current value: since when it holds, or when the event took place. |
| `last_occurred_at` | The latest date on those statements: when it was last stated to hold. |

Both are epoch seconds; `0.0` means not known. They are never empty for a belief
that rests on a statement, because a statement without a date is timed by when
its signal arrived. That orders statements well, but it is not when anything
happened: a page about a 2019 project, deposited today without a date, gives a
belief that looks like news from today. Two more fields tell the two apart:

| Field | Meaning |
|---|---|
| `dated_at` | `occurred_at`, counting only the statements that carried a date of their own: one read from the text, or the signal's declared `occurred_at`. `0.0` = none did. |
| `last_dated_at` | `last_occurred_at`, counted the same way. `0.0` = none did. |

When `dated_at` is `0.0`, all that is known is when the belief was deposited:
do not present it as recent, and do not count it as an event inside a period.
When some statements carried a date and others did not, `dated_at` and
`last_dated_at` span the dated ones, and `last_occurred_at` may be later (the
arrival of an undated repeat). What a person teaches (`/train`) is dated by when
they taught it. A claim carries the same as `dated_time` next to `event_time`.

A single belief is dated by its
current value, not by the values before it. An item of a list is dated on its
own. A list spans its items. The two differ when several sources report one
thing on different days: three articles about one appointment give one item,
dated by the first.

`GET /v1/etches` filters and orders by `occurred_at`:

```bash
# what happened at any company between January and March, newest first
curl "localhost:8000/v1/etches?entity_type=company&items=true\
&occurred_from=2026-01-01T00:00:00Z&occurred_to=2026-03-31T23:59:59Z&sort=occurred"
```

- `occurred_from`, `occurred_to`: ISO-8601 or epoch seconds, inclusive. Give a
  time zone; a time without one is read in the server's. A belief without a
  date matches no window.
- `items=true` returns each list as its items instead of as one row, so every
  entry has its own date. Beliefs that are not lists come back as before.
- `sort=occurred` orders by `occurred_at`, newest first (default: last changed).

`know`, `items`, `dossier`, `export` and `associate` return the same four fields.
With `as_of`, `occurred_at`, `dated_at` and `last_dated_at` are `0.0`: the dates
describe today's value, and of an older one only the newest fact behind it was
kept (`last_occurred_at`). The date filter and `sort=occurred` go by
`occurred_at`, as before.

Upgrading: the columns are added at the first start and filled from the
statements each belief rests on. A statement that was repeated before the
upgrade kept only its newest date, so such a belief starts with `occurred_at`
equal to `last_occurred_at`. `dated_at` and `last_dated_at` are filled the same
way at the first start of a version that has them: a statement's time counts as
a date that was given unless it is exactly the arrival time of a signal that
declared no `occurred_at`.

## How beliefs change over time

Facts get withdrawn, states move on, and people of different standing
contradict each other. Three deterministic rules in the gate handle that, each
with a recommended default and an env var to tune or switch it off.

**Retraction: deprioritised, not deleted.** A value whose newest negation
("we no longer need CSV export") is newer than its newest assertion is
*retracted*. It is kept, with its weight multiplied by
`ETCHMEM_RETRACTION_WEIGHT` (default `0.1`, one order of magnitude lower):

- `current_value` lists only the values still in force;
- `values` lists every value ever asserted, heaviest first:
  `{"value", "weight", "active", "last_asserted_at", "retracted_at"}`, so the
  memory knows both that a value is no longer valid and that it once was;
- when every value of a belief is retracted, the belief keeps its last value
  with confidence × 0.1, its narrative says so, and recall ranks it × 0.1:
  still findable, no longer competing with what is true;
- asserting the value again after the retraction reactivates it.

```json
"current_value": "parquet export",
"values": [
  {"value": "parquet export", "weight": 0.91, "active": true,
   "last_asserted_at": 1788566400.0, "retracted_at": null},
  {"value": "csv export", "weight": 0.09, "active": false,
   "last_asserted_at": 1788480000.0, "retracted_at": 1790035200.0}]
```

**Agreement half-life: history is not disagreement.** A belief that moved
`proposed → agreed → dropped` has three values in its history. Counting them
equally made the latest one look like a 1-in-3 minority. Now each claim weighs
`0.5 ** (age_days / ETCHMEM_AGREEMENT_HALF_LIFE_DAYS)` (default `14`, one
sprint), with age measured back from the newest claim in the fold, not from
"now", so a belief nobody touches does not erode. `0` restores equal weights.

**Comparable trust: who may overrule whom.** A newer value used to win on
recency alone, so a casual remark on Thursday overrode Monday's decision by
someone with more authority. Now the newer value wins only if its source is
at least as trusted, or *comparably* trusted, as the strongest older value's.
Trust is compared as odds, `t / (1 − t)`, the scale on which people judge
probabilities roughly linearly; the odds ratio may not exceed
`ETCHMEM_TRUST_SAME_ODDS_RATIO` (default `3`, the conventional line below which
evidence is "barely worth mentioning", Jeffreys 1961; Kass & Raftery 1995).
Beyond it the belief is **contested** and goes to conflict resolution, with
policy `trust_dispute`. A very large value restores pure recency.

| newer source | older source | odds ratio | outcome |
|---|---|---|---|
| 0.70 | 0.85 | 2.4 | newer wins (recency) |
| 0.60 | 0.85 | 3.8 | contested |
| 0.85 | 0.95 | 3.4 | contested |
| 0.95 | 0.50 | — | newer wins (more trusted) |

### What the extractor sees

Each signal reaches the extractor with a header,
`[sent 2026-10-16 (Fri) 14:05 UTC · source slack]`, built from `occurred_at`
(else ingest time) and `source`. Relative dates in the text ("by Friday",
"yesterday") are resolved against it into absolute ISO dates. It also gets the
subjects the resolve step found (`[subjects: ...]`) — and nothing else from
memory: lists of known names or labels pull vague records onto known subjects,
and make small models restate old facts instead of the new one. Existing labels
(`ETCHMEM_EXTRACT_KNOWN_LABELS`, default 10 per subject and property, retracted
ones included) go to the verify step instead, which puts a restated fact on its
existing label — so the same fact keeps one label (corroboration) and "we
dropped X" negates exactly the X that was asserted (retraction).

Existing beliefs pick up these rules the next time their `(entity, property)`
is folded.

## Conversations: context, focus, associations

A message like "this ticket is done now" means something precise only in the
conversation it was said in. Pass where it was said with `remember`:
`context` (the conversation — a Slack thread, a ticket's comments, a meeting)
and `context_parent` (the one around it — the channel). Plain ids the client
chooses; etchmem never interprets them, and the same words in another context
are another signal.

- **Focus.** Each conversation keeps the subjects it has been about, most
  recent first. A signal is read with that focus and its conversation's last
  messages; around a thread, the channel's last messages are shown with their
  age, and the model weighs whether they still frame it. The channel's focus
  itself carries over into a new thread within `ETCHMEM_CONTEXT_WINDOW_SECONDS`
  (7200). The focus reaches one hop through declared relations, so a
  conversation about a feature knows the ticket that tracks it.
- **Associations.** Related knowledge recalled while reading — an earlier
  iteration, a ticket that already covers the work — is recorded on the
  signal with a reason, never as a claim. Whether to flag it is the client's
  call.
- **Same area is not the same item.** A signal is about an existing item when
  it names it, or refers to it while the conversation is about it. New work in
  that item's area is a new subject, with the item as an association.
- **Meaning.** A reply that refers back ("let us implement that", "yes, but
  ...", "no, new task") is restated with its references spelled out, kept on
  the signal as `metadata.meaning`, and extracted from. Agreement turns the
  agreed work into requirements; a correction retracts exactly the facts that
  were recorded on the wrong subject, and nothing else.
- **Order.** Signals of one conversation are read in the order they were said,
  each seeing the ones before it; conversations run in parallel. A signal
  without a context is read as before, against the scope's knowledge alone.

`GET /signal/{id}` shows a signal's context, the focus when it was said, its
subjects (with the words that refer to each and `in_focus`), its associations
and its claims. `GET /context/{id}` shows a conversation's focus and signals.

## Relations: when the value is another entity

Declare a property's value as a reference and it stops being a string:

```yaml
properties:
  - name: fix_procedure
    relation: part          # the value IS a part, resolved like any subject
  - name: replaced_by
    relation: part
```

Three things follow. The value goes through the same identifier rules as a
subject, so `DK-1120` and `DK 1120` become one node instead of two values of one
belief fighting at the gate. The edge is followable backwards —
`etches_referencing(entity_id)` answers "which products are fixed by DK-1120?"
as one indexed lookup rather than a text search. And `associate` can walk it.

`relations_resolved` on every `/sleep` counts the edges built.

## Many values, compared by meaning

Most properties hold one value: a price, a status. Some hold a set, where every
value stands on its own and none should win: guidelines, good patterns, known
faults. Two options on a property, both off by default, declare that:

```yaml
properties:
  - name: guideline
    multi: true        # many values side by side, none wins
    match: meaning     # a new value is compared by meaning with the ones held
    detail: true       # short label + the full wording
    # judge_model: openai:...   # optional: model for the same/new judgement
sources:
  approvals:
    trust: 0.5
    reinforce_only: true   # may add evidence to a known value, never bring a new one
```

`multi: true` is the declared form of `ETCHMEM_MULTI_VALUE_PROPERTIES`; both
work. `match: meaning` changes what "the same value" means. Without it two
values are the same when their normalised text is. With it:

1. A value whose text memory already holds is that value. No model call.
2. Otherwise its wording (label and detail) is embedded and compared with the
   `ETCHMEM_VALUE_CANDIDATES` (8) nearest values **of the same subject and
   property**, above a similarity floor (`ETCHMEM_VALUE_SIM`). No candidate, no
   model call.
3. One small model call decides: it restates one of them, or it is new. A
   restatement is written as a claim of the known value, so the signal becomes
   its evidence and the known wording stays. A new value joins the set.
4. The same call names the values the new one contradicts. Those are linked
   `conflict`, or `conditional` with the condition that reconciles them. Both
   stay, each with its evidence; memory does not pick a winner.

The search never leaves one subject and property, so it never crosses scopes
and stays small however large the memory is. `match: meaning` also works
without `multi`: a restatement then agrees with the current value instead of
contesting it.

**Reading single values.** A multi-valued belief lists its values in
`current_value` and `values`; `value_conflicts` on `/v1/etches` and `/v1/recall`
names the ones that contradict. To work with the values one by one:

```bash
GET /v1/values?scope=acme&property=guideline                 # every value, newest first
GET /v1/values?scope=acme&property=good_pattern&q=CTO%20of%20a%20bank&limit=5   # closest in meaning
```

Each value comes with its full wording, `signals` and `sources` (in any
wording), `weight`, other wordings folded into it (`also_worded`) and the values
it contradicts (`conflicts`). `entity` narrows to one subject; `writers` applies
as elsewhere. The same is the MCP tool `values`.

**Values stored earlier.** `POST /v1/admin/consolidate` does the comparison for
values that were stored before a property declared `match: meaning`, or that
the first check missed. Per subject and property it searches each value **once**
for its nearest values, sends small clusters to a model, folds restatements into
the best-evidenced value (their claims are rewritten to it, the belief is
refolded, the old wording is kept in a merge record and resolves to the kept
value from then on) and links contradictions. A checked value is not searched
again; a new one still meets it.

```bash
curl -X POST localhost:8000/v1/admin/consolidate -H 'content-type: application/json' \
     -d '{"scope": "acme", "property": "guideline"}'                  # dry run: report only
curl -X POST localhost:8000/v1/admin/consolidate -H 'content-type: application/json' \
     -d '{"scope": "acme", "property": "guideline", "dry_run": false}'
```

The default is a dry run: it returns what it would keep, fold and link, as JSON
and as readable `text`, and changes nothing. A run makes at most
`ETCHMEM_CONSOLIDATE_MAX_CLUSTERS` model calls and continues where the last one
stopped. `ETCHMEM_CONSOLIDATE_INTERVAL_SECONDS` runs it from the worker (0 =
only on demand). Review a dry run before the first real one: how well a model's
idea of "the same" matches yours depends on the model and the data.

## Three ways to ask

| You know | Operation | Returns |
|---|---|---|
| the subject | `know(ref)` | every belief about it, exhaustive |
| the kind of belief (scope, property, subject type) | `etches(scope, property, entity_type)` | every matching belief across subjects, exhaustive, paged |
| only words | `recall(query)` | beliefs ranked by wording |
| only words, and want what they connect to | `associate(query)` | the above **plus** every fact of each matched subject **plus** the nodes they are linked to |

`associate` is for the question "what do we have on this?" when you cannot name
the thing. It seeds from beliefs whose narratives match, expands each matched
subject to its full set of facts, then follows declared relations one hop in
both directions.

```python
a = mem.associate("bathroom leaks")
for n in a.nodes:
    print(n["hops"], n["entity"]["name"], n["reached_via"])
```

The point is the hop. A fault matches by wording; the seal that fixes it shares
no word with the query and is reachable only because the memory is connected.
`min_score` (default 0.15) drops seeds that do not really match — `recall`
returns `top_k` whatever the similarity, and a zero-scoring seed would drag its
whole neighbourhood into the answer.

## Recall vs. entity facts

Two different questions, two different operations, and using the wrong one is a
quiet source of wrong answers.

`POST /recall` is **semantic search**: it ranks beliefs by embedding distance to
a query and returns `top_k`. Right for "what do we know about leaking seals",
where the caller cannot name the subject.

`GET /entity/{ref}/etches` is **exhaustive**: every belief held about one
subject, ordered by property. Right for "what do we know about MSM-0808". Recall
would answer that too, but a fact whose narrative embeds poorly against the
article number would simply be absent — and the caller cannot tell the
difference between *not known* and *not ranked*. When an answer depends on
completeness, rank is the wrong instrument.

`ref` is an entity id (`product_msm_0808`) or a surface name (`MSM-0808`,
`MSM 0808`, `INNOXEL Modul MSM-0808`), resolved exactly as ingestion resolved it,
so callers never need the internal id format. `?as_of=` gives the beliefs as
they stood then; the response carries a `contested` count so a caller can apply
the settled/contested rule without walking the list.

```python
facts = mem.know("MSM-0808")
for e in facts.settled(min_confidence=0.6):     # safe to state as fact
    print(e.property, "=", e.current_value)
print(facts.contested, "open questions")        # never in a customer reply
```

### Searching deposited texts: raw signals only

`recall` blends beliefs with fresh raw signals and returns one list of `top_k`. When the
texts themselves are what you want, such as stored templates matched against a contact,
the short beliefs those texts produced in the same scope outscore them and fill `top_k`.
`include_etches: false` searches raw signals only; with `source`, only the texts that one
writer deposited:

```bash
POST /v1/recall  {"query": "a platform lead in fintech", "scope": "draftwriter/kimchi",
                  "source": "writer_api.universal_template", "include_etches": false, "top_k": 20}
```

Results are ranked by similarity, `origin` is `signal`, `content` is the deposited text.
Raw signals are not served while time-travelling (`as_of`) or with claims anonymization
on, so the result is then empty.

## Explainability by construction

Every belief answers "why do you think that?" without extra tooling:

```
belief (narrative, confidence, status)
  └── claims (typed assertions, corroboration counts)
        └── signals (raw deposits: which source, which scope, when)
```

`GET /etch/{id}/history` returns the full version timeline —
what changed, when, and what triggered it.

## Runtime: one process, no broker

The API process also runs an in-process async **worker loop**. The
signal/claim `status` column *is* the queue. `POST /remember` writes a signal
and returns `202` immediately; the worker drains
`new → batched → extracted → consolidated` on a cadence. `POST /sleep` runs
one tick on demand. Run one etchmem process per database (or per
`ETCHMEM_DATABASE_SCHEMA`): the worker assumes it is the only one folding.

A tick reads its signals in steps: as many units as `ETCHMEM_EXTRACT_CONCURRENCY`
allows, a unit being a few loose signals or the next few of one conversation.
The models are asked without holding memory's write lock; each step is then
written and folded before the next is read. So a long tick does not keep anyone
from writing (`/train`, reviews, a restore wait for one step's write at most, not
for the tick), the beliefs of a backlog appear while the rest is still being
read, and a restart or a failing model costs the signals that were in flight,
never the tick. The lock is still held for what writing itself needs: embeddings,
and the model that settles a contested value. `GET /health` is answered without
a worker thread, so a busy server still answers its probe.

## Storage: PostgreSQL + pgvector, or DuckDB

Set `ETCHMEM_DATABASE_URL` and etchmem keeps everything in PostgreSQL:

```bash
ETCHMEM_DATABASE_URL=postgresql://etchmem:secret@db:5432/etchmem
ETCHMEM_DATABASE_SCHEMA=acme      # optional: one schema per instance / tenant
```

On start it creates the `vector` extension, its tables and HNSW indexes on the
embedding columns (the role needs `CREATE` on the database, or create the
extension beforehand). Similarity search orders by pgvector's cosine distance,
which the index serves. Several instances can share one database, each in its
own schema.

Leave `ETCHMEM_DATABASE_URL` empty and etchmem uses two embedded DuckDB files
in `ETCHMEM_DATA_DIR` (`left.duckdb`: signals and claims; `right.duckdb`:
entities, beliefs, versions) — no setup, fine for a laptop or a test. Both
engines run the same SQL (`app/db.py` renders it per engine) and the same test
suite. There is no automatic copy from DuckDB to Postgres: a new Postgres
instance starts empty.

## Access: keys

```bash
ETCHMEM_API_KEY=etm_...            # admin; comma-separate several keys to rotate
ETCHMEM_AGENT__EBDR__KEY=etch_...  # one per agent in agents.yaml
ETCHMEM_UI_TOKEN__ANNA=etch_...    # one per person using the console
```

Every REST and MCP call needs `Authorization: Bearer <key>` or
`X-API-Key: <key>`; anything else gets `401`.

| Key | Who | May |
|-----|-----|-----|
| admin | operations, integrations | everything |
| UI token | a person | everything; what they do is recorded under their name |
| agent key | one agent | read its collections, write to its scope |

`GET /v1/whoami` tells a caller what its key is. An admin or a person may add
`X-Etchmem-As-Agent: <name>` to a read to get exactly what that agent would
get. `/health` stays open for probes. With no key of any kind set, etchmem is
open: keep it on localhost, or behind a gateway that is the only thing allowed
to reach it.

## Scopes: topics, not permissions

Every signal has a `scope`: the knowledge area it belongs to, e.g. the skill that
produced or needs it (`customer-service-triage`, `spare-parts`). Reads can be narrowed
to one scope or several, so an agent running a skill gets focused knowledge:

```bash
POST /v1/recall  {"query": "Acme renewal", "scope": ["spare-parts", "warranty"]}
GET  /v1/etches?scope=spare-parts&scope=warranty       # or ?scope=spare-parts,warranty
GET  /v1/entity/Acme/etches?scope=spare-parts
```

Omit `scope` for every scope. Scopes say nothing about who may read what: that is
the job of writers (below).

Subjects are resolved **within** a scope: "Acme" in two scopes is two entities, and
`know` merges them when it reads several scopes. Databases created before 0.4 may hold
an entity that collected facts from more than one scope; those keep working.

## Writers: who may read what

Every signal has one writer, its `source`: the agent that deposited it, an import job,
or a source system. A belief records every writer behind it. Reads take `writers` and
return only beliefs **all** of whose writers are in the list:

```bash
POST /v1/recall  {"query": "Acme", "writers": ["mossy", "zendesk"]}
GET  /v1/entity/Acme/etches?writers=mossy&writers=zendesk
GET  /v1/etch/company_acme::tier/dossier?writers=mossy        # 404 if not readable
```

- A belief **all** of whose writers are on the list is returned in full.
- A belief that other writers also contributed to is returned only if a listed writer
  itself states its current value, and then **reduced** to that: the value, the listed
  writers as `source`, and a quote from their own signals, without the wording, evidence,
  other values or names the other writers added. Two agents shown the same ticket each
  see it; a fact only another writer's notes support stays hidden.
- `dossier` and `history` need every writer on the list.

Without `writers` there is no filter. etchmem does not control access: it applies the list it
is given. A gateway such as Myco decides that list from the caller's permissions
(`memory:<writer>:read`), and stamps the calling agent as the writer of what it deposits.

## Provenance on every signal

A signal's identity is its writer plus its text: the same words from the same writer
again are a duplicate, while the same words from two writers (two agents shown the same
ticket) are two signals, one in each writer's memory. Ids from before 0.4 had no writer
in them, so a database upgraded from 0.3 may store a re-deposited text once more; an
erasure recorded under an old id still refuses it.

`remember` also takes:

- `source_record_id` — the record it came from, e.g. `zendesk:ticket:123`, so a
  deletion in the source system can be followed here.
- `actor` — who deposited it, e.g. `{"agent": "support-bot", "user": "anna@acme.com"}`.

## Erasure (GDPR Art. 17)

```bash
POST /v1/forget  {"entity": "Maria Muster", "reason": "DSR-2026-114"}
POST /v1/forget  {"source_record_ids": ["zendesk:ticket:123"]}
POST /v1/forget  {"signal_ids": ["c554…"]}
```

1. **Signals** — the ones named, the ones from those source records, and for a
   subject every signal that cites it as evidence *or names it in its text*
   (including signals not extracted yet) are deleted. The name is matched in the text
   even when memory never made it a subject (a person who is only a value in someone
   else's belief, "primary contact = Maria Muster"): `signals_matched_by_name` counts
   those, and when nothing at all matched the report says so in `note`. A signal is erased whole:
   other facts it carried lose that evidence too.
2. **Claims** lose the erased signals as evidence; a claim left with none, and
   every claim about the subject or pointing at it, is deleted.
3. **Beliefs** — the subject's own, and any left without claims, are deleted with
   all their versions. A belief that lost only part of its evidence keeps its
   timeline, but every stored version is blanked to `[erased]` (when it changed
   stays, what it said goes), its head is blanked at once, and it is
   re-consolidated from what remains (`refold: "done"`, or `"pending"` until the
   next worker tick if no model is reachable).
4. **Tombstone** — the report is kept (`GET /v1/erasures`) with counts and the
   erased signals' ids (content hashes), never the text or the subject's name. A
   signal with the same content is refused afterwards (`status: "erased"`), and
   the tombstones let you re-apply erasures after restoring a backup.

Values compared by meaning follow: a value no claim states any more leaves the
value index (`values_deleted`), and a wording that was folded into another value
is deleted with the signals it came from (`merge_records_deleted`).

A name stands for every entity it resolves to, in every scope. Erasure is
REST-only on purpose; no MCP tool can delete memory.

## API

All paths live under `/v1` (the same paths without the prefix still answer, for
existing clients).

| Endpoint | Purpose |
|----------|---------|
| `POST /remember` | Deposit a raw signal (`source`, `scope`, `extract_mode`, `occurred_at`, `context`, `context_parent`, `source_record_id`, `actor`; `capture: record` for passive capture). |
| `POST /recall` | Semantic recall over beliefs; `scope` takes a list; `as_of` for time-travel; `include_etches: false` for raw signals only. |
| `POST /sleep` | Run one worker tick now (batch → extract → fold). |
| `POST /export` | Dump all etches to JSON files. |
| `POST /associate` | What the memory holds for a phrase: matching beliefs, their subjects' facts, and connected nodes. |
| `GET /entity/{ref}/etches` | **Every** belief about one subject — exhaustive, not ranked. |
| `GET /etches` | **Every** belief matching filters — `scope`, `property`, `entity_type` (repeat or comma-separate), `status`, `min_confidence`; paged with `limit`/`offset`, `total` counts all matches. `occurred_from` / `occurred_to` keep what happened between two dates, `items=true` returns lists as their items, `sort=occurred` orders by that date. Writes nothing to disk. |
| `GET /values` | Single values of `match: meaning` properties: every one matching `scope` / `property` / `entity`, or with `q` the closest in meaning. Evidence and contradictions per value. |
| `POST /admin/consolidate` | Fold restated values and mark contradicting ones. Dry run by default. |
| `GET /etch/{id}/history` | Version timeline of one belief, or of one item of a list. |
| `GET /etch/{id}/items` | The items of a list, each a belief of its own: content, state, confidence, version, waiting drafts. |
| `GET /etch/{id}/dossier` | Full provenance: etch + versions + claims + source signals. |
| `GET /signal/{id}` | What one signal became: status, context, focus, subjects, associations, claims. |
| `GET /context/{id}` | One conversation: its focus and its signals in order. |
| `POST /forget` | Erase a subject, source records or signals; returns the erasure report. |
| `GET /erasures` | Erasure tombstones: id, time, reason, counts. No personal data. |
| `GET /stats` | Queue depths + counts (signals/claims/entities/etches/contested). |
| `GET /brief` | The complete instructions the caller may use, grouped by subject, versioned, also as prompt text. `run_id` records it as used by that run. |
| `GET /history`, `GET /history?scope=`, `&since=` | The current version of every scope; one scope's history. |
| `GET /history/diff?scope=&from=&to=` | What differs between two versions of a scope. |
| `POST /history/restore` | Publish again what a scope said at an earlier version, as its next version. |
| `POST /etch/{id}/restore` | The same for one belief or one item of a list. |
| `POST /usage` | A run reports the beliefs it worked from and how it ended. |
| `GET /usage` | Runs with what each used; by belief, run, agent or outcome. |
| `GET /whoami` | What the calling key is: admin, person or agent, and what it reads and writes. |
| `GET /catalogue` | How much is known per collection, scope, kind and property. |
| `GET /changes?since=` | Belief changes after a point in time. |
| `GET /inbox` | What waits for a person: drafts, disputed beliefs, contradictions, stale beliefs. `?type=discarded`: what was discarded or retired. |
| `POST /review/{claim_id}` | Publish (`approve`) or discard (`reject`) one draft; move a discard back to the drafts (`reopen`). |
| `POST /retire` | Take a value out of force. |
| `POST /train` | Write knowledge as a maintainer (`direct` or `text`). |
| `POST /confirm` | Say a belief still holds; it leaves the "not confirmed lately" queue. |
| `GET /search?q=` | What is known about a topic, grouped by subject: by words and by meaning, with filters (`collection`, `kind`, `scope`, `property`, `entity_type`, `status`, `origin`) and facet counts. |
| `GET /etch/{id}/trace` | The whole story of one belief as one record: statements (also held and rejected), signals, decisions, versions, a SHA-256 digest. |
| `GET /etch/{id}/report?format=` | That record as a file: `html` (printable provenance record), `json`, `prov` (W3C PROV-JSON). |
| `GET /activity` | Who trained, approved, rejected, retired or downloaded a report; which configuration loaded. |
| `GET /config`, `POST /config/reload` | The configuration in force (read-only); re-read it now. |
| `GET /health` | Liveness + active config (database engine, configuration version, whether a key is required). Never needs a key. |
| `GET /ui` | **Console** — search, drafts, changes, usage, agents, configuration, activity. |
| `GET /explorer` | **Beliefs Explorer** — report UI with time-travel. |

`recall`, `etches`, `values`, `know`, `associate` and `brief` take `collection`
(and where it applies `kind`) to narrow a read. Agent keys reach `remember`,
`recall`, `associate`, `entity/.../etches`, `etches`, `values`, `search`,
`brief`, `catalogue`, `changes`, `whoami` and `POST /usage`; everything else needs an
admin key or a UI token.

REST, any language, any agent framework. Interactive docs at
`http://localhost:8000/docs`.

## Console (built-in UI)

`http://localhost:8000/ui` — no build step, served by the same process. Sign
in with the admin key or a UI token (`ETCHMEM_UI_TOKEN__<NAME>`); there are no
accounts.

- **Search** — what is known about a topic. One search box (words and
  meaning) and a kind switch; results as one card per subject. A typed word
  that names a scope, collection, subject type, property or agent is offered
  as a filter (`Tab` takes it), set filters show as removable chips, and
  *Filter* lists them all, including *see what one agent sees*. Click a belief
  to open its panel. `/` focuses the search from
  anywhere.
- **Drafts** — knowledge that is not published yet. Each draft says whether
  it is new or a change to what is published, and why it waits (needs a
  decision, disputed change, stated again after a discard, waits for
  evidence). The draft and what is published stand side by side, a change is
  shown word by word, with the source text. Publish, discard with a reason, or
  edit and publish; `J`/`K` move, `P` publishes, `D` discards, `E` edits. The
  queue is grouped by subject and filters by type, reason, source and text; a
  whole subject, or everything the filters show, is decided in one action. The
  same page lists disputed beliefs and contradictions (keep one) and beliefs
  not confirmed lately (still valid, or retire). **Discarded** keeps what was
  discarded or retired, with when and why: publish it after all, edit and
  publish, or move it back to the drafts (`B`).
- **Changes** — per scope, every change to what is published, with how it
  came about and what it added, changed and retired. Set a date and time (or
  *Today*, *Yesterday*, *7 days*) to get everything that changed since then as
  one list, and undo all of it in one step. A single change is compared with
  the state before it or with the current one, belief by belief; *Restore*
  publishes that state again. The number of a change is the scope version
  agents quote (`outreach@10`).
- **Usage** — runs with their outcome, the version of the knowledge they read,
  and the beliefs they used; a belief that changed since is marked.
- **Add knowledge** (on Search) — a person writes any property of any subject
  in any scope: one item as written, or free text for etchmem to file. *Edit*
  on a belief replaces one value. In force at once, under the writer's name.
- **The belief panel** — opened from anywhere a belief is named; one place for
  a belief's whole story: overview (values with *Edit* and *Retire*, evidence,
  the record's digest), timeline, every statement (also drafts and discarded
  ones), versions (each can be restored), the runs that used it, and source
  texts. A list shows its items, each with its state and waiting drafts; an
  item opens as a belief of its own. *Download report* gives a printable
  provenance record (save it as PDF), the same record as JSON, or W3C
  PROV-JSON.
- The navigation lists collections of the configuration as shortcuts (the
  six used most recently or largest; *All collections* is a searchable list), and
  the kind switch shows only the kinds the memory holds: no section of the
  console is tied to one kind of knowledge.
- **Agents** — who reads and writes what, whether a key is set, how to connect,
  and each agent's brief as text.
  Read-only: permissions are changed in the configuration.
- **Configuration** — the version in force, where it comes from, why a change
  was refused, the vocabulary, and how each scope validates. Read-only.
- **Activity** — who did what.

The provenance record has fixed sections (subject, what is in force, the rule
it was accepted under, sources, statements, decisions and human oversight,
versions, source texts, chronology, integrity). No law prescribes one form for
this; the record is laid out to support record-keeping and traceability duties
such as EU AI Act Art. 12 and GDPR Art. 5(2) and the documentation practices of
the NIST AI RMF. It is a technical record, not a certificate of compliance.

The **Beliefs Explorer** report page (search with an as-of date, belief
dossier, print to PDF) is at `/explorer`. Disable both with
`ETCHMEM_UI_ENABLED=false`.

## MCP interface

Over streamable HTTP at `http://localhost:8000/v1/mcp` (also `/mcp`;
stateless, JSON responses). MCP reads everything REST reads; it changes
nothing that is published.

**For a task** (every key):

| Tool | For |
|------|-----|
| `brief` | The complete instructions that apply to the agent. Load at task start. |
| `recall` | Search knowledge by wording; `as_of` for time-travel. |
| `know` | Every belief about one subject. |
| `associate` | Beliefs for a phrase, their subjects, and what those connect to. |
| `remember` | Deposit something worth keeping. |
| `record` | Deposit what happened (passive capture), for later consolidation. |
| `report_usage` | Say which beliefs a task worked from and how it ended. |

**More reads** (every key, narrowed to what the key may see):

| Tool | For |
|------|-----|
| `etches` | Every belief matching filters, across subjects; paged. With `items`, `occurred_from`, `occurred_to` and `sort="occurred"`: a timeline. |
| `values` | Values of properties compared by meaning, or the closest to a text. |
| `search` | What is known about a topic, grouped by subject. |
| `catalogue` | How much is known per collection, scope, kind and property. |
| `changes` | Belief changes after a point in time. |
| `whoami` | What the calling key is and what it reads and writes. |

**Admin reads** (the admin key or a UI token; an agent key is refused and does
not see them listed):

| Tool | For |
|------|-----|
| `items`, `belief_history`, `dossier`, `trace` | One belief: its list items, versions, sources, whole record. |
| `signal`, `context` | What a deposited signal became; one conversation. |
| `drafts` | What waits for a person; `type="discarded"` for what was discarded. |
| `usage` | Runs with the beliefs they used and how they ended. |
| `scope_history`, `scope_diff` | The change log of a scope; what differs between two versions. |
| `activity`, `config`, `erasures`, `stats` | Operations, read-only. |

```json
{
  "mcpServers": {
    "etchmem": {
      "type": "http",
      "url": "http://localhost:8000/v1/mcp",
      "headers": { "Authorization": "Bearer <the agent's key>" }
    }
  }
}
```

What the tools return is decided by the key: the agent's collections, published
knowledge only; its deposits go to its own scope. Whatever changes knowledge or
runs an operation (publish, discard, retire, train, restore, sleep, export,
erasure) is REST-only on purpose: an agent cannot approve its own knowledge.

### A skill for agents

[`skills/etchmem/SKILL.md`](skills/etchmem/SKILL.md) tells an agent in which
order to use the tools during a task: `brief` at the start, `know` / `recall` /
`associate` / `values` before acting, `remember` what it learned,
`report_usage` at the end, and what not to deposit. Install it where your agent
reads skills, or paste its text into the system prompt.

## Export: your knowledge as training data

`POST /export` dumps every consolidated etch to a
timestamped directory of JSON files — one file per belief, carrying the
current value, status, confidence, narrative, version and full provenance
(claim ids + source signal ids). Because etches are already deduplicated,
entity-resolved, conflict-settled and confidence-scored, the export is a
clean, typed dataset rather than a document dump: use it to build fine-tuning
corpora or evaluation sets from what your agents actually learned, feed
distilled domain knowledge into your own models, or snapshot the knowledge
base for backup and offline analysis. Combined with claims anonymization
(below), the exported JSON is free of personal data — ready to leave the
production boundary.

## Claims anonymization (privacy mode)

`ETCHMEM_CLAIMS_ANONYMIZATION=true` (default `false`) anonymizes personal
data at the point where signals are folded into claims/etches — the
retrieval surface:

- **Person/company subject names** become consistent numbered pseudonyms
  (`[PERSON_1]`, `[COMPANY_2]`), assigned once per canonical entity and
  persisted — so corroboration, conflict detection and versioning keep
  working across sources.
- **Addresses, bank cards, IBANs, emails, phone numbers** inside values and
  narratives become generic tokens (`[ADDRESS]`, `[BANK_CARD]`, `[IBAN]`,
  `[EMAIL]`, `[PHONE]`) — enforced by both LLM instructions and a
  deterministic regex safety net (`app/anonymize.py`).
- **Recall returns etches only**: raw signals keep their original text for
  provenance/audit but are never surfaced through retrieval while
  anonymization is on.

### Examples

```bash
# Deposit raw signals (source + scope on every signal)
curl -X POST localhost:8000/remember -H 'content-type: application/json' -d '{
  "data": "Acme Corp signed the enterprise contract today",
  "source": "agent-33", "scope": "sales", "extract_mode": "immediate"
}'

# Run a consolidation tick now (or let the worker do it on its cadence)
curl -X POST localhost:8000/sleep

# Recall the current belief — with confidence, narrative, provenance
curl -X POST localhost:8000/recall -H 'content-type: application/json' \
  -d '{"query": "what is Acme'\''s contract status?", "top_k": 5}'

# Time-travel: what did we believe as of a given moment?
curl -X POST localhost:8000/recall -H 'content-type: application/json' \
  -d '{"query": "Acme contract status", "as_of": "2026-06-24T01:30:00Z"}'
```

## Run with Docker

```bash
cp .env.example .env          # add your OPENAI_API_KEY (and an ETCHMEM_API_KEY)
cp -r config.example config   # your vocabulary, collections and agents
docker compose up --build
```

The `config` folder is mounted read-only at `/config`; edit it and etchmem
picks the change up. Open `http://localhost:8000/ui` for the console.

The compose file runs PostgreSQL with pgvector next to etchmem; its data
persists in the `etchmem-postgres` volume, exports in `etchmem-data`. To run
on DuckDB instead, set `ETCHMEM_DATABASE_URL=` (empty) and drop the `postgres`
service.

## Run locally

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
export ETCHMEM_DATA_DIR=./data       # DuckDB, or set ETCHMEM_DATABASE_URL for Postgres
uvicorn app.main:app --reload
```

## Configuration

Via environment / `.env` (see `.env.example`). Highlights:

- `ETCHMEM_DATABASE_URL` — PostgreSQL + pgvector; empty = DuckDB files in
  `ETCHMEM_DATA_DIR`. `ETCHMEM_DATABASE_SCHEMA` — this instance's schema.
- `ETCHMEM_API_KEY` — the admin key (comma-separated for rotation).
  `ETCHMEM_AGENT__<NAME>__KEY` — one per agent. `ETCHMEM_UI_TOKEN__<NAME>` —
  one per person using the console. None set = open.
- `ETCHMEM_CONFIG_DIR` — configuration folder (default `./config`).
  `ETCHMEM_CONFIG_REPO`, `_REF`, `_REPO_PATH`, `_TOKEN`, `_SYNC_SECONDS` — take
  it from a Git repository instead.
- `ETCHMEM_RECORD_MIN_SIGNALS` — signals needed before a fact that was only
  recorded is used (default 2).

- `ETCHMEM_CLAIM_MODEL` / `ETCHMEM_ETCH_MODEL` — cascade model strings.
- `ETCHMEM_RELAX_CHAT_METADATA` (false) — for an OpenAI-compatible gateway whose
  chat replies add a `metadata` object the SDK rejects (values must be strings).
  One switch wraps every `openai:` model; a real string map is kept. Point
  `OPENAI_BASE_URL` at the gateway. Other providers are unchanged.
- `MISTRAL_API_KEY` — for `mistral:` model strings (for example
  `ETCHMEM_CLAIM_MODEL=mistral:mistral-5-nano`) and for `EMBEDDING_PROVIDER=mistral`.
- `EMBEDDING_PROVIDER` — `openai` (default, 1536 dimensions), `mistral`
  (`MISTRAL_EMBEDDING_MODEL`, default `mistral-embed`, 1024 dimensions), `local`
  (fastembed/ONNX; needs `requirements-local.txt`), or `fake` (tests). The vector
  size is stored in the database, so etchmem refuses to start on data built with
  another embedding model: use a new database, schema or data dir. The default
  thresholds (`ETCHMEM_SIGNAL_DEDUP_DISTANCE`, `ETCHMEM_ENTITY_SIM_THRESHOLD`,
  `ETCHMEM_VALUE_SIM`) were chosen on OpenAI embeddings; check them on your data
  after switching the model.
- `LOCAL_EMBEDDING_MODEL` — default
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Weights cache
  under `$ETCHMEM_DATA_DIR/fastembed`.
- `ETCHMEM_SIGNAL_DEDUP_DISTANCE`, `ETCHMEM_ENTITY_SIM_THRESHOLD` — dedup and
  entity-merge thresholds.
- `ETCHMEM_MULTI_VALUE_PROPERTIES` — properties that union instead of conflict
  (or declare `multi: true` on the property in ext/).
- `ETCHMEM_VALUE_MODEL` — model for the same/new judgement of `match: meaning`
  values (default: the claim model). `ETCHMEM_VALUE_CANDIDATES` (8),
  `ETCHMEM_VALUE_SIM` (0.5) — how many nearest values it sees, and the floor.
- `ETCHMEM_VALUE_REASONING_EFFORT` — reasoning effort of that judge for `openai:` models (`minimal`, `low`, ...; empty = the model's default). A reasoning model at its default can stall on a judgement until the request timeout.
- `ETCHMEM_CONSOLIDATE_INTERVAL_SECONDS` (0 = on demand),
  `ETCHMEM_CONSOLIDATE_MAX_CLUSTERS` (200 model calls per run),
  `ETCHMEM_CONSOLIDATE_NEIGHBORS`, `ETCHMEM_CONSOLIDATE_CLUSTER_MAX`,
  `ETCHMEM_CONSOLIDATE_PAGE_SIZE`, `ETCHMEM_CONSOLIDATE_CONCURRENCY` — the
  value consolidation job. `ETCHMEM_CONSOLIDATE_RECHECK_NEW` (false): when true,
  a value the strict arrival judgement called new is left for the job, whose
  cluster judgement folds restatements a pair check kept apart (one more model
  call per such value, once).
- `ETCHMEM_EXT_DIR` — folder of claim-extension YAML files (see above).
- `ETCHMEM_SOURCE_TRUST_JSON` / `ETCHMEM_TRUST_GAP` — trust-based conflict
  resolution: rank your sources, let policy settle disagreements.
- `ETCHMEM_RETRACTION_WEIGHT` (0.1), `ETCHMEM_AGREEMENT_HALF_LIFE_DAYS` (14),
  `ETCHMEM_TRUST_SAME_ODDS_RATIO` (3) — how beliefs change over time (see above).
- `ETCHMEM_RESOLVE_MODEL` / `ETCHMEM_VERIFY_MODEL` — models for subject
  resolution and claim verification (empty = `ETCHMEM_CLAIM_MODEL`). Give the
  resolve step your top model: small models invent subjects like "the link"
  instead of resolving them (measured).
- `ETCHMEM_SUBJECT_CANDIDATES` (10) — similar subjects offered per signal, on
  top of the conversation focus and what is linked to it.
  `ETCHMEM_EXTRACT_KNOWN_LABELS` (10) — labels per subject and property shown
  to the verify step. `ETCHMEM_VERIFY_CLAIMS` (true).
- `ETCHMEM_CONTEXT_WINDOW_SECONDS` (7200) — how long a channel's focus carries
  over into a new thread.
- `ETCHMEM_EXTRACT_LLM_BATCH_SIZE` (6) / `ETCHMEM_EXTRACT_CONCURRENCY` (4) —
  signals per model call and parallel calls. Use 1 with small models: several
  signals in one prompt get their subjects and facts mixed. Together they are
  also the size of a step: what is read before it is written and folded (the
  signals of a conversation are read one by one, a batch of them per step).
- `ETCHMEM_CLAIMS_ANONYMIZATION` — anonymize personal data in claims/etches
  (see above). Default `false`.
- `ETCHMEM_DETAIL_DEFAULT` (true) — every claim may keep the author's full
  wording; `false` keeps it only for properties declared `detail: true`.
- `ETCHMEM_DETAIL_MAX_CHARS` (400) — longest wording kept per claim; the
  extractor condenses to it and a longer one is cut when stored. 0 = no limit.
- `ETCHMEM_QUOTE_CHARS` (300) — length of a quote's excerpt; 0 turns quotes off.
- `ETCHMEM_WORKER_ENABLED`, `ETCHMEM_WORKER_INTERVAL_SECONDS`,
  `ETCHMEM_EXTRACT_MIN_BATCH`, `ETCHMEM_EXTRACT_MAX_WAIT_SECONDS` — worker cadence.

## Architecture

```
app/
  config.py     env-driven settings (+ cascade models, worker cadence)
  schemas.py    request/response models
  embeddings.py pluggable EmbeddingProvider (openai | mistral | local | fake)
  text.py       entity-name / value normalization, slugs
  hashing.py    content + claim hashing (corroboration & idempotency)
  db.py         one SQL surface over PostgreSQL + pgvector or DuckDB
  stores.py     LeftStore (signals, claims) + RightStore (entities, etches, versions, erasures)
  dedup.py      Stage 1 — embedding dedup
  ext.py        claim extensions: YAML domain vocabulary → prompt + enum enforcement
  agents.py     Stage 2 claim_agent + Stage 3 conflict resolver (Pydantic AI)
  entities.py   entity resolution (find-or-create, alias, fuzzy)
  gate.py       deterministic routing gate + resolution policy + confidence
  anonymize.py  claims anonymization: pseudonym labels, prompt blocks, regex scrub
  consolidate.py values compared by meaning: fold restatements, link contradictions
  quotes.py     the quote on each belief: newest signal behind its value
  configstream.py the configuration folder or repository: load, validate, reload
  access.py     keys: admin, UI token, agent; what each may read and write
  governance.py validation, drafts, review, retire, training
  versions.py   scope versions, compare, restore; the usage record
  report.py     the provenance record of one belief (HTML, JSON, PROV)
  worker.py     Pipeline (batch/extract/fold) + in-process WorkerLoop
  service.py    wires everything; remember/recall/sleep/export/stats/history/forget
  mcp_server.py MCP tools (FastMCP, streamable HTTP; mounted at /v1/mcp and /mcp)
  main.py       FastAPI app + /v1 routes + key guard + MCP mount + worker lifespan
  cli.py        validate a configuration folder; print a new key
  static/       the console and the Beliefs Explorer
config.example/ a configuration to start from
skills/etchmem/ the skill for agents
tests/
  test_integration.py    offline end-to-end (fake embedder + stub agents)
  test_community.py      configuration, agent keys, collections, MCP per key
  test_validation.py     validation flow, drafts, discards, list items
  test_versions.py       scope versions, restore, usage record
  test_mcp.py            tool registration, /mcp mount, tool ↔ service parity
  test_gateway_api.py    API key, /v1, signal metadata, scopes, forget
  ...                    one file per area: trust, erasure, quotes, writers, ...
```

## Tests

```bash
pip install -r requirements.txt pytest
pytest -q       # fully offline on DuckDB; no API key needed

# the same suite on PostgreSQL + pgvector (one schema per test, dropped after)
docker run -d --rm -p 55432:5432 -e POSTGRES_USER=etchmem -e POSTGRES_PASSWORD=etchmem \
    pgvector/pgvector:pg17
ETCHMEM_TEST_DATABASE_URL=postgresql://etchmem:etchmem@localhost:55432/etchmem pytest -q
```

Covered: entity-boundary (no contamination), corroboration raising confidence,
recency supersession + versioning, genuine conflict → contested (LLM invoked),
time-travel recall, claims anonymization, the MCP interface, and retraction,
agreement half-life, comparable trust and extraction context
(`tests/test_reconsolidation.py`), the validation flow and list items
(`tests/test_validation.py`), scope versions, restore and the usage record
(`tests/test_versions.py`).

## Production deployments

etchmem is open source — clone it, ship it, never talk to us. If you want it
integrated into your agent stack faster (signal capture design, consolidation
policy tuning, scoped knowledge across teams, recall wiring), we do
fixed-scope implementations: [etchmem.io](https://etchmem.io).

## Confidence: who said it, and how many independent witnesses

A settled etch's confidence is built from evidence, deterministically and without
an LLM (`app/gate.py`):

```python
# per source: its declared trust; repeats from the SAME source count decay^(k-1)
effective  = (1 - decay**n) / (1 - decay)            # n signals from this source
belief_s   = 1 - (1 - trust_s) ** effective
strength   = 1 - prod(1 - belief_s)                  # independent sources, noisy-OR
confidence = clamp(agreement * strength * penalty, 0.05, 0.99)
```

`agreement` and `penalty` are unchanged (recency 0.85, source-trust win 0.9,
contested fallback 0.5). `decay` is `ETCHMEM_EVIDENCE_REPEAT_DECAY` (default 0.5).

| evidence | confidence |
|---|---|
| 1 signal, source trust 0.9 | 0.90 |
| 1 signal, source nobody declared (default 0.5) | 0.50 |
| 2 independent sources at 0.5 | 0.75 |
| 3 signals from one 0.5 source | 0.70 |

One deposit that yields several labels is one witness, not several (evidence is
counted by signal id). A source whose signals were purged by the TTL still counts
once, so confidence does not collapse when old signals expire.

### Declaring source trust

Trust is the domain owner's call, declared next to the vocabulary it governs, and
never supplied by the depositing caller or the model:

```yaml
# ext/care.yaml
sources:
  kb.article:         {trust: 0.9, description: published knowledge-base article}
  ticket.agent_closed: 0.8                   # short form
  chat.bot:           {trust: 0.4}
```

The keys are the `source` strings sent with `remember`. A source nobody declared gets
`ETCHMEM_DEFAULT_SOURCE_TRUST` (0.5, the same value a single source scored before).
`ETCHMEM_SOURCE_TRUST_JSON` still works as an override on top of the YAML. `/stats`
lists `sources_without_trust`: deposit sources seen but not declared, so a new channel
does not quietly sit at the default. Renaming a source in the depositor resets its trust.

### Evidence in the API

`recall`, `know`, `etches`, `export`, the dossier and the belief's history return an `evidence`
block (and the per-value `values` list) next to `confidence`, with the trust that was declared when the belief was folded:

```json
{"confidence": 0.9,
 "evidence": {"signals": 1, "max_trust": 0.9,
              "sources": [{"source": "slack.reject", "trust": 0.9, "signals": 1}]}}
```

A consumer can use the number, or apply its own rule on the evidence ("only inject
lessons backed by a source above 0.8").

### TODO

- Existing etches keep their old confidence and have no `evidence` until their
  (entity, property) pair is next folded; add a recompute endpoint if that matters.
- The extractor's self-reported claim `confidence` is stored but not used: an LLM
  rating its own certainty is poorly calibrated. Revisit with a calibration set.
- etchmem does not authenticate sources: a caller that can reach `remember` can
  use any `source` string, including a trusted one.
