# Core Concepts

Engrava models an agent's memory as a **thought-graph**: typed *thoughts*
connected by typed *edges*, made searchable by *embeddings*, and refined over
time by *dreaming* into higher-order *reflections*. This page explains those
pieces as a mental model (what each is, why it exists, and when you'd create
it) before the how-to guides. Read it once and the rest of the docs will make
more sense.

> For a one-line definition of any term used here (essence, cycle, signal, gate,
> provenance, ...), see the [Glossary](glossary.md).

```
                 +------------------------------------------+
   REFLECTION    |  cluster summary of related thoughts     |  (higher-order, system-made)
                 +---------------+--------------------------+
                                 | CONSOLIDATED_FROM  (created by dreaming)
                                 | (the edge points from the reflection to its member)
                 +---------------v--------------------------+
   OBSERVATION   |  "User prefers email over phone"         |  essence (short summary)
   (a thought)   |  content: "Stated during onboarding..."  |  content (full text)
                 |  priority P2, lifecycle ACTIVE           |
                 +---------------+--------------------------+
                                 | ASSOCIATED  (an edge: typed, weighted)
                 +---------------v--------------------------+
   BELIEF        |  "This user is low-touch"                |
                 +------------------------------------------+
```

## Thought

A **thought** (`ThoughtRecord`) is the unit of memory: one idea, fact,
observation, or message. Thoughts are *frozen* (immutable) value objects; you
don't mutate one in place, you `create_thought()` it and later
`update_thought()` to get a new version.

### `essence` vs `content` (two text fields, on purpose)

Every thought carries **two** texts, and the split is deliberate:

- **`essence`**: a short summary or preview of the thought (1-200 characters,
  enforced), stored beside `content`. Keep it short and self-contained.
- **`content`**: the **full** source text, retained for full-text search and
  provenance.

> What goes into a prompt is your choice: `content` for the full text, or
> `essence` where you wrote a real summary. `remember()` stores the first 200
> characters of the text as `essence`, so it is a preview unless you write a
> summary. Think *headline* (`essence`) vs *article* (`content`).

### `valid_from` / `valid_until` (optional valid time)

A thought also carries two optional, nullable timestamps (`valid_from` and
`valid_until`) that record **when the fact is true in the world**, a separate
axis from when Engrava stored it (`created_at`) and from the [cycle](#cycle-the-agent-clock).
Both default to `None`, which the point-in-time predicates (`valid_now`,
`valid_at`) treat as an open interval = "valid for all time": the interval
predicate `valid_between` is the exception and requires real bounds on both
ends, so you can ignore them entirely until you need point-in-time history.
The same two fields exist on an [edge](#edge). See
[The Bi-temporal Model](bitemporal.md) for the full
semantics and the query predicates.

### Thought types

`ThoughtType` is a closed set: choose the one that fits what you're storing:

| Type | What it is | Who creates it |
|---|---|---|
| `OBSERVATION` | Something learned from the world (a user message, a fact) | you (ingest) |
| `BELIEF` | A held conclusion or stance derived from observations | you / your agent |
| `TASK` | Something to be done | you / your agent |
| `OUTPUT_DRAFT` | The agent's own outgoing content (a reply it produced) | your agent |
| `NOTE` | A free-form internal note | you / your agent |
| `REFLECTION` | A cluster summary produced by **dreaming** | the system (don't hand-create) |

There is no `INSIGHT`/`IDEA`/`GOAL`: the set is exactly the six above. Type is
not cosmetic: dreaming only clusters `OBSERVATION`s by default, and
`REFLECTION` is reserved for dreaming's output, so mis-typing changes downstream
behaviour.

### Priority

`Priority` is `P1` (highest) ... `P4` (lowest). It is one of the signals that
hybrid search fuses into a ranking: when priority weighting is enabled and
positive, a higher-priority thought already in the candidate set scores
higher. Set it to reflect how important a memory is to keep at hand.

### Lifecycle

A thought moves through a small state machine:

```text
CREATED -> ACTIVE -> DONE -> ARCHIVED
              \--------------> ARCHIVED
ARCHIVED --restore_thought()--> ACTIVE
```

`LifecycleStatus` changes through `ThoughtRecord.evolve()` and `update_thought()` are
checked: `evolve(lifecycle_status=LifecycleStatus.DONE)` (and the equivalent
`update_thought` call) raises `InvalidTransitionError` on an illegal jump. A status
given as the member's name, such as `"DONE"`, is checked like the member, and
restating the current status is not allowed.
Most thoughts you create will start `ACTIVE`; `ACTIVE -> ARCHIVED` is a valid
direct transition and does not require an intermediate `DONE`. The canonical
reverse transition is `restore_thought()`, which restores `ARCHIVED -> ACTIVE`
and clears hygiene archive stamps. TTL cleanup and Memory Hygiene also have
dedicated archival paths for their eligibility rules. `ARCHIVED` is a **soft-retired**
retention state and a marker for garbage collection: the row and its content stay
in the database, but an archived thought is **excluded from default ranked
retrieval** (`search_hybrid` / `recall` / `search_fts` / `search_similar`): the
retrieval side of [Forgetting](memory-hygiene.md), an **opt-in, off-by-default**
loop. The exclusion applies to any archived row whether or not that loop is
enabled. It is still returned by `list_thoughts` / `count_thoughts` (those are not
ranked retrieval), and the exclusion is reversible (`restore_thought` /
`include_archived=True`). See
[Data Lifecycle](data-lifecycle.md) for the full retention and garbage-collection
behavior.

## Edge

An **edge** (`EdgeRecord`) is a typed, weighted, directional link between two
thoughts: this is what makes Engrava a *graph*, not just a table. The
`EdgeType` set includes `ASSOCIATED`, `DEPENDS_ON`, `DERIVED_FROM`,
`MESSAGE_OF`, `BRIDGE`, `CONSOLIDATED_FROM`, `CONTESTED_BY`, and `SUPERSEDES`.
`weight` (0.0-1.0) expresses how strong the relation is.

Create edges when a relationship between two memories is itself meaningful:
e.g. one thought supports, contradicts, or depends on another. Dreaming also
creates edges automatically (`ASSOCIATED` between consolidated thoughts, and
`CONSOLIDATED_FROM` from a reflection back to its sources).

Edges carry the same generic `metadata` field as thoughts: a
`dict[str, MetadataValue]` (default `{}`) for caller-defined structured
attributes, filterable through `list_edges(filters=...)`. The keys carry no
reserved meaning; see the [`metadata` field](api-reference.md#metadata-field-edges)
note in the API reference.

Engrava validates edge shape and referential integrity but does not infer the
relationship or reason over it. The database permits at most one edge for each
`(from_thought_id, to_thought_id, edge_type)` triple, independent of `edge_id`;
attempting to insert the same directed, typed relationship twice raises
`DuplicateEdgeError`. Deleting either
endpoint thought cascades to the edge row. That cascade is part of the thought
deletion and, when journaling is enabled, does not emit a separate `DELETE_EDGE`
journal entry. For a recommended direction convention for claims, evidence, and
`CONTESTED_BY`, see
[Evidence and conflicts](evidence-and-conflicts.md).

**Below core schema 12 there is no such cascade.** The `ON DELETE CASCADE` on
`edge`, `embedding` and `action` arrives with the core-12 migration.
`delete_thought` does not rely on it: it issues its own deletes for the thought's
rows in those three tables, in the same savepoint as the parent delete, which runs
first. See
[Deletion on a database that has not been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated)
for what `engrava migrate` cleans up on a database that already holds dangling
`embedding` rows.

## Embedding

An **embedding** is the vector representation of a thought that powers semantic
(meaning-based) search. Embeddings are optional: with no embedding provider
configured and no explicit `query_vector`, the vector signal is skipped and
search runs on its other signals, keyword (FTS5/BM25) matching among them by
default. Configure a provider (and `auto_embed`) to
get semantic retrieval. See [Configuration](configuration.md) and the search
docs for the provider options.

## Reflection

A **reflection** is a `ThoughtType.REFLECTION` thought. A reflection that
**dreaming** creates is centroid-embedded and carries lineage: Engrava
clusters semantically related thoughts and writes a higher-order summary
node, linked back to its members by `CONSOLIDATED_FROM` edges. Reflections
are how a pile of individual observations becomes fewer, more retrievable,
higher-level memories over an agent's lifetime. See
[Dreaming](dreaming.md).

## Cycle (the agent clock)

A **cycle** is a *logical clock*: a monotonically increasing integer tick that
**you own and advance**. It is not wall-clock time and not a database row;
Engrava never increments or stores it for you. Typically one cycle = one agent
turn / interaction / scheduled pass.

Three fields use it:

- **`created_cycle`** / **`updated_cycle`**: optional on `ThoughtRecord`, both
  default to `0` (so callers that don't track cognitive cycles can omit them);
  when set, the model enforces `updated_cycle >= created_cycle`. They stamp
  *when, in your agent's logical time*, a thought appeared and last changed.
- **`current_cycle`**: the value you pass into `search_hybrid(...)` and
  `run_consolidation(...)` to tell Engrava "it is now tick N."

Why a cycle exists *alongside* timestamps: it gives recency and dreaming
deterministic, wall-clock-independent math. Search's recency signal and all of
dreaming's age/scheduling gates (`min_age_cycles`, `schedule_every_n_cycles`,
`recency_half_life`) are expressed in cycles, not seconds.

> **The trap to avoid.** Because Engrava does not advance the cycle for you,
> there are two distinct failure modes, and neither raises an error:
>
> Recency's weight, like every hybrid-search default, comes from
> `SearchConfig`, whichever way the store was built (see
> [Hybrid Search: Signal model](search.md#signal-model)).
>
> - **Providing no recency reference** makes the recency signal **inactive**:
>   it is dropped from the ranking and its weight is redistributed to the other
>   signals. This means no explicit `current_cycle`, no explicit `recency_now`,
>   and no configured `cycle_provider`; omitting only `current_cycle` does not
>   disable recency when either of the other references is available.
> - **Passing a constant** (e.g. always `current_cycle=0`, and never advancing
>   `created_cycle`/`updated_cycle`) keeps recency active but **useless**: a
>   thought's age is `current_cycle - updated_cycle`, so with everything frozen
>   at the same value every memory looks equally fresh and recency cannot
>   distinguish old from new. The same staleness also means dreaming's age gate
>   (`min_age_cycles`) never opens: `created_cycle`/`current_cycle` never grow,
>   so no thought ever ages enough to be promoted.
>
> **Do this instead:** for a cycle-aware application, keep a counter, increment
> it once per turn, pass it as `current_cycle`, and use it for
> `created_cycle`/`updated_cycle` when building thoughts. On restart, recover it
> from [`max_cycle()`](#recovering-the-counter-max_cycle) so it stays monotonic.
> If your application has no meaningful cognitive cadence, use the separately
> typed transaction-time reference `recency_now` described below.

### The other recency axis: transaction time (`recency_now`)

The cognitive cycle is *one* of two recency axes. If your consumer has **no
natural cadence** (it never advances a cycle, so every write lands at cycle `0`),
cycle recency is degenerate (every row looks equally fresh). For that case,
rank by **transaction time** instead: pass `recency_now` (a caller-supplied
ISO-8601 instant) to `search_hybrid` / `recall`, and engrava ages each row by
its `updated_at` (falling back to `created_at`) in wall-clock seconds. This
expresses "recently *stored*": the signal cycle recency cannot give a
single-cycle store.

- **You pick exactly one axis per query.** `current_cycle` selects cycle
  recency; `recency_now` selects transaction-time recency. An explicit
  `recency_now` **takes precedence over a passive `cycle_provider`**: when you
  pass `recency_now` and no explicit `current_cycle`, the provider is *not*
  consulted, so a provider-configured store can still opt into transaction
  recency. Supplying **both explicit** references
  (`current_cycle` *and* `recency_now`) raises `RecencyModeConflictError`: the
  two clocks are never silently combined.
- **The caller owns "now".** The recency term and expiry use the caller's
  `recency_now`, not the host clock; the graph signal and candidate expansion
  skip an edge whose `valid_until` is at or before the host clock's instant (they do not
  check `valid_from`). A naive `recency_now` is interpreted as UTC (the host
  timezone is never consulted); a malformed `recency_now` (or a non-positive
  `recency_now_half_life` given with it) raises `InvalidRecencyArgumentError`; a row with a
  missing or malformed `updated_at`/`created_at` is treated as maximally old.
- **Expiry is judged at the same instant.** A `search_hybrid` / `recall` that
  is given `recency_now` also compares every `expires_at` of that call with it:
  a thought counts as expired when its `expires_at` is at or before that
  instant, whatever the recency weight. A replay or an audit at a past
  `recency_now` therefore returns a thought that has expired since and hides one
  that had already expired by then. Without `recency_now` the filters compare
  `expires_at` with one host-clock instant read when the call begins. Edge
  validity (`valid_until`) is the valid-time axis and keeps the host clock.
- **The half-life is in seconds** here (`recency_now_half_life`, default 604800 =
  7 days), never cycles: the units never mix. See
  [Hybrid Search: Two recency axes](search.md#two-recency-axes) for a worked
  example.

This is a separately-typed second axis, not a replacement: a consumer with a
real cadence keeps using `current_cycle`; one without simply supplies
`recency_now` at query time. The three time axes (transaction time, valid
time, cognitive cycle) stay distinct: recency ranking can read the
transaction-time axis *as well as* the cognitive-cycle axis.

### Injecting the cycle once (the cycle provider)

Threading `current_cycle` through every `search_hybrid` / `recall` /
`consolidate` / `run_hygiene` call is repetitive when your application already
owns a cadence. As an **opt-in** convenience you can configure a **cycle
provider** once (on the constructor or `from_config`), and those read /
eligibility paths pull the cycle from it whenever you don't pass one explicitly:

```python
from engrava import SqliteEngravaCore, StaticCycleProvider

# Opt-in: wire a cycle source once (constructor shown; open_store and
# from_config take the same keyword). The provider is a live runtime object, never part of config.
store = SqliteEngravaCore(conn, cycle_provider=StaticCycleProvider(0))
```

Resolution is deliberately simple, and an explicit argument always wins:

1. If you pass `current_cycle` (**including `0`**), that value is used: the
   check is "was an argument given", never truthiness, so an explicit `0` never
   silently falls through to the provider.
2. Otherwise, if a provider is configured, its value is pulled **and validated**:
   it must be a real, non-negative `int` (a `bool` is rejected). An invalid
   value raises `CycleProviderError`, and so does a provider whose
   `current_cycle()` raises an `Exception` (the original is the `__cause__`);
   a `CycleProviderError` or `CorruptRecordError` it raises propagates as itself.
3. Otherwise the cycle stays `None`. `search_hybrid` then applies no cycle
   (recency off, no age-gating). `consolidate()` and `run_hygiene()` are the
   exception: their age-gating needs a cycle, so once a real pass is about to run
   they raise `ValueError` rather than invent a default. (A disabled hygiene policy
   is a no-op that needs no cycle.) Pass `current_cycle=...` or configure a
   provider for those two.

> **Read-time only.** The provider feeds ranking and eligibility; it **never**
> stamps `created_cycle` / `updated_cycle` on writes. Write-side cycles stay your
> explicit choice on each `ThoughtRecord`.

Three reference providers ship: `StaticCycleProvider(value)` (a fixed value);
`CallableCycleProvider(fn)` (a thin adapter over your own zero-argument callable;
**its purity is your contract, not the adapter's**: whether it avoids
wall-clock reads and returns a genuine cognitive cycle depends entirely on your
`fn`); and `MaxCycleProvider` (below). Whatever a provider returns to be used as
a cognitive cycle **must not** be wall-clock-derived, nor conflate the three axes
Engrava keeps distinct (operation count, cognitive cycle, wall-time recency):
Engrava validates the *value*, but that containment is **your** obligation.

> **The seam standardises injection; it does not manufacture a cadence.** It
> gives you one plug point instead of threading `current_cycle` everywhere. A
> consumer that already advances a cycle can plug it in once; a consumer with
> **no** natural cycle has nothing to supply: the seam enables the wiring,
> it does not invent a clock.

#### Recovering the counter: `max_cycle()`

`max_cycle()` is a read-only accessor returning the store's cognitive-cycle
**high-water mark**: the maximum across *all* cycle-bearing records
(`MAX(thought.updated_cycle)` unioned with `MAX(edge.created_cycle)`), or `0` on
an empty store. Use it to resume your counter after a restart:

```python
# Resume your counter after a restart from the store's high-water mark.
resume_from = await store.max_cycle()  # 0 on an empty store
```

It is unioned across thoughts *and* edges deliberately: an edge created at a
higher cycle than any thought would otherwise be missed, letting a resumed
counter go backwards. The `MaxCycleProvider` reference provider wraps this into a
provider: `await MaxCycleProvider.create(store)` snapshots the current mark, its
`current_cycle()` returns that **cached** (possibly stale) snapshot, and
`await provider.refresh()` re-reads the store when your cadence advances.

> **Chicken-and-egg (disclosed).** On a store where *every* write is stamped
> cycle `0` (a consumer that never advances the cycle), `max_cycle()` returns
> `0`. It helps a consumer that *does* advance cycles resume its counter; it
> cannot recover a cadence that was never expressed in the data.

## Provenance (where a memory came from)

Two distinct fields record origin, and they are easy to confuse:

- **`source`**: a free-form **string** identifier of the origin (e.g.
  `"human"`, `"ingest"`, your component name). Required, your choice.
- **`source_type`**: the **`KnowledgeSource` enum**: how the knowledge was
  obtained.

| `KnowledgeSource` | Set it when the memory came from... |
|---|---|
| `EXPERIENCE` | The agent's own experience / observed reality (the default) |
| `SEEDED_LLM` | Content seeded by an LLM up front |
| `DISTILLED_LLM` | Content distilled/derived by an LLM |
| `DREAMING` | Produced by consolidation: **the system sets this itself** on dream-created edges/reflections |

Provenance is not decoration: dreaming can filter on it (e.g. preferring
experience-based confirmations), so setting `source_type` honestly lets you tune
what consolidation trusts.

## Visibility (inner vs outer speech)

`ThoughtVisibility` marks whether a thought may surface in the agent's **outer
speech** (what it says) or stays **internal** (what it only thinks):

- **`private`**: never disclosed externally; internal memory only.
- **`selective`**: shared with trusted entities on request (the **default**).
- **`public`**: may appear in the agent's outer speech / output.

Engrava *stores* the level; **honouring it is your application's
responsibility** (Engrava won't stop you from reading a `private` thought: it
records the intent so your agent can respect it). Use it to keep a privacy
boundary between what the agent knows and what it's allowed to say.

## Memory scopes

A scope keeps one group of memories apart from another inside one store file: one role's notes from another's, or
a team's from a shared pool. The scope of a thought is the string at `metadata["scope"]`. There is no column, no
index and no migration.

- **The grammar.** A scope matches `^[a-z0-9][a-z0-9_.:-]{0,63}$`: lowercase letters, digits and the characters
  `_ . : -`, starting with a letter or a digit, at most 64 characters. It is flat and opaque: there is no hierarchy
  and no wildcard.
- **The default scope.** A thought with no `scope` key, or with `scope` set to `null`, is in the default scope. A
  store that never sets a scope is one default scope.
- **Checked on write.** A write that stores a `scope` outside the grammar raises `ValueError`, naming the value, and
  writes nothing. That covers a number, a boolean, an object, a list, the empty string and a string outside the
  grammar. The check runs on `create_thought()`, `remember()`, `get_or_create()`, `upsert_by_hash()` and
  `bulk_store()`, and on `update_thought()` when the call passes `metadata`. It does not run on edges, which have
  no scope. Rows that are already stored are not rewritten: a row holding an off-grammar scope stays as it is until an
  `update_thought()` that passes `metadata` gives it a valid scope or drops the key.
- **What stays inside a scope.** Deduplication by content hash (`create_thought(deduplicate=True)`,
  `get_or_create()`, `bulk_store(deduplicate=True)` and `upsert_by_hash()`) matches only a thought of the same scope,
  so identical content in two scopes is two thoughts, and `upsert_by_hash()` never re-tags another scope's row.
  A thought that a derived-records producer derives takes its source's scope (see
  [the derived-records seam](extension-hooks.md#1a-derived-records-extension-seam)).
- **Search and dreaming.** A search that passes a filter on `$.scope` counts only included rows in every
  bound it applies: an edge to a thought in another scope takes no neighbour slot, and a REFLECTION source in
  another scope does not count toward the expansion ceiling (see
  [Scoped retrieval](search.md#scoped-retrieval)). The keyword arm's BM25 statistics stay store-wide, so another
  scope's text can still reorder an in-scope keyword result. Dreaming consolidates, links, clusters and reflects
  one scope at a time: each scope has its own candidate window and promotion budgets, its dream edges and
  clusters stay inside it, each REFLECTION carries its scope, and the orphan sweep counts a REFLECTION's
  members only in that scope (see [One scope at a time](dreaming.md#one-scope-at-a-time)).
- **Reading a scope.** Pass a `MetadataFilter` on `$.scope` (see [Scoped retrieval](search.md#scoped-retrieval)):
  `FieldPredicate("$.scope", FieldOp.EQ, "team-a")` for one scope, or
  `FieldPredicate("$.scope", FieldOp.IN, ("team-a", None))` for a scope plus the default one.
- **A convention, not enforcement.** Engrava checks the grammar and keeps deduplication and derivation apart, but it
  does not stop a caller from reading another scope, and a search without a filter ranks across every scope. When
  isolation has to hold, give each tenant its own store file
  ([`EngravaManager`](concurrency.md#per-service-isolation)).
- **Restore.** `engrava restore` does not check the scope of a snapshot's rows: it puts each back with the scope the
  snapshot holds, an off-grammar one included, because a backup has to restore what it holds.

## Reliability: `confidence` vs `confirmation_count`

A thought carries **two different** notions of how much to trust it, and they
feed dreaming as separate signals:

- **`confidence`**: a `0.0-1.0` belief-strength **you assign**, at creation
  or a later update (nullable; treated as `0.5` when unset). "How sure am I of
  this?"
- **`confirmation_count`**: a counter that grows on a deduplication hash hit
  via `deduplicate=True` on `create_thought` (identical content bumps the
  count), or via `confirm_thought()`. Engrava counts the hits; it does not
  establish that they are independent re-encounters. "How many times has a
  matching write recurred?"

Dreaming's `ConfidenceSignal` reads the first and `ConfirmationSignal` reads the
second, so they tune consolidation in different ways. (Relatedly,
`DreamingGates.allow_zero_confirmation` exists so single-write batch ingest
(where `confirmation_count` never grows) can still be consolidated.)

## Access tracking and usage telemetry

Access tracking supplies the `frequency` signal used by Dreaming and Memory
Hygiene. A store built with `from_config(...)` enables it only when dreaming is
enabled and `extensions.dreaming.access_tracking_enabled` is `true` (the setting
defaults to `true` inside an enabled dreaming configuration). A directly
constructed `SqliteEngravaCore` leaves it off unless
`access_tracking_enabled=True` is passed.

When enabled, these caller-facing paths implicitly record accesses:

- a successful `get_thought()` records the returned thought once;
- `get_thoughts()` records each thought it returns once per returned occurrence (an id given twice counts twice, a
  missing id counts nothing);
- `search_hybrid()` records each final result, including its query-less fallback;
- `recall()` delegates to `search_hybrid()` and has the same behavior; and
- `search_reflections_only()` records each returned reflection.

The lower-level `search_fts()` and `search_similar()` methods do not record an
implicit access when called directly. Neither do list/count and auxiliary reads
such as `list_thoughts()`, `count_thoughts()`, `get_edges()`, `list_edges()`,
`get_embedding()`, `get_actions()`, `metrics()`, or `max_cycle()`. Calls compose:
for example, a `search_hybrid()` result followed by `get_thought()` records two
access events for that thought. `record_access()` is the explicit immediate
write when the caller wants to mark an access outside the implicit paths.

Implicit events are best-effort telemetry, not durable read receipts. Repeated
events for one thought are coalesced in a bounded in-process buffer (up to
10,000 distinct ids; oldest-inserted ids are evicted first at the cap, with a
rate-limited warning). The buffer is flushed in one batched update:

- explicitly by `flush_access_buffer()`;
- in the background, once it is three quarters full (see
  [Dreaming](dreaming.md#access-tracking-the-frequency-substrate));
- at the start of `consolidate()`, before Dreaming scores frequency;
- before a real (not dry-run) `run_hygiene()` reads its candidates; and
- on `close()`, best-effort, so a flush failure does not prevent closing.

`flush_access_buffer()` returns the number of distinct buffered ids drained,
not the total access-count delta or a guarantee that every id still matched a
live row.

A real `run_hygiene()` flushes first, so that pass includes the newest pending
reads; a dry run writes nothing and drains nothing, and scores the stored rows
with the buffered reads laid over them. A crash before a flush, buffer eviction, or deletion before the
batched update can undercount. Both buffered updates and `record_access()` are
deliberately absent from the hash-chain journal.

Every read delegated through `ReadOnlyEngrava` runs with implicit tracking
suppressed, and its explicit `record_access()` method is blocked like every
other write. During `store.consolidate()`, internal Dreaming reads are suppressed
as well, so maintenance does not inflate its own frequency signal.

## Putting it together

```python
import uuid
from engrava import (
    ThoughtRecord,
    ThoughtType,
    Priority,
    LifecycleStatus,
    KnowledgeSource,
    ThoughtVisibility,
)

observation = ThoughtRecord(
    thought_id=str(uuid.uuid4()),
    thought_type=ThoughtType.OBSERVATION,  # learned from the world
    essence="User prefers email over phone",  # short summary
    content="The user said during onboarding that email is the best way to reach them.",
    priority=Priority.P2,
    lifecycle_status=LifecycleStatus.ACTIVE,
    created_cycle=12,  # your agent's logical clock, this turn
    updated_cycle=12,
    source="onboarding-flow",  # free-form origin id
    source_type=KnowledgeSource.EXPERIENCE,  # how it was obtained
    confidence=0.9,  # how sure you are
    visibility=ThoughtVisibility.SELECTIVE,  # inner/outer-speech boundary
)
```

## Next

- [Quick Start](quickstart.md): create, link, and search in five minutes.
- [Dreaming](dreaming.md): how consolidation turns observations into reflections.
- [Forgetting (Memory Hygiene)](memory-hygiene.md): the opt-in, reversible loop
  that lets cold memories fade.
- [Hybrid Search](search.md): how the signals (including recency/cycle and priority) fuse into a ranking.
- [The Bi-temporal Model](bitemporal.md): the optional second time axis (valid time) and how it differs from the cycle.
- [API Reference](api-reference.md): the exact fields, enums, and methods.
