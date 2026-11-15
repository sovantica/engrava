# FAQ

Short answers to the questions that come up most. For "something is broken" see
[Troubleshooting](troubleshooting.md); for "is this the right tool" see
[Positioning](positioning.md).

## Does Engrava call an LLM? Do I need an API key?

No, not on its own, and no API key is needed to run it. It stores and
retrieves what your agent gives it; deciding *what* to remember (extraction,
summarisation) is your agent's job, above the storage layer. The one feature
that synthesises new thoughts, [dreaming](dreaming.md), scores candidates
via its default signals (no LLM calls) and builds `REFLECTION` content with
a deterministic structural function (clustering, centroids, keyword counts),
with no LLM involved in either. A custom scoring signal you register runs
whatever code it contains, including a call to an LLM, if you write one that
does. See [Non-goals](positioning.md#non-goals).

An API key is only relevant if **you** choose a remote embedding provider (e.g.
an OpenAI-compatible endpoint), and that's for embeddings, not for any
Engrava-side reasoning. See the [Embeddings guide](guides/embeddings.md).

## Does it need network access or any running service?

No. Engrava is an in-process library built on SQLite. An embedding provider you
configure can use the network: a remote provider, or a local model that is
downloaded on first use.

## Does Engrava encrypt the database file?

Not by itself. The core writes an ordinary SQLite database, so protect it with
filesystem permissions and, when at-rest encryption is required, an encrypted
disk or volume managed by your operating environment. A remote embedding
provider also receives the text it embeds; choose a local provider when that
egress is unacceptable. See [Security](security.md).

## Are embeddings required?

No. Without an embedding provider and without an explicit `query_vector`,
semantic vector matching is skipped and search runs on its other signals,
keyword (FTS5/BM25) matching among them by default. A caller-supplied `query_vector` still activates it with no provider
configured, but only with a positive `vector_weight`; at `0.0` the vector arm
is skipped outright and the vector you passed is never read. With neither
arm left, the call falls back to a query-less window instead (see
[search.md](search.md#graceful-degradation)), which does not match the
query. Add a provider (local or remote) when you
want the store to generate vectors for you. See the
[Embeddings guide](guides/embeddings.md). Note that storing on write only embeds
when you set both `embedding_provider=...` **and** `auto_embed=True`.

## How large a corpus can it handle?

The default vector backend is a brute-force cosine scan done with NumPy: cost
grows with the eligible embedding population. Install the `sqlite-vec` backend
(`pip install 'engrava[vec]'`, then `extensions.vector.backend: sqlite-vec`)
for its compact compiled `vec0` storage. The pinned sqlite-vec 0.1.x backend
still performs an **exhaustive linear KNN scan**, not an approximate or
sub-linear vector index, so measure your own p95 latency for your data and
hardware rather than assuming a fixed corpus-size threshold. FTS5's own cost
depends on query shape, term frequency, and match count. See
[Performance](performance.md#the-brute-force-ceiling-and-how-to-pass-it) and
[Known Limitations](known-limitations.md#sqlite-vec-pre-v1-status).

## Can multiple processes or tasks use the same store at once?

**Tasks: yes, with limits.** Share one store across the tasks of one event
loop: WAL lets readers and a single writer coexist, and a task-reentrant write
lock makes each guarded write's own read and write one critical section, so a
genuinely concurrent task's whole operation does not land in the middle of
another's, except that `get_or_create` and `upsert_by_hash` release the lock
between their two probes on a miss when not nested inside a
`suspend_auto_commit()` window. Two tasks editing the *same field* of the
same row leave only the later one's value; that is not a race, just two edits
to one field. The limits: one store used from several event loops is not
supported (use one store per loop), and a read-modify-write *your own code*
spans across two separate calls (`get_thought()` now, `update_thought()` later)
is not covered by default: serialise that yourself when tasks genuinely compete
for a row, or, for a thought, an edge or an action, opt in to a revision token
(read with `get_thought_versioned()`, `get_edge_versioned()` or
`get_action_versioned()`, write with `expected_revision=`) and the later write
is refused with `StaleDataError` if the row changed in between. See
[Concurrency](concurrency.md#many-async-tasks-one-store) and
[the caller-held token](concurrency.md#the-caller-held-token).

**Processes: no.** Only one store may *write* a given database file; any number
may read it. This is not a contention trade-off you can tune away: the locks
that order engrava's own operations stop at the store instance. A guarded update
whose read-to-write window another writer's guarded write lands in raises
`StaleDataError` instead of silently overwriting that write (the write that
landed first succeeds; the stale one raises). Deduplication does not duplicate
across stores apart from a raw-transaction fallback. Other cross-store races
remain, so one writer per file is the contract. For multi-tenant or
multi-worker setups, give each writer its own database file via `EngravaManager`
(each has its own lock).

See [Concurrency](concurrency.md) for the full contract,
[Known Limitations: Concurrent Write Safety](known-limitations.md#concurrent-write-safety)
for the short version, and the
[migration guide's scoping section](guides/migrating-from-other-memory.md#filtering-scoping--multi-tenancy)
for the isolation options.

## How do I scope search to one user or session?

Ranked retrieval is **unscoped by default**, but `search_hybrid(...)` and
`recall(...)` accept typed `filters=` and `visibility=` arguments that constrain
eligible rows before each ranking arm's limit. Put your user/session identifier
in thought metadata and query it with `filters=`; use `visibility=` for the
public-or-mine presentation pattern. These are query capabilities, not access
control: the caller can omit or forge them, so use one database per tenant via
`EngravaManager` when you need a security boundary. The direct low-level
`search_fts(...)` and `search_similar(...)` methods do not expose public metadata
filters. See [Scoped retrieval](search.md#scoped-retrieval) and the
[multi-tenancy tradeoffs](guides/migrating-from-other-memory.md#filtering-scoping--multi-tenancy).

## How does Engrava handle conflicting facts?

Engrava does not infer entities, detect semantic contradictions, choose a true
claim, or overwrite one side automatically. Conflicting thoughts can coexist.
The caller must establish that a conflict exists. Your application can attach
provenance and valid-time bounds, then record a directional `CONTESTED_BY` edge
under a documented convention and retrieve both sides for review or
clarification. Recording an explicit or rule-detected conflict needs no LLM;
open-ended contradiction detection may use an optional LLM above the store. See
[Evidence and conflicts](evidence-and-conflicts.md).

## When should I enable dreaming?

Enable [dreaming](dreaming.md) when memory **accumulates over time** and you want
the store to surface and link what matters: it promotes important thoughts to P1,
builds associative edges, and clusters related thoughts into
[`REFLECTION`](concepts.md) summaries. It is not useful on a tiny or write-once
store. Run it periodically (every N cycles, a cron
job, or manually): never on the hot CRUD path. For single-write batch ingest,
keep `allow_zero_confirmation=True` or nothing will ever pass the confirmation
gate. See the agent loop's
[consolidation cadence](guides/agent-memory.md) pattern.

## What is a "cycle" and do I have to manage it?

A cycle is a **consumer-owned monotonic logical clock**: your agent's tick.
Engrava never advances or persists it for you; pass `current_cycle` explicitly or
configure a runtime `cycle_provider` for read/eligibility paths. It drives
cognitive-cycle recency and the dreaming age gate. On restart, recover its
high-water mark with `await store.max_cycle()`, which considers thought updates
and edge creation cycles rather than only thought creation.

The recency weight, like every hybrid-search default, comes from
`SearchConfig`, whichever way the store was built; see
[Hybrid Search: Signal model](search.md#signal-model).
Recency is inactive only when a query has no explicit `current_cycle`, no
explicit transaction-time `recency_now`, and no configured cycle provider. An
explicit `recency_now` suppresses a passive provider; supplying both explicit
references raises `RecencyModeConflictError`. Passing a **constant** cognitive
cycle (for example always `0`, while never advancing
`created_cycle`/`updated_cycle`) keeps that axis active but useless: every
thought's age collapses to the same value, and the dreaming age gate never opens.
Advance the cycle each turn when your application has a meaningful cadence; use
`recency_now` when it does not. See
[Core Concepts: Cycle](concepts.md) and the related
[Troubleshooting entry](troubleshooting.md#dreaming-promotes-nothing-consolidation-is-inert).

## How do I back up the database safely?

Because Engrava uses WAL mode, a naive copy of just the `.db` file can miss
in-flight data in the `-wal` file. Use a WAL-safe approach: checkpoint then
copy, `VACUUM INTO`, or SQLite's backup API. Note that a logical snapshot does
**not** include the audit journal. See
[Backup & Recovery](backup-and-recovery.md) for the current backup guidance:
both backup kinds, the WAL-safe procedure, and restore.

## Is the audit trail tamper-proof?

It is **tamper-evident**, not tamper-proof. The journal is a keyless in-file
SHA-256 hash chain: it detects changed retained journal rows and broken links
when the affected hashes are not recomputed. It cannot detect self-consistent
tail removal without an external high-water mark/tail anchor, and it does not
reconcile live thought or edge rows against journal history. It covers entry
**ordering and content**. An entry written by 0.8.0 or later is bound in every
column, `created_at` and `entry_id` included, so rewriting a timestamp, an id or a
field boundary fails verification. An entry written before 0.8.0 keeps the older
hash, which leaves `created_at` and `entry_id` out, so a journal of such entries with
every timestamp rewritten still verifies; `legacy_entries` in the verification
result counts them. A rewrite across a `get_entries(since=...)` lower bound
changes that window either way, downward hiding an entry from it and upward
planting one inside it, because the query reads the stored timestamps without
checking a hash: verify first, and do not rely on a time-bounded query alone for
a journal that holds older entries. A write-capable
actor who rewrites the file and recomputes the chain is also out of scope. Treat
it as integrity evidence with OS file permissions and periodic off-box
checkpointing, not as a cryptographic guarantee against a privileged attacker.
It is **off by default** (`journal.enabled: false`). See
[Audit Trail](audit-trail.md).

## Is Engrava production-ready?

Engrava is published on PyPI and maintained to a strict quality bar (typed,
linted, high test coverage). For production, the things to plan are the same as
for any embedded SQLite system: pick the right vector backend for your corpus
size, respect the single-writer model, set up WAL-safe backups, and (if you need
it) enable and monitor the audit trail. The [Known Limitations](known-limitations.md)
page is the honest list of constraints to design around.
