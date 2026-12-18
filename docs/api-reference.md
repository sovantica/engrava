# API Reference

Complete reference for engrava's public API.

## Core Store

### Open a store from a path

`open_store()` and `open_read_only()` open a store from a database path in one
`async with`. Each is an async context manager only: there is no awaited form,
because the read-only view has no `close()` and an awaited form would hand out
a store nobody can close. A long-lived caller, such as a server, enters the
opener on an `contextlib.AsyncExitStack`.

```python
from engrava import open_read_only, open_store

async with open_store("memory.db") as store:
    await store.remember("The harbour opens at six.")

async with open_read_only("memory.db") as view:
    result = await view.recall("when does the harbour open?")
```

**The `database` argument** (both functions) is always a filesystem path, a
`str` or `os.PathLike`, never a URI: a string that begins with `file:` is a file
name like any other. A relative path resolves against the current working
directory when the file is opened. `open_store(":memory:")` opens a private
in-memory database; `open_read_only(":memory:")` raises `ValueError`, because an
empty private database cannot be read-only and useful.

#### `open_store(database, *, config=None, embedding_provider=None, cycle_provider=None, write_lock_acquire_timeout_seconds=..., close_timeout_seconds=...)`

Opens a read-write store and yields it. It creates the file if it does not
exist (the parent directory must exist) and brings an existing database to the
current schema, running the extension migrations the configuration names, the
same open `SqliteEngravaCore.from_config()` does.

- `config`: an `EngravaConfig` whose settings are wired. It needs no
  `database_path`, and one it carries is ignored; `database` is the file opened.
  `None` means every setting at its default, which is the store a configuration
  file holding only `database.path` gives: the default `SearchConfig`, WAL, no
  embedding provider. For a configuration file, pass
  `config=load_config("engrava.yaml")`.
- `embedding_provider`: a pre-built provider used instead of one resolved from
  `config.embeddings`. A provider passed in stays the caller's: the store never
  closes it, so close it yourself (`await provider.aclose()` on the remote
  providers). A provider resolved from `config.embeddings` belongs to the store,
  which closes it when the block ends and when the open fails.
- `cycle_provider`, `write_lock_acquire_timeout_seconds` and
  `close_timeout_seconds`: forwarded to the store; the timeouts default to the
  constructor's own values.
- On exit the store closes with its own rules: a failure of the body wins over
  an ordinary failure to close, and a cancellation is never swallowed.
- Raises `sqlite3.OperationalError` when the file cannot be opened (for example,
  its directory does not exist), `SchemaVersionError` when the database cannot
  be brought to the current schema, `ConfigError` for an unresolvable class path
  in `config` or a `sqlite-vec` dimension that differs from the provider's, and
  `JournalIntegrityError` when `journal.verify_on_open` is on
  and the hash chain fails.

#### `open_read_only(database, *, config=None, embedding_provider=None, cycle_provider=None, close_timeout_seconds=...)`

Opens an existing database read-only and yields a `ReadOnlyEngrava` over it
(see [`ReadOnlyEngrava`](#readonlyengrava)). The connection is a SQLite
`mode=ro` connection, so SQLite itself refuses a write, and a write method on the
view raises `ReadOnlyViolationError` before it reaches SQLite. Reads stage no
access-count write.

The open never writes the database's content. It does not switch the journal
mode, run `ensure_schema()` or an extension migration, create the database file,
verify the embedding model, set up or sync a vector index, or run TTL clean-up. A
configured journal with `verify_on_open` is checked (that only reads), and every
other setting is wired as configured. SQLite's own sidecar files (`-shm`, `-wal`)
may appear beside a WAL database in a writable directory; that is SQLite's
locking, not a content write.

- The stamped schema version is read first. A database written by a newer engrava
  raises `SchemaVersionError` with reason `"newer_than_head"`. A database whose
  schema is behind this build raises it with reason `"behind_head_read_only"`,
  naming both versions: open it once read-write (`open_store`, or
  `engrava migrate`), then open it read-only. The library's reads assume the
  current schema.
- A file that does not exist raises `ReadOnlyOpenError`; a read-only open never
  creates one.
- A WAL database in a directory this process cannot write, with no writer holding
  it open, raises `ReadOnlyOpenError`: SQLite needs to create the `-shm` file a
  WAL reader uses. The message names the cause and the three ways out: make the
  directory writable, open the database while the writing application holds it
  open, or switch the database to the rollback journal. The open never falls back
  to SQLite's `immutable=1`, which takes no locks and so reads inconsistently once
  a writer appears. Any other failure to open propagates as it does from
  `open_store`.
- With a `sqlite-vec` backend configured, the store binds the database's sqlite-vec
  index when it can tell whether that index is current (the database carries the
  index counters), the index table exists at the configured width and the extension
  loads. Each search checks the counters in the same statement that reads the index,
  and answers from the `embedding` table with NumPy when the index is behind, so
  results are correct whatever state the index is in. Otherwise the backend is
  NumPy, and the open logs one INFO line giving the reason; the line names no path.
  NumPy costs memory and latency on a
  large store (see
  [Deployment: Serving a database read-only](deployment.md#serving-a-database-read-only)).
- `embedding_provider`: as for `open_store`; a provider passed in stays the
  caller's, and one resolved from `config.embeddings` is closed with the store.
- On exit the store closes with the same rules as `open_store`.

### `SqliteEngravaCore`

The main persistence engine. All operations are async.

`SqliteEngravaCore` wraps an **already-open** `aiosqlite.Connection`. For a
config-driven, one-call setup that opens and owns the connection, use the
`from_config` factory instead.

A connection handed to the store must not be used by another task while a store
call is in flight, because the store commits and rolls back on that connection.
Give each concurrent task its own store, or share one store.

```python
import aiosqlite
from engrava import SqliteEngravaCore

# Abbreviated for brevity: see "Graceful shutdown" in deployment.md for the
# full shape, which also handles a failure. Close the store, then the
# connection, and only once store.close() has returned normally.
conn = await aiosqlite.connect(":memory:")
conn.row_factory = aiosqlite.Row
store = SqliteEngravaCore(conn)
await store.ensure_schema()
await store.close()
await conn.close()

# Or, config-driven (opens and owns the connection):
async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    ...  # schema already applied by from_config
```

#### Constructor

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `db` | `aiosqlite.Connection` | none | An already-open aiosqlite connection (set `row_factory = aiosqlite.Row`). Do not use it from another task while a store call is in flight: the store commits and rolls back on it |
| `hooks` | `EngravaHooksProtocol \| None` | `None` | Extension hooks (defaults to `DefaultEngravaHooks`) |
| `embedding_provider` | `EmbeddingProviderProtocol \| None` | `None` | Provider used when `auto_embed=True`. It stays the caller's: `close()` never closes it |
| `auto_embed` | `bool` | `False` | Auto-embed thoughts on create, and on update when `essence` or `content` changes. Governs writes only: with a provider configured and `auto_embed` off, a non-blank search query is still sent to the provider whenever the vector weight is above `0` and no query vector is supplied |
| `require_embedding` | `bool` | `False` | When `True`, a failure of the provider's embed call raises `EmbeddingGenerationError` instead of only logging a `WARNING` and re-raising the provider error (see [Embeddings](guides/embeddings.md#when-auto-embed-fails-the-honest-boundary) for what that covers). Two independent questions decide the outcome for the thought row. If the call does not own the outermost transaction (nested inside the caller's own `suspend_auto_commit()` window), nothing is durable yet, on any path: the outermost window's exit decides, so a caller that catches the failure and exits that window cleanly still commits every row inserted so far, single item or batch alike, while an uncaught failure rolls it back (see `bulk_store` below). If the call does own the outermost transaction, the path decides: `create_thought`/`update_thought` have already committed by the time embedding runs, so the failure cannot undo them; a standalone `bulk_store` instead wraps its whole batch's inserts and trailing embed call in one transaction, so a failure there rolls the whole batch back regardless, and none of it is persisted (batch auto-embed is one provider call made after every row is inserted, not a per-row step, so nothing is aborted partway). What is left behind is path-specific and only meaningful for whatever actually committed: `create_thought` leaves no embedding row at all; `update_thought` leaves any embedding the row already had in place: if the update committed, that embedding is now stale against the new content, and the row is still findable by vector search against that outdated vector; if the row had no embedding before, it still has none, and remains unfindable by vector search; if the update instead rolled back (only possible when this call is nested inside a caller's own window and the caller lets the failure escape it), the durable state reverts to whatever existed when that outermost window opened, not merely to what this call itself started from: an earlier write to the same thought inside the same window is undone right along with it; if the thought was created inside that same window, it no longer exists at all afterward; if it already existed before the window opened, it reverts to that pre-window state, and the retained embedding matches it only if it already did: an earlier update on the same thought, before this window ever opened, whose own re-embed failed can already have left that pre-window state stale, and this rollback neither detects nor repairs that. No effect unless `auto_embed=True`. |
| `search_config` | `SearchConfig \| None` | `None` | Default hybrid-search weights, recency half-lives, graph expansion, reflection handling, and bounded candidate-pool settings |
| `journal_enabled` | `bool` | `False` | Record mutations in the hash-chain journal |
| `ttl_strategy` | `str` | `"archive"` | Expiry action: `"archive"` or `"delete"` |
| `ttl_check_every_n` | `int` | `0` | Automatic expiry-cleanup cadence, counted in thought create/update calls, not every store operation; `0` disables automatic cleanup |
| `ttl_default_seconds` | `int \| None` | `None` | Default relative TTL for new thoughts |
| `metrics_config` | `MetricsConfig \| None` | `None` | Metrics enablement and latency-window settings |
| `manifests` | `Sequence[ExtensionManifest]` | `()` | Extension manifests whose schema migrations are applied by `ensure_schema()` |
| `access_tracking_enabled` | `bool` | `False` | Buffer retrieval access events for the dreaming frequency signal |
| `hygiene_policy` | `HygienePolicyConfig \| None` | `None` | Memory Hygiene policy; `None` means `run_hygiene()` is unavailable |
| `derive_gates` | `DeriveGates \| None` | `None` | Automatic derived-record production gates; defaults to disabled gates |
| `cycle_provider` | `CycleProvider \| None` | `None` | Runtime-only cognitive-cycle source used when a supported call omits `current_cycle` and no explicit `recency_now` selects transaction-time recency; explicit cycle values, including `0`, win |
| `write_lock_acquire_timeout_seconds` | `float` | `600.0` | Bound on how long a *different* task waits to acquire the in-process guarded-write lock before `WriteLockTimeoutError` is raised instead of hanging; the same task re-enters its own lock for free regardless of this value. Raise it for a store whose embedding provider or batch sizes can legitimately hold the lock (e.g. `bulk_store`'s batch embedding call) longer than the default covers |

> The `SqliteEngravaCore(db_path=...)` form does **not** exist: pass a
> connection, or use `await SqliteEngravaCore.from_config(path)`.

#### Factory

| Method | Returns | Description |
|--------|---------|-------------|
| `await SqliteEngravaCore.from_config(config_path, *, cycle_provider=None, write_lock_acquire_timeout_seconds=600.0)` | `SqliteEngravaCore` | Build from a YAML config; opens + owns the connection and applies the schema. `cycle_provider` is a runtime object and is never read from YAML. `write_lock_acquire_timeout_seconds` is forwarded verbatim to the constructor (below) and is likewise never read from YAML: a runtime tuning knob, not corpus-affecting configuration. Use the result as an async context manager. |

#### Schema

| Method | Description |
|--------|-------------|
| `await ensure_schema()` | Create tables if missing, run migrations |
| `await verify_journal()` | Verify the complete persisted hash chain and return `JournalIntegrityResult` (`valid`, `entries_checked`, `first_invalid_sequence`, `error_message` and `legacy_entries`, the entries written before 0.8.0 in the older hash format). A row it cannot read is `valid=False`, not an exception |
| `await close()` | Close the database connection |

#### Thought CRUD

`create_thought` takes a single frozen `ThoughtRecord` object (build it, then
pass it) and returns the persisted record: it does **not** take field
keyword arguments and does **not** return a UUID string.

| Method | Returns | Description |
|--------|---------|-------------|
| `await remember(text, *, thought_type=ThoughtType.OBSERVATION, priority=Priority.P2, lifecycle_status=LifecycleStatus.ACTIVE, source="agent", metadata=None, deduplicate=False)` | `ThoughtRecord` | Store a bare string as a thought at cycle `0`; by default an `ACTIVE` P2 `OBSERVATION` from source `"agent"`, the type default dreaming promotes and clusters. The four keywords set those fields (an enum member or its string value; a value the record refuses raises `ValidationError` and writes nothing). Its first 200 characters become `essence`. On a `deduplicate=True` hit the stored row comes back with a confirmation recorded and the other keywords are ignored. Use an explicit `ThoughtRecord` when the caller owns cognitive cycles or needs other fields. |
| `await create_thought(thought, *, expires_after_seconds=None, deduplicate=False)` | `ThoughtRecord` | Persist a `ThoughtRecord`; returns the stored record. Raises `ValueError` if the ID already exists, or, before anything is looked up or written, if `expires_after_seconds` is not a positive `int` (a `bool` is not one) whose expiry fits a `datetime`. A `deduplicate=True` hit returns the existing row with its own `expires_at` unchanged; the TTL applies only to a row this call inserts. |
| `await get_or_create(thought, *, expires_after_seconds=None)` | `tuple[ThoughtRecord, bool]` | Content-hash convenience over dedup: returns `(existing, False)` on a hash hit (confirmation recorded, like `deduplicate=True`) or `(new, True)` on a miss. The `bool` tells you whether it created, removing the check-then-create round trip. Does not alter a matched row's fields, and a hit leaves its `expires_at` unchanged: `expires_after_seconds` applies only to a new row, and an invalid value raises `ValueError` on a hit as on a miss. |
| `await upsert_by_hash(thought, *, expires_after_seconds=None, expected_revision=None)` | `ThoughtRecord` | Update-on-match upsert: on a hash hit, overwrites the stored row's mutable fields (`essence`, `priority`, `metadata`, `visibility`, `lifecycle_status`, `source`, `confidence`, `source_type`, `thought_type`) from `thought` and returns it (**no** confirmation bump, distinct from `deduplicate=True`, which returns the stored record unchanged); on a miss, inserts. `content` is never rewritten (it is the hash key). A hit leaves `expires_at` unchanged: `expires_after_seconds` applies only to an inserted row, and an invalid value raises `ValueError` on a hit as on a miss. With `expected_revision` (a token from `get_thought_versioned`) only the exploratory probe runs and the call never inserts: no row with this content raises `StaleDataError` (without running `prepare_thought_for_insert`), a matched row other than the one the token names raises `InvalidRevisionTokenError`, and a matched row whose `revision` moved since the read, or a completed restore since then, raises `StaleDataError`, a no-op upsert included (see [the caller-held token](concurrency.md#the-caller-held-token)). |
| `await bulk_store(thoughts, *, deduplicate=False)` | `list[ThoughtRecord]` | Transactional batch insert: the whole list commits **once**. Called on its own, any row error rolls the whole batch back and nothing is persisted. Nested inside the caller's own `suspend_auto_commit()` window, a row error still aborts the batch's inserts, but only the outermost window's exit decides commit/rollback: if the caller catches the error and that outer window then exits cleanly, the batch's successful prefix commits along with the rest of the window's work. Order preserved. Under `auto_embed`, once the insert loop has completed, the records whose returned id was not already stored before the batch (or returned earlier in it) are embedded in one batch provider call; with none to embed, or after an error in the loop, there is no call. If that call returns a different number of vectors than it was given texts, `bulk_store` raises `EmbeddingProviderContractError` naming both counts (`EmbeddingGenerationError` under `require_embedding=True`) before any vector is paired with a row; a returned vector the store refuses for its width (`VectorDimensionMismatchError`) is reported the same way, naming the first refused thought. The rows then follow the failure boundary above. `deduplicate` applies per row. |
| `await get_thought(thought_id)` | `ThoughtRecord \| None` | Retrieve by ID; `None` if not found |
| `await get_thoughts(thought_ids)` | `list[ThoughtRecord \| None]` | Retrieve many thoughts by ID in one call: one entry per input ID, in input order, `None` where a thought is not found, with the filters, hook and access behaviour of `get_thought`. It works in phases, so it differs from a loop in the ways [Reading many thoughts by id](#reading-many-thoughts-by-id) states. Raises `TypeError` when `thought_ids` is a `str` or `bytes`, or an element is not a `str` |
| `await get_thought_versioned(thought_id)` | `Versioned[ThoughtRecord] \| None` | Retrieve by ID together with a `RevisionToken` for the version read; `None` if not found. The record is what `get_thought` returns (the `on_retrieve` hook runs and an access is buffered, the same way); the token describes the stored row, so it is not changed by what a hook returns. Pass the token back as `expected_revision` to `update_thought`, `restore_thought`, `invalidate_thought`, `upsert_by_hash` or `supersede_thought` (which takes the predecessor's token; see [the caller-held token](concurrency.md#the-caller-held-token)). Raises `MalformedRestoreEpochError` if the thought exists and the database's stored restore epoch is not a non-negative integer |
| `await update_thought(thought_id, *, expected_revision=None, **changes)` | `ThoughtRecord` | Partial update: writes only the fields named in `changes` (plus the `updated_at` stamp), so columns another writer changed meanwhile are preserved; returns the row read back after the write. Raises `EngineOwnedFieldError`, before anything is read or written, when `changes` names `confirmation_count`, `access_count`, `last_accessed_at` or `action_outcome_score` (engine-owned, refused whatever the value; use `confirm_thought()` for a confirmation). `updated_at` stays caller-settable. Raises `ValueError`, with nothing written or journaled, when `changes` names a field the stored record does not have (a typo such as `prioritty`); the accepted names are the fields of the record's own type, so a store subclass whose records carry extra fields keeps them. Raises `ThoughtNotFoundError` if the thought is missing when the call starts. Raises `StaleDataError` when the guarded write matches no row: any other guarded write bumped the row's `revision` in between (which rejects this update whatever field it touched), or deleted the row (see [Concurrency](concurrency.md#optimistic-concurrency-and-staledataerror)). With `expected_revision` (a token from `get_thought_versioned`), the update is also refused with `StaleDataError` if the thought's `revision` moved, or `engrava restore` completed, since that read. That check follows the argument checks and comes before every validation that depends on the stored row; a token that cannot belong to this call raises `InvalidRevisionTokenError` before anything is read (see [the caller-held token](concurrency.md#the-caller-held-token)) |
| `await restore_thought(thought_id, *, current_cycle=None, expected_revision=None)` | `ThoughtRecord` | Un-archive: transition an `ARCHIVED` thought back to `ACTIVE`, clearing both hygiene markers (`archived_at_cycle` and `archived_at`). It does not restore `expires_at`: an expiry cleared during hygiene archival stays cleared after restore. The reversible counterpart to the memory-hygiene / TTL / manual archive paths, journaled as an `UPDATE_THOUGHT`. Raises `ThoughtNotFoundError` if missing, `InvalidTransitionError` if the thought is not currently `ARCHIVED`, `StaleDataError` if the guarded write matches no row: another guarded write bumped `revision` in between, or deleted the row (see `update_thought` for what that guard does and does not catch). With `expected_revision` the token is checked before the `ARCHIVED` check (see `update_thought`). This is the **canonical** un-archive path; a raw `update_thought(lifecycle_status=...)` back to `ACTIVE` does not manage those markers. |
| `await list_thoughts(...)` | `list[ThoughtRecord]` | List with filters (keyword-only), newest first; `order_by` picks the order |
| `await count_thoughts(...)` | `int` | Count with filters (keyword-only) |
| `await scope_partitions(*, lifecycle_status="ACTIVE")` | `list[ScopeKey]` | The distinct [scope](concepts.md#memory-scopes) partition keys of the thoughts in a lifecycle status, from one query: the default scope first, then each scope name in name order, then each legacy value outside the scope grammar (a number, a boolean, an object, an off-grammar string, kept apart by JSON type), then one key for an empty `metadata` document. A `ScopeKey` (in `engrava.domain.scope`) has `is_default`, `is_valid`, `name` and `selector()`, the `MetadataFilter` that selects its thoughts (`None` for a key outside the grammar and for the malformed key). Expired thoughts are included. Dreaming uses it to consolidate [one scope at a time](dreaming.md#one-scope-at-a-time). Never fails on a decodable legacy value. The default scope and a name inside the grammar are decided in SQL; every other key is built from the whole decoded document, so a number keeps its identity. A document that cannot become metadata is a damaged record, not a scope: when SQL does not certify it (text SQLite calls invalid, a damaged document whose `scope` is outside the grammar, a BLOB) the call raises `CorruptRecordError` naming a thought that holds it, and when it is stored as text that SQLite reads with a `scope` that is absent, `null` or a grammar name it is listed under that partition, where the read of the partition raises. A document that decodes keeps its key even when its scope is outside the grammar, and an empty document (or one holding a `NaN` or infinity constant) keeps the malformed key. |
| `await delete_thought(thought_id, *, expected_revision=None)` | `bool` | Hard delete; `True` if a row was removed. Deleting a thought also deletes the edges for which it is either endpoint, its embedding, and its linked actions: `delete_thought` issues those deletes itself, in the same savepoint as the parent delete, rather than relying on the `ON DELETE CASCADE` the core-12 migration adds to `edge`, `embedding` and `action`. See [Deletion on a database that has not been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated) for a database that already holds dangling `embedding` rows from an older engrava build. The same unit retires each `ACTIVE` REFLECTION that was consolidated from the thought, unless it is pinned or at a protected priority, and a trigger that refuses a retirement vetoes the delete, which then returns `False` (see [Dreaming: Orphan sweep](dreaming.md#orphan-sweep)). With `expected_revision` (a token from `get_thought_versioned`) the delete is conditional: a thought that is gone or whose `revision` moved since that read, or any thought once an `engrava restore` into the database has completed since then, raises `StaleDataError` (an absent thought is stale here, not `False`), and nothing is deleted or swept. A trigger that vetoes the delete returns `False`, with its own writes undone, only while the thought is still at the token's revision and the restore epoch is unchanged; otherwise the call raises `StaleDataError`. A token that cannot belong to this call raises `InvalidRevisionTokenError` before anything is read (see [the caller-held token](concurrency.md#the-caller-held-token)). A trigger on `edge`, `embedding` or `action` that skips the child delete with `RAISE(IGNORE)` is not detected: when the child table has its foreign-key constraint and enforcement is on, the call fails with `IntegrityError`; without that constraint (an unmigrated database) or with enforcement off, the call returns `True` and the skipped child rows stay. A trigger that raises (`RAISE(ABORT)` or `RAISE(FAIL)`) fails the call and keeps the thought. |
| `await invalidate_thought(thought_id, valid_until, *, expected_revision=None)` | `ThoughtRecord` | Close the thought's *valid-time* interval at the given ISO-8601 instant: deterministic, idempotent, non-cascading, and **not a delete** (the row stays on file and remains retrievable for instants before `valid_until`). Raises `ThoughtNotFoundError` if missing. With `expected_revision` the token is checked at the first read, before the interval ordering, and forwarded to `update_thought` (see that row). See [Bi-temporal Model](bitemporal.md#invalidate-vs-delete) |
| `await supersede_thought(predecessor_id, successor, *, at=None, expected_revision=None)` | `SupersessionResult` | Replace a thought with its successor at one instant, in one transaction. The predecessor's `valid_until` and the successor's `valid_from` are both `at` (now when `None`; read like every valid-time value, so an offset is converted to UTC and no offset means UTC), and a `SUPERSEDES` edge runs from the successor to the predecessor (weight `1.0`, `valid_from` the instant, `created_cycle` and `source` the successor's). The close, the insert and the edge, with their three journal entries (`UPDATE_THOUGHT`, `INSERT_THOUGHT`, `INSERT_EDGE`), succeed or fail together, in a savepoint of their own, at the top level and inside a caller's `suspend_auto_commit()` window. The successor always becomes a new row (no deduplication) and goes through `prepare_thought_for_insert` once, before the call takes the write lock; its auto-embedding, expiry cleanup, `on_store` and, at the top level only, derivation run after the writes, as for `create_thought`. Valid-time intervals are half open, so an empty one is allowed (`at` equal to the predecessor's `valid_from`, or a successor whose `valid_until` equals `at`). A predecessor whose `valid_until` lies after `at` is moved back to `at`. Raises `SupersessionError` (see its `reason` values under [Exceptions](#exceptions)) before any write, `ThoughtNotFoundError` if the predecessor is missing, `StaleDataError` for a stale `expected_revision` (the predecessor's token, from `get_thought_versioned`, checked once under the write lock when the predecessor is read; `MalformedRestoreEpochError` if the stored restore epoch is malformed), and `ValueError` when `at` is not a timestamp. Not available in MindQL or the CLI; `ReadOnlyEngrava` raises `ReadOnlyViolationError`. See [Supersede a fact](bitemporal.md#supersede-a-fact) |
| `await record_access(thought_id)` | `None` | Mark a thought as accessed: bumps `access_count` and sets `last_accessed_at` (never to a time earlier than the stored one); raises `ThoughtNotFoundError` if missing. Drives the access-frequency dreaming signal. |
| `await confirm_thought(thought_id)` | `ThoughtRecord` | Record one confirmation, relative to the stored `confirmation_count` like a deduplication hit, and return the row read back after the write. It does not bump `revision` and does not write `updated_at`. Works on a thought in any lifecycle status. Journaled as an `UPDATE_THOUGHT` whose before and after images differ at most in `confirmation_count`. Raises `ThoughtNotFoundError` if missing. The replacement for `update_thought(id, confirmation_count=...)`, which is refused. Blocked on `ReadOnlyEngrava`. |

```python
import uuid
from engrava import ThoughtRecord, ThoughtType, Priority, LifecycleStatus

record = ThoughtRecord(
    thought_id=str(uuid.uuid4()),
    thought_type=ThoughtType.OBSERVATION,
    essence="Short summary (1-200 chars)",
    content="Full text content.",
    priority=Priority.P2,
    lifecycle_status=LifecycleStatus.ACTIVE,
    created_cycle=0,
    updated_cycle=0,
    source="human",
)
stored = await store.create_thought(record)
```

```python
from engrava import LifecycleStatus

# Archive, then restore - a lossless round-trip.
await store.update_thought(stored.thought_id, lifecycle_status=LifecycleStatus.ARCHIVED)
restored = await store.restore_thought(stored.thought_id, current_cycle=42)
assert restored.lifecycle_status is LifecycleStatus.ACTIVE
```

##### A damaged stored record

A thought or edge whose `metadata_json` or `provenance` cannot become its record makes every read that hydrates it, and
every write that reads it to change it, raise `CorruptRecordError`. Some writes do not, among them the access counters of
`record_access()` and `flush_access_buffer()`, which never read the payload, and the retirement of a REFLECTION when a
delete removes a thought it summarises, which tolerates damaged payloads (see
[A damaged stored record](error-handling.md#a-damaged-stored-record)). Four calls stay usable as the repair: `update_thought()`
with `metadata=` and/or `provenance=` for every damaged column (`metadata={}` and `provenance=None` are written, not
compared), `update_edge()` with `metadata=`, `delete_thought()` and `delete_edge()`. A repair that leaves a damaged
column in place raises before it writes. A journal before-image of a repair has each damaged column empty and the delta
lists them under `damaged_columns`. See [A damaged stored record](error-handling.md#a-damaged-stored-record).

##### Reading many thoughts by id

`get_thoughts(thought_ids)` is the batch form of `get_thought()`, for turning the ids a search returns into records. It
returns one entry per input id, in input order, with `None` at a position whose id has no row; an id given twice is
returned twice, each occurrence hydrated on its own before its hook runs. Pair the result with the ids by position, not
by `thought_id`, because
`on_retrieve` may return a record under another id. It applies no filter, like `get_thought()`: expired, archived,
private and other-scope rows come back, so use `list_thoughts()` for a filtered listing. `thought_ids` must be a sequence
of `str`: a `str` or `bytes` value, or an element that is not a `str`, raises `TypeError` naming the first offending
position before anything is read, where `get_thought()` binds whatever it is given. It runs in phases, which is where it
differs from a loop of `get_thought()` calls. First the distinct ids are read in chunks of 999, one `SELECT` per chunk,
with no snapshot shared across chunks. Then every found position is mapped through `_row_to_thought`, in input order.
Then one call hands every found occurrence, duplicates included, to the access buffer, so the batch carries one access
timestamp. Last, `on_retrieve` runs once per found position, in input order, one at a time. So a record reflects its
chunk's read, and a write that lands after that read (by a hook, by another task, or between chunks) is not seen. A
damaged record (`CorruptRecordError`, naming the first one in input order) or an exception from an overriding mapper is
raised before anything is staged and before any hook runs. A hook that raises leaves every found occurrence already
submitted to the access buffer, which is the existing bounded, best-effort one (at most 10,000 distinct ids, oldest
evicted first, with a warning): a batch with more distinct ids than it holds, or other buffer activity, can evict some of
them before a hook runs or a flush happens. A mapper or hook whose output depends on what earlier hooks did, or on the
time, sees a different order. When the rows do not change during the call, the mapper and the hooks are pure functions
of their arguments, and every phase completes without an exception, the records, the hook call sequence and the per-id
access counts (while the buffer evicts nothing) equal those of the loop. The method is declared on `EngravaReadProtocol`
and works through `ReadOnlyEngrava` with access tracking suppressed. A subclass that overrides `get_thought()` (an access
check, an audit line) is not consulted by `get_thoughts()`, as with `get_thought_versioned()`: override it too.

##### `create_thought` keyword-only options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `expires_after_seconds` | `int \| None` | `None` | Relative TTL in seconds, a positive `int` (not a `bool`) whose expiry fits a `datetime`, else `ValueError`; overrides the store default. Applies only to an inserted row: a `deduplicate=True` hit keeps the existing row's `expires_at` |
| `deduplicate` | `bool` | `False` | Collapse identical `content` (SHA-256) into the existing thought and record a confirmation |

##### `list_thoughts` / `count_thoughts` filters (keyword-only)

| Parameter | Type | Description |
|-----------|------|-------------|
| `thought_type` | `str \| None` | Filter by type |
| `lifecycle_status` | `str \| None` | Filter by status |
| `priority` | `str \| None` | Filter by priority |
| `include_expired` | `bool` | Include expired thoughts (default `False`) |
| `min_cycle` | `int \| None` | Minimum `updated_cycle`, inclusive (`list_thoughts` only) |
| `max_cycle` | `int \| None` | Maximum `updated_cycle`, inclusive (`list_thoughts` only) |
| `filters` | `MetadataFilter \| None` | Typed `AND` filter over the thought's own `metadata`, through the same machinery `search_hybrid`'s `filters` uses. `None` (or an empty filter) leaves the result unchanged; applied before `limit`/`offset` so it never starves a page. A row whose `metadata` is malformed JSON never matches a non-empty filter |
| `valid_time` | `ValidTime \| None` | A [`ValidTime`](#validtime) predicate over the thought's own `valid_from` / `valid_until` (`ValidTime.at`, `ValidTime.within` or `ValidTime.between`, meaning what the MindQL predicate of that name means). `None` leaves the result unchanged; applied before `limit`/`offset`, so `count_thoughts(valid_time=v, ...)` counts the rows `list_thoughts(valid_time=v, ...)` pages over |
| `order_by` | `Literal['updated_cycle', 'updated_at', 'created_at']` | What the listing is ordered by, newest first (`list_thoughts` only; default `'updated_cycle'`). See [Order and paging](#order-and-paging) |
| `limit` | `int` | Max results (`list_thoughts` only; default `50`). An integer from `0` to `9223372036854775807`: `0` returns an empty list, a value outside that range raises `ValueError`, a `bool` or non-integer raises `TypeError` |
| `offset` | `int` | Results to skip (`list_thoughts` only; default `0`, the first page). An integer from `0` to `9223372036854775807`; a value outside that range raises `ValueError`, a `bool` or non-integer raises `TypeError` |

> `list_thoughts` also supports `provenance_filter` (see
> [Provenance capture](#provenance-capture)).
>
> `list_thoughts` and `count_thoughts` both take `visibility` and
> `exclude_visibility`, filters on the thought's own `visibility` column (equal
> to the value, and not equal to it): `count_thoughts(visibility=v,
> exclude_visibility=w, ...)` counts the rows
> `list_thoughts(visibility=v, exclude_visibility=w, ...)` pages over, for the filters both
> calls take. A row a listing cannot decode is
> still counted when the filter matches it, while the listing raises on it. Both
> calls refuse a
> value that is not a `ThoughtVisibility` or one of its strings (`"private"`,
> `"selective"`, `"public"`) with a `ValueError` that names the argument, before
> any query.
>
> `count_thoughts` takes only `filters` from the metadata-predicate family (no
> `min_cycle`/`max_cycle`/`provenance_filter`): `count_thoughts(filters=f, ...)`
> counts the matching rows across every page of `list_thoughts(filters=f, ...)`, not just one page's
> length. For the same supported filters the count equals the sum of the page lengths when the matching
> rows do not change, the whole listing succeeds and an `on_retrieve` hook returns one record per row.

##### Order and paging

`list_thoughts` returns rows newest first. `order_by` picks
the key: `'updated_cycle'` (the default) is the cognitive cycle of the last
update, `'updated_at'` and `'created_at'` are wall time. A store whose rows all
carry the same cycle (cycle `0`, for a caller that never advances one) lists
"most recent first" with `order_by='updated_at'` or `'created_at'`. Every order
ends with `thought_id` descending. Given non-`NULL` ids (the schema accepts several `NULL` ones, which tie on the id), rows that tie on the key come back in a
fixed order, and consecutive `limit`/`offset` pages partition the selected rows
while those rows and their order do not change between calls: no row is repeated and none is skipped.
That is about rows, not returned records: a page that holds an unreadable row raises, and an
`on_retrieve` hook can return the same id on two pages. Unless `include_expired=True`, each call leaves
out the rows that have expired by then, so expiry alone can change the rows between calls. A
row with no `updated_at` or `created_at` (a legacy row) sorts after every row that
has one. Any other `order_by` raises `ValueError` before anything is read.
`ReadOnlyEngrava` and `EngravaReadProtocol.list_thoughts` take the same keyword.
The default `updated_cycle` order is read through an index that holds both keys,
with no sort, when the filter is none, a `thought_type` equality, a `min_cycle` /
`max_cycle` range, or an equality and a range. A filter on another column is
applied to the rows read in order, and the rows that `offset` skips are read too.
The wall-time orders are not indexed and sort the filtered rows (see
[Performance](performance.md)).

##### Provenance capture

Attach optional, typed write-time **provenance** to a thought: the signals that
become irrecoverable once a synthesised thought exists (which session/actor
produced it, what query and instruction shaped it, which thoughts it was built
from). Set `ThoughtRecord.provenance` to a `ProvenanceContext` before
`create_thought`; every field is optional and bounded, and the default `None` is
byte-identical to not using provenance at all.

```python
from engrava.domain.models.provenance import ProvenanceContext

record = ThoughtRecord(
    # ... the usual fields ...
    provenance=ProvenanceContext(
        session_id="sess-42",                              # identity hint
        actor_id="agent-a",                                # identity hint
        retrieval_query="remote work trade-offs",          # ≤4096 chars
        instruction_context="summarise for a busy exec",   # ≤4096 chars
        retrieval_context_ids=["t-1", "t-2"],              # ≤128 ids, ≤256 chars each
    ),
)
await store.create_thought(record)
```

| `ProvenanceContext` field | Type | Notes |
|---|---|---|
| `session_id` | `str \| None` | Session handle. <=256 chars |
| `actor_id` | `str \| None` | Actor/agent handle. <=256 chars |
| `retrieval_query` | `str \| None` | Query text that retrieved the feeding context. <=4096 chars |
| `instruction_context` | `str \| None` | Instruction / system-prompt fragment. <=4096 chars |
| `retrieval_context_ids` | `list[str] \| None` | Source thought ids. Queryable, not indexed. <=128 x <=256 chars |

**Query by provenance.** `list_thoughts(provenance_filter=...)` takes a
`MetadataFilter`: an `AND` of `FieldPredicate`s over the `provenance` JSON
column. Rows whose `provenance` is `NULL` or malformed JSON never match a
non-empty filter.

```python
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter

mine = await store.list_thoughts(
    provenance_filter=MetadataFilter(
        [FieldPredicate("$.session_id", FieldOp.EQ, "sess-42")]
    ),
)
```

> **Untrusted hint: never identity, authentication, or authorization.**
> Provenance is descriptive-only: the engine grants it zero authority and
> consults it for no access, ranking, or consolidation decision. `actor_id` is
> **not** a tenant boundary: tenant isolation is the store's file boundary (one
> store per tenant). The engine never infers provenance; the caller passes it
> explicitly.

#### Edge CRUD

`create_edge` takes a single `EdgeRecord` object and returns the persisted
record. It raises `ReferentialIntegrityError` when an endpoint thought does
not exist and `DuplicateEdgeError` when the same directed, typed relationship
already exists.

| Method | Returns | Description |
|--------|---------|-------------|
| `await create_edge(edge)` | `EdgeRecord` | Persist an `EdgeRecord`; raises `ReferentialIntegrityError` on a missing endpoint or `DuplicateEdgeError` for an existing `(from, to, type)` relationship. Raises `ValueError`, before anything is written, when `from_thought_id` and `to_thought_id` are the same thought: a self-edge is refused (one already stored stays readable and gives no graph boost) |
| `await get_edges(thought_id, *, direction='BOTH', limit=None)` | `list[EdgeRecord]` | Edges for a thought (`direction` is `'IN'`/`'OUT'`/`'BOTH'`, keyword-only); `limit` must be `None` or an integer from `0` to `9223372036854775807` and keeps the highest-`weight` edges (edges of equal weight are ordered by `edge_id` descending, so, given non-`NULL` ids, which of them survive the bound is the same on every call), `0` returns an empty list, `None` returns every edge unordered. Raises `ValueError` if `limit` is negative or above `9223372036854775807` and `TypeError` if it is a `bool` or not an integer |
| `await get_edge_versioned(edge_id)` | `Versioned[EdgeRecord] \| None` | Retrieve one edge by ID together with a `RevisionToken` for the version read; `None` if not found. The record is the one `get_edges` returns for it (no hook runs and no access is buffered, like every edge read). Pass the token back as `expected_revision` to `update_edge` or `invalidate_edge` (see [the caller-held token](concurrency.md#the-caller-held-token)). Raises `MalformedRestoreEpochError` if the edge exists and the database's stored restore epoch is not a non-negative integer |
| `await list_edges(*, edge_type=None, source=None, filters=None, endpoint_filters=None, limit=5000, offset=0)` | `list[EdgeRecord]` | List edges with optional filters (`filters` is a typed `MetadataFilter` over the edge `metadata`; see the [`metadata` field](#metadata-field-edges) note). `endpoint_filters` is the same kind of filter applied to **both** endpoints' own `metadata`: an edge is kept only when the source and target thought both exist and both match; `None` (or empty) leaves the result unchanged. `limit` and `offset` must each be an integer from `0` to `9223372036854775807` (`ValueError` outside that range, `TypeError` if a `bool` or not an integer), and `offset` is applied with `limit` after every filter. Ordered by `created_cycle` DESC, then `edge_id` DESC; given non-`NULL` edge ids, consecutive pages partition the filtered edges while they and their order do not change between calls |
| `await update_edge(edge_id, *, expected_revision=None, **changes)` | `EdgeRecord` | Update edge fields: only those that actually change (a no-op writes no column and, with journaling enabled, appends no `UPDATE_EDGE` entry). Raises `EngineOwnedFieldError`, before anything is read or written and even for an edge that does not exist, when `changes` names `confirmation_count`, `access_count`, `last_accessed_at` or `action_outcome_score`. Raises `ValueError`, with nothing written or journaled, when `changes` names a field `EdgeRecord` does not have. Raises `EdgeNotFoundError` (also a `ValueError`) if the edge does not exist at the initial read. Raises `ValueError` when a change of `from_thought_id` or `to_thought_id` would leave both on the same thought (a self-edge). Raises `StaleDataError` on a real change whose guarded write matches no row: another guarded write bumped `revision` in between, or deleted the row (see [Concurrency](concurrency.md#optimistic-concurrency-and-staledataerror)). With `expected_revision` (a token from `get_edge_versioned`), the update is also refused with `StaleDataError` if the edge's `revision` moved, or `engrava restore` completed, since that read, an update that changes nothing included. That check follows the argument checks and the read of the edge, and comes before the merge and every validation that depends on the stored row; a token that cannot belong to this call raises `InvalidRevisionTokenError` before anything is read (see [the caller-held token](concurrency.md#the-caller-held-token)) |
| `await delete_edge(edge_id, *, expected_revision=None)` | `bool` | Hard delete; `True` if a row was removed, `False` for an id that names no edge (it does not raise `EdgeNotFoundError`). With `expected_revision` (a token from `get_edge_versioned`) the delete is conditional: an edge that is gone or whose `revision` moved since that read, or any edge once an `engrava restore` into the database has completed since then, raises `StaleDataError` (an absent edge is stale here, not `False`), and nothing is deleted. A trigger that vetoes the delete returns `False` and its own writes are undone, on both forms and inside a caller's transaction too; with `expected_revision` that holds only while the edge is still at the token's revision and the restore epoch is unchanged, otherwise the call raises `StaleDataError`. A token that cannot belong to this call raises `InvalidRevisionTokenError` before anything is read (see [the caller-held token](concurrency.md#the-caller-held-token)) |
| `await invalidate_edge(edge_id, valid_until, *, expected_revision=None)` | `EdgeRecord` | Close the edge's *valid-time* interval at the given ISO-8601 instant: deterministic, idempotent, and **not a delete** (the row stays on file). Invalidating a thought does **not** cascade to its edges; invalidate them separately. An edge whose `valid_until` is at or before now gives no graph boost in search. Raises `EdgeNotFoundError` (also a `ValueError`) for an id that names no edge; a malformed or inverted `valid_until` still raises a plain `ValueError`. Repeating the stored instant, in any spelling that normalizes to it, changes no column, appends no journal entry and leaves a held token valid. With `expected_revision` the token is checked at the first read, before the interval ordering, and forwarded to `update_edge` (see that row). See [Bi-temporal Model](bitemporal.md#invalidate-vs-delete) |

The database permits at most one edge for each
`(from_thought_id, to_thought_id, edge_type)` tuple, independently of
`edge_id`; attempting to insert the same directed, typed relationship twice
raises `DuplicateEdgeError`. Reversing the endpoints or using a different edge
type produces a distinct edge. A duplicate caller-supplied `edge_id` for a
different relationship remains a separate integrity failure. A **hard** thought
delete cascades to edges where
the thought is either endpoint; `invalidate_thought()` does not remove or
invalidate any edge.

**Below core schema 12 there is no such cascade.** The `ON DELETE CASCADE` on
`edge`, `embedding` and `action` arrives with the core-12 migration.
`delete_thought` does not rely on it: it issues its own deletes for the thought's
rows in those three tables, in the same savepoint as the parent delete, which runs
first. See
[Deletion on a database that has not been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated)
for what `engrava migrate` cleans up on a database that already holds dangling
`embedding` rows.

```python
import uuid
from engrava import EdgeRecord, EdgeType

await store.create_edge(
    EdgeRecord(
        edge_id=str(uuid.uuid4()),
        from_thought_id=src_id,
        to_thought_id=dst_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.8,
        created_cycle=0,
    )
)
```

#### REFLECTION lineage

Helpers for navigating the `CONSOLIDATED_FROM` graph that dreaming builds
between a REFLECTION and the source thoughts it summarises.

| Method | Returns | Description |
|--------|---------|-------------|
| `await consolidated_member_ids(reflection_id)` | `list[str]` | The thought IDs a REFLECTION was consolidated from |
| `await consolidated_source_statuses(reflection_id)` | `list[str]` | The lifecycle statuses of those source thoughts (e.g. to detect a fully-archived, orphaned cluster) |
| `await reflections_consolidated_from(source_id)` | `list[str]` | The REFLECTION IDs that consolidated a given source thought (the reverse direction) |
| `await thought_exists_by_source(*, source, thought_type_value, filters=None)` | `bool` | Whether any thought exists with the given `source` and type: keyword-only. With `filters` (a `MetadataFilter` over the thought's own `metadata`, as `list_thoughts(filters=)` takes), only a thought that passes it counts, so a REFLECTION in another scope does not stand in for this scope's; a row whose `metadata` is malformed JSON never matches a non-empty filter |

```python
# Walk a REFLECTION down to its sources, and back from a source to its REFLECTIONs.
member_ids = await store.consolidated_member_ids(reflection_id)
for thought_id in member_ids:
    source = await store.get_thought(thought_id)
    if source is not None:
        print(source.essence)

# Detect an orphaned cluster - every source archived/gone:
statuses = await store.consolidated_source_statuses(reflection_id)
is_orphaned = bool(statuses) and all(s != "ACTIVE" for s in statuses)

# Reverse direction: which REFLECTIONs summarise this source?
parents = await store.reflections_consolidated_from(member_ids[0])

# Exact-source existence check (e.g. dreaming's idempotency guard - a REFLECTION's
# source is "dreaming:<cluster_hash>", so match the full value, not a prefix):
exists = await store.thought_exists_by_source(
    source="dreaming:abc123def4567890", thought_type_value="REFLECTION"
)
```

#### Embedding Operations

| Method | Returns | Description |
|--------|---------|-------------|
| `await store_embedding(thought_id, vector, *, model_name="all-MiniLM-L12-v2", embedding_id=None)` | `EmbeddingRecord` | Store an embedding vector (dimension derived from `len(vector)`). When the store declares an embedding dimension (the vector backend's, otherwise the provider's `dimension`) and `len(vector)` differs from it, raises `VectorDimensionMismatchError` before anything is written, for every `model_name` including the dreaming centroid tag. A store with neither leaves the width to the stored embedding identity (`EmbeddingModelMismatchError`), except that a dreaming centroid, which skips that identity, is held to the width the store already holds (the `embedding_dimension` lock, else one stored embedding row of any kind) and refused with `VectorDimensionMismatchError` when it differs; a store with neither a lock nor an embedding row takes any width |
| `await get_embedding(thought_id)` | `EmbeddingRecord \| None` | Retrieve embedding |
| `await search_similar(query_vector, top_k=10, threshold=0.0, *, include_archived=False, filters=None)` | `list[tuple[str, float]]` | Cosine similarity search -> `(thought_id, score)`. A candidate is kept only when its score is strictly greater than `threshold`, so the default `0.0` drops orthogonal and opposite vectors (pass a negative `threshold` to keep zero-cosine rows). `filters` is a `MetadataFilter` over the thought's own `metadata`, applied before cosine and `top_k` (so a row it excludes is never returned and never takes a slot); it takes the exhaustive scan even with a `vec0` backend, and `None` or an empty filter leaves the search unchanged (see [Scoped retrieval](search.md#scoped-retrieval)). Raises `VectorDimensionMismatchError` on a wrong-length query vector; a degenerate vector degrades to `[]` (see [Known Limitations](known-limitations.md#query-vector-dimension-mismatch)). |
| `await backfill_embeddings(*, batch_size=64, limit=None)` | `EmbeddingBackfillResult` | Embed the thoughts that own no vector (the set under **Which thoughts**, below), oldest first, `batch_size` (at least 1) to a provider call, trying at most `limit` thoughts (`None` tries all; `0` tries none). Idempotent: a thought that has a vector is never embedded again. Raises `ValueError` for an invalid `batch_size` or `limit`, and `ConfigError` when the store has no embedding provider; a `CorruptRecordError` raised from a provider or a `store_embedding` override propagates and is not counted in `failed`. See below. |

##### `backfill_embeddings`

A failed auto-embed can leave an eligible thought without a vector, and semantic
search misses it. `metrics().embeddings` counts the eligible thoughts without a vector
and `backfill_embeddings()` embeds them. It is not on `EngravaCoreProtocol`
(like `run_hygiene`), and `ReadOnlyEngrava` refuses it.

- **Which thoughts.** Every thought that owns no `embedding` row with
  `owner_type = 'THOUGHT'`, archived ones included, except a REFLECTION whose
  `source_type` is `DREAMING` or that has an outgoing `CONSOLIDATED_FROM` edge. Any other REFLECTION, and a thought created with
  `auto_embed=False`, are embedded like any other.
- **How.** Texts are built and sent the way auto-embed does it (the role-aware
  document route when the provider has one). Each vector goes through `store_embedding`, so the
  model identity lock, the width check and the vector index apply. Candidates are
  read a page at a time, oldest `created_at` first. Backfill itself takes the write lock
  only for each thought's check-and-store. At that check, a thought that is missing, is no longer
  eligible, has a vector, or differs in essence or content from the batch's read is skipped.
- **Outcomes are per thought: a failed provider call or store call is recorded, and the run goes on.** A failed
  provider call fails every thought of its batch; a vector the store refuses (a wrong width, a stored
  dimension or document prefix that differs) fails that thought only. A model name
  stored in the database that is not the provider's raises
  `EmbeddingModelMismatchError` before the first provider call, with nothing
  written. A failed thought is not tried again by the same run. Outside a
  caller's transaction each stored vector is committed on its own, so an
  exception or a cancellation ends the run with what it had stored kept; inside a
  `suspend_auto_commit()` window, that window's exit decides. A damaged stored
  record that either call meets (`CorruptRecordError`), a quarantined connection
  the store call meets (`ConnectionQuarantinedError`) and an error outside those two calls (the
  provider's `model_name`, for one) are raised instead of being reported thought
  by thought, and they stop the run.

The result is an [`EmbeddingBackfillResult`](#embeddingbackfillresult).

#### Full-Text & Hybrid Search

`search_fts` and `search_similar` return `(thought_id, score)` tuples: fetch
the record with `get_thought` when you need its fields. `search_hybrid`
returns a single `HybridSearchResult` container.

| Method | Returns | Description |
|--------|---------|-------------|
| `await recall(query, *, top_k=10, current_cycle=None, recency_now=None, recency_now_half_life=None, thought_type=None, lifecycle_status=None, priority=None, filters=None, visibility=None, valid_time=None, thought_visibility=None, exclude_thought_visibility=None, collapse_key=None, collapse_max_per_unit=None, include_archived=False)` | `HybridSearchResult` | Ergonomic shorthand over `search_hybrid` for the common retrieval case; supports either recency axis, scoped retrieval, collapse, and archived-row opt-in |
| `await search_fts(query, top_k=10, *, include_archived=False)` | `list[tuple[str, float]]` | FTS5 text search -> `(thought_id, score)`, BM25 except that when the bare normalization adds parts, on the first attempt or the retry, an exact match scores its BM25 over the query's own words plus half its BM25 over the added parts, and a thought found only through the added parts follows the exact matches, at most half their score (scaled down when needed); a primary statement that raises `OperationalError` (in practice, a malformed expression) is retried once through safe bare normalization when that leaves a term (`"?"?` leaves none and returns `[]`) |
| `await search_hybrid(query_text, query_vector=None, *, top_k=10, ...)` | `HybridSearchResult` | Combined FTS + vector + recency + priority + graph |
| `await search_reflections_only(query_text, query_vector=None, *, top_k=10, current_cycle=None)` | `HybridSearchResult` | Search restricted to active, unexpired REFLECTION thoughts, ranked by vector similarity and optional cycle recency. Expiry is evaluated against one UTC instant captured for the call; `expires_at <= now` is excluded. It takes no weight: with a provider configured and no `query_vector`, a non-blank query text is embedded, whatever `auto_embed` says. |

`recall`, `search_similar`, `search_fts`, `search_hybrid` and
`search_reflections_only` take `top_k` as an integer from `0` to
`9223372036854775807` (SQLite's largest integer). `top_k=0` returns an empty
result; a value outside that range raises `ValueError` and a `bool` or a
non-integer raises `TypeError`, before any query runs. `search_hybrid` applies
the same check to `fts_top_k` and `vector_top_k`. `ReadOnlyEngrava` forwards to
the store, so the same applies to the calls it exposes.

The complete `search_hybrid` signature is:

```python
async def search_hybrid(
    query_text: str,
    query_vector: list[float] | None = None,
    *,
    top_k: int = 10,
    fts_weight: float | None = None,
    vector_weight: float | None = None,
    recency_weight: float | None = None,
    recency_half_life: int | None = None,
    current_cycle: int | None = None,
    recency_now: str | None = None,
    recency_now_half_life: int | None = None,
    fts_top_k: int = 50,
    vector_top_k: int = 50,
    priority_weight: float | None = None,
    graph_weight: float | None = None,
    graph_edge_decay: float | None = None,
    include_reflections: bool = True,
    reflection_boost: float | None = None,
    thought_type: str | None = None,
    lifecycle_status: str | None = None,
    priority: str | None = None,
    filters: MetadataFilter | None = None,
    visibility: VisibilityQueryFilter | None = None,
    valid_time: ValidTime | None = None,
    thought_visibility: ThoughtVisibility | str | None = None,
    exclude_thought_visibility: ThoughtVisibility | str | None = None,
    collapse_key: str | Sequence[str] | None = None,
    collapse_max_per_unit: int | None = None,
    include_archived: bool = False,
) -> HybridSearchResult: ...
```

`current_cycle` and `recency_now` are mutually exclusive when both are supplied
explicitly. `recency_now_half_life` is measured in seconds and is only used
with `recency_now`: it must then be positive, and without `recency_now` it is
ignored (no error); `recency_half_life` is measured in cognitive cycles.

With `recency_now`, `search_hybrid` and `recall` also judge expiry at that
instant: every `expires_at` comparison of the call treats a thought as expired
when its `expires_at` is at or before `recency_now`, whatever the recency
weight. Without `recency_now` they compare with one host-clock instant read when
the call begins.

> **Archived thoughts are excluded by default.** `recall`, `search_fts`,
> `search_hybrid`, and `search_similar` drop `ARCHIVED` thoughts from the default
> candidate set (the mechanism behind [Forgetting](memory-hygiene.md)). Pass
> `include_archived=True` to re-admit them for one call, or `restore_thought` to
> re-activate a row. `search_reflections_only` remains restricted to active
> reflections and has no archive opt-in. See
> [Search](search.md#archived-thoughts-are-excluded-by-default).
>
> Passing `lifecycle_status="ARCHIVED"` without `include_archived=True` raises
> `ValueError` at argument time, before any query, naming `include_archived=True`
> as the way to search archived rows. With `include_archived=True` it returns
> archived rows only.

##### Scoped & de-fragmented retrieval (keyword-only)

Both `recall` and `search_hybrid` accept the same opt-in keywords for
narrowing and de-duplicating ranked results. Every one defaults to `None` and
the `None` path is byte-identical to an unscoped query.

| Parameter | Type | Description |
|-----------|------|-------------|
| `thought_type` | `str \| None` | Exact-equality filter on the thought's own `thought_type` column, with the same semantics `list_thoughts(thought_type=...)` has. `None` leaves the candidate set unchanged. Applied pre-ranking at every site `filters` reaches (both arms, the query-less fallback, and `CONSOLIDATED_FROM` expansion): an excluded row is never selected, never takes an arm's slot, and is never added by expansion. `AND`-ed with `lifecycle_status` / `priority` and with `filters`, but combined **outside** the metadata predicate's `json_valid` guard: a column-only filter still matches a row whose `metadata` is malformed. |
| `lifecycle_status` | `str \| None` | Exact-equality filter on `lifecycle_status`, with the same pre-ranking semantics as `thought_type`. `"ARCHIVED"` without `include_archived=True` raises `ValueError` (see above). |
| `priority` | `str \| None` | Exact-equality filter on `priority`, with the same pre-ranking semantics as `thought_type`. |
| `filters` | `MetadataFilter \| None` | Metadata scope: an `AND` of typed `FieldPredicate`s over the thought's `metadata`, applied *in-arm* before each arm's candidate limit so it never starves `top_k`. `None` (or an empty filter) leaves the candidate set unchanged. A query refinement, **not** a security boundary. |
| `visibility` | `VisibilityQueryFilter \| None` | Bounded `(visibility IN ... [OR owner = ...])` refinement over `$.visibility` / `$.owner`: the "public-or-mine" pattern. **A query filter, not access control:** it performs no authentication, authorization, or ownership enforcement; the caller can forge `owner`; it is bypassable and must not be used to protect tenant data (use one store per tenant for isolation). |
| `valid_time` | `ValidTime \| None` | A [`ValidTime`](#validtime) predicate over the thought's own `valid_from` / `valid_until`, with the meaning of the MindQL predicate of that name. `None` leaves the candidate set and the SQL unchanged. Applied pre-ranking at every site `filters` reaches (each arm, the query-less window, the graph signal's neighbour fetch and the `CONSOLIDATED_FROM` expansion, which judges a source before its per-reflection cap and counts only passing sources toward the ceiling), so the top-k is filled from the thoughts that pass. `AND`-ed with every other filter. |
| `thought_visibility` | `ThoughtVisibility \| str \| None` | Filter on the thought's own `visibility` **column**, with the semantics of `list_thoughts(visibility=...)`. A string is validated against `ThoughtVisibility`; an unknown one raises `ValueError` at argument time, before any query. **Not** the `visibility` filter above, which reads `$.visibility` and `$.owner` from `metadata`. Pre-ranking, like `valid_time`. |
| `exclude_thought_visibility` | `ThoughtVisibility \| str \| None` | Exclusion on the `visibility` column, with the semantics of `list_thoughts(exclude_visibility=...)`, the same type and validation as `thought_visibility`, and the same pre-ranking. |
| `collapse_key` | `str \| Sequence[str] \| None` | Opt-in de-fragmentation unit key: a single metadata path (`"$.session_id"`) or an ordered sequence forming a composite key. When set, only the single best-ranked row per caller-defined unit reaches the result and the freed slots backfill deeper distinct units. A **presentation / de-dup convenience, not a filter and not isolation.** The collapse step mutates no score, but *setting* `collapse_key` widens the internal candidate pool, which can rescale the min-max-normalized keyword scores and shift order among units; only `collapse_key=None` leaves the path byte-identical. A missing/malformed key -> the row is its own unit, never collapsed. |
| `collapse_max_per_unit` | `int \| None` | Opt-in intra-unit retention depth for `collapse_key`. `None` (default) keeps one best row per unit; an integer `>= 1` keeps up to that many highest-ranked members of a unit and lets the freed slots backfill deeper distinct units. Only effective together with `collapse_key`; a value `< 1` is rejected. |

```python
from engrava import MetadataFilter, VisibilityQueryFilter
from engrava import FieldOp, FieldPredicate

# Scope recall to one session's memories, keep only "public" or my own rows,
# and collapse per-turn fragments to one best row each.
result = await store.recall(
    "remote work trade-offs",
    top_k=10,
    filters=MetadataFilter([FieldPredicate("$.session_id", FieldOp.EQ, "sess-42")]),
    visibility=VisibilityQueryFilter(frozenset({"public"}), owner="alice"),
    collapse_key="$.session_turn",
    collapse_max_per_unit=2,   # keep up to 2 rows per turn instead of 1
)
```

#### Metrics & maintenance

| Method | Returns | Description |
|--------|---------|-------------|
| `await metrics()` | `EngravaMetrics` | Snapshot of thought/edge counts, storage, search-latency percentiles, and embedding coverage (`embeddings`: how many of the thoughts that should own a vector do, and the model the store recorded for them; see [Observability](observability.md)) |
| `await max_cycle()` | `int` | Cognitive-cycle high-water mark across `thought.updated_cycle` and `edge.created_cycle`; returns `0` for an empty store |
| `await cleanup_expired(now=None, *, exclude_id=None)` | `CleanupResult` | Archive or delete thoughts past their `expires_at`. A call that opens its own transaction works in batches of 500, each its own committed unit under the write lock (a batch that fails raises and the earlier batches stay); inside your own transaction or `suspend_auto_commit()` window it is one unit. An already archived row keeps its `archived_at_cycle` and `archived_at`. The `CleanupResult` counts the candidates (`expired_count`), the rows actually archived or deleted (`applied_count`) and the rows a trigger refused, which still exist unchanged (`vetoed_count`) |
| `await run_hygiene(*, current_cycle=None, now=None)` | `HygieneResult` | Run one [Forgetting / Memory Hygiene](memory-hygiene.md) pass: archive cold thoughts (reversibly) and, when `auto_gc_enabled`, GC ones past both restore windows. A real run first flushes the access buffer, so a thought read a moment ago counts as accessed; a dry run (`dry_run=True`) writes nothing and drains nothing, and scores the stored rows with the buffered reads laid over them. Raises `RuntimeError` if no policy was supplied; returns an empty result when the supplied policy is disabled. |
| `await derive_existing(thought_id)` | `DeriveResult` | Backfill: run the registered derived-records producer over an already-stored source thought (idempotent for a deterministic producer). Raises `SourceThoughtNotFoundError` if the id is absent. See [Backfilling existing thoughts](extension-hooks.md). |
| `await flush_access_buffer()` | `int` | Persist buffered retrieval-access deltas in one batch (a real `run_hygiene` and `consolidate` call it first, and the store also runs it in the background once the buffer is three quarters full); `last_accessed_at` keeps the later of the stored and the buffered time; returns the number of buffered entries drained (distinct thought ids submitted to the update), not necessarily the number of rows actually updated: an id whose thought was deleted since it was buffered is drained but matches no row |
| `await retire_orphan_reflections()` | `int` | Archive active REFLECTIONs whose entire `CONSOLIDATED_FROM` source set is no longer live: a source is live while it is `ACTIVE` and in the REFLECTION's own scope; one with no resolvable source is retired only if its `source_type` is `DREAMING` (see the [orphan sweep](dreaming.md#orphan-sweep)) |
| `attach_dreaming_extension(extension)` | `None` | Wire a `DreamingConsolidatorProtocol` implementation onto the store so `consolidate()` can run it: the supported alternative to setting the private `_dreaming_extension` attribute directly. A second call replaces whatever was attached before; there is no way to detach through this method. Checks `extension` against the `runtime_checkable` `DreamingConsolidatorProtocol` (which looks for a `run_consolidation` member) and raises `TypeError` if that check fails; it does not check the method's signature or that it is a coroutine function, so a same-named but wrong-shaped one (sync, or a different signature) fails only once `consolidate()` calls it. See [Dreaming](dreaming.md#attaching-a-hand-built-extension-to-a-store). |
| `await consolidate(*, current_cycle=None)` | `ConsolidationResult` | Run the dreaming extension wired by `from_config`, one [scope partition](dreaming.md#one-scope-at-a-time) at a time (`ConsolidationResult.partitions` holds one `PartitionOutcome` per partition that ran); raises `RuntimeError` when dreaming is not enabled and uses `cycle_provider` when no explicit cycle is supplied |
| `await verify_embedding_model()` | `None` | Raise `EmbeddingModelMismatchError` if the stored model lock disagrees with the configured provider |
| `async with store.suppress_access_tracking():` | context manager | Suppress implicit retrieval-access buffering inside the current async task; nestable and concurrency-safe, with no effect when access tracking is disabled. Used by internal maintenance and read-only views so their reads do not inflate the frequency signal. |
| `async with store.suspend_auto_commit():` | context manager | Defer per-call commits so a block of writes commits once; an escaping error attempts rollback. A failed rollback quarantines this store before another writer can enter, preserving the body exception with the rollback error as cause; an interrupt or `CancelledError` the rollback raises itself takes precedence. Short of that, a cancellation of the caller during the rollback replaces an ordinary body error, never a `KeyboardInterrupt` or `SystemExit`. See [Transaction context behavior](error-handling.md#transaction-context-behavior). Holds a task-reentrant lock for its duration: a *different* task's write waits for the window to close rather than joining its transaction; the *same* task's own nested writes (and nested windows) proceed normally. See [Concurrency](concurrency.md#suspend_auto_commit-is-a-real-exclusive-window) |
| `await close()` | `None` | Close the owned connection (only when the store opened it via `from_config`). On a store built with the manual constructor it closes nothing, except that after a quarantine it waits, for at most `close_timeout_seconds`, for the close the quarantine started of your connection, and raises `ConnectionQuarantinedError` if that wait expires. If `close()` raised `ConnectionQuarantinedError`, leave your own connection to quarantine's close; after a cancellation call `close()` again before closing it; otherwise close it after `close()` has returned or raised. See [Graceful shutdown](deployment.md#graceful-shutdown) |

**Read-only health counters** (plain properties, not `await`, not in the metrics
snapshot): `store.fts_match_failure_count` and `store.vector_arm_degradation_count`
are monotonic `int` counters that surface silent, self-healing search-arm
degradations. See [Observability signals](observability.md#observability-signals).

```python
# Bulk ingest: one transaction instead of one commit per write.
async with store.suspend_auto_commit():
    for record in many_records:
        await store.create_thought(record)
# commit happens once on clean exit; any exception rolls the whole block back
```

### `ReadOnlyEngrava`

A composition wrapper that delegates reads to the wrapped store and raises
`ReadOnlyViolationError` on any write. Use it to hand a retrieval-only view of
shared memory to a component that should never mutate it: e.g. a sub-agent or
worker whose job is only to look things up. Delegated reads suppress access
tracking, so they do not stage deferred access-count mutations.

Every application write the store offers raises `ReadOnlyViolationError`,
whether or not a protocol declares it. That includes `invalidate_thought`,
`invalidate_edge`, `run_hygiene`, `backfill_embeddings`, `consolidate`,
`retire_orphan_reflections` and `flush_access_buffer`, each of which takes the
same arguments as on the store. `execute_mindql(query)` works for a read: it runs on the wrapped store like any
other read, with access tracking suppressed. A query whose command is a mutation (`CREATE`, `UPDATE`,
`DELETE` or `INVALIDATE`) raises `ReadOnlyViolationError` naming the command, as the first thing the
view does: before the plan or the `extensions` map is looked at, and before anything reaches the
wrapped store. Passing a non-empty `extensions`
map raises `ReadOnlyViolationError` before anything runs, because extension
handlers are caller code the view cannot vouch for; omitted, `None` and `{}`
are all accepted. `get_thought_versioned(thought_id)` is a read like
`get_thought`: it works through the view with access tracking suppressed, and the
token it returns is for a writable store, because the view rejects every write
that could use it. `get_edge_versioned(edge_id)` and
`get_action_versioned(action_id)` work through the view the same way, as does
`get_thoughts(thought_ids)`, the batch form of `get_thought`. The setup
and ownership methods (`close`, `ensure_schema`, `from_config`,
`verify_embedding_model`, `suspend_auto_commit` and `verify_journal`) are not
part of the view at all.

Every forwarded read accepts exactly the keywords of the store method it
forwards (`search_hybrid(include_reflections=...)`, `get_edges(limit=...)` and the
rest), and a test compares the signatures so they cannot drift. Besides the
protocol's reads, the view forwards `count_thoughts`, `search_reflections_only`,
`consolidated_member_ids`, `consolidated_source_statuses`,
`reflections_consolidated_from`, `thought_exists_by_source` and
`scope_partitions`, plus the two
read-only properties `fts_match_failure_count` and
`vector_arm_degradation_count`. These stay off `EngravaReadProtocol`.
`open_read_only()` yields this view over a read-only store.

The guarantee is **behavioural, not structural**. `ReadOnlyEngrava` implements
the narrower `EngravaReadProtocol`, but also exposes signature-compatible write
methods whose only behaviour is to raise. Because `EngravaCoreProtocol` is a
runtime-checkable structural protocol, those blockers mean
`isinstance(ro, EngravaCoreProtocol)` is also `True`. Use
`EngravaReadProtocol` to type a read capability; do not use the structural core
check as evidence that a value is writable.

```python
from engrava import ReadOnlyEngrava

ro = ReadOnlyEngrava(store)
thought = await ro.get_thought("abc")  # OK
await ro.create_thought(...)           # Raises ReadOnlyViolationError
```

`ReadOnlyEngrava(store)` raises `TypeError` for a store that cannot back the view.
The message names each member of `EngravaReadProtocol` the store lacks and,
separately, a missing `suppress_access_tracking()`; a store that lacks both gets
both named.

### `EngravaManager`

Multi-service database isolation. Each service owns a separate
`<data_dir>/<service_name>.db` file, with its own schema, connection, embedding
configuration, and journal. Service names accepted by `get_store()`,
`service_exists()`, and `delete_service()` must match
`^[a-z][a-z0-9_-]{0,62}$`: start with a lowercase
letter, then use lowercase letters, digits, `_`, or `-`, up to 63 characters.

| Method | Description |
|--------|-------------|
| `await get_store(service_name, *, migrate=True)` | Lazily create/open and initialize a service store on first access. The manager caches the store, so later calls for the same name return the same live instance until `close_all()` or deletion (`migrate` is ignored on a cache hit: the schema state was already decided by whichever call created the cached instance). With the default `migrate=True`, construction calls `ensure_schema()`: a fresh service is bootstrapped and an existing behind one is brought current: this can raise `SchemaVersionError`. Pass `migrate=False` to skip `ensure_schema()` and open the core schema exactly as stored; for a service that does not exist yet this leaves it with no core schema (pair it with a version check first, e.g. via `peek_schema_version()`). **This is not "no schema write at all":** the manager still configures the configured vector backend after construction regardless of `migrate`, and with `vector_backend="sqlite-vec"` that creates the `embedding_vec` virtual table and its supporting shadow tables on first use if they are not already present: independent of `ensure_schema()` and of `migrate`. |
| `await peek_schema_version(service_name)` | Read a service database's stamped `user_version` without opening it through `ensure_schema()`: a plain `PRAGMA` on a throwaway connection, so this call itself can never migrate or refuse anything. Returns `None` when the service has no database file yet. Raises `ConfigError` for an invalid name. Meant to be checked before `get_store(..., migrate=False)`, so a caller can warn, refuse, or proceed on its own terms first. |
| `service_exists(service_name)` | Validate the service name, then check whether its `.db` file exists without opening or creating it. Raises `ConfigError` for an invalid name. |
| `await list_services()` | Scan `data_dir` for `.db` files and return their stems in sorted order; returns `[]` when the directory does not exist. |
| `await delete_service(service_name)` | Close and evict a cached store, then delete its `.db`, `.db-wal`, and `.db-shm` files. Raises `FileNotFoundError` when the main database file does not exist. This permanently deletes that service's data. |
| `await close_all()` | Close all cached connections and clear the cache; idempotent. Database files remain on disk, and a later `get_store()` opens a fresh store instance. Async context-manager exit calls this method. |

```python
from pathlib import Path

from engrava import EngravaManager

async with EngravaManager(data_dir=Path("./data")) as mgr:
    store = await mgr.get_store("my-service")
    assert mgr.service_exists("my-service")
    print(await mgr.list_services())  # ["my-service"]

# The context manager has closed its cached connections, but the database
# remains. Delete is a separate, destructive operation:
async with EngravaManager(data_dir=Path("./data")) as mgr:
    await mgr.delete_service("my-service")
```

## Domain Models

All models are **frozen** Pydantic objects. For `ThoughtRecord`, use
`thought.evolve(...)` when changing lifecycle or temporal fields: it validates
lifecycle transitions, preserves `created_at` immutability, refreshes
`updated_at` unless supplied explicitly, and revalidates the complete record.
Likewise, `ActionRecord.evolve(...)` validates action-status transitions.

`evolve(...)` on a `ThoughtRecord` or an `ActionRecord` raises `ValueError` for a
keyword that is not a field of the model (`thought.evolve(essnce="x")`), before
it builds anything. The message names every such keyword, sorted. An input alias
is not a field name and is refused too, as in `update_thought`.

Pydantic's `model_copy(update={...})` does **not** validate its update payload.
Reserve it for trusted, already-validated changes to fields on which no domain
invariant depends (or use `model_copy()` without `update` for an unchanged
copy). Do not use it for `ThoughtRecord` lifecycle or timestamp changes.

### `ThoughtRecord`

| Field | Type | Description |
|-------|------|-------------|
| `thought_id` | `str` | UUID primary key |
| `thought_type` | `ThoughtType` | Classification |
| `essence` | `str` | Short summary (1-200 chars) |
| `content` | `str` | Full text |
| `priority` | `Priority` | P1-P4 |
| `lifecycle_status` | `LifecycleStatus` | State machine status |
| `created_cycle` | `int` | Creation cycle number |
| `updated_cycle` | `int` | Last update cycle |
| `source` | `str` | Origin identifier |
| `confidence` | `float \| None` | Confidence score |
| `embedding_ref` | `str \| None` | Embedding ID reference |
| `source_type` | `KnowledgeSource` | Knowledge provenance |
| `confirmation_count` | `int` | Experience confirmations. Engine-owned: a deduplication hit or a `confirm_thought()` call records a confirmation in it, and `update_thought()` refuses it |
| `consolidated_from` | `list[str] \| None` | Source thought IDs if consolidated |
| `visibility` | `ThoughtVisibility` | Access scope |
| `access_count` | `int` | Times explicitly accessed |
| `action_outcome_score` | `float \| None` | Mean outcome value (`[0.0, 1.0]`) over the thought's terminal linked actions; `None` when it has none. Maintained by the store when a linked action reaches a terminal state |
| `last_accessed_at` | `str \| None` | ISO-8601 datetime of last access |
| `created_at` | `str \| None` | ISO-8601 datetime when persisted |
| `updated_at` | `str \| None` | ISO-8601 datetime of last mutation |
| `expires_at` | `str \| None` | ISO-8601 datetime when the thought expires (TTL) |
| `valid_from` | `str \| None` | ISO-8601 start of the fact's real-world *valid time* (open lower bound when `None`); see [Bi-temporal Model](bitemporal.md) |
| `valid_until` | `str \| None` | ISO-8601 end of *valid time*, **exclusive** (open upper bound when `None`); see [Bi-temporal Model](bitemporal.md) |
| `metadata` | `dict[str, MetadataValue]` | Caller-supplied structured attributes (default `{}`) |
| `provenance` | `ProvenanceContext \| None` | Optional bounded write-time provenance; an untrusted query hint, never identity or authorization |
| `pinned` | `bool` | Hard keep-intent for Memory Hygiene; pinned thoughts are never auto-archived or auto-GC'd (default `False`) |
| `archived_at_cycle` | `int \| None` | Cognitive cycle stamped by hygiene archival and cleared by `restore_thought`; gates cycle-based GC eligibility. A generic `update_thought(lifecycle_status=ARCHIVED)` call leaves a previously-set value in place instead of refreshing or clearing it, so a non-null value is not by itself proof this archival episode was hygiene's |
| `archived_at` | `str \| None` | UTC ISO-8601 instant stamped by hygiene archival and cleared by `restore_thought`; gates wall-clock GC eligibility, with the same caveat as `archived_at_cycle` above for a generic lifecycle write |

#### `metadata` field

`MetadataValue = str | int | float | bool | None | dict[str, MetadataValue]`:
leaf values must be JSON-serializable scalars; nested `dict` values are
accepted for structured namespaces (e.g.
`metadata["source"] = {"is_self": True, "confidence": "high"}`). Lists,
tuples, and other rich containers are rejected at the `create_thought` /
`update_thought` boundaries with a `ValueError`.

Conventional keys (recommended, **not enforced**: callers decide what
to populate):

| Key | Type | Purpose | Example |
|-----|------|---------|---------|
| `role` | `str` | Conversation role | `"user"`, `"assistant"`, `"system"` |
| `lang` | `str` | Content language (ISO 639-1) | `"en"`, `"pl"`, `"ja"` |
| `content_type` | `str` | Content category | `"natural_language"`, `"code"`, `"speech"` |
| `session_id` | `str` | External session reference | UUID, business ID |
| `turn_index` | `int` | Turn position within a session | `0`, `1`, `2` |
| `speaker` | `str` | Named speaker (multi-party) | `"Alice"`, `"Customer"` |

```python
await store.create_thought(
    ThoughtRecord(
        thought_id="...",
        thought_type=ThoughtType.OBSERVATION,
        essence="...",
        content="...",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="ingest",
        metadata={"role": "user", "lang": "en", "turn_index": 5},
    ),
)
```

**Size limits.** Serialized payloads above ~4 KiB emit a `WARNING` log;
payloads above ~64 KiB are rejected with `ValueError`.  If the data is
genuinely large (e.g. transcripts, structured documents), store it in
`content` or via an external reference rather than in `metadata`.

**Persistence.** Stored as a `metadata_json TEXT NOT NULL DEFAULT '{}'`
column on the `thought` table since `user_version = 11`.  JSON1
extension is recommended for filtering queries (`json_extract(metadata_json, '$.role')`).

### `Versioned` and `RevisionToken`

`get_thought_versioned()` returns a `Versioned[ThoughtRecord]`: a frozen, slotted,
generic dataclass with two fields.

| Field | Type | Description |
|-------|------|-------------|
| `record` | `ThoughtRecord` | The record, exactly as `get_thought()` returns it |
| `token` | `RevisionToken` | The token for the stored row the record was read from |

`get_edge_versioned()` and `get_action_versioned()` return a `Versioned[EdgeRecord]`
and a `Versioned[ActionRecord]` in the same shape; their `record` is the one
`get_edges()` or `get_actions()` returns for that row.

`RevisionToken` is a `NewType` of `str`: an opaque string that names one version of
one thought, edge or action and the database's restore epoch. Pass it back, unchanged, as
`expected_revision`. Do not parse it, compare it or build one; its encoding belongs
to the engine and may change in a later release. The token is not a field of any
domain model, so a record's `model_dump()`, equality and serialization are the same
with or without one. See [the caller-held token](concurrency.md#the-caller-held-token).

### `EdgeRecord`

| Field | Type | Description |
|-------|------|-------------|
| `edge_id` | `str` | UUID primary key |
| `from_thought_id` | `str` | Source thought |
| `to_thought_id` | `str` | Target thought |
| `edge_type` | `EdgeType` | Relationship type |
| `weight` | `float` | Strength (0.0-1.0) |
| `created_cycle` | `int` | Creation cycle |
| `source` | `KnowledgeSource` | Provenance (default `EXPERIENCE`) |
| `decay_multiplier` | `float` | Decay rate multiplier (default `1.0`) |
| `valid_from` | `str \| None` | ISO-8601 start of the edge's real-world *valid time* (open lower bound when `None`); see [Bi-temporal Model](bitemporal.md) |
| `valid_until` | `str \| None` | ISO-8601 end of *valid time*, **exclusive** (open upper bound when `None`); see [Bi-temporal Model](bitemporal.md) |
| `metadata` | `dict[str, MetadataValue]` | Caller-supplied structured attributes (default `{}`); see the [`metadata` field](#metadata-field-edges) note below |

An edge of type `SUPERSEDES` runs from a successor to the thought it replaced and
is written by `supersede_thought()`. It is an ordinary edge: `update_edge()` and
`delete_edge()` can change or remove it, and the rule that a thought has at most
one successor holds only while callers leave lineage edges alone. It gives no
[graph boost](search.md#graph-aware-ranking).

#### `metadata` field (edges)

Edges carry the **same** generic `metadata` field as thoughts:
`dict[str, MetadataValue]`, default `{}`, with the identical value domain
(`str | int | float | bool | None | dict[str, MetadataValue]`; lists and
non-finite floats such as `NaN` / `Infinity` are rejected) and the same
~4 KiB warn / ~64 KiB hard-reject size limits. It is validated at the
`create_edge` / `update_edge` boundaries with a `ValueError`.

Unlike thought metadata, edge metadata keys carry **no reserved meaning and
no conventional-key table**: the field is a purely generic carrier. Engrava
assigns no domain semantics to any key, applies no metadata-driven ranking,
enforces no vocabulary, and makes no compatibility guarantee about key names,
so do **not** treat any key as "well-known". Engrava's own edge creators
(dreaming, derived records) write an empty `{}`.

**Filtering.** `list_edges(filters=...)` accepts a typed `MetadataFilter` (an
`AND` of `FieldPredicate`s over the edge `metadata`) reusing the exact
machinery that backs thought-metadata filtering: operators `EQ` and `IN` only,
the restricted `$` / `$.key` / `$[0]` JSONPath grammar, and a 250-predicate
cap. An edge whose stored metadata is malformed JSON never matches a non-empty
filter. This is a query refinement, **not** a security boundary.

```python
from engrava import EdgeType
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter

supports = await store.list_edges(
    edge_type=EdgeType.ASSOCIATED,
    filters=MetadataFilter([FieldPredicate("$.subtype", FieldOp.EQ, "supports")]),
)
```

**Filtering by endpoint.** `list_edges(endpoint_filters=...)` takes the same
kind of `MetadataFilter`, but applies it to **both endpoints' own metadata**
instead of the edge's: an edge is kept only when the source thought and the
target thought both exist and each one's `metadata` matches the predicate.
An edge with only one matching endpoint, or with an endpoint that resolves no
thought at all, is excluded. Only the endpoint's metadata is consulted; its
expiry, lifecycle and visibility are not.

```python
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter

scoped = await store.list_edges(
    endpoint_filters=MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "team-a")]),
)
```

**Persistence.** Stored as a `metadata_json TEXT NOT NULL DEFAULT '{}'` column
on the `edge` table since `user_version = 19`.

### `EmbeddingRecord`

| Field | Type | Description |
|-------|------|-------------|
| `embedding_id` | `str` | UUID primary key |
| `owner_type` | `str` | Owning entity type (currently `"THOUGHT"`) |
| `owner_id` | `str` | Owning record ID (the thought ID) |
| `model_name` | `str` | Embedding model identifier |
| `dimension` | `int` | Vector dimensionality |
| `vector_blob` | `bytes` | Serialized vector (packed floats) |
| `created_at` | `str` | ISO-8601 creation timestamp |

### `EmbeddingBackfillResult`

| Field | Type | Description |
|-------|------|-------------|
| `embedded` | `list[str]` | IDs of the thoughts the run stored a vector for, in the order stored |
| `failed` | `dict[str, str]` | For each thought the run tried and could not embed, its ID mapped to the name of the error's class. A skip at the check before the store adds nothing to `embedded` or `failed` |
| `remaining` | `int` | Eligible thoughts still missing a vector, counted afresh once the run is over; a thought deleted, embedded or made ineligible meanwhile is not counted |

### `ActionRecord`

Records an action the agent took (a tool call, a message, ...), linked to the
thought that prompted it, with execution and verification state.

| Field | Type | Description |
|-------|------|-------------|
| `action_id` | `str` | UUID primary key |
| `source_thought_id` | `str` | The thought this action originated from |
| `action_type` | `ActionType` | Action classification |
| `intent` | `str` | Description of intent (min length 1) |
| `status` | `ActionStatus` | Current execution status |
| `verification_status` | `VerificationStatus` | Verification state |
| `raw_metrics_json` | `str \| None` | Optional ground-truth facts for verification |

**Store methods** (on `SqliteEngravaCore`):

| Method | Returns | Description |
|--------|---------|-------------|
| `await create_action(action)` | `ActionRecord` | Persist an `ActionRecord` |
| `await update_action(action_id, *, status=None, verification_status=None, expected_revision=None)` | `ActionRecord` | Advance a stored action's `status` and/or `verification_status`. Validates the transition when `status` changes (illegal jump raises `InvalidTransitionError`); a verification-only update is allowed even on a terminal action. Raises `ActionNotFoundError` when the id is unknown at the initial read. A supplied value equal to the stored one is a no-op (no write, so without `expected_revision` it cannot go stale). On a real change, raises `StaleDataError` if the guarded write matches no row: another guarded write bumped `revision` in between, or deleted the row (see [Concurrency](concurrency.md#optimistic-concurrency-and-staledataerror)). With `expected_revision` (a token from `get_action_versioned`), the update is also refused with `StaleDataError` if the action's `revision` moved, or `engrava restore` completed, since that read. That check comes right after the read of the action, before the no-op short-circuit, so a stale token is refused even for a no-op; a current token on a no-op returns the stored action and writes nothing. A token that cannot belong to this call raises `InvalidRevisionTokenError` before anything is read (see [the caller-held token](concurrency.md#the-caller-held-token)) |
| `await get_action_versioned(action_id)` | `Versioned[ActionRecord] \| None` | Retrieve one action by ID together with a `RevisionToken` for the version read; `None` if not found. The record is the one `get_actions` returns for it (no hook runs and no access is buffered, like every action read). Pass the token back as `expected_revision` to `update_action` (see [the caller-held token](concurrency.md#the-caller-held-token)). Raises `MalformedRestoreEpochError` if the action exists and the database's stored restore epoch is not a non-negative integer |
| `await get_actions(thought_id)` | `list[ActionRecord]` | Actions linked to a thought |

`ActionStatus` is a state machine: `PLANNED -> EXECUTING -> CONFIRMED` / `FAILED`,
and `PLANNED -> BLOCKED -> PLANNED`. `can_transition_to(...)` / `evolve(...)`
enforce valid transitions on the in-memory record, and `update_action(...)`
enforces the same transitions when advancing the **stored** action (an illegal
change raises `InvalidTransitionError`).

When a linked action reaches a terminal state (`CONFIRMED` / `FAILED`), the
source thought's `action_outcome_score`, the mean outcome value over its
terminal actions (`None` when it has none), is recomputed. That score is also
read by the optional `action_outcome` dreaming signal and by Memory Hygiene's
usage-history gate and scoring path.

The per-action value is exact and depends on both terminal execution status and
verification:

| Action status | Verification status | Outcome value |
|---------------|---------------------|---------------|
| `FAILED` | Any | `0.0` |
| `CONFIRMED` | `CONFIRMED` | `1.0` |
| `CONFIRMED` | `FAILED` | `0.0` |
| `CONFIRMED` | `PENDING`, `PARTIAL`, or `UNVERIFIABLE` | `0.5` |
| `PLANNED`, `EXECUTING`, or `BLOCKED` | Any | Excluded (outcome undecided) |

`action_outcome_score` is the arithmetic mean of those values across terminal
actions only. It remains `None` when a thought has no terminal action.

```python
import uuid
from engrava import ActionRecord, ActionType, ActionStatus, VerificationStatus

action = ActionRecord(
    action_id=str(uuid.uuid4()),
    source_thought_id=prompting_thought_id,
    action_type=ActionType.TOOL_CALL,
    intent="search the web for flight prices",
    status=ActionStatus.PLANNED,
    verification_status=VerificationStatus.PENDING,
)
await store.create_action(action)

# advance the STORED action through its lifecycle (journaled; validates each
# transition). A terminal status recomputes the source thought's outcome score:
await store.update_action(action.action_id, status=ActionStatus.EXECUTING)
await store.update_action(action.action_id, status=ActionStatus.CONFIRMED)
# verification can still advance while the status stays terminal:
await store.update_action(
    action.action_id, verification_status=VerificationStatus.CONFIRMED
)

actions = await store.get_actions(prompting_thought_id)
```

### `ValidTime`

A frozen value that names a valid-time predicate over a thought's `valid_from` /
`valid_until`, for the `valid_time` keyword of `search_hybrid`, `recall`,
`list_thoughts` and `count_thoughts` (and `ReadOnlyEngrava` and
`EngravaReadProtocol`, which carry the same keyword). Exported from `engrava`;
it lives in `engrava.domain.models.filters`. Each constructor carries the
semantics of the MindQL predicate of the same name, open bounds and the exclusive
upper bound included (see [The Bi-temporal Model](bitemporal.md#the-same-predicates-on-search-and-listing)).

| Constructor | MindQL | Matches a thought when its interval... |
|---|---|---|
| `ValidTime.at(instant)` | `valid_at` | contains `instant` |
| `ValidTime.within(start, end)` | `valid_within` | overlaps the half-open window `[start, end)` |
| `ValidTime.between(start, end)` | `valid_between` | lies inside the closed range `[start, end]` (both bounds set) |

| Field | Type | Description |
|-------|------|-------------|
| `kind` | `ValidTimeKind` | `AT`, `WITHIN` or `BETWEEN` (the enum is in `engrava.domain.models.filters`) |
| `start` | `str` | The instant, or the lower bound, in the canonical UTC form the store keeps |
| `end` | `str \| None` | The upper bound; `None` for `at` |

Timestamps are ISO-8601 strings: a value with no offset is read as UTC, an
offset-aware value is converted to UTC, and two spellings of one instant build
equal values. A string that is not ISO-8601 raises `ValueError`, and so does
`within` or `between` with `start` after `end` (MindQL accepts a reversed
window; the API call does not). Equal bounds are accepted. A non-string raises
`TypeError`.

```python
from engrava import ValidTime

on_the_day = ValidTime.at("2026-03-15T00:00:00+00:00")
first_quarter = ValidTime.within("2026-01-01", "2026-04-01")
lifetime = ValidTime.between("2026-01-01", "2026-12-31")

rows = await store.list_thoughts(valid_time=on_the_day)
hits = await store.search_hybrid("where does the user live", valid_time=first_quarter)
inside = await store.count_thoughts(valid_time=lifetime)
```

### `HybridSearchResult`

A frozen container of ranked results plus backend diagnostics. It is **not** a
per-result object with score breakdowns.

| Field | Type | Description |
|-------|------|-------------|
| `results` | `list[tuple[str, float]]` | Ranked `(thought_id, combined_score)`, highest first |
| `backends_used` | `frozenset[str]` | Backends/signals available or applicable to the query (e.g. `"fts5"`, `"vector"`, `"graph_expansion"`); a backend may appear even when it returned no rows |
| `reflections_evicted` | `int` | Number of REFLECTION rows removed from the final top-K window by `reflection_topk_cap` and backfilled with non-reflections (default `0`) |

```python
result = await store.search_hybrid("query text", top_k=5)
records = await store.get_thoughts([thought_id for thought_id, _ in result.results])
for (thought_id, score), record in zip(result.results, records, strict=True):
    ...
```

### `SupersessionResult`

A frozen dataclass returned by `supersede_thought()`: what the call wrote.

| Field | Type | Description |
|-------|------|-------------|
| `predecessor` | `ThoughtRecord` | The replaced thought as stored after the call; its `valid_until` is the instant |
| `successor` | `ThoughtRecord` | The new thought, with `valid_from` set to the instant; the record `create_thought()` would return for the same insert |
| `lineage` | `EdgeRecord` | The `SUPERSEDES` edge from the successor to the predecessor |

### Forgetting (Memory Hygiene) types

Configured under `hygiene_policy` and returned by
[`run_hygiene`](#metrics--maintenance): see [Memory Hygiene](memory-hygiene.md)
and [Configuration: `hygiene_policy`](configuration.md#hygiene_policy).

| Type | Kind | Key fields |
|------|------|------------|
| `HygienePolicyConfig` | config | `enabled`, `eviction_threshold`, `protected_priorities`, `signal_weights`, `auto_gc_enabled`, `gc_min_archive_age_cycles`, `gc_restore_window_seconds`, `min_inactivity_age_seconds`, `max_evictions_per_run`, `dry_run` |
| `HygieneResult` | result | `archived_count`, `gc_count`, `candidates_evaluated`, `dry_run`, `would_evict`, `flat_signals` |
| `EvictionReason` | audit record | `thought_id`, `keep_score`, `eviction_score`, `decay_multiplier`, `threshold`, `signals`, `mechanism` (always `"hygiene"`) |

## Metadata Helpers

Three exported helpers build the structured `metadata` dict that pins a
thought's origin (self vs external, source id, language). They are pure
functions (same arguments always return an equal dict), and you are free to
pass a literal dict instead; the helpers exist to remove typo-driven shape
mismatches at the call site.

| Helper | Signature | Use for |
|--------|-----------|---------|
| `percept` | `percept(*, is_self=False, source_id=None, label=None, confidence="high", lang="en")` | Input arriving from outside (user message, document) |
| `utterance` | `utterance(*, lang="en")` | The agent's own output sent to the world |
| `thought` | `thought(*, lang="en")` | The agent's internal cognition (reflection, plan) |

```python
from engrava import percept

metadata = percept(source_id="user-1", label="user")
# -> {'perspective': 'percept',
#     'source': {'is_self': False, 'confidence': 'high', 'id': 'user-1', 'label': 'user'},
#     'lang': 'en', 'content_type': 'natural_language'}
```

Pass the returned dict as `ThoughtRecord(..., metadata=...)`.

## Enums

All enums are `StrEnum`: JSON-serializable and stored as strings.

| Enum | Values |
|------|--------|
| `ThoughtType` | `TASK`, `OBSERVATION`, `BELIEF`, `REFLECTION`, `OUTPUT_DRAFT`, `NOTE` |
| `Priority` | `P1`, `P2`, `P3`, `P4` (P1 highest) |
| `LifecycleStatus` | `CREATED`, `ACTIVE`, `DONE`, `ARCHIVED`: allowed transitions are `CREATED -> ACTIVE`, `ACTIVE -> DONE`, `ACTIVE -> ARCHIVED` (direct, without passing through `DONE`), `DONE -> ARCHIVED`, and the reverse `ARCHIVED -> ACTIVE` |
| `EdgeType` | `ASSOCIATED`, `DEPENDS_ON`, `DERIVED_FROM`, `MESSAGE_OF`, `BRIDGE`, `CONSOLIDATED_FROM`, `CONTESTED_BY`, `SUPERSEDES` |
| `ActionType` | `CLI_OUTPUT`, `TOOL_CALL`, `MESSAGE`, `STATE_UPDATE` |
| `ActionStatus` | `PLANNED`, `EXECUTING`, `CONFIRMED`, `FAILED`, `BLOCKED` |
| `ThoughtVisibility` | member names `PRIVATE`, `SELECTIVE`, `PUBLIC`: **stored values are lowercase** (`"private"`, `"selective"`, `"public"`) |
| `KnowledgeSource` | `EXPERIENCE`, `SEEDED_LLM`, `DISTILLED_LLM`, `DREAMING` |
| `VerificationStatus` | `PENDING`, `CONFIRMED`, `PARTIAL`, `FAILED`, `UNVERIFIABLE` |
| `SplitMode` | `PARAGRAPH`, `FIXED_WINDOW`: the `StructuralSplitProducer` split strategy (see [Structural split modes](extension-hooks.md#1a5-split-modes-structuralsplitproducer)) |

## Exceptions

The table below defines the public types. For operational retry, repair, and
store-replacement guidance, see [Error handling and recovery](error-handling.md).

| Exception | Base | Description |
|-----------|------|-------------|
| `EngravaError` | `Exception` | Base for every engrava error except `ConfigError` and `MalformedRestoreEpochError`, which derive from `ValueError`, and `MindQLParseError`, which derives from `Exception` |
| `ThoughtNotFoundError` | `EngravaError` | Thought ID not found |
| `EdgeNotFoundError` | `EngravaError`, `ValueError` | Edge ID not found: raised by `update_edge` and `invalidate_edge`; carries the failing `edge_id`. It is also a `ValueError`, so a handler written for the bare `ValueError` catches it too. A malformed `valid_until` still raises a plain `ValueError`. `delete_edge` does not raise it: a missing id returns `False`, or raises `StaleDataError` with `expected_revision` |
| `CorruptRecordError` | `EngravaError` | A stored thought or edge whose `metadata_json` or `provenance` cannot become its record, or a journal entry `get_entries()` cannot read (for example a damaged file). Carries `record_kind` (`"thought"`, `"edge"` or `"journal_entry"`, or `None` when a raw reader cannot tell), `record_id`, `columns`, `cause_types` and `repair_blocked`; its message is a fixed template of those fields and never holds the stored text. Raised by every read that hydrates the row and every write that reads it to change it, other than a repair and the exceptions listed there; see [A damaged stored record](error-handling.md#a-damaged-stored-record) |
| `StaleDataError` | `EngravaError` | The guarded update matched no row: another guarded write bumped the row's `revision`, or deleted the row, before this write. Raised by `update_thought` / `restore_thought` / `invalidate_thought` / `supersede_thought` / `update_edge` / `invalidate_edge` / `update_action` (on a real change) / `upsert_by_hash`. With `expected_revision` it also means your token is stale: the row's `revision` moved, or `engrava restore` completed, since the versioned read (`get_thought_versioned`, `get_edge_versioned` or `get_action_versioned`) that issued it, a call that changes nothing included. `delete_thought` and `delete_edge` raise it only with `expected_revision`: the row is gone, its `revision` moved, or `engrava restore` completed since the read, and nothing is deleted. Nothing of the update was applied. Not a general staleness check (see [Concurrency](concurrency.md#optimistic-concurrency-and-staledataerror)) |
| `SupersessionError` | `EngravaError`, `ValueError` | `supersede_thought()` refused the call before writing anything. `reason` says why, and the checks run in this order, on the successor as `prepare_thought_for_insert` returned it: `self_supersession` (the successor has the predecessor's id); `predecessor_superseded` (a `SUPERSEDES` edge already points at the predecessor, whatever its instant, so a chain cannot branch); `predecessor_closed` (the predecessor's `valid_until` is set and at or before the instant; a later one is not a refusal, it is moved back to the instant); `instant_before_start` (the instant is before the predecessor's `valid_from`); `successor_valid_from_mismatch` (the successor carries a `valid_from` that is not the instant); `successor_interval_inverted` (the successor's `valid_until` is before the instant); `successor_exists` (a thought with the successor's id is stored). Carries `reason`, `predecessor_id` and `successor_id`, and pickles. A missing predecessor raises `ThoughtNotFoundError` and a stale token `StaleDataError` instead |
| `InvalidTransitionError` | `EngravaError` | Invalid lifecycle or action status transition |
| `ReferentialIntegrityError` | `EngravaError` | `create_edge` named an endpoint (`from_thought_id` or `to_thought_id`) that is not an existing thought |
| `DuplicateEdgeError` | `EngravaError` | The directed `(from_thought_id, to_thought_id, edge_type)` relationship already exists |
| `ReadOnlyViolationError` | `EngravaError` | Write attempt on read-only store |
| `ReadOnlyOpenError` | `EngravaError` | `open_read_only()` refused the open on purpose: the database file does not exist (a read-only open never creates one), or the database is in WAL mode in a directory this process cannot write with no writer holding it open, so SQLite cannot create the shared-memory file (`-shm`) a reader needs. The message names the cause and, for the second case, the ways out (make the directory writable, open while the writing application holds the database open, or switch the database to the rollback journal); the original `sqlite3` error is chained as `__cause__`. The open never falls back to `immutable=1`, which takes no locks and reads inconsistently once a writer appears |
| `EngineOwnedFieldError` | `EngravaError` | `update_thought` or `update_edge` was called with an engine-owned field: `confirmation_count`, `access_count`, `last_accessed_at` or `action_outcome_score`. Raised before anything is read or written, whatever the value, so nothing changes. Carries `entity_type` (`"ThoughtRecord"` or `"EdgeRecord"`) and `fields`, the sorted tuple of the engine-owned names the call passed. Recover by dropping those fields from the call; use `confirm_thought()` to record a confirmation |
| `MalformedRestoreEpochError` | `ValueError` | The database's stored restore epoch (the `restore_epoch` row of `_metadata`) is not a non-negative integer, so it cannot be trusted to tell a restore from no restore. Raised by `get_thought_versioned`, `get_edge_versioned` and `get_action_versioned` when the row exists, and by `update_thought` / `restore_thought` / `invalidate_thought` / `upsert_by_hash` / `supersede_thought` / `update_edge` / `invalidate_edge` / `update_action` when `expected_revision` is given, and by `delete_thought` / `delete_edge` when `expected_revision` is given, at their initial read (a value that turns malformed after it raises `StaleDataError`). The `engrava restore` CLI command does not raise this class: it reports a corrupt epoch as a CLI error (exit `1`). The database is corrupt, not the call: it is not a caller error and retrying does not help. Correct the row to the highest epoch the database has reached, as the message says |
| `InvalidRevisionTokenError` | `EngravaError` | An `expected_revision` token cannot belong to the call: it is malformed, has an unknown version prefix, or was issued for another entity type or another id. A mistake in the call's arguments, raised before anything is read or written (in `upsert_by_hash`, after the content-hash probe, with nothing written); a well-formed token that is out of date raises `StaleDataError` instead. Carries `reason`. Recover by passing the unchanged token a versioned read of the same entity returned |
| `EmbeddingModelMismatchError` | `EngravaError` | The embedding identity (model name, dimension, document-prefix fingerprint) supplied to a write or to `verify_embedding_model()` disagrees with the identity already stored for the corpus. The identity comes from the configured provider; for `store_embedding()` the model name and dimension come from the `model_name` and vector passed in, while the document-prefix fingerprint still comes from the configured provider, so with a prefixed provider the identity is assembled from both, and the error can fire with no provider configured. Raised when an embedding is stored (`store_embedding`, including the auto-embed path) and by `verify_embedding_model()`. The identity is compared on every embedding write and on every `verify_embedding_model()` call, not only the first: a later write on the same store instance with a different model name, dimension, or document-prefix raises `EmbeddingModelMismatchError` instead of being silently accepted (see [Known Limitations](known-limitations.md#embedding-dimension-consistency)), except a write tagged with the internal `dreaming-centroid` sentinel model name (a REFLECTION centroid, not a configured provider's output), which skips the comparison entirely. A first `store_embedding()` call whose own write then fails locks nothing: the identity commits only together with that write actually landing, so a corrected retry is never refused by an identity a failed first call left behind. The `engrava restore` CLI command does not raise this class: it reports a snapshot/target model mismatch as a CLI error (exit `1`) that names the restore flags which repair the state it reports. There is no in-place migration: use the matching provider, or move the data by taking a snapshot and restoring it with `engrava restore --clear --re-embed` into a database configured with the new provider (see [Troubleshooting](troubleshooting.md#embeddingmodelmismatcherror-when-opening-an-existing-database)) |
| `EmbeddingProviderContractError` | `EngravaError` | A configured embedding provider does not expose `dimension`, a required `EmbeddingProviderProtocol` member. Carries `provider_class` / `member`. Raised where the core reads the member (vector search, `verify_embedding_model`), never at construction. A provider that has the property and fails inside it raises its own exception instead. Also raised by `bulk_store()` when a provider's batch call returns a different number of vectors than texts: it then carries `expected_count` / `returned_count`, and `member` names the batch method (`embed_batch` or `embed_document_batch`) |
| `EmbeddingDimensionUnknownError` | `EngravaError`, `RuntimeError` | A provider's `dimension` raised because the provider does not know it yet: the built-in Ollama, OpenAI-compatible and Hugging Face providers built without a `dimension` raise it until their first embedding. A signal, not a fault: opening a store and `store_embedding()` treat it as no declared dimension, and vector search raises it (it is a `RuntimeError` too, so an `except RuntimeError` around the property keeps working). A custom provider whose `dimension` is not known before its first embedding should raise it |
| `EmbeddingGenerationError` | `EngravaError` | Auto-embed failed under `require_embedding=True`; carries the failing `thought_id`. If the call does not own the outermost transaction (nested inside the caller's own `suspend_auto_commit()` window), nothing is durable yet, on any path: the outermost window's exit decides, so a caller that catches this and exits that window cleanly commits everything inserted so far, single item or the whole batch alike (not a prefix, since this error only fires after the whole batch is already inserted, see `bulk_store` above), while an uncaught failure rolls it back. If the call does own the outermost transaction, the path decides: `create_thought`/`update_thought` have already committed by the time this fires, so the failure cannot undo them; a standalone `bulk_store` instead wraps the whole batch's inserts and trailing embed call in one transaction, so this failure rolls the whole batch back regardless (including this thought), so nothing is persisted. What is left behind is path-specific and only meaningful for whatever actually committed: `create_thought` leaves no embedding row at all; `update_thought` leaves any embedding the row already had in place: if the update committed, that embedding is now stale against the new content, and the row is still findable by vector search against that outdated vector; if the row had no embedding before, it still has none, and remains unfindable by vector search; if the update instead rolled back (only possible when this call is nested inside a caller's own window and the caller lets the failure escape it), the durable state reverts to whatever existed when that outermost window opened, not merely to what this call itself started from: an earlier write to the same thought inside the same window is undone right along with it; if the thought was created inside that same window, it no longer exists at all afterward; if it already existed before the window opened, it reverts to that pre-window state, and the retained embedding matches it only if it already did: an earlier update on the same thought, before this window ever opened, whose own re-embed failed can already have left that pre-window state stale, and this rollback neither detects nor repairs that |
| `ExtensionMigrationError` | `EngravaError` | Extension schema migration failed (e.g. attempted downgrade) |
| `ActionNotFoundError` | `EngravaError` | Action record ID not found; carries the failing `action_id` |
| `InvalidFilterError` | `EngravaError` | Metadata/visibility filter invalid at construction (bad value, empty filter, unsupported operator, or too many predicates) |
| `InvalidFilterPathError` | `EngravaError` | Filter path does not match the allowed JSONPath grammar (`$`, `$.key`, `$[0]` only) |
| `EmbeddingQueryPrefixMismatchError` | `EngravaError` | Active query prefix diverges from the corpus pairing, silently degrading ranking |
| `JournalIntegrityError` | `EngravaError` | On-open journal check (`journal.verify_on_open`) found a broken hash chain; carries first-broken diagnostics |
| `DerivedRecordError` | `EngravaError` | The derived-records seam rejected a producer result (over-cap return, a derived identity colliding with its source, a record naming a scope other than its source's, or a source holding a scope outside the grammar); carries the failing `source_thought_id` |
| `SourceThoughtNotFoundError` | `EngravaError` | `derive_existing` targeted a source `thought_id` that does not exist; carries the failing `thought_id` |
| `VectorDimensionMismatchError` | `EngravaError` | A vector-search query vector's length differs from the store's embedding dimension; carries `expected` / `actual`. **Not** a `ValueError`: catch this typed error (or `EngravaError`). Also raised by `store_embedding()` for a vector to be stored whose length differs from the declared dimension, with `thought_id` set. |
| `CycleProviderError` | `EngravaError` | A configured cycle provider returned a boolean, non-integer, or negative value, or its `current_cycle()` raised an `Exception`; the original is the `__cause__` and the message names the provider's type, not the original's text. A `CycleProviderError` or `CorruptRecordError` the provider raises propagates as itself |
| `RecencyModeConflictError` | `EngravaError` | A query explicitly supplied both `current_cycle` and `recency_now` |
| `InvalidRecencyArgumentError` | `EngravaError` | `recency_now` is malformed, or `recency_now_half_life` is not positive while `recency_now` is given (without `recency_now` the half-life is ignored) |
| `ConnectionQuarantinedError` | `EngravaError` | The connection was quarantined because a rollback or unwind this store depends on could not be proven to have completed, leaving the transaction potentially indeterminate; the store instance is terminal and must be replaced. Reachable when an outer transaction rollback fails (including recovery after a failed commit), and from independent guarded-unwind paths: the savepoint unwind of a guarded write failing (a derived child's own row or edge insert included), and **any** failure of `delete_thought`'s (or the TTL delete strategy's, or hygiene GC's) child-row savepoint unwind, such as an ordinary error (e.g. a trigger veto) whose own `ROLLBACK TO` is then itself unable to complete, with no cancellation and no derivation involved. A cancellation racing a savepoint release does not quarantine on its own: the call waits for its queued statements and unwinds from what ran. Also reachable when a write call's statement has not finished within `close_timeout_seconds` of its write unit first seeing a cancellation or a failure, because the worker did not answer; a call with nested units, a deduplicating create for one, can spend one such bound per unit. Reachable with the derived-records seam **disabled**, since neither of the delete-path triggers touches that seam. The triggering call preserves its original failure unless a cancellation of the caller (never ahead of an original `KeyboardInterrupt` or `SystemExit`), or a `KeyboardInterrupt`, `SystemExit` or `CancelledError` the unwind raises itself (ahead of any original failure), takes precedence; `ConnectionQuarantinedError` surfaces on subsequent guarded operations, including queued writers. A close timeout can itself raise it |
| `WriteContentionError` | `EngravaError` | Three distinct raise sites. (1) The dedup probe-and-insert window (`create_thought(deduplicate=True)`, `get_or_create`, `upsert_by_hash`, and `bulk_store(deduplicate=True)` per row: sharing the same internal dedup-insert path `create_thought(deduplicate=True)` uses, not a call to the public `create_thought()` itself, but `bulk_store`'s whole batch runs inside one transaction, so only its *first* row opens this window; later rows in the same batch share the window the first row already holds) could not get the cross-connection write lock: `PRAGMA busy_timeout` already waits out normal contention on *each* `BEGIN IMMEDIATE` attempt, and the store's own bounded retries with backoff are exhausted on top of that (`attempts` counts these). (2) A `revision`-guarded write (`update_thought`, `restore_thought`, `update_edge`, `update_action`) kept getting lock contention on its guarded `UPDATE` for the connection's whole `PRAGMA busy_timeout`: the statement is run again, with the same revision guard, while less than the timeout has elapsed since the first attempt, so a loser whose winner has committed meanwhile gets `StaleDataError` instead, and `attempts` counts the attempts made. Inside a transaction the caller opened, or a `suspend_auto_commit()` window, there is one attempt and `attempts` is `1`. (3) A migrating open (`ensure_schema()`, `engrava migrate`, `open_store()`) whose wait for a peer's write lock outlasts the open's 60-second budget: `operation` names the step (`core migration to schema version 13`, `connection setup`, `schema setup`, `extension migration '002_x.sql' of 'name'`, `sqlite-vec index setup`, `sqlite-vec index rebuild`) and the open leaves no transaction open; a later open carries on. Carries `operation` and `attempts`; from `bulk_store`, `operation` reads `"create_thought"` (that shared path's fixed label, not evidence the public method ran), not `"bulk_store"`: a caller branching on `operation` should account for that. Retrying the call outright is safe in all three cases: in the first two nothing was read or written under the failed attempt, and in the third the failed migration unit is rolled back (the steps that committed before it stay applied, and a later open carries on from there) |
| `WriteLockTimeoutError` | `EngravaError` | A task could not acquire the store's in-process write lock within `write_lock_acquire_timeout_seconds`. Usually a task spawned and awaited from inside another task's own `suspend_auto_commit()` window (an out-of-contract deadlock this store ends by raising, rather than hanging); can also mean that bound is configured too small for a legitimately slow embedding provider (see [Concurrency](concurrency.md#a-deadlock-this-store-cannot-resolve-raises-it-does-not-hang)) |
| `DedupLockReentryError` | `EngravaError` | The current task already holds the store's dedup lock and tried to acquire it again: same-task reentry into `create_thought(deduplicate=True)`, `get_or_create`, `upsert_by_hash`, or `bulk_store(deduplicate=True)` while one of those is still mid-window on this task, most concretely an `update_thought` override (reached from `upsert_by_hash`'s hit branch, which calls it when a mutable field differs, while `_write_lock` and `_dedup_lock` are held) that calls back into one of those same four entry points. A plain, non-reentrant lock would block that second acquisition on itself forever; this is raised instead, the same "raise, don't hang" policy `WriteLockTimeoutError` applies to a *different* task's wait (see [Extension hooks section 1B.3](extension-hooks.md#1b3-a-pre-existing-restriction-update_thought-on-upsert_by_hashs-hit-branch)) |
| `SchemaVersionError` | `EngravaError` | `ensure_schema()` refused the database: a populated sub-floor schema (below the bootstrap floor, but already carrying a row, not safe to silently stamp current), a sub-floor schema whose core tables hold zero rows but already exist under an older shape the bootstrap script's `CREATE ... IF NOT EXISTS` statements would leave untouched, or one stamped above this build's head version (nothing to migrate; opening it would understand less than it claims to). Carries `current_version` and `reason` (`"populated_sub_floor"`, `"stale_shape_sub_floor"`, `"newer_than_head"`, or `"behind_head_read_only"`). Reachable anywhere `ensure_schema()` runs, which includes `open_store()`, `from_config()`, `EngravaManager.get_store()`, and the CLI's `migrate` command. `open_read_only()` never migrates, so it raises this error instead of opening a database it cannot read as it stands: `"newer_than_head"`, and `"behind_head_read_only"` for a database whose schema is behind this build (open it once read-write first). See [Deletion on a database that has not been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated) |
| `CoreMigrationError` | `EngravaError` | `ensure_schema()` upgraded the on-disk schema but a migration step's own postcondition (a required column, table, index, foreign key, or trigger) did not hold afterward. Carries the target schema version and what was missing. The version is **not** stamped past the last fully-applied step, so the next call to `ensure_schema()` retries the remaining steps rather than silently treating a half-migrated database as current. In practice this means the on-disk file or the running build is not one this version of engrava can safely bring current: replace the database from a backup, or use a build that matches its schema history. Reachable anywhere `ensure_schema()` runs: `from_config()`, `EngravaManager.get_store()`, and the CLI's `migrate` command |
| `ConfigError` | `ValueError` | YAML or direct config construction violates a documented configuration invariant |
| `MindQLParseError` | `Exception` | `parse()` rejects invalid MindQL syntax (see [Discovery and parsing helpers](#discovery-and-parsing-helpers)) |
| `MindStoreError` | `Exception` | Deprecated compatibility alias. It does not *derive* from `EngravaError`, it **is** `EngravaError`: the same class object, resolved lazily through `engrava.__getattr__`, which emits a `DeprecationWarning` on access. Its base is therefore `Exception`, like the class it aliases. New code should catch `EngravaError` directly (see [Deprecated compatibility aliases](#deprecated-compatibility-aliases)) |

> `create_edge` raises `ReferentialIntegrityError` when an endpoint thought
> does not exist and `DuplicateEdgeError` when the relationship already exists.
> All three of `ReferentialIntegrityError`, `DuplicateEdgeError`, and
> `CoreMigrationError` are importable directly from `engrava`, the same as
> every other exception in the table above.

## Protocols

### `EngravaReadProtocol`

The non-mutating capability shared by the writable store and
`ReadOnlyEngrava`: thought/edge/action/embedding reads, FTS/vector/hybrid
retrieval, `recall`, metrics, and `max_cycle`. Read-only retrieval suppresses
the concrete SQLite store's optional access-frequency instrumentation.
`ReadOnlyEngrava` declares and type-checks against this read-side protocol. It
declares `get_thought_versioned`, `get_edge_versioned`, `get_action_versioned` and
`get_thoughts`;
because the protocol is `runtime_checkable`, a custom store written against it
needs those methods to keep passing `isinstance(store, EngravaReadProtocol)`. Its
compatibility write methods are blocked and raise `ReadOnlyViolationError`. The
guarded `execute_mindql` forward lies outside this protocol: the view offers it
(without extensions), but `EngravaReadProtocol` does not declare it, so code
typed against the protocol cannot call it.

### `EngravaCoreProtocol`

The writable abstract interface for an engrava implementation. It extends
`EngravaReadProtocol`, the separately exported read capability implemented by
both `SqliteEngravaCore` and `ReadOnlyEngrava`. Because runtime structural
checks inspect member names and `ReadOnlyEngrava` exposes rejecting write
methods, the wrapper also satisfies `isinstance(ro, EngravaCoreProtocol)`.
That result describes structural compatibility, not permission to write; use
the narrower read protocol for capability boundaries.

### `CycleProvider`

A runtime-checkable, synchronous pull protocol with one method:
`current_cycle() -> int`. It supplies a cognitive cycle only when a supported
call omits an explicit one and no explicit `recency_now` selects transaction-time
recency. It never advances a cycle, never stamps writes, and is never loaded from
YAML. The store validates each pulled value as a real, non-negative `int`.

| Implementation | Construction | Behavior |
|---|---|---|
| `StaticCycleProvider` | `StaticCycleProvider(value)` | Always returns one fixed value |
| `CallableCycleProvider` | `CallableCycleProvider(fn)` | Calls a zero-argument consumer function on every pull; purity is the consumer's responsibility |
| `MaxCycleProvider` | `await MaxCycleProvider.create(store)` | Caches `await store.max_cycle()`; `current_cycle()` may be stale until `await refresh()` |

### `EngravaHooksProtocol`

Extension hook interface: see [Extensions](extensions.md).

### `DerivedRecordProducerProtocol`

Optional capability: return `N` derived records from one stored thought. Core
handles child persistence through a core-owned, guarded, per-child lifecycle. See
[Extension hooks section 1A](extension-hooks.md#1a-derived-records-extension-seam).

```python
class DerivedRecordProducerProtocol(Protocol):
    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]: ...
```

Companion generic types (all public, `X.Y.x`-stable): `DerivedRecord`
(producer-owned non-empty `content` / `thought_type` / `priority` / `metadata` /
`attach_provenance_edge`; core derives the `essence` and owns identity),
`DeriveContext` (source id, content hash, cycle, informational `origin`; no
store handle), `DeriveGates`
(`enabled`, `on_error`, `max_derived_per_source`), and `DeriveResult` (the
`created` / `reused` / `skipped` tally returned by
[`derive_existing`](#metrics--maintenance)). Configure via the `derive:`
YAML section or the `derive_gates=` constructor argument. The shipped reference
producer is `StructuralSplitProducer` (see
[Structural split modes](extension-hooks.md)).

### `EmbeddingProviderProtocol`

```python
class EmbeddingProviderProtocol(Protocol):
    @property
    def dimension(self) -> int: ...
    @property
    def model_name(self) -> str: ...
    async def embed(self, text: str) -> list[float]: ...
    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...
```

`embed` returns the model's own output, and its magnitude is not guaranteed.
`SentenceTransformerProvider` returns unit-length vectors; the other built-in
providers return what the model or callback returns.

## MindQL

See [MindQL](mindql.md) for the query language reference.

### `execute_mindql` (on the store)

`SqliteEngravaCore` exposes a convenience that runs a MindQL query directly
against the store's own connection, so you don't have to construct a
`MindQLExecutor` yourself. Like the executor, it takes a **parsed**
`MindQLQuery`: `parse()` the string first.

| Method | Returns | Description |
|--------|---------|-------------|
| `await execute_mindql(query, *, extensions=None)` | `MindQLResult` | Run a parsed `MindQLQuery` on the store's connection. `extensions` is an optional `dict[str, MindQLExtension]` registering extension commands; a map that registers `CREATE`, `UPDATE`, `DELETE` or `INVALIDATE` raises `MindQLParseError`. A mutation command is not run as SQL: it is dispatched to the store's public method (see below). |

```python
from engrava import parse

result = await store.execute_mindql(
    parse("FIND thoughts WHERE lifecycle_status = 'ACTIVE' LIMIT 10")
)
print(result.rows)
```

**Mutations.** When `query.command` is `CREATE`, `UPDATE`, `DELETE` or `INVALIDATE`,
`execute_mindql()` checks the whole plan again, as if no parser had run (a `MindQLQuery`
can be built by hand), and then makes one call to `create_thought`, `update_thought`,
`delete_thought`, `invalidate_thought`, `create_edge`, `update_edge`, `delete_edge`,
`invalidate_edge`, `create_action` or `update_action`. A malformed plan raises
`MindQLParseError` before any call; after that the method's own errors propagate
(`StaleDataError` for a stale `expected_revision`, the not-found errors, `ValueError`
for an unknown field on `UPDATE THOUGHT` or `UPDATE EDGE`). Refused before the call
with `MindQLParseError` are a `CREATE` field the record does not have or its id field, an
`UPDATE` of the id field, `expected_revision` or `self`, and an `UPDATE ACTION` field other
than `status` and `verification_status`. A `DELETE` that removes nothing raises
`ThoughtNotFoundError` or `EdgeNotFoundError`. The dispatcher adds no transaction,
savepoint or commit. The result has `command` set to the verb, `columns` of
`["command", "entity", "id", "revision"]` and one row; `revision` is the entity's
current token, read after the call, and `None` for a `DELETE` or when that
informational read fails with an ordinary error; a damaged record it meets raises
`CorruptRecordError`, after the mutation has been applied. See [Mutations](mindql.md#mutations).

For a read command, `execute_mindql()` returns what SQLite holds. When the driver cannot decode a value (TEXT that is
not valid UTF-8), it raises `CorruptRecordError` with `record_id=None` and `cause_types=("UnicodeDecodeError",)`: for
a `FIND` or `COUNT` over one table whose failing column is that table's own payload column it also sets `record_kind`
and `columns`; for any other query (a passthrough `SELECT`, an alias, a join, a union, an expression) the source is
unknown (`record_kind=None`, `columns=()`), and the driver's label and the stored text are never in the error. A
mutation is the domain call, so it raises that call's `CorruptRecordError`, naming the record, when the call does (an
update that replaces the damaged payload, or a delete, can succeed), or when the outcome row's revision read after a
successful call meets a damaged record.

### `MindQLExtension`, `ReadOnlyAccessor`, and `ReadOnlyCursor`

`MindQLExtension` registers a custom MindQL command: `command_name`,
`handler`, `description`, and `category` (defaults to `"extension"`). The
executor invokes `handler` with two positional arguments (a
`ReadOnlyAccessor` and the parsed argument list) and awaits a
`list[dict[str, object]]` back. See
[Custom MindQL Commands](extensions.md#custom-mindql-commands) for a worked
example.

A handler receives a `ReadOnlyAccessor`, never the store's live connection:
its only capability is `execute()`, restricted to a single `SELECT`:

| Type | Member | Description |
|---|---|---|
| `ReadOnlyAccessor` | `await execute(sql, parameters=()) -> ReadOnlyCursor` | Runs one `SELECT` statement through the same guard as the `SELECT` passthrough; raises `MindQLParseError` for anything else. |
| `ReadOnlyCursor` | `fetchone()`, `fetchall()`, `fetchmany(size=None)`, `async for row in cursor`, `.description` | The read surface of an `aiosqlite.Cursor` and nothing else: no `execute()`-family method, no `connection`. |

See [Extension Commands](mindql.md#extension-commands) for the read-only
guarantee this closes off.

### `MindQLExecutor`

`MindQLExecutor` runs against an open `aiosqlite.Connection` (the same
connection the store wraps), and `execute()` takes a **parsed** `MindQLQuery`:
parse the string first.

```python
from engrava import MindQLExecutor, MindQLResult, parse

executor = MindQLExecutor(conn)  # an aiosqlite.Connection, not a store
result: MindQLResult = await executor.execute(
    parse("FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 10")
)
print(result.rows)    # list[dict]
print(result.count)   # int | None (set for COUNT queries)
```

`MindQLResult` fields: `columns: list[str]`, `rows: list[dict]`,
`count: int | None`, `command: str`.

`MindQLExecutor` is read-only: `execute()` raises `MindQLParseError` for a mutation
command before it runs any SQL, and for an `extensions` map that registers one of the
four mutation verbs. Run a mutation through the store's `execute_mindql`.

### `parse`

`parse()` returns a `MindQLQuery` plan (not a `MindQLCommand`). The grammar
requires a table name and an optional `WHERE` clause:
`FIND <table> [WHERE <field> <op> '<value>' [AND ...]] [LIMIT n]`.

```python
from engrava import parse, MindQLQuery

query: MindQLQuery = parse("FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 5")
print(query.command)     # MindQLCommand.FIND
print(query.table)       # "thought"
print(query.conditions)  # list of parsed conditions (field / operator / value)
print(query.limit)       # 5
```

`MindQLCommand` has the members `FIND`, `COUNT`, `SELECT`, `EXTENSION`, `CREATE`,
`UPDATE`, `DELETE` and `INVALIDATE`; code that matches on it exhaustively must handle
the last four. A mutation plan fills four more `MindQLQuery` fields, all defaulted:
`entity_id: str | None`, `assignments: tuple[MindQLAssignment, ...]`,
`valid_until: str | None` and `expected_revision: str | None`. `MindQLAssignment(path, value)`
is a frozen dataclass exported beside `MindQLQuery`: `path` is a tuple of field-name
segments (only `metadata` has more than one) and `value` a `MindQLValue`, that is a `str`,
`int`, `float`, `bool`, `None`, a `list` of values or a `dict` with `str` keys.

```python
from engrava import MindQLAssignment, MindQLCommand, MindQLQuery

plan = MindQLQuery(
    command=MindQLCommand.UPDATE,
    table="thought",
    entity_id="t-1",
    assignments=(MindQLAssignment(path=("metadata", "team"), value="it"),),
)
```

See [MindQL](mindql.md) for the full grammar, operators, and per-table
filterable columns, and [Mutations](mindql.md#mutations) for the four mutation verbs.

## Additional top-level exports

The sections above cover the primary store, records, protocols, and query
surface in depth. The remaining names exported directly from `engrava` are
listed here so the top-level package has a complete index; follow the linked
specialist guide for operational detail.

### Configuration objects and resolvers

| Export | Purpose |
|---|---|
| `EngravaConfig` | Root typed configuration returned by `load_config`. `database_path` is optional and `None` by default; a loaded configuration always carries one, and `open_store`, `open_read_only` and `EngravaManager` use their own path |
| `SearchConfig` | Hybrid-search weights, half-lives, graph/reflection controls, and candidate-pool bounds |
| `DreamingConfig`, `DreamingGates` | Consolidation settings and eligibility gates |
| `EmbeddingConfig` | Embedding provider and model settings |
| `HygienePolicyConfig` | Forgetting / Memory Hygiene policy |
| `JournalConfig` | Journal enablement and verify-on-open settings |
| `MetricsConfig` | Metrics enablement and rolling latency-window size |
| `TTLConfig` | Expiry strategy, cadence, and default TTL |
| `ServiceConfig`, `ServicesConfig` | Per-service and multi-service manager configuration |
| `load_config(path)` | Parse and validate YAML into `EngravaConfig` |
| `resolve_embedding_provider(config)` | Construct the provider selected by an `EmbeddingConfig` |
| `resolve_hooks(hooks_class)` | Import and construct a dotted-path hooks class, or return default hooks for `None` |
| `resolve_manifests(manifest_paths, *, discover=False)` | Load explicit manifest paths. `discover=True` is deprecated: it still appends entry-point discovery results and emits a `DeprecationWarning`; the store discovers when `manifests.discover` is set |

See [Configuration](configuration.md) for the fields, defaults, validation, and
YAML examples.

### Embedding and vector implementations

| Export | Purpose |
|---|---|
| `CallbackProvider` | Adapt caller-supplied embedding callbacks to `EmbeddingProviderProtocol` |
| `SentenceTransformerProvider` | Local sentence-transformers provider |
| `HuggingFaceProvider` | Hugging Face inference/provider adapter; `timeout` (default 120 seconds, passed to `InferenceClient`), no retry, one request per text in a batch, `await aclose()` |
| `OllamaProvider` | Ollama embedding provider; `timeout` (default 120 seconds, a phase timeout), retries transient failures like `OpenAICompatibleProvider` (`max_attempts`, `base_retry_delay_s`), `await aclose()` |
| `OpenAICompatibleProvider` | Provider for OpenAI-compatible embedding endpoints; `timeout` (default 60 seconds, a phase timeout), retries transient failures (`max_attempts`, `base_retry_delay_s`), `await aclose()`; `embed_batch` splits a long batch into requests within `max_inputs_per_request` (default 2048) and `max_tokens_per_request` (default 300000) |
| `RoleAwareEmbeddingProvider` | Optional protocol for distinct query/document embedding paths |
| `SqliteVecSearchBackend` | sqlite-vec `vec0` backend used by configured stores |

See [Embeddings](guides/embeddings.md) and [Performance](performance.md) before
selecting a provider or vector backend.

### Dreaming and scoring types

| Export | Purpose |
|---|---|
| `DreamingExtension` | Consolidation implementation. `run_consolidation()` runs immediately; `is_due()` / `run_if_due()` apply the configured cycle cadence without starting a background scheduler. |
| `DreamingContext` | Per-run context supplied to dreaming signals |
| `DreamingSignalProtocol` | Contract implemented by promotion-scoring signals |
| `ActionOutcomeSignal`, `ConfidenceSignal`, `ConfirmationSignal` | Outcome, confidence, and confirmation scoring signals |
| `FrequencySignal`, `RecencySignal`, `StalenessSignal` | Access-frequency, cycle-recency, and staleness scoring signals |
| `ScoringContext` | Context type accepted by the reserved hook-level `score_function` |

See [Dreaming](dreaming.md) for activation, gates, signal semantics, and the
no-retrieval-accuracy-claim boundary.

### Journal, cleanup, and metrics value objects

| Export | Purpose |
|---|---|
| `JournalEntry` | One persisted hash-chain journal entry |
| `JournalWriter` | Low-level journal writer bound to an open connection; ordinary callers use `store.journal` / `verify_journal()`. `JournalWriter.compute_entry_hash(...)` is the static method that computes the hash of an entry written by 0.8.0 or later from its stored column values; `compute_hash(...)` is the older hash |
| `MutationType` | Journal mutation-kind enum |
| `CleanupStrategy` | TTL cleanup enum: `ARCHIVE` or `DELETE` |
| `ThoughtCounts`, `EdgeCounts` | Count components nested in `EngravaMetrics` |
| `EmbeddingCoverage` | Embedding coverage nested in `EngravaMetrics.embeddings`: `eligible`, `embedded`, `missing`, and the `model_name` and `dimension` recorded for the store's vectors. `None` when the store has no provider and holds no embedding row |
| `EmbeddingBackfillResult` | Result of `backfill_embeddings()` (see [`EmbeddingBackfillResult`](#embeddingbackfillresult)) |
| `StorageFootprint` | Database, WAL, vector-index, and total byte counts |
| `LatencyHistogram` | Rolling search-latency count and percentile summary |

### Discovery and parsing helpers

| Export | Purpose |
|---|---|
| `discover_manifests(group="engrava.extensions", *, strict=False)` | Discover opt-in extension manifests from package entry points; a broken entry point is skipped with a warning, or raises `ConfigError` with `strict=True` |
| `MindQLParseError` | Raised when `parse()` rejects invalid MindQL syntax |

### Deprecated compatibility aliases

`CoreThoughtRecord` is a compatibility alias of `ThoughtRecord`. The legacy
MindStore-era names below resolve lazily to their Engrava equivalents and emit a
`DeprecationWarning`; new code should not use them.

| Deprecated export | Use instead |
|---|---|
| `SqliteMindStoreCore` | `SqliteEngravaCore` |
| `MindStoreManager` | `EngravaManager` |
| `MindStoreConfig` | `EngravaConfig` |
| `MindStoreError` | `EngravaError` |
| `MindStoreCoreProtocol` | `EngravaCoreProtocol` |
| `MindStoreHooksProtocol` | `EngravaHooksProtocol` |
| `DefaultMindStoreHooks` | `DefaultEngravaHooks` |
| `ReadOnlyMindStore` | `ReadOnlyEngrava` |
