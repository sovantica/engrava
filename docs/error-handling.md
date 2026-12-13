# Error Handling and Recovery

This guide describes the error and persistence contracts of Engrava v0.8. It is
for application code that must decide whether to fix an input, retry a remote
call, reconcile a partial write, or replace a store.

The central rule is: **classify the failure and establish what committed before
retrying.** An exception does not universally mean "nothing was written," and
Engrava does not make every write idempotent.

## Decision table

| Signal | State after the error | Action | Retry unchanged? |
|---|---|---|---|
| `ConfigError`, validation `ValueError`, invalid filter/recency/cycle, dimension or prefix mismatch | Rejected at a validation boundary in the usual path | Correct the configuration or arguments | No |
| `ThoughtNotFoundError`, `ActionNotFoundError`, `SourceThoughtNotFoundError`, `ReferentialIntegrityError` | Required data is absent | Refresh identifiers or create the missing parent deliberately | No |
| `EdgeNotFoundError` | `update_edge()` or `invalidate_edge()` named an edge id that is not stored; nothing was written. It is also a `ValueError`, so a handler for the bare `ValueError` catches it too | Refresh the edge id (list the thought's edges again) | No |
| `CorruptRecordError` | A stored thought or edge has a `metadata_json` or `provenance` that SQLite accepts but Engrava cannot turn into its record (for example a hand-edited or damaged file, or a restored snapshot), or a journal entry has a column `journal.get_entries()` cannot read (`record_kind` is then `"journal_entry"`; `verify_journal()` reports the same row as a failed verification and does not raise). It names `record_kind`, `record_id`, `columns` and `cause_types`, never the stored text. Every read that hydrates the row raises it, and so does every write that reads the row to change it, other than a repair and the exceptions listed under [A damaged stored record](#a-damaged-stored-record), which also says what a call writes before it refuses. `repair_blocked` is `True` only when the repair itself would fail inside SQLite | Find the record, then replace the damage or delete it (see [A damaged stored record](#a-damaged-stored-record)); with `repair_blocked`, follow the recovery there | No, not until it is repaired |
| `DuplicateEdgeError` | The requested directed, typed relationship already exists | Treat the write as idempotent success or choose a different direction/type | No |
| `InvalidTransitionError`, `ReadOnlyViolationError` | Requested operation is not allowed in the current state/view | Change the requested transition or use a writable capability | No |
| `ReadOnlyOpenError` | `open_read_only()` refused the open: the database file does not exist (a read-only open never creates one), or the database is in WAL mode in a directory this process cannot write with no writer holding it open, so SQLite cannot create the `-shm` file a reader needs; nothing was written | Create the database first, or make the directory writable, open it while the writing application holds it open, or switch it to the rollback journal; the message names the cause | No, not until the cause is fixed |
| `EngineOwnedFieldError` | `update_thought()` or `update_edge()` named an engine-owned field (`confirmation_count`, `access_count`, `last_accessed_at` or `action_outcome_score`); rejected before anything was read or written | Drop the field; use `confirm_thought()` for confirmations | No |
| `InvalidRevisionTokenError` | An `expected_revision` token cannot belong to the call: it is malformed, has an unknown version prefix, or was issued for another entity type or another id; rejected before anything was read or written (in `upsert_by_hash()`, after the content-hash probe, with nothing written) | Pass the unchanged token a versioned read of the same entity returned | No |
| `MalformedRestoreEpochError` | The database's stored restore epoch (the `restore_epoch` row of `_metadata`) is not a non-negative integer. Raised by `get_thought_versioned()`, `get_edge_versioned()` and `get_action_versioned()` and, with `expected_revision`, by the four thought writes, `supersede_thought()` (on the predecessor's token), `update_edge()`, `invalidate_edge()`, `update_action()` and the two deletes, before anything is written (for the two deletes, at their initial read: a value that turns malformed after it raises `StaleDataError`); `engrava restore` reports it as a CLI error (exit `1`) instead. The file is corrupt, not the call | Stop using tokens on this database, correct the row to the highest epoch the database has reached (the message names the key), or restore from a backup | No |
| `SupersessionError` | `supersede_thought()` refused the call before any write; `reason` names the check (`self_supersession`, `predecessor_superseded`, `predecessor_closed`, `instant_before_start`, `successor_valid_from_mismatch`, `successor_interval_inverted` or `successor_exists`). Nothing was written | Fix the argument or the stored state the reason names: a successor id that is new, an instant inside the predecessor's valid time, a predecessor that has no successor yet. After `predecessor_superseded`, supersede the successor instead | No |
| `StaleDataError` | The guarded update matched no row: another guarded write bumped the row's `revision` in between, **or deleted the row**; with `expected_revision`, also your token is stale (the row's `revision` moved, or an `engrava restore` into the database completed, since the read that issued it); a conditional delete (`delete_thought()` or `delete_edge()` with `expected_revision`) raises it when the row is gone or its `revision` moved, because an absent row is stale there, not `False`; **nothing** of the rejected update was written | Re-read, recompute the intended change, then issue a new update, and handle the row being gone; for a delete, decide again whether it is still wanted | No, not without re-reading |
| Remote embedding timeout, network error, `408`, `409`, `425`, `429`, or selected `5xx` | Depends on the operation; a single thought/update may already be committed | Let the provider exhaust its bounded retry policy, then reconcile by thought ID | Not the whole write blindly |
| SQLite `OperationalError` containing `locked` or `busy` | The operation did not complete successfully; reconcile durable state when the write boundary is ambiguous | Reduce writer contention or increase `busy_timeout`; retry only an operation known to converge | Only with operation-specific proof |
| `WriteContentionError` | The call could not get the cross-connection write lock, after `busy_timeout` and, for the dedup calls, the store's own bounded retries, and for a `revision`-guarded update the retries of its guarded statement within `busy_timeout` (or, for an opening `ensure_schema()` or `engrava migrate`, the open's 60-second budget, with `operation` naming the step); the failed attempt wrote nothing | Retry the call; if it keeps recurring, remove the contention (see SQLite lock contention below) | Yes, the call itself |
| `WriteLockTimeoutError` | A task could not get the store's in-process write lock within `write_lock_acquire_timeout_seconds`; the guarded write did not start | Find the cause first: a task spawned and awaited from inside another task's open `suspend_auto_commit()` window (drive writes from the one task that opened it), or a bound too small for a slow embedding provider (raise it) | Not until the cause is fixed |
| `DedupLockReentryError` | A task re-entered the dedup window it already holds and was refused instead of blocking on itself | Fix the caller: an `update_thought()` override reached from `upsert_by_hash()`'s hit branch must not call back into a dedup entry point | No |
| Rising `fts_match_failure_count` | Search retried with sanitized FTS syntax when the bare normalization left a term (`"?"?` leaves none: the FTS arm returned no results); the vector and other hybrid arms can still contribute | Inspect warning logs and offending queries | Engrava already retries the FTS arm once when the bare normalization leaves a term |
| Rising `vector_arm_degradation_count` | The vector arm returned no results for an all-zero or non-finite query vector, or an empty one on a store that declares no embedding dimension | Fix query embedding generation | No; the same vector degrades again |
| `EmbeddingGenerationError` from single-item create/update | If this call owns its outermost transaction, the thought/update is committed; embedding is missing (create), or, only if the row already had one, left in place and now stale (update), otherwise still none. Nested inside the caller's own `suspend_auto_commit()`, nothing is durable yet: the *outermost* window's exit decides, and rollback reverts to whatever existed when that outermost window opened, not just to before this call: an earlier write to the same thought inside the same window is undone too, and a thought created inside that window no longer exists at all after rollback | If this call owned its transaction: look up the thought and repair its embedding, do not recreate it. If it was nested and the outer window rolled back, do not assume based on which call you issued; look the thought up by id first: absent means nothing this window wrote for it survived, including an earlier create in the same window: create it; present means it reverted to whatever state existed before the window opened: reissue the write against that state (a blind create instead raises `ValueError` on the still-existing id) | Only when durable: retry embedding, not creation/update. Otherwise, look the thought up first and branch on what you find: create it if absent, or reissue the update if it is present; do not retry blindly based on which call you originally issued |
| `JournalIntegrityError`, `ExtensionMigrationError`, `SchemaVersionError`, `CoreMigrationError` | Store opening or migration was rejected; `CoreMigrationError` leaves the schema version at the last fully applied step | Stop writes, preserve the files, diagnose or restore. For `SchemaVersionError`, read `reason`: `newer_than_head` needs a newer Engrava; `behind_head_read_only` (a read-only open of a database behind this build) needs one read-write open first; for the two sub-floor reasons, do not delete or re-initialise the file (see below) | No |
| `EngravaError` caught as the base class | Depends on the subclass; the base type says nothing about what committed | Handle the specific subclasses above first and put a base-class handler after them; treat anything that reaches it as unclassified | Not on the base type alone |
| `ConnectionQuarantinedError` | The store instance is terminally unusable | Close it, create a new store over a fresh connection, then reconcile durable state | Never on the same store |

Engrava's exceptions survive `pickle` and `copy` with their message and attributes, so an error
raised in a worker process (`multiprocessing`, `concurrent.futures.ProcessPoolExecutor`, a task
queue) reaches the parent with the same type, `args` and attributes, a caller-added attribute and
an `add_note()` note included. The cause, the context and the traceback do not cross, as for any
Python exception. Building one error from another's `args` (`type(error)(*error.args)`) is not
supported, because the constructors take structured arguments; use `pickle` or `copy`.

## Caller, data, and configuration errors

These failures require a changed request, not backoff:

- `ConfigError` means configuration loading, provider resolution, or a bounded
  configuration value failed validation.
- `ValueError` is also used by some public write boundaries, including duplicate
  thought IDs and invalid metadata/provenance. Pydantic may raise its own
  validation error while constructing records.
- `ValueError` also rejects an `expires_after_seconds` that is not a positive
  `int` (zero, a negative number, a `bool` or a float) or whose expiry does not
  fit a `datetime`, on `create_thought()`, `get_or_create()` and
  `upsert_by_hash()`. The message names the argument. The check runs before any
  lookup or write, on a content-hash hit as on a miss, so a refused call leaves
  the store, and the matched row's confirmation count, as they were.
- `ValueError` also rejects a `visibility` or `exclude_visibility` that is not a
  `ThoughtVisibility` on `list_thoughts()` and `count_thoughts()`, before any
  query. The message starts with the argument's name.
- `ValueError` also rejects a self-edge: `create_edge()` with equal
  `from_thought_id` and `to_thought_id`, or `update_edge()` moving an endpoint
  so that both become the same thought. Nothing is written.
- `ValueError` also rejects a name in `update_thought()` or `update_edge()` that
  is not a field of the record, usually a typo. The message names the record type
  and the unknown names. Nothing is written.
- `InvalidFilterError` and `InvalidFilterPathError` reject an invalid compiled
  metadata or visibility filter before query execution.
- `RecencyModeConflictError`, `InvalidRecencyArgumentError`, and
  `CycleProviderError` identify an invalid recency request, or a cycle provider
  that returned an invalid value or raised.
- An exception raised by a configured cycle provider's `current_cycle()` is
  `CycleProviderError`, raised from the original, which stays available as
  `__cause__`. The message names the provider's type, not the original's text.
  This covers `search_hybrid()`, `recall()`, `run_hygiene()` and `consolidate()`
  whenever they pull the cycle from the provider; an explicit `current_cycle`
  argument never calls it. A cancellation, `KeyboardInterrupt` and `SystemExit`
  propagate unchanged, and so do a `CycleProviderError` or a
  `CorruptRecordError` the provider raises itself. The ordinary argument guards (an inverted valid-time interval, an
  unknown `visibility` value, an unknown field name) stay `ValueError`. The
  specialised validation errors keep their documented types. An embedding
  provider keeps its own contract.
- `EmbeddingModelMismatchError`, `EmbeddingQueryPrefixMismatchError`, and
  `VectorDimensionMismatchError` protect the corpus from incompatible vectors.
  Restore the matching model/prefix/dimension or deliberately re-embed the
  corpus; repeating the same call cannot repair the mismatch. A wrong-length
  vector is fixed at its source; re-embed the corpus only when the model,
  dimension or document prefix changed.
- `EmbeddingProviderContractError` identifies a custom embedding provider that
  does not expose a required `EmbeddingProviderProtocol` member, a public
  `dimension`. It names the provider class and the member; retrying cannot help,
  add the property. A provider that *has* the property and fails inside it does
  not raise this: its own exception propagates unchanged, and is classified by
  whatever raised it.
- `EmbeddingDimensionUnknownError` (also a `RuntimeError`) is what a provider's `dimension` raises
  while the provider has not learned it yet: the built-in Ollama, OpenAI-compatible and Hugging Face
  providers built without a `dimension` raise it until their first embedding. It is a signal, not a
  fault. Opening a store and `store_embedding()` treat it as no declared dimension; vector search
  raises it, because a query vector cannot be checked without one, so embed once (or pass
  `dimension`) and retry the search.
- A vector of the wrong width is refused with `VectorDimensionMismatchError` when it is written
  (`store_embedding()`, and so auto-embed, `bulk_store()` and dreaming's centroids), before anything
  is stored or any embedding identity is locked. A provider batch that returns a different number of
  vectors than texts raises `EmbeddingProviderContractError` from `bulk_store()`, naming both counts
  (`expected_count` and `returned_count`). Neither is transient: fix the provider or the configured
  dimension.
- A `sqlite-vec` configuration whose dimension differs from the provider's `dimension` is refused at
  open with `ConfigError` naming both values, before the file is written. The `numpy` backend ignores
  the configured dimension, so it is not checked.
- `ThoughtNotFoundError`, `ActionNotFoundError`,
  `SourceThoughtNotFoundError`, and `ReferentialIntegrityError` identify a
  missing target or parent.
- `EdgeNotFoundError` identifies a missing edge for `update_edge()` and
  `invalidate_edge()`. It subclasses `ValueError`, which those calls used to
  raise bare, so existing handlers keep working; catch `EdgeNotFoundError` to
  tell it from a malformed `valid_until`, which stays a plain `ValueError`.
  `delete_edge()` does not raise it: a missing id returns `False`, or raises
  `StaleDataError` when a token is given.
- `DuplicateEdgeError` identifies an existing `(from, to, type)` relationship;
  callers can safely use it as the idempotent-create signal without parsing
  SQLite error text.
- `InvalidTransitionError` rejects an illegal lifecycle/action transition, and
  `ReadOnlyViolationError` rejects a write through `ReadOnlyEngrava`.
- `StaleDataError` means a guarded update matched no row: another guarded write
  bumped the row's `revision` between your read and your write, or the row was
  deleted in that window. The error does not say which, and nothing of the
  rejected update was written. With `expected_revision` it also means your
  token is stale: the row's `revision` moved, or an `engrava restore` into the database completed
  since the versioned read that issued it. A
  conditional delete (`delete_thought()` or `delete_edge()` with
  `expected_revision`) raises it too, when the row is gone or its `revision`
  moved since the read: with a token an absent row is stale, not `False`, and
  nothing is deleted. A trigger that vetoes such a delete is not stale only
  while the row is still at the token's revision and the restore epoch is
  unchanged, because then nothing moved: the call returns `False`, as an
  unconditional delete does, with the trigger's own writes undone. It is
  recoverable only through a new
  read-modify-write cycle: re-read the record, recompute the change, and do not
  replay stale `changes` without checking the newer record. Do not assume the
  record still exists, because a row deleted mid-call raises this too. The
  engine bumps `revision` on every guarded write (within the signed 64-bit range), so a guarded update whose
  read-to-write window another writer's guarded write lands in raises this
  error, whatever field that other write touched, instead of silently
  overwriting that write. Between ordinary tasks sharing one store the write
  lock serialises guarded writes, so it almost never fires there; the shapes it
  does catch are a write from a second store on the same file and a same-task
  nested write from a caller-owned hook: see
  [Concurrency](concurrency.md#optimistic-concurrency-and-staledataerror). A
  token held across calls is the exception to "almost never": it exists to
  catch a change made between your read and a later write (see
  [the caller-held token](concurrency.md#the-caller-held-token)).
- `InvalidRevisionTokenError` rejects an `expected_revision` that cannot belong
  to the call: it is malformed, has an unknown version prefix, or was issued
  for another entity type or another id. It is a mistake in the arguments, not
  a sign that the data moved, so do not re-read and retry: pass the unchanged
  token a versioned read of the same entity returned.
- `WriteLockTimeoutError` and `DedupLockReentryError` are raised instead of a
  hang. The first means a task waited longer than
  `write_lock_acquire_timeout_seconds` for the store's write lock; the exception
  alone does not say whether a task was spawned and awaited from inside another
  task's open `suspend_auto_commit()` window (a caller bug: issue the window's
  writes from the one task that opened it) or the bound is too small for a
  slow embedding provider or large batch (raise it). The second means the same
  task tried to enter the dedup window it already holds, typically an
  `update_thought()` override reached from `upsert_by_hash()`'s hit branch that
  calls back into `create_thought(deduplicate=True)`, `get_or_create()`,
  `upsert_by_hash()` or `bulk_store(deduplicate=True)`. Repeating that call unchanged
  cannot help; see
  [Concurrency](concurrency.md#a-deadlock-this-store-cannot-resolve-raises-it-does-not-hang)
  and
  [Extension hooks](extension-hooks.md#1b3-a-pre-existing-restriction-update_thought-on-upsert_by_hashs-hit-branch).
- `DerivedRecordError` means a producer violated a derivation gate, named a
  scope other than its source's, or collided with an unrelated identity (or
  with a stored thought of another scope), or the source holds a scope outside
  the grammar. The source's own write has already run on the
  automatic post-store path; some earlier derived children may also be durable.

`JournalIntegrityError` and `ExtensionMigrationError` are operator failures,
not caller mistakes. Do not keep opening the same files in a write-capable
process. Preserve the database and WAL files, inspect the reported sequence or
migration, and follow [Backup & Recovery](backup-and-recovery.md).

`SchemaVersionError` and `CoreMigrationError` are the same kind of failure,
raised by `ensure_schema()` and so by `from_config()`,
`EngravaManager.get_store()`, and `engrava migrate`. `SchemaVersionError`
carries `current_version` and a `reason`:

- `newer_than_head`: the file was written by a newer Engrava. `engrava migrate`
  cannot help; upgrade Engrava before opening it.
- `behind_head_read_only`: raised only by `open_read_only()`, which never
  migrates. The file's schema is behind this build, and the library's reads
  assume the current schema. Nothing was written. Open the database once
  read-write (`open_store()`, or `engrava migrate`), then open it read-only.
- `populated_sub_floor` and `stale_shape_sub_floor`: the file is stamped below
  the bootstrap floor and this build cannot tell which older version produced
  it, so it refuses instead of stamping it current. Do not delete or
  re-initialise it (even when no core table holds a row, it may carry data
  outside the core tables); preserve it and follow Backup & Recovery.

`ReadOnlyOpenError` is the other refusal `open_read_only()` raises on purpose,
for a missing file and for a WAL database in a directory the process cannot
write while no writer holds it open (SQLite cannot create the `-shm` file a
reader needs). Neither is a fault in the database, and nothing was written. The
message names the cause and the ways out; the original `sqlite3` error is its
`__cause__`. The open never falls back to `immutable=1`, which takes no locks and
would read inconsistently once a writer appears.

`CoreMigrationError` means a migration step returned without leaving the
structure it targets (a column, table, index, foreign key, or trigger) in place.
The version is not stamped past the last fully applied step, so the next
`ensure_schema()` retries the remaining steps rather than treating a
half-migrated file as current; repeating the open without changing anything is
not a fix. Replace the database from a backup, or use a build that matches its
schema history.

`EngravaError` is the base of every typed error above except `ConfigError` and
`MalformedRestoreEpochError`, which derive from `ValueError`. It is not raised
directly and carries no guarantee about what committed, so a handler for it
belongs after the specific ones: Python runs the first `except` clause that
matches, and a base-class clause written first hides the specific recovery
below it. A raw `sqlite3.OperationalError` is not an `EngravaError` either.

The complete exception surface is listed in the
[API Reference](api-reference.md#exceptions).

## A damaged stored record

A row whose `metadata_json` or `provenance` cannot become its record can come, for example, from a hand-edited or damaged
database file, a restored snapshot, or an ordinary write read back under a lower integer digit limit.
A payload is **damaged** when it is not valid text in the database encoding, is not a JSON object (an array, a number,
`null`), holds a value a record cannot (a nested array, an integer past Python's digit limit, nesting past the recursion
limit, an embedded NUL), or, for `provenance`, is not a provenance object. Any other failure on a row (an unknown enum
value, a bad cycle) is not this error.

`CorruptRecordError` (a plain `EngravaError`, not a `ValueError`) carries `record_kind` (`"thought"`, `"edge"` or
`"journal_entry"`), `record_id`, `columns` (the damaged payload columns) and `cause_types` (the type names of the decoding failures, for
example `"UnicodeDecodeError"` or `"ValidationError"`). Its message is a fixed template of those fields. **The stored text
never enters the error, a log record or a journal entry**, and the original exception is attached neither as `__cause__`
nor as `__context__`, because a decoder's message can quote the value.

**A damaged journal row.** `journal.get_entries()` raises the same error, with `record_kind="journal_entry"`,
for a row it cannot read: a text column that is not valid text in the database encoding or holds a BLOB, a
`delta` that is not JSON (an integer past Python's digit limit and nesting past the recursion limit count), or a
`sequence_number` that is not an integer. `record_id` is the entry's id (`None` when the id is the unreadable
column) and `columns` are the unreadable columns in table order. `verify_journal()` and `engrava verify` do not
raise for such a row: they report `valid=False`, at that row's sequence, naming the column. A `sequence_number`
that is not an integer anywhere in the journal is found before any row is read: the result is `valid=False` with
`entries_checked=0` and no `first_invalid_sequence`, so read `valid` before the count. A journaled write needs the
last entry's `sequence_number` and `entry_hash` to link the new entry; when either cannot be read, the write raises
this error for that entry and writes nothing. See [Audit Trail](audit-trail.md#verifying-integrity).

**Calls that refuse a damaged record:**

- every read that hydrates the row: `get_thought()`, `get_thought_versioned()`, `list_thoughts()` (any page that holds
  it), `get_edges()`, `list_edges()`, `get_edge_versioned()`, and the calls built on them. `get_thought()` and
  `get_thought_versioned()` stage no access for a record they refuse;
- every write that reads the row to change it, other than a repair and the exceptions named after this list, with
  journaling on or off: `update_thought()` and
  `update_edge()` that do not replace every damaged column, `confirm_thought()`, `invalidate_thought()`,
  `restore_thought()`, `supersede_thought()` (on the predecessor), `cleanup_expired()` (both strategies),
  `run_hygiene()`, `retire_orphan_reflections()`, `derive_existing()`, and `create_action()` or `update_action()` whose
  terminal status would recompute a damaged source's outcome (the action is not written either);
- these do NOT refuse: the access counters of `record_access()` and `flush_access_buffer()`, which never read the
  payload, and the retirement of a REFLECTION when a delete removes a thought it summarises, which tolerates damaged
  payloads (its journal entry names the damaged columns). A `gc` pass can
  also delete a damaged edge of a thought it deletes;
- `search_hybrid()` and `recall()` with a `collapse_key` that read a metadata value the driver cannot decode, MindQL
  when the driver cannot decode a value it returns, `engrava snapshot` and `engrava export` (see below);
- `scope_partitions()` and so a dreaming run, for a `metadata` document it must decode to learn a scope (text SQLite
  calls invalid, a scope outside the grammar, a BLOB) that cannot become metadata; a document stored as text that
  SQLite reads with a scope that is absent, `null` or a name is met when its partition is read. A decodable scope
  outside the grammar is not damage: its partition is skipped.

**The repairs stay usable** and write what you give them: `update_thought(id, metadata=...)`,
`update_thought(id, provenance=...)`, both together, `update_edge(id, metadata=...)`, `delete_thought()` and
`delete_edge()`. Every damaged column you supply is written, never compared with the stored value, so
`metadata={}` and `provenance=None` land. A repair that leaves another column damaged raises before it writes: replace
both columns, or delete the row. Where a repair journals a before-image, each damaged column is empty (`{}` for
`metadata`, `None` for `provenance`; `"{}"` for the `metadata_json` of a deleted edge's raw image) and the delta lists
the columns under `damaged_columns`. `engrava restore` replaces a damaged row with the snapshot's, and
`engrava restore --clear` removes it, under the restore's usual journal gate and its `--orphan-journal-entries`
override.

**Units inside one call.**

- A standalone `cleanup_expired()` works in batches of 500 and each batch
  is one unit, so a call that meets a damaged expired record selected for archive or deletion refuses the batch that met it, and the batches committed
  before it stay. Inside a caller's transaction or `suspend_auto_commit()` window it is one unit over every candidate.
- `run_hygiene()` after it flushes the access buffer is one unit (the archive and GC stages share one check). The flush
  persists accesses recorded by earlier reads and may run before the refusal; that is bookkeeping, not a record write.
- `create_thought()` and `update_thought()` commit their write first. The cadence auto-cleanup that follows works in
  batches like a standalone `cleanup_expired()`: when it meets a damaged expired record selected for archive or
  deletion, the batch that met it writes
  nothing, the batches committed before it stay, and it logs one WARNING naming the record. An explicit
  `cleanup_expired()` raises. When `update_thought()`
  re-embeds a member, the centroid rebind of the REFLECTIONs that summarise it is a unit of the same kind: it
  checks every such REFLECTION and each of their members before it replaces a centroid, and when it meets damage
  present at that point it writes no centroid and logs one WARNING naming the record (kind, id, columns, cause
  types). Damage that appears after that check leaves the centroids already
  replaced in place, each a complete effect. The derivation run after
  a `create_thought()` is a unit too: it checks every existing row a derived child would reuse before it writes the
  first child, and a damaged one raises whatever `on_error` says (it is never counted as a skip or a failure in
  `DeriveResult`), as does a producer that reads a damaged record; a source committed in its own transaction stands.
- `consolidate()` works one scope partition at a time, and runs promotion, dream edges and reflections of a partition,
  then the orphan sweep and the optional hygiene pass, as separate units. Each reads what it will decode before its
  first write (promotion: the partition's candidate read; the sweep: every REFLECTION and member), so the unit that
  meets damage present at that point writes nothing, and the units that completed keep their effects, each matching
  its journal entries, as on any other error that escapes mid-call. Damage that appears after that read is still
  raised, naming the record; the dream-edge and reflection stages roll back in their window, while promotions and
  sweep retirements already made stay, each a complete effect with its journal entry.
- A real `engrava gc` pass (`--dry-run` does not check) whose eligible thoughts include a damaged one refuses
  before it deletes anything (with
  `--expired` and `ttl.strategy: delete`, an expiry pass that already ran stays committed if the archived pass meets
  the damage), so the rows it removes and the journal entries it writes stay aligned.

The one place that **skips** a damaged record is the by-hash duplicate scan (`create_thought(deduplicate=True)`,
`get_or_create()`, `upsert_by_hash()`, `bulk_store(deduplicate=True)`): a damaged candidate cannot be the match, so it
is passed over, and a usable row behind it still matches. A candidate that is valid JSON but cannot become a record is
named in one WARNING per row and call (kind, id, columns, cause types), however many times the call looks; a candidate
whose `metadata_json` is not valid JSON is passed over without one.

**Raw readers.** A MindQL read returns what SQLite holds. When the driver cannot decode a value (invalid UTF-8 text),
`execute_mindql()` and `engrava query` raise `CorruptRecordError` with `record_id=None` and
`cause_types=("UnicodeDecodeError",)`. A `FIND` or `COUNT` over one table whose failing column is that table's own
payload column sets `record_kind` and `columns`; any other query (a passthrough `SELECT`, an alias, a join, a union,
an expression) leaves the source unknown (`record_kind=None`, `columns=()`). A MindQL mutation is the domain call, so
it raises that call's error, naming the record, when the call does, or when the outcome row's revision read after a
successful call meets a damaged record. SQL your own code runs on a connection it holds, outside a MindQL command's
handler, is its own and meets the driver's error. `engrava snapshot` and `engrava export` check each
payload as above and raise on the first damaged record, leaving no output file; repair first, or copy the database
file.

**Finding damaged records.** SQL alone cannot test whether text is valid UTF-8, so list them with the reads
themselves, which apply exactly the definition above:

```python
from engrava import CorruptRecordError, parse


async def damaged_records(store):
    """List (kind, id, columns) of every stored thought and edge that cannot be read."""
    found = []
    async with store.suppress_access_tracking():
        for kind, sql, read in (
            ("thought", "SELECT thought_id AS id FROM thought", store.get_thought),
            ("edge", "SELECT edge_id AS id FROM edge", store.get_edge_versioned),
        ):
            for row in (await store.execute_mindql(parse(sql))).rows:
                try:
                    await read(row["id"])
                except CorruptRecordError as error:
                    found.append((kind, error.record_id, error.columns))
    return found
```

**A provenance SQLite itself cannot parse.** Two expression indexes evaluate `json_extract(provenance, ...)`. SQLite
evaluates them on a row's old value when an update sets `provenance`, or when the row is deleted or replaced, so a
`provenance` its JSON functions cannot parse makes those statements fail inside SQLite. Damage to the file, or a write
made while the indexes were dropped, can leave one. Each such call checks first and raises `CorruptRecordError` with `repair_blocked=True`, naming the row and
`provenance`, and writes nothing. The test is the indexes' own: the indexed expressions are evaluated on the stored
value, so JSON5 text and a JSONB blob, which SQLite 3.45 and later evaluates, are ordinary damaged payloads that a
repair replaces, while an older SQLite that cannot evaluate them blocks them. To recover, either `restore` the latest
snapshot into a new database file, or run this in one transaction against the file (with no Engrava process using it).
It drops the two provenance indexes, clears every provenance SQLite cannot read as strict JSON (use a `DELETE FROM
thought WHERE ...` with the same condition to remove the rows instead), and recreates the indexes with their schema
definition:

```sql
BEGIN IMMEDIATE;
DROP INDEX idx_thought_prov_session;
DROP INDEX idx_thought_prov_actor;
UPDATE thought SET provenance = NULL WHERE json_valid(provenance) = 0;
CREATE INDEX idx_thought_prov_session ON thought(json_extract(provenance, '$.session_id'));
CREATE INDEX idx_thought_prov_actor ON thought(json_extract(provenance, '$.actor_id'));
COMMIT;
```

## Remote embedding failures

Provider behavior is deliberately provider-specific:

- `OpenAICompatibleProvider` retries transport timeouts/network errors and HTTP
  `408`, `409`, `425`, `429`, `500`, `502`, `503`, and `504`. It makes at most
  `max_attempts` attempts (default `3`), waiting
  `base_retry_delay_s * attempt_number` before each next attempt (default waits:
  1 second, then 2 seconds). Other non-success statuses, such as `400`, `401`,
  `403`, and `404`, fail immediately.
- `OllamaProvider` retries in exactly the same way, with the same `max_attempts` and
  `base_retry_delay_s` knobs. A transport failure that persists across every attempt
  is raised as a `RuntimeError` chained to the `httpx` exception, for both providers.
- `HuggingFaceProvider` does not add an Engrava retry loop.
  `timeout` is passed to `InferenceClient` and defaults to 120 seconds (`timeout=`).
  If the inference request times out, `HuggingFaceProvider` propagates the exception
  raised by `huggingface_hub`.
- Local, callback, and third-party providers define their own failure behavior.

Once provider attempts are exhausted, auto-embedding on the thought a caller
explicitly created or updated never swallows the error. With
`require_embedding=true`, Engrava wraps it in `EmbeddingGenerationError`;
otherwise the provider's original exception is re-raised. A `CorruptRecordError`
that a provider (or a `store_embedding` override) raises by reading a damaged stored
record is neither wrapped nor counted as a failure: it propagates. Strict mode changes
the exception type, **not** the single-item commit boundary. A derived
child's own embedding failure is a separate path: under the default
`on_error="log"` derivation gate, it is logged and derivation continues, so
the call that created or updated the source does not see it (a
`CorruptRecordError`, or a failure that quarantines the connection, still
propagates): see
[Derived records](#derived-records).

For a search that only failed while generating its query vector, retrying the
search after a transient provider recovery does not replay a graph write. For a
write with auto-embedding, inspect the persistence boundary below before doing
anything else. See [Embeddings](guides/embeddings.md) for provider setup and
retry controls.

A provider that answers with the wrong shape has broken its contract, and retrying
cannot repair that. A vector whose length is not the dimension the store declares is
refused with `VectorDimensionMismatchError`. Auto-embed reports the refusal like a
provider failure: a `WARNING` naming the thought (the first refused one, in a
`bulk_store()` batch), then that error, or an `EmbeddingGenerationError` chaining it
under `require_embedding=true`. A batch with a different number of vectors than texts
(`bulk_store()` with auto-embed) raises `EmbeddingProviderContractError` naming both
counts, or an `EmbeddingGenerationError` chaining it under `require_embedding=true`,
before any vector is paired with a row. The thought and the rows follow the persistence
boundaries below.

## Persistence boundaries

### Single thought creation

Outside `suspend_auto_commit()`, `create_thought()` (and therefore `remember()`)
commits the thought and its journal entry before auto-embedding, TTL cleanup,
`on_store`, and automatic derivation run. A later failure leaves the source
thought durable.

Consequences:

- An embedding-provider failure leaves a newly-created thought without an
  embedding. It remains available to direct/FTS retrieval but is absent from
  vector search.
- An `on_store` or derivation failure does not roll back the source. Depending on
  where derivation failed, earlier derived children may already be committed.
- Retrying `create_thought()` with the same ID raises `ValueError`. Retrying
  `remember()` with the default `deduplicate=False` creates another random
  ID; with `deduplicate=True`, a byte-identical existing row is reused and
  a confirmation is recorded on it instead. Neither the default call
  nor the deduplicated one is a repair for a failed embedding.

Use strict embedding mode when callers need the typed thought ID for repair:

```python
from engrava import EmbeddingGenerationError


async def create_with_partial_state(store, thought):
    try:
        return await store.create_thought(thought), True
    except EmbeddingGenerationError as exc:
        persisted = await store.get_thought(exc.thought_id)
        if persisted is None:
            raise RuntimeError("embedding failure did not leave the expected thought") from exc
        return persisted, False
```

The `False` result means "the thought exists but embedding repair is required,"
not "creation failed atomically."

A `BEFORE INSERT` trigger on `thought` that skips the row with `RAISE(IGNORE)` makes
`create_thought()` (and `remember()` and MindQL `CREATE THOUGHT`) raise
`EngravaError`, whose message names the thought id; `engrava remember` and
`engrava query` print that message and exit `1`. The check reads the insert's own
row count inside the insert's savepoint, so the unwind removes whatever the trigger
wrote, and no journal entry, embedding, `on_store` call or derived child follows. The
miss paths of `create_thought(deduplicate=True)`, `get_or_create()` and
`upsert_by_hash()` raise the same error and leave no write reservation open, inside an
empty `suspend_auto_commit()` window too; a transaction the caller held keeps its
earlier work. A deduplication hit is not affected. The undone unit
is the insert's own savepoint: a write a `prepare_thought_for_insert` override made
before that savepoint opened is not part of it and can survive.

`engrava restore` fails the same way on a snapshot thought that a `BEFORE INSERT` trigger
skips, whether the restore merges, is gated by the journal, or runs with `--clear`: it
exits `1`, names the snapshot line and the thought id, and rolls the whole restore back.
The target keeps its rows (a vetoed replacement of an existing id keeps the old row),
the `--clear` deletions are undone, and the restore epoch does not advance.

If the application retains the provider, it can rebuild the same payload and
role-aware dispatch used by auto-embedding, then upsert the missing vector:

```python
from engrava import RoleAwareEmbeddingProvider, ThoughtNotFoundError


async def repair_embedding(store, provider, thought_id):
    thought = await store.get_thought(thought_id)
    if thought is None:
        raise ThoughtNotFoundError(thought_id)

    essence = thought.essence.strip()
    content = thought.content.strip()
    payload = thought.content if content.startswith(essence) else f"{thought.essence}\n{thought.content}"

    if isinstance(provider, RoleAwareEmbeddingProvider):
        vector = await provider.embed_document(payload)
    else:
        vector = await provider.embed(payload)

    return await store.store_embedding(
        thought_id,
        vector,
        model_name=provider.model_name,
    )
```

Use the same provider/model and role prefixes that built the corpus. The store's
model lock rejects an incompatible model or dimension.

### Thought updates

`update_thought()` commits the updated row and journal entry before re-embedding
when `essence` or `content` changed, provided this call owns its outermost
transaction. Nested inside the caller's own `suspend_auto_commit()` window,
nothing is durable yet on any path: the outermost window's exit decides,
rolling back an uncaught failure and everything it inserted. If the update
does commit and query generation then fails, the row contains the new text
but:

- a thought that had no embedding remains unembedded, and stays unfindable by
  vector search;
- a thought that had an embedding retains the old, now stale vector, and
  stays findable by vector search against that outdated content;
- dependent REFLECTION centroids may not yet have been rebound.

Re-read the thought and repair/recompute enrichment. Do not replay the update
unchanged and assume that doing so re-embeds: an update that no longer changes
`essence` or `content` does not enter the re-embedding branch.

### Superseding a thought

`supersede_thought()` makes three writes: the predecessor's closed valid time,
the successor row and the `SUPERSEDES` edge, each with its journal entry. They
run in one savepoint of their own and succeed or fail together. A failure at any
of the three, a failed journal append included, leaves the predecessor open at
its old revision, with no successor, no edge and no journal entry of the call.
That holds at the top level, where the call commits once at its end, and inside a
caller's `suspend_auto_commit()` window, where the caller's earlier writes stay
pending and a failure the caller catches undoes the supersession alone.

The successor's follow-up (auto-embedding, TTL cleanup, `on_store` and
automatic derivation) is `create_thought()`'s, in the same context:

- At the top level the call commits first and the follow-up runs afterward. A
  failure there leaves the supersession durable and is reported as
  `create_thought()` reports it: the provider's own exception, or
  `EmbeddingGenerationError` in strict embedding mode. Re-read the successor and
  repair its enrichment as for any created thought. Do not call
  `supersede_thought()` again for the same predecessor: it already has its
  successor, and the call raises `SupersessionError` (`predecessor_superseded`).
- Inside a caller's window the follow-up runs before the caller commits, and
  derivation is skipped. An error that leaves the window rolls the whole window
  back, the supersession included. One the caller catches before the window
  exits leaves the supersession committed, together with the follow-up effects
  that completed before the error.

A successor that a `BEFORE INSERT` trigger vetoes raises `EngravaError` before the
lineage edge is attempted, and the call rolls back as above.

A `SupersessionError` is raised before any write, so a refused call leaves the
store as it was. With `expected_revision` (the predecessor's token) the token is
checked once, under the write lock, when the predecessor is read; a stale token
raises `StaleDataError`, and a malformed stored restore epoch
`MalformedRestoreEpochError`, in either case before any `SupersessionError`.

### Bulk ingest

`bulk_store()` is different. Source rows, journal entries, and batch-generated
embeddings run inside one `suspend_auto_commit()` transaction. Called on its
own, any exception during that phase, including a provider exception or a task
cancellation, rolls the batch back and nothing from it is persisted. The
`require_embedding` option controls whether a failure of the provider's embed
call is wrapped as `EmbeddingGenerationError`; it does not change the rollback
(see [Embeddings](guides/embeddings.md#when-auto-embed-fails-the-honest-boundary)
for what that covers). The one window the rollback does not cover is a
cancellation that lands during the final commit,
described under transaction contexts below.

Nested inside a caller's own `suspend_auto_commit()` window, the batch shares
that outer transaction: a row error still aborts the batch's own inserts, but
only the outermost window's exit decides commit or rollback. If the caller
catches the propagated exception and the outer window then exits cleanly, the
batch's successful prefix commits along with the rest of the outer block's
work instead of being rolled back.

A row that a `BEFORE INSERT` trigger vetoes raises `EngravaError`, like any other
failing row. The rollback covers the writes owned by the unit that raised: the row's
own insert savepoint, and the whole batch when the call owns the outermost
`suspend_auto_commit()` window (which also owns a raw transaction opened before
entry). It does not cover writes a `prepare_thought_for_insert` override made before
that unit, or effects of hooks outside the database, and a nested batch whose caller
catches the error can commit its successful prefix.

Automatic derivation runs only after the batch window has exited. A derivation failure can
therefore leave the complete source batch durable and zero or more derived
children durable. Reconcile sources by ID/content and use `derive_existing()` to
complete deterministic derivation rather than blindly replaying `bulk_store()`.

### Derived records

A derived child whose insert a `BEFORE INSERT` trigger on `thought` vetoes is not
created and is not an error: its savepoint is unwound (the trigger's own writes with
it), no journal entry, embedding or provenance edge is written, derivation goes on with
the next child under either `on_error` policy, and the child is in none of the
`created`, `reused` and `skipped` tallies, also when its content-addressed identity
already exists. When that unwind itself fails, the connection is quarantined and no
further child is attempted.

Automatic derivation runs after a single-record create (`create_thought()`, `get_or_create()`,
`upsert_by_hash()`, `supersede_thought()`) has run its own write and its `on_store` hook, or, for
`bulk_store()`, once the batch window has exited. Outside a `suspend_auto_commit()` window, each
derived child's row is then committed as its own unit before any embedding and, if requested, its
`DERIVED_FROM` edge are completed. `derive_existing(source_id)` can retry eligible sources. Core attempts to roll a failed child step (the row and its
journal entry, the edge and its journal entry, or an embedding attempt) back to its own
savepoint while that savepoint exists, also when `derive_existing` runs inside the caller's own
`suspend_auto_commit()` window or a raw `BEGIN`. SQLite can still end the whole
transaction (a failed commit, a trigger's `RAISE(ROLLBACK)`, an `ON CONFLICT ROLLBACK`
constraint), and then every pending write goes, the caller's included. An error that then escapes the
outermost window (under `on_error="raise"`, or a `CorruptRecordError` under either
policy) rolls back everything the window holds, earlier children included, unless the
connection is quarantined. When a step's own unwind
cannot itself be trusted to have completed, it terminally quarantines the
connection; that is one of several causes, listed under
[Terminal connection quarantine](#terminal-connection-quarantine).

## Transaction context behavior

`suspend_auto_commit()` groups writes on one store connection. A normal exit
commits once; any exception escaping the block, including task cancellation,
attempts a rollback of the outermost transaction. A successful rollback re-raises
the identical body exception and leaves the connection usable. If rollback also
fails, the store is quarantined before another guarded writer can enter: an
ordinary rollback error is the explicit cause of the original body exception,
while a `KeyboardInterrupt`, `SystemExit` or `CancelledError` the rollback raises
itself takes precedence over the body failure. Otherwise, a cancellation of the
caller that arrives while the rollback runs propagates in place of an ordinary
body error; a `KeyboardInterrupt` or `SystemExit` from the body propagates as
itself.

```python
async def store_atomically(store, first, second, link):
    async with store.suspend_auto_commit():
        await store.create_thought(first)
        await store.create_thought(second)
        await store.create_edge(link)
```

Operational rules:

- Let an error escape the `async with` block. Catching it inside and then leaving
  normally tells the context manager to commit.
- `suspend_auto_commit()` holds a task-reentrant lock for its whole duration: a
  *different* task's write on the same store instance waits for the window
  to close instead of joining its transaction (a wait that is bounded: past
  `write_lock_acquire_timeout_seconds` it raises `WriteLockTimeoutError`), and
  nesting on the *same* task is supported (only the outermost call commits or
  rolls back). Drive the
  window from one task at a time regardless: a second task's write is safe
  from corruption, but it still simply waits, so interleaving unrelated writes
  through a long-running window serialises them for no benefit. See
  [Concurrency](concurrency.md#suspend_auto_commit-is-a-real-exclusive-window)
  for the full contract.
- Automatic on-store derivation is skipped inside a `suspend_auto_commit()` window.
  After the window commits, invoke `derive_existing()` explicitly for sources that need it.
- The rollback branch catches `BaseException`, so `asyncio.CancelledError`
  (and `SystemExit` or `KeyboardInterrupt`) escaping the block body rolls the
  outermost transaction back like any other error. The exception to that rule is
  a cancellation that lands during the outermost window's own `commit()`: the
  commit runs after the body has returned, outside the rollback branch, so it
  may or may not have completed by the time the cancellation propagates. Treat
  the outcome as indeterminate: reconcile the affected IDs from a new store
  before repeating anything, and do not let a later commit decide it. See the
  `suspend_auto_commit()` entry in the
  [0.6 to 0.7 upgrade notes](upgrade.md#06---07) for the change.
- A single call's own commit is indeterminate in the same way. A write call that
  is cancelled while its auto-commit is queued stops waiting at once, and the
  commit may still run, so the write may be durable although the call raised
  `CancelledError`. Reconcile from a new store before repeating it. A
  cancellation anywhere earlier in a call leaves no transaction of the call's
  own behind, except that a deduplicating call cancelled during its duplicate
  probe inside your own window keeps the transaction it opened until the window
  ends. Inside your own `suspend_auto_commit()` window that catches the
  cancellation, a write that had already run (a released write, or a completed
  `record_access()` or `flush_access_buffer()`) is not the call's to undo: it
  stays in the window and becomes durable if the window commits. See
  [Concurrency](concurrency.md#a-cancelled-write-call-leaves-the-connection-as-it-found-it).

For the supported writer topology and task boundaries, see
[Concurrency](concurrency.md).

## SQLite lock contention

SQLite permits many readers but only one writer. Stores opened through
`SqliteEngravaCore.from_config()` or `EngravaManager` set
`PRAGMA busy_timeout=5000`, so a competing connection waits for up to five
seconds before surfacing `database is locked`. A manually supplied connection
keeps its own pragma settings.

`create_thought(deduplicate=True)`, `get_or_create()`, `upsert_by_hash()`,
`bulk_store(deduplicate=True)` and the `revision`-guarded updates
(`update_thought`, `restore_thought`, `update_edge`, `update_action`) convert
contention that outlasts `busy_timeout` into `WriteContentionError`, carrying
`operation` and `attempts`; from `bulk_store` the `operation` reads
`"create_thought"`, the shared dedup path's label. The failed attempt wrote
nothing, so retrying that call outright is safe. Other write
paths can still surface the raw `OperationalError` from the table above.

A `revision`-guarded update that loses a race to another connection reports
`StaleDataError`, not contention it never waited out: when the guarded `UPDATE`
fails busy and the call opened its own transaction, the store runs the same
statement again, with the same revision guard, until `busy_timeout` has elapsed
since the first attempt, and a winner that has committed meanwhile makes the next
attempt match no row. `WriteContentionError` from a guarded update therefore means
the lock stayed taken for the whole `busy_timeout`, and `attempts` is the number of
attempts made. Inside a transaction you opened yourself or a `suspend_auto_commit()`
window the transaction is yours: there is one attempt, `attempts` is `1`, and the
retry is yours. Repeating a guarded update that passed no `expected_revision`
re-reads the row, so a change another writer made to the same field is written over.

A store that migrates when it opens (`ensure_schema()`, `open_store()`,
`engrava migrate`) raises `WriteContentionError` too, once its wait for a peer's
write lock outlasts the open's 60-second budget. `operation` names the step (for
example `core migration to schema version 13`, or `sqlite-vec index rebuild` for the
preparation of a sqlite-vec index: its rebuild, or the rows it adds to a current
index), the step in progress is rolled
back, and a later open carries on from the last step that committed.

Prefer removing contention over adding a generic retry loop:

1. Keep write transactions short.
2. Serialize writes per store/process.
3. Partition independent writers into separate database files with
   `EngravaManager`.
4. Increase `busy_timeout` only when the added tail latency is acceptable.

`busy_timeout` is a latency knob, not a correctness one. It decides how long a
connection waits for the file lock; it does nothing about two stores interleaving
inside one of engrava's read-modify-write operations, which is why only one store
may write a given file
([Concurrency](concurrency.md#multiple-stores-one-database-file)).

If an operation is known to be read-only and repeatable, bounded retry is
reasonable. This example deliberately retries journal verification, not an
arbitrary write:

```python
import asyncio
import sqlite3


async def verify_journal_with_lock_retry(store, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return await store.verify_journal()
        except sqlite3.OperationalError as exc:
            locked = "locked" in str(exc).lower() or "busy" in str(exc).lower()
            if not locked or attempt == attempts:
                raise
            await asyncio.sleep(0.1 * attempt)
    raise AssertionError("unreachable")
```

Do not wrap every Engrava method in this helper. After an ambiguous write error,
query the durable state from a healthy connection and choose a method whose
repetition is known to converge.

## Self-healing search and counters

Search has two intentional degradation paths:

- If the primary FTS5 `MATCH` raises `OperationalError`, Engrava increments
  `fts_match_failure_count`, logs a warning, sanitizes the original query into
  bare mode, and retries once if that leaves a term (`"?"?` leaves none: the FTS
  arm returns no results and runs no second statement). If that fallback also
  fails, the FTS arm returns no results; hybrid search can still use its other
  active arms.
- An empty, all-zero, `NaN`, or infinite query vector has no cosine direction.
  `search_similar()` increments `vector_arm_degradation_count` and returns `[]`.
  A wrong-length vector is not degraded: it raises
  `VectorDimensionMismatchError`. The length is checked first, so an empty
  vector degrades only on a store that declares no embedding dimension (no
  vector backend and no embedding provider configured); where a dimension is
  declared, an empty vector is a wrong-length vector and raises.

The counters are cumulative per store instance and reset when a new store is
constructed. Alert on growth/deltas, not merely on a non-zero lifetime value:

```python
async def recall_with_degradation_flags(store, query):
    fts_before = store.fts_match_failure_count
    vector_before = store.vector_arm_degradation_count

    result = await store.recall(query)

    return (
        result,
        store.fts_match_failure_count > fts_before,
        store.vector_arm_degradation_count > vector_before,
    )
```

An unavailable FTS5 index returns an empty FTS arm. Failure to load the optional
`sqlite-vec` extension at store setup logs a warning and falls back to exhaustive
NumPy search; it does not increment `vector_arm_degradation_count`. Runtime
backend failures outside the two cases above are not covered by a blanket
self-healing guarantee.

See [Search](search.md#graceful-degradation) and
[Observability](observability.md#observability-signals) for the result-level and
metrics-level signals.

## Terminal connection quarantine

`ConnectionQuarantinedError` means Engrava could not prove that a rollback or
unwind it depends on completed, or that the connection's last operation ever
reported. The old connection may have an indeterminate open transaction, so the
store revokes database access for new operations and replaces its internal connection with a
failing proxy. This state never clears. Any of these triggers it:

- the savepoint unwind of a guarded write (`update_thought`,
  `restore_thought`, `update_edge`, `update_action`, a derived child's row
  insert or edge insert) failed;
- the savepoint unwind of a `delete_thought` failed, including a delete made
  through the TTL delete strategy or hygiene garbage collection: an ordinary
  error such as a trigger veto can cause this, and the derived-records seam need
  not be involved;
- the outer transaction's body failed and its rollback also failed, or the
  compensating rollback after a failed commit could not complete;
- `close()` gave up waiting on the physical close after
  `close_timeout_seconds`: see
  [Deployment](deployment.md#if-the-worker-never-answers);
- a write call's statement had not finished within `close_timeout_seconds` of its
  write unit first seeing a cancellation or a failure, because the worker did not
  answer; a call with nested units, a deduplicating create for one, can spend one
  such bound per unit. The reason names the unit and the statement, for example
  `insert_new_thought_row could not settle its BEGIN`. A worker that answers in
  time costs nothing: the call waits for its queued statements and unwinds from
  what they did.

The call that triggered the quarantine can surface its original error (or a
cancellation, or a second `KeyboardInterrupt` or `SystemExit`, that outranks
it); a `close()` whose bound expired raises `ConnectionQuarantinedError` itself. Once quarantine is installed, the next
newly-admitted public operation that reaches the database raises
`ConnectionQuarantinedError` (`close()` catches it from its flush).
This includes a writer already queued on the failed
window's lock: it cannot commit that window's abandoned writes. Retirement does
not wait for physical close, which may fail or remain pending; a concurrent
`close()`, on an owned store or on one built with the manual constructor, shares
that same physical-close task under its existing bound. A separately retained
caller-owned raw connection is outside the core admission guarantee.

Close the old store, open a new one, and inspect durable state before deciding
what to repeat:

```python
from engrava import ConnectionQuarantinedError, SqliteEngravaCore


async def replace_and_reconcile(store, config_path, source_id):
    try:
        source = await store.get_thought(source_id)
    except ConnectionQuarantinedError:
        await store.close()
        store = await SqliteEngravaCore.from_config(config_path)
        source = await store.get_thought(source_id)

    if source is not None:
        await store.derive_existing(source.thought_id)
    return store
```

The caller owns the returned replacement and should close it during normal
shutdown.

Do not retry against the quarantined instance, including through its journal.
Quarantine detaches the real connection and schedules its best-effort close even
when the store was built with the manual constructor. Any external reference to
that same connection must still be treated as revoked and discarded.

On a store built with the manual constructor, `close()` closes nothing itself, but
it waits for the close quarantine started, for at most `close_timeout_seconds`
(the same wait an owned store's `close()` makes), and raises
`ConnectionQuarantinedError` when that wait expires. Close your own reference to
the connection only once `close()` has finished its wait: on aiosqlite 0.22 two
overlapping closes of one connection never return, so after a
`ConnectionQuarantinedError` from `close()` leave the connection to quarantine's
close, and after a cancellation of it call `close()` again before closing the
connection. See
[Deployment](deployment.md#graceful-shutdown) for the shutdown shape.

## Idempotency and convergence

Use these contracts narrowly:

| Operation | Repetition contract |
|---|---|
| `invalidate_thought(id, same_valid_until)` | Idempotent; converges to the same valid-time boundary |
| `invalidate_edge(id, same_valid_until)` | Idempotent; converges to the same valid-time boundary |
| `derive_existing(source_id)` | Can retry eligible sources |
| `upsert_by_hash(same_desired_record)` | State-convergent on the mutable fields, but a first-call post-commit enrichment failure still needs explicit reconciliation/derivation |
| `store_embedding(thought_id, same_vector, same_model)` with the default deterministic embedding ID | Upserts the same vector, but refreshes embedding metadata such as `created_at`; convergent, not byte-identical |
| `create_thought()` | Not idempotent; the same ID raises and a new ID creates another row |
| `remember()` | Not idempotent; each call creates a fresh ID unless content deduplication is requested |
| `create_thought(deduplicate=True)` / `get_or_create()` | Prevent duplicate content rows, but each hit records a confirmation; not observationally idempotent |
| `bulk_store()` | Atomic through source+embedding commit when it owns that transaction outright: nested inside a caller's own `suspend_auto_commit()`, a caught row error can still commit the batch's successful prefix, while a caught embedding failure (see [API reference](api-reference.md#exceptions)) commits every row the batch inserted instead, since that failure only fires after every row is already in; either way, not safe to replay blindly after a post-commit derivation failure |
| Retrieval calls | Do not mutate graph content, but can buffer access-frequency events when access tracking is enabled |

When an API is not listed as idempotent, assume that retry requires an
application-level operation key and a read-back/reconciliation step.

## Related documentation

- [API Reference](api-reference.md): signatures, return types, and typed errors
- [Troubleshooting](troubleshooting.md): symptom-to-fix entries
- [Concurrency](concurrency.md): WAL, busy timeout, and writer topology
- [Embeddings](guides/embeddings.md): providers, model locks, and retry settings
- [Observability](observability.md): metrics and degradation signals
- [Backup & Recovery](backup-and-recovery.md): WAL-safe backup and restore
