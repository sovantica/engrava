# Known Limitations

This document covers platform-specific notes, constraints, and known issues.
For the consolidated threat and trust-boundary model, see [Security](security.md).

## Search is unscoped by default (multi-tenant caveat)

`search_hybrid()` / `recall()` / `search_similar()` span the **entire store** by
default: there is no implicit per-user or per-session boundary. If you keep
multiple tenants' thoughts in one database file, an unfiltered search can return
another tenant's memories.

Two supported ways to isolate:

- **A file per tenant** (the strongest boundary): one store per tenant, managed
  via `EngravaManager`. Isolation is then the file boundary itself.
- **Scoped retrieval within one file**: pass `filters=` / `visibility=` to
  `search_hybrid()` or `recall()` to constrain results to a metadata scope
  (e.g. an owner or session key). The public `search_similar()` and
  `search_fts()` methods do not accept those metadata filters. See
  [Search](search.md#scoped-retrieval).

Choose file-per-tenant when tenants must never share a file; use scoped filters
for soft, in-file partitioning.

## Metadata paths below the top level

A filter or a collapse key on a top-level metadata key (`$.scope`, `$.owner`) reads the key exactly. A path with more
than one segment, or with an index (`$.a.b`, `$.tags[0]`), is read by SQLite's own path rules, so a key below the top
level that holds an escaped NUL character is read as the shorter key there.

## Dreaming / consolidation: mechanism, not a proven retrieval lift

The built-in `DreamingExtension`'s default signals make no LLM calls, and
reflection content is built by a structural function; a custom
signal registered via `custom_signals` runs whatever code it contains,
including a call to an LLM. Consolidation is: scoring, and, conditional on
gates, thresholds, and caps, promotion to priority boost, association edges,
and reflections. Those are real
**mechanical** ranking effects, but Engrava makes **no claim that enabling
dreaming improves retrieval accuracy. The v0.5/v0.6-candidate frozen synthetic
snapshot measured aggregate recall@5 at `0.80` with Dreaming off and `0.70` with
it on, even though the separate curated release gates passed. Enable it for the
cognitive-hygiene mechanics it provides, not for an expected accuracy gain. See
[Dreaming](dreaming.md) and the current [benchmark evidence](benchmarks.md).

## Embedding-provider conformance is not checked at construction

`EmbeddingProviderProtocol` requires public `dimension` and `model_name`
members, but the protocol is **structural**: a store accepts any object passed
as `embedding_provider=` and only discovers a missing member when it reads one.
A provider that keeps the dimension privately (`self._dimension`) with no public
property therefore constructs cleanly and fails later (on the first vector
search that has to ask the provider) with `EmbeddingProviderContractError`
naming the class and the member. A store whose vector backend is `sqlite-vec`
takes the dimension from its dimension-typed `vec0` table instead, so that search
path does not ask the provider for it; `verify_embedding_model()` asks
regardless.

This is deliberate. Construction does not read the member, and a store that
never searches by vector, and never calls `verify_embedding_model()`, never
needs it, so failing at construction would reject stores that work without it. Call
`verify_embedding_model()` after construction when you want the failure at
startup instead.

`dimension` is a required member of the protocol. See
[Upgrade](upgrade.md#05---06).

## HuggingFace model lookup has no timeout

`HuggingFaceProvider` gives its inference request a 120 second phase timeout
(`timeout=`, `None` for none). For a model named by id, such as the default
`sentence-transformers/all-MiniLM-L12-v2`, `huggingface_hub` first looks the model
up through its own process-wide HTTP session. That session has no timeout and
other code in the process shares it, so Engrava does not reconfigure it: the
lookup has no timeout at all, and the `timeout` on the request that follows applies to
each phase of that request, not to its whole duration. Pass an endpoint URL as `model_name` to skip the lookup. See the
[embeddings guide](guides/embeddings.md#huggingfaceprovider-huggingface-inference-api).

## Validity intervals cannot be inverted

The bi-temporal `valid_from` / `valid_until` bounds on a `ThoughtRecord` or
`EdgeRecord` describe a forward interval. When **both** bounds are set, engrava
**rejects** an inverted interval (`valid_from` strictly after `valid_until`):

- **On write**: construction fails with a `ValidationError`; the store's update
  path re-validates the whole record, so a change that would invert a stored
  interval is refused; and `invalidate_thought()` / `invalidate_edge()` reject a
  `valid_until` earlier than the record's stored `valid_from`.
- **On read**: the invariant lives in the domain model, and the store
  reconstructs that model whenever it loads a full record (`get_thought()`,
  `list_thoughts()`, `get_edges()` and `list_edges()`). A row that became
  inverted **out of band** (for example one written by an older engrava build,
  or edited directly in the database file)
  therefore raises a `ValidationError` when it is loaded through one of those
  calls, rather than silently returning a corrupt interval. This is a
  deliberate fail-loud choice for a data-integrity fault. Ranked search is the
  exception: `search_fts()`, `search_similar()`, `search_hybrid()` and
  `recall()` return ids and scores without rebuilding the model, so an inverted
  row can still appear in their results, and the `ValidationError` surfaces
  only when you load that record (for example with `get_thought()`). If you are
  upgrading a database that may contain such rows, repair them (set the
  offending bound to `NULL`, or correct the order) before reading.

Bounds are compared as UTC-normalised instants, so differing offsets are
reconciled before the check. Two cases are **not** inversions and remain
accepted:

- **Equal bounds** (`valid_from == valid_until`): a zero-length interval is a
  legitimate instantaneous fact.
- **An open bound** (`valid_from` or `valid_until` is `None`): the interval is
  open on that side (see [The bi-temporal model](bitemporal.md)).

There is no way to store a fact "valid from June to March"; express an open-ended
fact with a `None` bound instead.

## macOS SQLite Extension Loading

macOS ships with a system SQLite that has extension loading disabled by default.
If you use the `vec` extra (`pip install engrava[vec]`), you may encounter:

```
sqlite3.OperationalError: not authorized
```

**Workaround:** Install Python via Homebrew or pyenv, which links against a
full-featured SQLite build:

```bash
brew install python@3.12
# or
pyenv install 3.12
```

## aiosqlite Proxy Architecture

engrava uses [aiosqlite](https://github.com/omnilib/aiosqlite) which runs
SQLite on a dedicated background thread and proxies calls via `asyncio`.
This has implications:

- **Connection objects** should not be shared across event loops.
- **Long-running SQL statements** block the background thread: it runs one call
  at a time, so a slow statement delays every other call on that connection. An
  open transaction alone does not: while a `suspend_auto_commit()` window sits
  idle, other tasks' reads still run. What the window does hold is the store's
  write lock, so a different task's write waits for it, for at most
  `write_lock_acquire_timeout_seconds`, and raises `WriteLockTimeoutError`
  after that: a long hold can make the waiting write fail instead of complete
  (see [Concurrency](concurrency.md)). Keep transactions short.
- **WAL mode** is used by default for concurrent read access. Writes are
  serialized by SQLite's single-writer lock.
- **Two overlapping closes of one connection never return on aiosqlite 0.22.**
  The later close stays pending for good; aiosqlite 0.20 and 0.21 return from
  both. A store built on your own connection (the manual constructor) can have a
  close of it running that you did not start: quarantine closes that connection
  too. `store.close()` waits for that close, so closing your connection after a
  `store.close()` that returned normally is safe. You can still hang if you close
  the connection without closing the store first, or after `store.close()` raised
  `ConnectionQuarantinedError`, or was cancelled and not called again, because
  quarantine's close may still be running. Leaving `async with
  aiosqlite.connect(...)` is such a close. In those cases leave the connection to
  quarantine's close, and after a cancellation call `store.close()` again first.
  See [Graceful shutdown](deployment.md#graceful-shutdown).

## sqlite-vec Pre-v1 Status

The [sqlite-vec](https://github.com/asg017/sqlite-vec) extension is pre-v1.
engrava pins `>=0.1.0,<0.2.0` to avoid breaking changes. When sqlite-vec
reaches 1.0, the pin will be relaxed.

Without the `vec` extra, engrava falls back to a brute-force cosine scan done
with NumPy: cost grows with the eligible embedding population. Run
`pip install 'engrava[vec]'` to use the compact compiled `vec0` backend
instead, but note that the pinned sqlite-vec 0.1.x line still performs an
**exhaustive linear KNN scan** over a tightly packed columnar store: it is
not an approximate or sub-linear index. Relative latency and memory use
between the two backends depend on your data and hardware; measure your own
p95 latency and see
[Performance](performance.md#the-brute-force-ceiling-and-how-to-pass-it).

**A fetch window the live rows do not fill.** `vec0` applies its `k` before
expired, archived and retired rows are filtered out, so such rows nearest a query
can fill the whole fetch window. When that happens and fewer than `top_k` live
rows remain, engrava discards the `vec0` answer and runs the exact NumPy scan
instead, so the query returns what the NumPy backend returns. The price is one
scan of the eligible embeddings for that query. It can repeat: the `archive` TTL
strategy, and any other archiving (memory hygiene forgetting included), leaves an
archived row's vector in the `vec0` index, where it keeps taking a slot of the
window; under the `delete` strategy the vector goes with the row. A window the
index exhausted, or whose farthest row the `threshold` rejected, is used as it
is, and an ordinary query costs one `vec0` statement and no scan.

**The two backends still score similarity differently.** `vec0` computes cosine
distance in float32 and the NumPy backend in float64, and the fallback above does
not change that:

- A row within float32 rounding of the `threshold` can be kept by one backend and
  not by the other.
- Overflow or underflow in `vec0`'s intermediate arithmetic, also on finite,
  nonzero vectors (components near `1e20` or `1e-30`, say), gives a null or wrong
  distance, and its ranking drops or mis-scores the row where NumPy scores it.
- A zero vector gets no distance from `vec0`, while NumPy scores it `0.0`.

## FTS5 Availability

FTS5 is included in the standard SQLite build since version 3.9.0 (2015).
Most Python distributions include it. If FTS5 is not available, creating the
schema fails: `ensure_schema()` (and so opening a new store) raises a
`sqlite3.DatabaseError` and the store does not open. Separately, on a store that
is already open, `search_fts()` returns an empty list rather than raising when
the `thought_fts` table does not exist.

To verify FTS5 support:

```python
import sqlite3
conn = sqlite3.connect(":memory:")
conn.execute("CREATE VIRTUAL TABLE test USING fts5(content)")
conn.close()
print("FTS5 is available")
```

## Concurrent Write Safety

SQLite supports one writer at a time. With WAL mode, readers do not block
writers and vice versa. `aiosqlite` marshals every call onto one background
thread, so concurrent tasks' **statements** do not run at the same time.

That is statement-level serialisation, and it is not by itself operation-level
safety. Engrava's update methods (`update_thought`, `restore_thought`,
`upsert_by_hash`, `update_edge`, `update_action`) read the row, apply the change
in memory, then write. Two genuinely concurrent tasks **sharing one store
instance** are serialised end to end by an in-process write lock, so one
task's own read-modify-write cannot be corrupted by another's landing mid-way:
see [Concurrency](concurrency.md#many-async-tasks-one-store). What survives
as a real gap is a competing write from **outside** that lock: a same-task
nested call reached through a caller-owned hook, or a write from a *second
store on the same database file* (a second connection, or a second process).
Every core row carries a `revision` column that every guarded update
checks and increments atomically, so a competing write landing in either of
those gaps makes the guard match no row and raises `StaleDataError` (nothing
of the rejected update is written) rather than silently overwriting. Two
writers editing the same field, serialised through that guard, still resolve
last-write-wins, which is the correct outcome for two genuine edits; what the
guard removes is a write being torn or lost without any signal at all. A read in
one call and a write in a later one are covered by none of this unless you opt
in: for a thought, an edge or an action, a revision token from
`get_thought_versioned()`, `get_edge_versioned()` or `get_action_versioned()`,
passed back as `expected_revision`, makes the later write raise `StaleDataError`
if the row's `revision` moved in between. The calls without it behave as
described above, and the token does not make a second writer on one file a
supported topology. See
[Optimistic concurrency](concurrency.md#optimistic-concurrency-and-staledataerror)
for the full contract.

**Only one store may write a given database file.** The locks that order
engrava's own operations live on the store instance, so a second store (in
another process, or a second connection in this one) is outside all of them.
WAL and `busy_timeout` keep the *file* intact under that topology, and the
`revision` guard above keeps a lost-update race from landing silently; neither
makes multiple concurrent writers on one file a supported topology.

The full contract, the guarantees that do hold, and the idioms that close the
gap are in [Concurrency](concurrency.md). For multi-service setups via
`EngravaManager`, each service has its own database file with independent
locking: that is the supported way to run independent writers.

Separately: if the store ever quarantines its connection (an internal safety
response to an indeterminate transaction), quarantine revokes admission
synchronously: any new operation that touches the database or its journal then
fails fast with `ConnectionQuarantinedError`, so no write can flush an orphaned
transaction. A call that never reaches the database can still return, for
example `search_fts()` with an empty query text, or `search_similar()` with a
degenerate query vector that passes dimension validation, which returns `[]`.
Quarantine does not retract an operation already in flight: a reader admitted
just before quarantine may complete a possibly-stale read on the pre-quarantine
connection (never a commit). During quarantine the physical connection close is
a detached, best-effort cleanup; a permanently-hung close cannot commit anything, but a
wedged worker thread is non-daemon and keeps the process from exiting (see
[Deployment: If the worker never answers](deployment.md#if-the-worker-never-answers)).

## Embedding Dimension Consistency

All embeddings for a given database must use the same dimensionality. Mixing
dimensions (e.g., 384 and 768) is not supported. What happens:

- Writing a vector whose length differs from the dimension the store declares
  (the vector backend's, otherwise the provider's `dimension`) raises
  `VectorDimensionMismatchError` before anything is written, on either backend.
- On a store that declares no dimension (no vector backend, and no provider that
  knows its dimension), a dreaming centroid is held to the width the store
  already holds: the stored identity's `embedding_dimension`, else the width of
  one stored embedding row of any kind. A different width raises
  `VectorDimensionMismatchError`; with neither, the centroid takes any width.
  An ordinary embedding on such a store is checked by the stored identity.
- With the NumPy backend, once a store holds vectors of two lengths (written by
  an older build, say), a search raises: `VectorDimensionMismatchError` for a
  query whose length differs from the first stored vector's, and a `ValueError`
  from NumPy for a query of that length.

Engrava also checks the stored model identity (name, dimension and document
prefix); a mismatch it finds is reported as `EmbeddingModelMismatchError`. The
model check runs on every embedding write and on every `verify_embedding_model()`
call on a store that has a provider (not only the first), so it does not stop
comparing after the first write.

A first `store_embedding()` call whose own write fails (a `thought_id` naming no
`thought` row, say; a vector of the wrong width is refused before the identity
is touched) locks nothing: the model identity commits only
together with that first write actually landing, so a corrected retry on the
same store is not refused by an identity a failed call left behind.

A deliberate CLI re-embed is available while restoring a snapshot into a
configured direct database or service. Pass `--config`: direct mode uses the
top-level `embeddings` provider, while service mode prefers its per-service
override and otherwise uses the top-level provider. Without a configured
provider, use `--skip-embeddings` or preserve the source vectors. See
[CLI restore](cli.md#restore).

## Query-vector dimension mismatch

Distinct from the DB-wide **Embedding Dimension Consistency** above (which is
about the *stored corpus* all sharing one dimension): this is about a single
**query** vector whose length does not match the store's embedding dimension.

`search_similar()` (and the vector arm of `search_hybrid()`, when that arm
actually runs, which needs a positive `vector_weight`; at `0.0` an explicit
`query_vector` is neither read nor checked, so this section does not apply)
computes cosine similarity between the query vector and stored embeddings,
which is only defined when both share a dimension. A wrong-length query
vector is a caller-contract violation, so it is **raised loudly** as
`VectorDimensionMismatchError` (carrying `expected` and `actual`) rather than
silently returning an empty result. The check is dimension-only and runs before
the degeneracy check, so a wrong-length all-zero vector is a dimension error, not
a [degenerate-vector degradation](observability.md#observability-signals).

> **Catch the typed error.** The wrong-dimension case raises
> `VectorDimensionMismatchError` (a subclass of `EngravaError`, **not** of
> `ValueError`). A caller that wraps a vector search catches
> `VectorDimensionMismatchError` (or `EngravaError`); a plain `ValueError`
> handler does not match it.

## Archived thoughts and default retrieval

Archived thoughts (`lifecycle_status = ARCHIVED`) are **excluded from default
retrieval** on every ranked read: `search_hybrid()`, `recall()`, `search_fts()`,
and `search_similar()`. This is the retrieval side of
[Forgetting](memory-hygiene.md) (an **opt-in, off-by-default** hygiene loop), but
the exclusion applies to **any** archived row, whether or not that loop is enabled:
a forgotten (archived) thought stops surfacing without being deleted.

- **TTL archive:** the exclusion also covers the TTL `archive` strategy: a
  TTL-expired, archived thought drops out of default search too.
- **Reversible:** `restore_thought()` re-activates a row, and `include_archived=True`
  re-admits archived rows for a single call without restoring them.
- **Not applied to counts/listing:** `count_thoughts()` and `list_thoughts()` still
  include archived rows (they are not ranked retrieval): filter on
  `lifecycle_status` yourself if you need them excluded there.

## Deletion on a database that has not been migrated

A database below the core-12 schema (the migration that adds
`ON DELETE CASCADE` to `edge`, `embedding`, and `action`) has no cascade to
remove a deleted thought's child rows. What the code does about that:

- **Child rows are deleted explicitly.** `delete_thought`, the TTL `delete`
  strategy, and hygiene GC each issue their own deletes for a thought's
  `edge`, `embedding`, and `action` rows, in the same savepoint as the
  parent delete, which runs first, instead of relying on the cascade.
- **Reconciliation only backfills for an owner that matches a thought.**
  `sync_embeddings` (the pass that runs when a sqlite-vec backend opens)
  backfills a vector only for an `embedding` row whose owner id matches a
  row in `thought`.
- **The purge is the same join.** The sweep that removes orphaned
  `embedding_vec` rows (on reconcile, and in `engrava gc`) treats a vector
  as orphaned when its `embedding` row is gone or its owner id matches no
  row in `thought`.
- **Search resolves through a join that requires the thought row.** Both the
  `vec0` rowid-to-id resolution and the post-search eligibility check
  confirm that a `thought` row with that id exists (and is otherwise
  eligible) rather than only checking that it isn't *excluded*; an id that
  matches no `thought` row is dropped, not passed through by default.
- **A trigger that skips a child delete is not detected.** A trigger you install
  on `edge`, `embedding` or `action` that skips the child delete with
  `RAISE(IGNORE)` is not noticed: when the child table has its foreign-key
  constraint and enforcement is on, `delete_thought` fails with `IntegrityError`;
  without that constraint (an unmigrated database) or with enforcement off, it
  returns `True` and the skipped child rows stay. A trigger that raises
  (`RAISE(ABORT)` or `RAISE(FAIL)`) fails the call and keeps the thought.

**Historical residue.** On a pre-core-12 schema an older engrava build left
a deleted thought's `embedding` row behind, since nothing removed it.
`engrava migrate` runs the core-12 step, which recreates the three child
tables with `ON DELETE CASCADE` and purges the orphan rows that had already
accumulated.

```bash
engrava --db engrava.db migrate
```

**A new thought under a reused id does not inherit a leftover vector.** An
`embedding` row can outlive its thought on any schema version: an older
build's delete on a schema without the cascade, a delete made with foreign
keys off, or a database whose schema stamp claims more than its tables
have. When a thought row is inserted (`create_thought()`, the insert of
`get_or_create()` or `upsert_by_hash()`, a derived child, or a row of
`bulk_store()`), any `embedding` row still naming that id is removed in the
same write, and so is its `embedding_vec` vector when the store's active
vector backend is sqlite-vec. The new thought starts without a vector, and
a search by the deleted thought's meaning does not return it. This costs
one indexed lookup per insert (one per 500 rows in `bulk_store()`) and
deletes nothing when there is nothing to remove. Only a row that is really
inserted triggers it: a deduplication hit, or a derived child that was
already stored, keeps its own vector. A leftover that a migration adopted
before 0.8.0, under an id that already belongs to a stored thought,
is not removed by this.

**Limitation: a store without the sqlite-vec backend leaves `embedding_vec`
alone.** A store whose vector backend is numpy does not touch the
`embedding_vec` table when it inserts or deletes a thought. A database once
opened with sqlite-vec and later written without it can therefore keep
vectors in `embedding_vec` that a later sqlite-vec open serves for a newer
thought.

**`engrava gc` refuses instead of running on a database below head.**
`gc` (and every other built-in command that deletes user data)
exits non-zero and names `engrava migrate` rather than proceeding on an
unmigrated database. A read-only command (the list is under
[Schema-version checks](cli.md#schema-version-checks), which also names the one
exception, `recall` under `--config`) is allowed to run against a behind
schema, because refusing an ordinary read for a pending
migration would do more harm than good; it warns
on stderr that the schema is behind rather than staying silent about it.

## A damaged stored record stops what reads or writes it

A thought or edge whose `metadata_json` or `provenance` SQLite accepts but Engrava cannot turn into its record (invalid
UTF-8, JSON that is not an object, a nested array, a provenance that is not a provenance object) can come from a
hand-edited or damaged file, or from a restored snapshot. Until it is repaired, it stops every read that hydrates it
(`get_thought()`, a `list_thoughts()` page that holds it, `get_edges()`, `list_edges()`, the commands built on them)
and every write that reads it to change it, other than a repair and the exceptions in
[A damaged stored record](error-handling.md#a-damaged-stored-record), each with a `CorruptRecordError` naming the record. That includes expiry cleanup,
hygiene, `confirm_thought()`, `supersede_thought()` and `engrava gc` (for its eligible thoughts; `--dry-run` does not check), which refuse the whole batch they would have
written the record in. `count_thoughts()`, `engrava info` and search scoring do not hydrate and keep working.

- **Find and repair.** The reads name the record; the snippet in
  [A damaged stored record](error-handling.md#a-damaged-stored-record) lists every damaged thought and edge, and
  `update_thought()`, `update_edge()`, `delete_thought()` and `delete_edge()` repair or remove one. Engrava does not
  rewrite a row on its own.
- **A provenance SQLite cannot parse** blocks the repairs that would fail inside SQLite (an update that sets
  `provenance`, a delete, a restore that replaces the row) with `repair_blocked`; the same page gives the recovery.
- **Your own SQL.** SQL an extension runs on the connection it holds is its own: it meets the driver's error for
  invalid UTF-8 text, which can quote the value.
- **Snapshots from before 0.8.0.** A payload stored as a BLOB was written to a snapshot as base64 and restores as text,
  which reads then name as damaged. Repair those rows after the restore.
- **Other columns.** A value in another column that Engrava cannot decode or validate (for example a type outside its
  set, a timestamp that does not parse, or a `consolidated_from` that is not JSON) is not named: the reads that
  hydrate that row, and `update_thought()` or `update_edge()` on it, fail with the underlying decoding, validation or
  driver error, often a `ValueError`, which can quote the value. With journaling on, deleting the row can fail the
  same way. Repair the cell with SQL.

## Maximum Database Size

SQLite supports databases up to 281 TB (theoretical). In practice, engrava
has been tested with databases up to ~10 GB (millions of thoughts) without
issues. Performance depends on index coverage and query patterns.

## `HybridSearchResult.backends_used` Is an Open Set

`backends_used` is a `frozenset[str]` that may grow as new scoring signals
are added (e.g. `"priority"` was added in v0.3.0). Do **not** compare it
with exact equality (`== {"fts5", "vector"}`). Use subset checks instead:

```python
assert {"fts5"} <= result.backends_used  # preferred
```
