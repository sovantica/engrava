# Deployment

How to run Engrava in production: opening the store, the database files on disk,
multi-worker setups, and shutting down cleanly. Engrava is an in-process library;
"deployment" means how your process opens and owns the database.

For the concurrency model behind these recommendations, see
[Concurrency](concurrency.md). For backups, see
[Backup & Recovery](backup-and-recovery.md).

## One store per process, opened at startup

Open the store **once at process startup** and reuse it for the process's
lifetime. `from_config` opens and **owns** the connection (it applies the schema
and the right PRAGMAs), so use it as an async context manager that spans your
app's life:

```python
from engrava import SqliteEngravaCore


async def main() -> None:
    async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
        # Hold this store for the lifetime of the process / app.
        await run_app(store)
```

- **Do not open a new store per request.** Opening a store applies schema checks
  and PRAGMAs; doing it per request is wasteful and multiplies open handles to
  the same file.
- **Do not share one store across event loops.** The store holds `asyncio.Lock`s
  that bind to one loop the first time they have to wait, and reject a waiter
  from any other loop: see
  [Concurrency](concurrency.md#many-async-tasks-one-store). One store belongs to
  one running loop.
- **Share that one store across the tasks in the loop.** You do **not** need a
  pool of stores for in-process concurrency. A guarded write's own read and
  write are one critical section across tasks, so a genuinely concurrent
  task's whole operation does not land in the middle of another's, except that
  `get_or_create` and `upsert_by_hash` release the lock between their two
  probes on a miss when not nested inside a `suspend_auto_commit()` window. Two
  tasks editing the *same field* of the same row leave only the later one's
  value in place. What this does not cover by default is a read-modify-write
  *your own code* spans across two separate calls; for a thought, an edge or an
  action, an opt-in revision token covers it. See
  [Concurrency](concurrency.md#many-async-tasks-one-store) for the exact
  guarantees and the idioms that close that gap.

## The database files on disk

In WAL mode (the default for file databases opened via `from_config` or `open_store`), SQLite
keeps **three** files side by side:

| File | Purpose |
|---|---|
| `engrava.db` | The main database. |
| `engrava.db-wal` | The write-ahead log: **uncommitted and recently-committed data lives here** until checkpointed. |
| `engrava.db-shm` | Shared-memory index for the WAL. |

Operational consequences:

- **Use a WAL-safe backup method**: copying only the `.db` file (or copying the
  three files non-atomically while writes continue) can capture inconsistent
  state. See [Backup & Recovery](backup-and-recovery.md) for the live-vs-stopped
  options.
- **Put them on a real local filesystem.** SQLite + WAL on networked filesystems
  (NFS, some container overlay mounts) can corrupt or fail locking. Use a local
  disk or a properly-configured volume.
- **Permissions.** The process needs read/write on the directory (SQLite creates
  and deletes `-wal`/`-shm`), not just the `.db` file. Lock the directory down to
  the service user.

## Containers

- **Mount a volume for the database directory**, not just the file: SQLite needs
  to create the `-wal`/`-shm` siblings next to the `.db`.
- Point `database.path` in your `engrava.yaml` at the mounted volume: that's the
  setting `from_config` reads. (`ENGRAVA_DB` is a **CLI-only** fallback for the
  `engrava --db` flag; it does **not** configure `from_config`, so application
  code should set `database.path`, not rely on `ENGRAVA_DB`.)
- One container instance = one writer. If you scale to multiple replicas, they
  must **not** all write the same database file: that is unsupported, not merely
  contended (see
  [multiple stores, one file](concurrency.md#multiple-stores-one-database-file)).
  Either run a single writer replica, or give each replica its own database via
  [`EngravaManager`](concurrency.md#per-service-isolation): construct it with
  the full `EngravaConfig` (not just `config.services`) so each replica's
  store gets the same journal, hygiene policy, TTL, hooks and dreaming
  settings a single-database `from_config` open would.

## Multiple workers

Engrava supports **one writing store per database file**. For multi-worker app
servers (Gunicorn/Uvicorn workers, etc.):

- **WAL lets many readers and one writer coexist**, across processes as well
  as within one. Reads issued through one store instance still serialise on
  that store's single connection (see
  [Concurrency](concurrency.md#many-async-tasks-one-store)); it is separate
  store instances, including across processes, that read concurrently.
- **Route every write to one process.** Two workers writing one file is not a
  contention trade-off you can tune with `busy_timeout`. A guarded update
  whose read-to-write window another writer's guarded write lands in raises
  `StaleDataError` instead of silently overwriting that write (the write that
  landed first succeeds; the stale one raises). Deduplication does not duplicate
  across stores apart from a raw-transaction fallback. Other cross-store races
  remain, so one writer per file is the contract. See
  [Concurrency: Multiple stores, one database file](concurrency.md#multiple-stores-one-database-file).
- **Workers that start together after an upgrade converge.** If they all find
  the database behind, the one that takes the write lock migrates it and the
  others wait and find the work done. A stale sqlite-vec index is rebuilt the
  same way, once: the others wait for the lock under the open's budget and find
  the index current. A read-write open of a sqlite-vec store takes the write
  lock for its index on every open, so it can wait for a writer even when the
  schema is current, under the same budget (a store class that does not keep the
  index current, and a database that has no index-currency counters, add the rows
  the index lacks and drop its orphans). See
  [Concurrency](concurrency.md#multiple-stores-one-database-file) and
  [Rolling upgrades](upgrade.md#rolling-upgrades-multiple-workers).
- **Per-tenant or per-worker isolation:** give each its own database file via
  [`EngravaManager`](concurrency.md#per-service-isolation) when you need
  independent writers. Construct it with the full `EngravaConfig` (not just
  `config.services`) to apply the rest of `engrava.yaml` (the journal,
  hygiene policy, TTL, hooks and dreaming) to every service it builds.

## Graceful shutdown

Who closes the connection depends on how you opened the store: because the store
only closes a connection it **owns**:

- **`from_config` (owned connection).** `from_config` opens and owns the
  connection. Leaving the `async with` block closes it for you; equivalently, call
  `await store.close()`, which **closes and releases the owned connection
  cleanly**. (It does not issue an explicit WAL checkpoint: that is a
  backup/maintenance step, `PRAGMA wal_checkpoint(TRUNCATE)`, covered in
  [Backup & Recovery](backup-and-recovery.md#if-you-can-stop-or-quiesce-writers).)

  ```python
  async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
      ...
  # connection closed here

  # or, if you hold the store yourself:
  await store.close()
  ```

- **Manual `SqliteEngravaCore(conn)` (caller-managed connection).** The store does
  **not** own your connection, so `store.close()` never closes it: *you* close the
  connection you created, after the store. On a store that has not quarantined,
  `store.close()` flushes access tracking and returns. After a quarantine it also
  waits, for at most `close_timeout_seconds`, for the close that quarantine
  started of your connection (quarantine closes it even though it is yours, see
  [Terminal connection quarantine](error-handling.md#terminal-connection-quarantine)),
  and raises `ConnectionQuarantinedError` if that close has not finished by then.
  That is why the order matters: on aiosqlite 0.22 a close of a connection issued
  while another close of it is running never returns. When `store.close()`
  returns, or raises any other `Exception` (a `CorruptRecordError` the flush met,
  say), that wait has finished, and closing the connection is safe. When it raised
  `ConnectionQuarantinedError`, quarantine's close may still be running, so leave
  the connection to it. A cancellation does not say whether one is running, so the
  helper calls `store.close()` once more: that call joins a close in flight, under
  the same bound, and does nothing on a store with none. The connection is then
  closed or left by the same rule, and the cancellation is raised either way. If
  that retry is cancelled too, the cancellation propagates and the connection is
  left open with its worker running: close it yourself afterwards, with the same
  helper:

  ```python
  import asyncio
  import contextlib

  import aiosqlite
  from engrava import ConnectionQuarantinedError, SqliteEngravaCore


  async def close_store_then_connection(
      store: SqliteEngravaCore, conn: aiosqlite.Connection
  ) -> None:
      try:
          await store.close()
      except ConnectionQuarantinedError:
          # Quarantine's own close of conn is still running: leave conn to it.
          raise
      except Exception:
          # close() has finished its wait, so conn is safe to close.
          await conn.close()
          raise
      except asyncio.CancelledError:
          # A cancellation does not say whether a quarantine's close is running.
          # Another close() joins one that is, and does nothing on a store with
          # none, so conn is closed or left by the same rule. The cancellation
          # is what propagates, in every case.
          close_conn = True
          try:
              await store.close()
          except ConnectionQuarantinedError:
              close_conn = False  # still running: leave conn to it
          except Exception:  # noqa: BLE001 - the cancellation is what propagates
              pass
          if close_conn:
              with contextlib.suppress(Exception):
                  await conn.close()
          raise
      await conn.close()  # store.close() returned normally


  async def run_with_manual_connection() -> None:
      conn = await aiosqlite.connect("engrava.db")
      conn.row_factory = aiosqlite.Row
      store = SqliteEngravaCore(conn)
      try:
          await store.ensure_schema()  # your work with the store goes here
      except BaseException:
          # A failure above is what the caller needs to see; a failure to close is
          # secondary, so it is reported rather than allowed to replace it.
          try:
              await close_store_then_connection(store, conn)
          except Exception as exc:  # noqa: BLE001 - never replace the real error
              print(f"warning: failed to close the store or its connection: {exc}")
          raise
      else:
          await close_store_then_connection(store, conn)
  ```

  A `ConnectionQuarantinedError` propagates out of the helper without closing the
  connection. A cancellation propagates after the retry above, and leaves the
  connection open only when the retry expires or is cancelled itself.

  A bare `async with aiosqlite.connect(...) as conn:` is not a substitute for
  this shape. `aiosqlite.Connection.__aexit__` is an unconditional `await
  close()`, so it closes the connection even after `store.close()` raised
  `ConnectionQuarantinedError` or was cancelled, which can hang on aiosqlite 0.22
  (see [known limitations](known-limitations.md#aiosqlite-proxy-architecture)),
  and if the block raised, a close failure there replaces the real error instead
  of the caller ever seeing it. `async with store:` nested inside it has the same
  problem. Use the explicit shape above.

  A connection handed to the store must not be used by another task while a
  store call is in flight, because the store commits and rolls back on that
  connection. Give each concurrent task its own store, or share one store.

A store also closes the **embedding provider it built**. A provider that engrava
resolved from `config.embeddings` (through `from_config`, `open_store` or
`open_read_only` with a `config`, or an `EngravaManager`) belongs to the store:
`close()` awaits its `aclose()` after the connection is closed, also when that
close failed or quarantined the store, and the same happens when an open fails
after the provider was resolved. The remote providers release the client they
built and stay usable, since each builds a new one when it next needs one (the Hugging Face hub
shares one HTTP session per process, so `HuggingFaceProvider` has no connection of
its own to close). A provider you pass
in (to the constructor, to `open_store(embedding_provider=...)`, or from a
manager's `embedding_provider_factory`, which may return one object for several
services) is yours: the store never closes it, so call `await provider.aclose()`
yourself when you are done with it. The provider close is bounded by
`close_timeout_seconds` and shielded from your cancellation: a provider close that
raises is logged and changes nothing for the caller, a failed open still raises
its original error, and one that is still running at the bound is not cancelled,
only no longer awaited. It is kept until it finishes, and an ordinary failure it
raises then (late, after the bound) is logged once. (The one-shot `restore
--re-embed` command is the exception: its event loop ends when it returns, which
cancels a close still running, see [CLI: restore](cli.md#restore).) A cancellation that reaches
`close()` meanwhile does not cut the wait short; it is raised once the wait ends.
There are exceptions to "logged and changes nothing". A `KeyboardInterrupt` or
`SystemExit` that the provider close raises before the bound propagates, from
`close()`, from a failed open and from `restore`, and it replaces the outcome that
call had. A `CorruptRecordError` (a damaged stored record it met) raised before the
bound propagates from `close()` when the rest of `close()` succeeded; with another
error already propagating, in a failed open, or in `restore`, it is logged by its
fixed text instead. A `KeyboardInterrupt` or `SystemExit` raised late is not logged
and nobody is left to receive it: it is re-raised from the completion callback of the
close, which hands it to the event loop, as any interrupt raised by a callback is.

Wire whichever applies into your framework's shutdown hook (e.g. FastAPI
`lifespan`, a signal handler) so an interrupted process still closes cleanly.

### If the worker never answers

`store.close()` waits for the background worker to finish whatever it was
doing before it can close the connection: including flushing buffered
access-tracking data first, when that feature is on. (On a caller-managed
connection it closes nothing itself, but it waits out the same flush, and the
close a quarantine started when there is one.) Those are two separate
waits, each bounded on its own by `close_timeout_seconds` (30 seconds by
default; tune it on `from_config()` / the manual constructor) rather than
open-ended (a flush cut short gets one more such bound to settle its queued
statement), **not one shared budget for the call, and not the same
consequence if either one expires:**

- **The flush wait's bound expiring** cancels the flush. The flush's
  `UPDATE` is then still queued behind the worker, so the flush waits for it,
  for at most one more `close_timeout_seconds`, before it gives up (see
  [Concurrency](concurrency.md#a-cancelled-write-call-leaves-the-connection-as-it-found-it)).
  If the worker answers in that time, the cancelled flush is an ordinary
  flush failure (the buffered access-tracking counts are best-effort
  telemetry that self-heals from a lost flush) and quarantines nothing.
  If it does not, the flush quarantines the store with the reason
  `flush_access_buffer could not settle its UPDATE`, and `close()` goes on
  to wait for the physical close, which that quarantine has already started,
  on a caller-managed connection too.
  Otherwise `close()` goes on to attempt the physical close afterwards on an
  owned connection; a caller-managed store has none of its own to attempt.
- **The physical-close wait's bound expiring** has a lasting consequence
  too, as the flush's recovery running out does: the store is left
  permanently unusable (every further operation on it that reaches the database
  raises `ConnectionQuarantinedError`) because the worker's last operation never
  reported and the connection's true state can no longer be trusted. A
  second `close()` call is the one exception with a timing-dependent outcome: while the abandoned physical close is still
  pending, it waits out its own bound on that same close and raises
  `ConnectionQuarantinedError` too, but once that close finishes, a later
  `close()` call returns normally instead; every other operation on the
  store still raises.

**A background flush is part of the flush wait.** When the access buffer reached three
quarters of its cap, a background flush may be in flight. The flush wait is one deadline
of `close_timeout_seconds` counted from the start of the phase: `close()` waits for that
flush, then runs its own flush with what remains of the deadline (nothing left skips it,
as a failed flush is skipped). A background flush that has drained the buffer is not
cancelled early, because a cancelled flush rolls its batch back and the drained counts
are not restored; at the deadline it is cancelled, and `close()` waits for its rollback,
for at most one more `close_timeout_seconds`, before it goes on (a rollback that does not
settle in that time quarantines the store). A cancellation of the `close()` call during
this wait is held back until the flush is settled and the close has finished, then raised.
No new background flush starts once `close()` has begun. The phases after the flush keep
their own bounds, so the totals below hold unchanged.

A worker that never answers at all can therefore make one `close()` call on
an owned connection wait up to *three times* `close_timeout_seconds` (90
seconds at the default), and so can a call on a caller-managed connection whose
flush quarantines the store. A store that owns an embedding provider can wait up
to *four times* (120 seconds), because its close is awaited for one more bound
and can itself never finish. The three waits are, in turn: up to the full bound
stuck in the flush, up to the full bound again while the cancelled flush waits
for its queued statement (which quarantines the store if the worker is still
silent), then up to the full bound again stuck in the physical close, which on
a caller-managed connection is the close that quarantine started. With access
tracking off there is no flush, and the wait is up to the one bound of the
physical close, or up to two bounds when the store owns an embedding provider (the
physical close, then the provider close); a caller-managed store waits for a
physical close only after a quarantine has started one, and it owns no provider.
Either way, a caller closing a store whose worker has
stopped responding still gets control back instead of hanging forever, just
not within a single `close_timeout_seconds` window.

Bounding `close()` does not bound the ordinary ~20-second residual delay
measured behind this bound, and for that delay the reason is not the worker
thread: a daemon and a non-daemon worker thread took the same ~20 seconds to
exit, and by the time that residual delay is even observed the worker
thread has already finished. That delay instead lives inside the
interpreter's own async-runtime shutdown sequence, which runs *after* your
code (including a returned `close()`) has already handed back control, so
nothing about how `close()` waits (bounded or not) can shorten it.

That measurement did not test, and does not rule out, a worker that never
finishes at all. aiosqlite creates its connection's worker thread non-daemon,
so a genuinely wedged worker leaves that thread running indefinitely even
after `close()` has abandoned the wait and raised `ConnectionQuarantinedError`,
and a live non-daemon thread is what keeps a Python process from exiting,
regardless of the async-runtime delay above. If a clean, prompt process exit
matters for your deployment, treat a `ConnectionQuarantinedError` from
`close()` as a signal to end the process explicitly (rather than trusting the
ordinary shutdown path): that is a choice about how you exit, not a fix to
either delay.

The command-line tool is the exception to those bounds. Its own connections do
not bound their close: `_opened_db`, which `info`, `verify`, `query`, `gc`,
`migrate`, `export` and single-database `snapshot` and `restore` use, with or
without `--config`; and `_read_only_connection`, which the memory verbs'
schema check uses before the configured store opens. A worker that never
answers keeps such a command from exiting, because aiosqlite's worker is a
non-daemon thread: a bound in the CLI could not end the command, since the
event loop's shutdown and the interpreter's exit both wait for that thread.
Ctrl-C may not end it either, because the interrupt can stay blocked in
cleanup or in the interpreter's shutdown; the process may have to be
terminated from outside.

## Serving a database read-only

A component that only reads a database another application writes (a dashboard,
a retrieval sidecar, an MCP server in read-only mode) opens it with
[`open_read_only()`](api-reference.md#open-a-store-from-a-path). The connection is
a SQLite `mode=ro` connection, so the process needs no write access to the
database file, and the open never switches the journal mode, migrates, or
creates the database file.

- **File and directory permissions.** A rollback-journal database opens with read
  permission on the file alone, even in a directory the process cannot write. A
  WAL database is different: SQLite keeps a shared-memory file (`-shm`) beside it
  that every reader must be able to open. While the writing application holds the
  database open, `-shm` and `-wal` exist, and a read-only process that can open
  them (run it as the same user, or give it the same group access) reads normally
  from a directory it cannot write. When no writer holds it open (the writer closed it
  cleanly, so `-shm` and `-wal` are gone) and the directory is not writable,
  SQLite cannot create `-shm`, and `open_read_only()` raises `ReadOnlyOpenError`
  naming that cause. Make the directory writable by the reading process, serve
  the database while the writer is running, or switch the database to the
  rollback journal (`PRAGMA journal_mode=DELETE`, from a process that can write
  it). The open never falls back to SQLite's `immutable=1`: it takes no locks, so
  a writer that appears later would be read inconsistently.
- **Sidecar files.** In a writable directory, a read-only open of a WAL database
  may create `-shm` and `-wal` beside it. That is SQLite's locking, not a write to
  the database's content.
- **The schema must be current.** A database whose schema is behind this build
  raises `SchemaVersionError` (reason `"behind_head_read_only"`): the library's
  reads assume the current schema and a read-only open never migrates. Open it
  once with `open_store()`, or run `engrava migrate`, from the application that
  owns the database, then serve it read-only. A database written by a newer
  engrava raises it with reason `"newer_than_head"`.
- **Vectors come from the sqlite-vec index only while it is current.** The
  database counts every change to the `embedding` table, when it is attempted, and
  keeps a second count level with it for each write the sqlite-vec backend mirrored
  into its index in full, and the index is current exactly when the two counts are
  equal. A read-only open with `vector_backend` set to
  `sqlite-vec` binds the existing index when the database carries the counters,
  the index table exists at the configured `dimension` and the extension loads.
  Every search then reads the counts and the nearest vectors in one statement and,
  when they differ, answers from the `embedding` table with NumPy, so results are
  right whatever state the index is in. A read-only open never creates, fills or
  repairs the index: a read-write open with `sqlite-vec` rebuilds a stale index
  once, and until then a reader searches with NumPy. A write made on the NumPy
  backend makes the index stale. When the index cannot be bound (no table, another
  width, no counters, the extension missing, or the database busy while the open
  looks) the store uses NumPy and the open logs one INFO line giving the reason; the line names no path. NumPy reads every vector from the table, at a cost in memory
  and latency that grows with the store: in the project's own measurements it took
  about 1.5 seconds per query at 100,000 thoughts and ran out of memory at about a
  million. For a store that size, keep the index current by writing through the
  sqlite-vec backend.

## See also

- [Concurrency](concurrency.md): what one store guarantees, busy timeout, isolation
- [Backup & Recovery](backup-and-recovery.md): WAL-safe backup and restore
- [Security](security.md): file, network, extension, and tenant trust boundaries
- [Error handling and recovery](error-handling.md): retry, repair, or replace
- [Configuration](configuration.md): the YAML the deployment loads
- [Known Limitations](known-limitations.md): filesystem and locking constraints
