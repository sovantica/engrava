# Concurrency

Engrava is built on SQLite, so it inherits SQLite's concurrency model: **many
concurrent readers, one writer at a time.** This page states what a single store
guarantees concurrent callers, what it deliberately does **not** guarantee, and
which writer topologies are supported.

## WAL: many readers, one writer

File databases opened via `from_config` or `open_store` use **WAL** (write-ahead
logging) mode **by default**: it is the `database.wal_mode` setting. Setting it to `false`
skips this pragma: a brand-new database then keeps SQLite's own default
rollback journal, but an existing database that is already in WAL mode stays
in WAL mode, since engrava issues no pragma to change it back. Outside WAL,
readers and a writer can block each other: an open read keeps a writer from
committing, so the first guarantee below is WAL-specific; the second (only
one writer at a time) is an ordinary SQLite property and holds under either
journal mode.
Under WAL:

- **Readers don't block the writer and the writer doesn't block readers.** A
  read sees a consistent snapshot while a write is in progress.
- **There is still only one writer at a time.** SQLite serialises writes; an
  Engrava-owned connection waits up to the configured busy timeout (five
  seconds by default) for the first to finish and then raises rather than
  waiting indefinitely: see [Busy timeout](#busy-timeout) below.

This is ideal for read-heavy agent-memory workloads: retrieval (the hot path)
avoids per-result writes, and writes are comparatively infrequent. Calls
sharing one store still serialise their SQLite statements (see
[Many async tasks, one store](#many-async-tasks-one-store) below), and with
access tracking enabled, retrieval can buffer telemetry for a later write
([Deployment](deployment.md#graceful-shutdown)).

## Many async tasks, one store

Share one store instance across the `asyncio` tasks in your event loop. You do
not need a connection pool or multiple stores for in-process concurrency.
**Every guarded write path on a store instance shares one in-process,
task-reentrant write lock:** `create_thought` / `get_or_create` /
`upsert_by_hash` / `bulk_store` / `update_thought` / `restore_thought` /
`delete_thought` / `create_edge` / `update_edge` / `delete_edge` /
`create_action` / `update_action` / `store_embedding` / `record_access` /
`cleanup_expired` / `run_hygiene` / `suspend_auto_commit()` all take it before
touching a row (a standalone `cleanup_expired` takes it once per batch of 500
candidates and lets other writers in between; inside a caller's transaction or
window, or under an outer hold of the lock, it is one hold as below). **Once
locked**, each one's locked work runs inside one continuous hold of the lock (one critical section **with respect to every
other task on this instance**), so a different task's call to any of these
blocks until the one in progress has committed (or rolled back) rather than
landing in the middle of it. That "once locked" qualifier is load-bearing for
four of them: `get_or_create` and `upsert_by_hash` take the lock *twice* on a
miss, with a real gap between (below); `create_thought` and `bulk_store` both
run the
[pre-insert seam](extension-hooks.md#1b-pre-insert-preparation-seam) (and,
for `create_thought`, its surrounding metadata/provenance validation too)
*before* the single locked window even opens, holding no lock this call
itself acquires while they do. `create_thought` validates the candidate,
runs the seam, and revalidates whatever it returns before it ever takes the
lock, then takes the lock once for the existence check and the insert or
confirmation-bump together. `bulk_store` runs the seam item by item, in
input order until one call raises, for the whole batch, before it takes the lock
itself; it then takes the
lock once, for the rest of the batch (per-item validation, the existence
check, and the insert or bump, item by item), so on both of these entry
points the seam (and, for `create_thought`, its surrounding validation) is
not covered by the same critical section that protects the write (see
[Extension hooks section 1B.1](extension-hooks.md#1b1-contract) for the
per-entry-point seam invocation count).

A connection handed to the store (`SqliteEngravaCore(conn)`) must not be used by
another task while a store call is in flight, because the store commits and rolls
back on that connection. Give each concurrent task its own store, or share one
store.

**`get_or_create` and `upsert_by_hash` are the exception, on a miss.** Each
runs an exploratory probe under the lock; when that probe finds nothing, the
call releases `_write_lock`, `_dedup_lock`, and any `BEGIN IMMEDIATE` it
opened, runs the [pre-insert seam](extension-hooks.md#1b-pre-insert-preparation-seam)
(`prepare_thought_for_insert`) with **no lock this call itself took still
held** (a lock an *enclosing* caller took is a different matter, covered
below) and only then reacquires `_write_lock` and `_dedup_lock` and, when
the connection has no transaction open, opens a `BEGIN IMMEDIATE` for a
decisive probe before it inserts. For a *different*
task, that gap is real: any other guarded write on this instance (a
second task's `get_or_create` / `upsert_by_hash` /
`create_thought(deduplicate=True)` / `bulk_store` targeting the same content,
or an unrelated `update_thought` / `delete_thought` / anything else in the
list above) can start and finish inside it, because nothing is held there to
stop it. The decisive probe exists to catch exactly that: it is re-run, keyed
on the seam's own output, so a write that landed in the gap turns this call's
outcome into a hit instead of a double insert (see
[Extension hooks section 1B.1](extension-hooks.md#1b1-contract) for the full
per-entry-point invocation-count contract). On a stable hit neither method
ever opens this gap: the seam does not run, and the exploratory probe's own
critical section is the whole call.

**Nested inside the caller's own `suspend_auto_commit()`, none of that
applies to that caller's own task.** `_write_lock` is task-reentrant (below):
the outer window's hold of it never actually drops while this call's own
exploratory probe releases its nested acquisition, so `_write_lock` stays
held (blocking every *other* task) for the whole seam call. Whatever
transaction the outer window had already opened before this call began is
untouched by it too: the exploratory probe only opens its own `BEGIN
IMMEDIATE` when none was open yet, and only rolls one back on that same
condition, so an already-open outer transaction is never the one it closes.
`_dedup_lock` is not task-reentrant and is unaffected by any of this: it is
acquired and released fresh by this call regardless of nesting, and is the
one thing that genuinely comes off, for the duration of the seam call, in
this case. See [Extension hooks section 1B.1](extension-hooks.md#1b1-contract) (the
nesting note) for the same fact stated from the seam-override side.

The lock is **task-reentrant, not call-reentrant**: the *same* task may freely
nest calls (notably a write issued from inside its own
`suspend_auto_commit()` window), but a *different* task genuinely waits for
whichever critical section it is trying to enter (a task is not waiting on
this lock at all while it sits in the gap described above: nothing holds the
lock there to wait for). This closes several races between tasks on one
store instance; the exact scope (what it covers and what it does not) is
stated precisely below rather than summarised here, because the two are easy
to conflate and the difference matters.

**What this does not do:** it does not make a read-modify-write your own code
performs *across two separate calls* atomic: `thought = await
store.get_thought(id)` followed later by `await store.update_thought(id,
field=thought.field + 1)` is still two independent critical sections with a gap
between them. For a thought, an edge or an action you can
opt in to close that gap with a revision token: read with
`get_thought_versioned` (or `get_edge_versioned`, `get_action_versioned`), write
with `expected_revision`, and the write is refused with `StaleDataError` if the
row's `revision` moved in between (see
[the caller-held token](#the-caller-held-token)
and [the safe idioms](#the-safe-idioms) below). Without the token nothing
changes. It also does not reach across connections (a second store on the same
database file is unaffected, see
[Multiple stores, one database file](#multiple-stores-one-database-file)) or
around a caller holding a raw, unmediated transaction directly against the
connection (see [Busy timeout](#busy-timeout)). **Nor does it reach a direct
call to `store.journal.append()`**: the public `JournalWriter` returned by
`store.journal` does not hold this lock itself (it only serialises its own
sequence-number allocation), so appending through it yourself, outside of a
write this store performs on your behalf, has the same exposure as the raw,
unmediated connection case: it can land inside another task's open window and
be rolled back with it. Let the store journal its own mutations; treat a
direct `append()` call as unmediated use of the connection.

### What is guaranteed

- **Statements do not run concurrently.** aiosqlite runs the actual SQLite calls
  on a dedicated background thread and marshals every call onto it, so two tasks'
  statements are serialised rather than executed at once, and SQLite applies
  each statement atomically, so no query observes a half-written row.
- **A guarded write's own existence check and write are atomic across
  tasks, and so is its validation for most of these calls**: the exception
  is broader than one miss path: `get_or_create` / `upsert_by_hash` have
  their own real gap between the two probes on a miss, and `create_thought` /
  `bulk_store` validate the candidate and run the pre-insert seam before they
  ever take the lock, holding no lock this call itself acquires while they do
  (see [above](#many-async-tasks-one-store) for both). Neither reopens a race
  on *stored* data (that pre-lock work only validates and enriches the
  incoming candidate, it never reads a row this store already holds), but it
  means the atomicity below covers each call's locked work, not literally
  every line it executes. For every other guarded write, a
  different task's entire operation cannot land between one call's read and
  its write: it cannot start until the first call's write
  lock is released. Concretely: a second task's read inside
  `update_thought` / `restore_thought` / `update_edge` / `update_action` always
  observes the *first* task's already-committed result, never a stale
  in-flight value; its version guard is captured against the post-first-call
  row, so an unrelated edit is not rejected merely because the two calls'
  reads and writes straddle each other; and a lifecycle transition
  is validated against whatever the *most recently completed* call on this
  instance actually left behind, not a value another task's call might still be
  mid-write on.
- **An edit writes only the columns it owns.** `update_thought` writes the fields
  the call gave a new value to, plus the `updated_at` stamp, not the whole
  record. A field another task changed since this call read the row is preserved
  rather than rolled back. That includes the fields engrava maintains for you:
  `access_count` / `last_accessed_at` from `record_access()`, and
  `confirmation_count`.

  **This holds for the ordinary case (two genuinely concurrent tasks on this
  store) because the write lock above already serialises them end to end: by
  the time the second call does its own internal read, the first call's write
  has fully committed, so the second call's guard is captured against the
  post-first-call row and never finds it stale.** Every update also carries a
  `revision` guard ([below](#optimistic-concurrency-and-staledataerror)),
  and the engine bumps `revision` on *every* guarded write, automatically (while
  it stays within the signed 64-bit range): not only when a caller stamps something. What that guard actually catches is
  exactly the interleavings the write lock does **not** serialise: a same-task
  nested write reached through a caller-owned hook (the lock is
  task-reentrant, so it does not block this), and a second *store* on the same
  database file (a second process, or a second connection in this one). Either
  of those makes the guarded write match no row and raise `StaleDataError`
  in full, even when the two edits share no column (see [Multiple stores,
  one database file](#multiple-stores-one-database-file)).
- **A deduplication sighting counts.** `create_thought(deduplicate=True)`,
  `get_or_create()` and `confirm_thought()` write `confirmation_count`
  **relative to what is stored** (`confirmation_count + 1`, evaluated by
  SQLite), so a confirmation by another writer since the row was read is added to,
  never overwritten. None of these paths refreshes `updated_at` or bumps `revision`.
- **Deduplication is serialised against itself, and against every other
  guarded write too.** `create_thought(deduplicate=True)`, `get_or_create()`
  and `upsert_by_hash()` share an internal `asyncio.Lock` covering the whole
  "probe the content hash, then insert or bump" window, so two tasks on this
  instance calling **one of these three methods** cannot both race past the
  probe, and that same window is also held under `_write_lock`,
  so an *unrelated* guarded write from a different task cannot land inside it
  either (see the "riding along" exposure this closes, described under
  [Busy timeout](#busy-timeout)). The probe-and-insert window is *also*
  serialised across connections: see
  [Multiple stores, one database file](#multiple-stores-one-database-file).
- **`suspend_auto_commit()` genuinely excludes every other task's guarded
  write for its duration**, and survives nesting. See
  [the dedicated section below](#suspend_auto_commit-is-a-real-exclusive-window).

### What is not guaranteed

- **A caller-level read-modify-write across two separate calls is still not
  atomic by default.** The lock above covers one call's *own* internal read and
  write: it does not, and cannot, cover a gap between two calls your own code
  makes (`get_thought` then, later, `update_thought`). For a thought, an edge or
  an action, the opt-in [caller-held token](#the-caller-held-token) refuses the
  second call if the row's `revision` moved in between; for any row, see
  [the safe idioms](#the-safe-idioms) for the caller-owned-lock pattern that
  closes that gap within one process.
- **`get_or_create` / `upsert_by_hash` have this same kind of gap internally,
  on a miss.** Between their exploratory probe and their decisive probe,
  every lock and transaction the call itself opened is released while the
  pre-insert seam runs: see [above](#many-async-tasks-one-store) for what
  can land there and why the decisive probe exists.
- **Same-field edits still resolve last-write-wins.** Two tasks legitimately
  editing the same field is not a bug the lock removes: it removes the
  *silent corruption* (a call's own read or write being torn by another call
  landing mid-operation), not the ordinary fact that two edits to the same
  field can only leave one final value. Whichever call's critical section runs
  second determines the field's value, deterministically and without error.
- **`StaleDataError` does not detect "someone else wrote it," in general.** See
  [Optimistic concurrency](#optimistic-concurrency-and-staledataerror) below for
  what the `revision` guard actually rejects: it is a per-row write counter (a
  row deleted and created again under the same id (not `NULL`) starts above the highest
  revision the delete triggers recorded, up to the signed 64-bit maximum, so an old token is refused),
  not a semantic-conflict detector, and it says nothing about two sessions
  writing contradictory content to two *different* rows. For a thought, an edge
  or an action, the opt-in [caller-held token](#the-caller-held-token) extends
  the check across two calls.
- **A same-*task* nested call is not blocked by its own lock.** A caller-owned
  hook or callback that itself issues a write, invoked synchronously from
  inside another operation's read-modify-write span (not a second `asyncio`
  task, a genuinely nested call on the *same* task), still runs freely: the
  lock is task-reentrant by design (see the re-entrancy requirement above), so
  it does not (and structurally cannot) protect against this shape. This is
  a narrow, same-task case; ordinary callers issuing a second independent
  operation from a second task are covered by the guarantee above.
- **A second store on the same database file is unaffected.** See
  [Multiple stores, one database file](#multiple-stores-one-database-file).
- **One store belongs to one event loop.** Not because of the connection:
  aiosqlite creates each operation's future on the *calling* loop, so a plain
  read from a second loop works. It is the store's own synchronisation: the
  deduplication lock (and the audit journal's per-connection lock) are
  `asyncio.Lock`s, which bind to the first loop that has to **wait** on one and
  then raise `RuntimeError` for a waiter from any other loop. An uncontended
  lock never binds, so a store shared across loops can look healthy right up to
  the first time two callers actually contend. Use one store per loop; within
  that loop, share it freely. (See
  [Known Limitations](known-limitations.md#aiosqlite-proxy-architecture).)

### A cancelled write call leaves the connection as it found it

The connection's worker thread runs its statements in the order they were queued. A task that is
cancelled while its statement is still queued stops waiting at once, but the worker runs the statement
afterwards. A write call therefore waits for its own boundary statements, however it is cancelled:
`BEGIN`, `SAVEPOINT`, `RELEASE`, and the `ROLLBACK TO`, `RELEASE` and `rollback()` that undo them. It
decides what to undo from what those statements did, not from what the connection looked like when the
cancellation arrived. The same holds for the writes whose transaction the driver opens implicitly,
`record_access()`, `flush_access_buffer()` and the first-call embedding identity write.

What a cancellation leaves behind depends on where it lands:

| Where the cancellation lands | What is left |
|---|---|
| At a statement that opens the call's transaction or savepoint, or anywhere in the call before its `RELEASE` ran | Nothing. A transaction or savepoint the call opened is rolled back, and the store stays usable. One exception: a deduplicating call (`create_thought(deduplicate=True)`, `get_or_create()`, `upsert_by_hash()`, `confirm_thought()`) cancelled after its opening `BEGIN` ran, inside your own `suspend_auto_commit()` window, can keep that transaction for the window, even an otherwise empty one: a cancellation during its duplicate probe keeps it, while one that lands once the call has begun rolling its probe back leaves none. A kept transaction ends when the window does. |
| After the call's `RELEASE` ran, or after an implicit write's statement ran, inside your own `suspend_auto_commit()` window | The write stays in the window's transaction. The window rolls it back when the cancellation propagates out of it. If you catch the cancellation and the window then commits, the write is published. |
| After an implicit write's statement ran, outside a window | Nothing. The transaction the call opened is rolled back, a partly applied batch included. A write that fails without any cancellation (`record_access()` on an id that does not exist, a batch a trigger aborts midway) leaves nothing either. |
| During the commit | Indeterminate. The commit may have run, so the write may be durable although the call raised `CancelledError`. This is true of a single call's own commit as well as a window's. Reconcile from a new store before repeating anything. |

The wait is bounded. From the moment one write unit first sees a cancellation or a failure, it has
`close_timeout_seconds` for the rest of its own recovery, counted once for all of its statements. A call
whose units are nested (a deduplicating create inside its dedup probe, for one) can spend one such bound per
unit. A repeated cancellation neither ends a wait nor extends it. If the worker has not answered a statement by then, the
store is quarantined, with a reason of the form `<unit> could not settle its <statement>` (see
[Error handling](error-handling.md#terminal-connection-quarantine)), and the cancellation propagates, unless the
call was unwinding an original `KeyboardInterrupt` or `SystemExit`, which propagates as itself. A
statement of the unwind that genuinely fails still quarantines the store, with exceptions kept from before: the
rollback a deduplicating call issues to end its own transaction after a failure outside a window, or after a probe
that found nothing to write, and the rollback that closes a transaction a call opened but wrote nothing in (a delete
that matched no row, say), quarantine nothing themselves when they fail. The failure propagates and can leave the
transaction open; inside your own `suspend_auto_commit()` window, an enclosing recovery, the call's own or the
window's, can still quarantine the store. Close the store after such a failure. A second
`KeyboardInterrupt` or `SystemExit` raised while a call unwinds, or a `CancelledError` an unwind statement raises
itself, propagates as itself, ahead of the error being unwound.

### `suspend_auto_commit()` is a real, exclusive window

The deferred-commit state lives on the store instance, so without a lock a
*different* task's write could land inside an open `suspend_auto_commit()`
window: it would join the window's transaction, and if the window rolled back,
that unrelated write would roll back with it, silently, with the other task
never told. `suspend_auto_commit()` holds `_write_lock` for
its entire duration, so a different task's call to any guarded write path
cannot even begin until the window has closed. Concretely:

- **A different task's write waits, and survives independently.** It
  cannot join the window's transaction (by the time it runs, the window has
  already committed or rolled back), so it cannot share the window's writes.
  If the window's rollback fails, the store instead revokes admission before
  releasing the lock: the queued write raises `ConnectionQuarantinedError`
  rather than committing abandoned work. Open a new store and reconcile
  durable state; the quarantined instance cannot be reused.
- **Nesting is supported and safe.** A nested `suspend_auto_commit()` call
  (reachable only from the *same* task, since the lock above blocks any other
  task before it could nest) shares the outer call's transaction. Only the
  **outermost** call commits on a clean exit or rolls back on an exception; an
  inner call's own exit does neither.
- **A write issued from inside your own window still works.** The lock is
  task-reentrant: the same task's own writes inside the window it opened do
  not block on themselves.

This governs **this store instance** only. A second store on the same
database file is unaffected (see
[Multiple stores, one database file](#multiple-stores-one-database-file)), and
the residual raw-transaction case described under
[Busy timeout](#busy-timeout) is still outside what any in-process lock can
reach.

### A deadlock this store cannot resolve raises, it does not hang

The in-process write lock is task-reentrant: the task that opened a
`suspend_auto_commit()` window may issue writes of its own inside it freely,
but a *different* task cannot reuse that grant. If the window's own task then
spawns a task (`asyncio.create_task`, `gather`, `wait_for`, or one spawned
inside an `on_store` hook or embedding provider callback) and **awaits it
before the window closes**, neither can make progress: the spawned task can
never get the lock the window's task holds, and the window's task can never
release it while still awaiting the spawned task. This is already out of the
documented contract above (drive every write inside an open window from the
one task that opened it), so it is a caller bug, not a case this store can
make safe by construction.

What it must not become is a silent, unattributable hang. Acquiring this lock
as a *different* task is bounded, and past the bound the acquiring call raises
`WriteLockTimeoutError` instead of waiting forever. Raising also ends the
deadlock itself: the spawned task's failure lets whatever was awaiting it
unwind, which frees the window's task to finish and release the lock.

**The same policy applies to the dedup lock's own, narrower failure mode: a
*same*-task re-entry.** The write lock above is task-reentrant by design (a
write nested inside your own `suspend_auto_commit()` window must proceed);
the in-process lock guarding the dedup probe-and-insert window
(`create_thought(deduplicate=True)`, `get_or_create`, `upsert_by_hash`) has
no such legitimate reentrant use, so a second acquisition by the same task
is always a bug rather than an intentional nesting to accommodate. The
concrete shape is `upsert_by_hash`'s hit branch, when it updates the row,
calling the overridable `update_thought` while it holds `_write_lock` and the dedup lock (see [Extension hooks
section 1B.3](extension-hooks.md#1b3-a-pre-existing-restriction-update_thought-on-upsert_by_hashs-hit-branch)):
an `update_thought` override that calls back into
`create_thought(deduplicate=True)` / `get_or_create` / `upsert_by_hash` /
`bulk_store(deduplicate=True)` on that same task tries to acquire the dedup
lock a second time. Rather than blocking on itself
forever, that second acquisition raises `DedupLockReentryError`: detected
synchronously, with no bound to configure, since whether the current task
already owns the lock is known immediately.

**Say plainly what the bound is, since it is easy to state this in a way that
contradicts itself: it is a backstop that converts an unattributable hang
into an attributable error, and that backstop *can* fire on a legitimate
hold longer than the configured value: that is not a contradiction of its
purpose, it is why the value is configurable rather than fixed.** Sizing it
requires real care for exactly that reason. `bulk_store`'s batch embedding
call runs *inside* `suspend_auto_commit()`'s window (the batch's atomicity
spans insert + embed + commit as one unit), so this lock is held for that
whole call: a genuine network round trip to an embedding provider, which
can legitimately take minutes for a large batch. A bound sized for "ordinary
contention" would fire on this correct, documented usage; the default is
instead derived from the shipped default provider's own worst-case
retry-exhaustion time (three attempts at a 60s timeout each, plus backoff,
about 183 seconds) with headroom on top for larger batches and for other
providers this store cannot see the timeout/retry budget of. That headroom
lowers the odds of a false positive; it does not remove them, since this
store cannot know every caller's actual worst case.

Configure it to match your own embedding provider and batch sizes:

```python
store = SqliteEngravaCore(
    conn,
    embedding_provider=my_slow_provider,
    auto_embed=True,
    write_lock_acquire_timeout_seconds=900,  # if your batches legitimately run longer
)
```

or via `open_store(..., write_lock_acquire_timeout_seconds=...)` or
`from_config(..., write_lock_acquire_timeout_seconds=...)`. Raise it
if your own provider's or batch's worst case is close to or above the
default: a legitimate hold longer than the configured value fails loudly
instead of completing, and that failure looks identical to the deadlock case
from the exception alone. Lower it only for a deployment that never drives
`bulk_store` with network-bound embedding under load.

### The safe idioms

- **Hold one store for the process lifetime** and share it across tasks: see
  [Deployment](deployment.md#one-store-per-process-opened-at-startup).
- **Let one task own a row**, or partition edits so that no two tasks write the
  same field of the same row. This needs no locking at all.
- **Or serialise the read-modify-write yourself** when tasks genuinely compete
  for one field:

  ```python
  # engrava does not make read-modify-write atomic; a caller-owned lock does.
  # edit_lock is one asyncio.Lock shared by every task that writes this way.
  async with edit_lock:
      thought = await store.get_thought(thought_id)
      if thought is not None:
          await store.update_thought(
              thought_id,
              confidence=min(1.0, thought.confidence + 0.1),
          )
  ```

  This closes the window **within one process only**: see
  [Multiple stores, one database file](#multiple-stores-one-database-file).
- **Or, for a thought, an edge or an action, hold a revision token** instead of
  a lock: read it with `get_thought_versioned` (`get_edge_versioned`,
  `get_action_versioned`), write with `expected_revision`, and re-read on
  `StaleDataError`. A competing writer is refused rather than made to wait; see
  [the caller-held token](#the-caller-held-token). It is opt-in: a call without
  it keeps the single-call guard described above.
- **`suspend_auto_commit()` does not need this discipline enforced by
  convention**: see the dedicated section above. Only
  the task that opened the window (or a write nested inside it) should be the
  one issuing writes inside it; a *different* task's write simply waits
  rather than racing in, which is what `bulk_store()` relies on.

## Optimistic concurrency and `StaleDataError`

`update_thought`, `restore_thought`, `update_edge`, `update_action` and
`upsert_by_hash` all carry a `revision` guard. Every core row (`thought`,
`edge`, `action`) has a `revision` column, and every one of these guarded
writes both checks and increments it in the same atomic `UPDATE`: `revision
= revision + 1 WHERE id = ? AND revision = ?`. **No caller action arms this:**
`revision` moves on *every* guarded write to a row, automatically, while it stays
within the signed 64-bit range.

**Without a token, `StaleDataError` means the guarded `UPDATE` matched no
row.** Two different situations produce that, and the error does not tell them
apart:

- the row's `revision` is no longer the value this call read: *any* other
  guarded write landed on this row in between, whatever field it touched; or
- **the row no longer exists**: a competing writer deleted it between this
  call's read and its write. (`ThoughtNotFoundError` / `ActionNotFoundError` /
  a `ValueError` for edges covers a row that was already missing when the call
  *started*, not one that vanished mid-call.)

The consequences are worth stating plainly:

- **An ordinary concurrent edit raises `StaleDataError`, whatever field it
  touched**, the moment it lands on a row between this call's own read and
  write: because `revision` moved. The rejected update then writes *nothing
  at all*: no field of it reaches storage. Recover by re-reading the record
  and recomputing the change; do not replay the original `changes`.
- In the ordinary case of two genuinely concurrent tasks **on this store
  instance**, this almost never fires: the write lock ([Many async tasks, one
  store](#many-async-tasks-one-store)) already serialises them end to end, so
  the second call's own read happens strictly after the first call's write has
  committed, and its guard is captured against the post-first-call `revision`.
- What it *does* catch is exactly the two shapes the
  write lock cannot reach: a same-task nested write issued from inside a
  caller-owned hook (the lock is task-reentrant, so it does not block this:
  see the narrow shape noted under [Many async tasks, one
  store](#many-async-tasks-one-store)), and a write from a **second store on
  the same database file**: a second connection in this process, or a second
  process entirely. Both raise `StaleDataError` before anything is written. See
  [Multiple stores, one database file](#multiple-stores-one-database-file) for
  the cross-connection case in full.

Without a token, `StaleDataError` is still not a general semantic-conflict
detector: it is "this write found no row to apply to", nothing more, and it
only guards a call's own read-to-write window. It says nothing about two
sessions writing contradictory content to two *different* rows. With a token it
has a second, earlier cause: right after reading the row, before any `UPDATE`
is attempted, the engine compares the token with the row, and refuses the write
if the token's `revision` or restore epoch is not the current one. The row may
be unchanged: after `engrava restore` only the epoch has moved, and the token is
refused all the same. To know that the row a write lands on is the one you read
earlier, hold a token (next section); it covers thoughts, edges and actions.
Without a token, an `update_edge` / `update_action` call that changes nothing (a
true no-op) issues no `UPDATE` at all, so it cannot go stale: there is nothing
for it to be stale against. With a token, a no-op is checked first and refused if
the token is stale (next section).

### The caller-held token

The guard above covers one call's own read-to-write window. A token extends it
across calls. For thoughts: `get_thought_versioned(thought_id)` returns the
record together with a `RevisionToken`, in a `Versioned(record, token)`
envelope, and the four thought writes `update_thought`, `restore_thought`,
`invalidate_thought` and `upsert_by_hash` take it back as the keyword-only
`expected_revision`, as does `supersede_thought`, which takes the predecessor's
token. The write is then refused with `StaleDataError` if the thought's
`revision` moved since the read (a confirmation or a recorded access does not
move it). Read, think, write, and on `StaleDataError` read again:

```python
from engrava import StaleDataError


async def mark_reviewed(store, thought_id):
    versioned = await store.get_thought_versioned(thought_id)
    if versioned is None:
        return None
    # ... think, call a model, wait for a person: the thought may change meanwhile ...
    try:
        return await store.update_thought(
            thought_id,
            essence=versioned.record.essence + " (reviewed)",
            expected_revision=versioned.token,
        )
    except StaleDataError:
        # The thought changed, or was deleted, since the read: read it again.
        return None
```

Edges and actions work the same way. `get_edge_versioned(edge_id)` and
`get_action_versioned(action_id)` return a `Versioned[EdgeRecord]` and a
`Versioned[ActionRecord]`, and `update_edge`, `invalidate_edge` and
`update_action` take the token back as the keyword-only `expected_revision`.
These are the first single-id reads for an edge and an action (`get_edges`,
`list_edges` and `get_actions` return lists). Like those, they run no retrieval
hook and buffer no access. `delete_thought` and `delete_edge` take the token as
well, as a conditional delete (below).

The token is opaque. Do not parse it, compare it or build one: its encoding
belongs to the engine and may change in a later release. It names one row (its
entity type and its id), one version of it (its `revision`) and the database's
restore epoch, so a token for another row (another thought, another edge, or a
row of another entity type), or one that is malformed, raises
`InvalidRevisionTokenError` (an argument error, raised before anything is read,
except in `upsert_by_hash`, which can compare the id only once its probe has
found a row) rather than `StaleDataError`. It is not a security boundary: a token
carries no signature, and a forged one can only fail as stale or match the
truth. Omitting `expected_revision`, or passing `None`, leaves each call guarded
over its own read-to-write window only.

**The order of refusals** with a token is fixed, so a refusal means one thing:

1. argument errors: an engine-owned field (`EngineOwnedFieldError`), then a
   token that cannot belong to the call (`InvalidRevisionTokenError`), then
   `invalidate_thought`'s malformed `valid_until` (`ValueError`). Nothing is
   read;
2. an absent thought: `ThoughtNotFoundError`;
3. a stale token: `StaleDataError`;
4. everything the call validates on its own, starting with the unknown field
   check of `update_thought` and `update_edge` (a name in `changes` that the
   record does not have, a plain `ValueError`): the `ARCHIVED` check of
   `restore_thought`, the `created_at` guard, the lifecycle transition, the
   field and metadata checks, and `invalidate_thought`'s interval ordering.

A stale token is therefore reported even for a call the stored row would have
refused: re-read before you decide what is wrong with the request. The
argument errors in step 1 still win over it.
`invalidate_thought` checks the token at its first read and forwards it to
`update_thought`, so a change between its two reads is caught too.

**For edges and actions** the order is the same. Step 1 holds an engine-owned
field (`update_edge` only), then a token that cannot belong to the call, then
`invalidate_edge`'s malformed `valid_until`; step 2 is an absent row
(`EdgeNotFoundError`, a `ValueError`, for an
edge, `ActionNotFoundError` for an action); step 3 is a stale token; step 4 is the unknown field check and the field and metadata
checks of `update_edge`, the transition check of `update_action` and the
interval ordering of `invalidate_edge`. `invalidate_edge` checks the token at
its first read and forwards it to `update_edge`, as `invalidate_thought` does.

**`supersede_thought` with a token** takes the predecessor's token and checks it
once, when it reads the predecessor under the write lock, in the transaction the
close then writes in; the close does not check it again. The order is the one
above, with the call's own validation in front: a token that cannot belong to the
call, then a malformed `at`, then the successor's own validation and the
pre-insert seam, all before the predecessor is read; an absent predecessor
(`ThoughtNotFoundError`); a stale token (`StaleDataError`, or
`MalformedRestoreEpochError` if the stored restore epoch is not a non-negative
integer); and last the verb's own refusals (`SupersessionError`). A stale token is
therefore reported even for a call the stored row would have refused.

**A call that changes nothing, under a token.** `update_action` and
`update_edge` return the stored record untouched when the change they are given
equals what is stored. With a token the check comes first: a stale token raises
`StaleDataError` instead of returning, because a stale caller must not get a
silent success. A current token leaves the call as it is without one: no revision
change, no `UPDATE`; `update_action` also writes no journal entry, recomputes no
outcome score and commits nothing, so it never flushes unrelated pending work,
and `update_edge` likewise appends no journal entry and commits nothing.
`invalidate_edge` that repeats the stored `valid_until`, in any spelling that
normalizes to it, is such a call too: it changes no column, appends no journal
entry and leaves a held token valid.

**`upsert_by_hash` with a token** asserts that a row holding this content
exists and has not moved. Only the exploratory probe runs. If no row has this
content the call raises `StaleDataError`: it inserts nothing and never runs
`prepare_thought_for_insert`. If the matched row is not the one the token
names it raises `InvalidRevisionTokenError`. A matched row that already equals
the candidate is returned unchanged when the token is current, and refused
with `StaleDataError` when it is stale: a no-op under a stale token is not a
success.

**A conditional delete.** `delete_thought` and `delete_edge` take the same
keyword-only `expected_revision` (a token from `get_thought_versioned` for a
thought, from `get_edge_versioned` for an edge). The row is then deleted only if
it is still the version the token names. The call reads the row and the restore
epoch in one statement inside the transaction it holds, whether or not
journaling is on, and the `DELETE` itself repeats the `revision` and the epoch
in its `WHERE` clause, so a write that lands after that read is refused too.
The order is the one above for the arguments: a token that cannot belong to the
call raises `InvalidRevisionTokenError` before anything is read or opened.
Then **an absent row is stale, not `False`**: the row you hold is gone, so the
call raises `StaleDataError`, deletes nothing, and for a thought does not sweep
orphaned child rows. A row whose `revision` moved, or a completed restore since the read,
raises `StaleDataError` the same way. Without a token, deleting an
absent id returns `False` and sweeps.

One outcome is not an error. If a `BEFORE DELETE` trigger vetoes the delete
(`RAISE(IGNORE)`) while the row is still at the token's revision and epoch,
nothing moved and the token is still valid, so "read again and retry" could
never succeed. The call returns `False`, as an unconditional delete does for a
veto, with nothing deleted and the trigger's own writes undone.

A refused delete ends a transaction the call opened and leaves a
`suspend_auto_commit()` window as it found it, like the writes above. The TTL
`delete` strategy and memory-hygiene collection delete without a token.

**What invalidates a token.** Any guarded write to the thought bumps its
`revision` (within the signed 64-bit range) and makes the held token stale, and so do the archive paths:
hygiene archival, TTL archival (`cleanup_expired`) and
`retire_orphan_reflections`. Engine bookkeeping does not: a confirmation
(`confirm_thought`, or a deduplication hit), `record_access`,
`flush_access_buffer`, an action's outcome score landing on its thought, and
the rebind of a reflection's centroid when `update_thought()` re-embeds one of
its members all leave a held token valid. A committed `engrava restore` into the same
database makes every held token stale, because it raises the restore epoch, including
for a row the restore does not rewrite, such as a surviving row that a merge omits.
The guarded `UPDATE` also requires the stored restore epoch to be what the check
saw, in the same statement, so a restore that commits between the check and the
write cannot slip through.

For an edge or an action, any guarded write bumps its `revision` (within the same range) and makes the
held token stale: an `update_edge` that changes a column, an `invalidate_edge`
that changes `valid_until`, and an `update_action` that changes the status or the
verification status. A call that changes nothing does not, as above. Deleting an
edge (`delete_edge`), or a thought, which deletes the edges it is an endpoint of
and the actions linked to it, leaves the token naming nothing: the next write
raises the not-found error for an absent row (`EdgeNotFoundError`,
a `ValueError`, for an edge, `ActionNotFoundError` for an action), or `StaleDataError` if the delete
lands after the write's own read of the row. A conditional delete given that
token raises `StaleDataError` instead, as above. A committed `engrava restore` into the same
database makes these tokens stale through the epoch exactly as it does for a thought, and
the guarded `UPDATE` of `update_edge` and `update_action` holds the epoch in the
same statement too.

**A row deleted and created again under the same id.** A token names one version of
one row, and a row created again under the id of a deleted one is another row. The
database keeps one revision floor in `_metadata`, the `revision_floor` value: every
delete of a thought, an edge or an action raises it to the revision the deleted row
held, when that is higher, and a row created with a non-null id at or below it starts
above it. So a new row with a non-null id starts above the highest revision the delete
triggers recorded, and a token read before the delete is refused with `StaleDataError`,
however many writes follow the create. It holds for a thought, an edge and an action,
for revisions up to `9223372036854775807` (the signed 64-bit maximum), and for each of
these deletes: `delete_thought` and `delete_edge`, the edges and actions that go with a
thought, `engrava gc` and a plain SQL `DELETE`. The revision a new row starts at is
not part of the contract: the token stays opaque.

**What that protects, and what it does not.** A token that names a row version
written inside a batch window (`suspend_auto_commit()`) or another transaction is valid
only if that transaction commits. If it rolls back, that version never existed, and a
write made afterwards can reach the same revision. The protection covers deletes made through
engrava or a plain SQL `DELETE`. It does not cover a raw edit of `revision` or of
`_metadata`, or a raw `REPLACE`: `revision` and `_metadata` belong to the engine, and
such edits are not supported. A restore is covered by the epoch, as above.

A database file copied back from a backup is not a restore the engine sees: its
epoch is the backup's, so a token issued after the backup can validate against
older content. Only `engrava restore` advances the epoch.

A refusal leaves a `suspend_auto_commit()` window as it found it: an update's
early refusal opens no transaction of its own, `upsert_by_hash` ends the probe
transaction it opened before raising, and a delete that removes nothing (the id
names no row, or a `BEFORE DELETE` trigger vetoes it) rolls back to its own
savepoint, so what the trigger wrote is undone and the window's pending writes
stay; it rolls back a transaction only when it opened that itself. An exception
that escapes the window rolls the whole window back; one you catch
inside it keeps the window's earlier writes.

The same holds for a dedup call (`create_thought(deduplicate=True)`,
`get_or_create()`, `upsert_by_hash()`, `confirm_thought()`) that fails having
written nothing: an illegal lifecycle transition in `upsert_by_hash`'s
matched-row update, a stored row the mapper refuses, `confirm_thought()` on an
absent id. If the call opened the transaction, in an empty window, it closes it
before raising, so a second connection can take the write lock at once and the
window's later writes work as usual. A caller's own pending write keeps the
transaction open, and the write survives. A failure that relies on this rule
leaves the transaction to the window's exit in four cases: a failure
after the call's own write (a raising embedding provider under
`require_embedding`, say); a failure that unwound a statement of its own; a
cancellation that lands during the duplicate probe; and a store that replaces `update_thought`, by subclass, on the
instance or on the class. A write still pending in those cases, the store's own
or an override's, commits or rolls back with the window. With none pending, each
costs only a write reservation held until the window ends. A refusal that closes
its probe explicitly, such as a duplicate id or a token miss, does so on every
store.

## Busy timeout

When a connection can't immediately get the lock it needs (another writer holds
it), SQLite waits up to the **busy timeout** before giving up with
`database is locked`.

How the timeout is set depends on how the store opened its connection:

- **`open_store`, `from_config` and `EngravaManager`** (engrava owns the connection) open it
  with `PRAGMA busy_timeout=5000` **explicitly**: a second connection waits up to
  **5 s** for a lock instead of failing immediately. These paths also set
  `PRAGMA synchronous=NORMAL`, the documented-safe companion to WAL (durable
  across an application crash; only the most recent transactions are at risk on an
  OS crash or power loss).
- **The manual `SqliteEngravaCore(conn)` constructor** (you own the connection)
  changes none of these pragmas. The connection keeps whatever it was opened with;
  Python's `sqlite3`/`aiosqlite` default `busy_timeout` already happens to be
  **5000 ms**, and the default `synchronous` is `FULL`.

For workloads with more write contention you can raise the timeout on your own
connection before handing it to the store, or after `from_config` via the store's
connection:

```python
import aiosqlite
from engrava import SqliteEngravaCore

conn = await aiosqlite.connect("engrava.db")
conn.row_factory = aiosqlite.Row
await conn.execute("PRAGMA busy_timeout = 15000")  # wait up to 15s for a lock
store = SqliteEngravaCore(conn)
await store.ensure_schema()
```

A longer busy timeout trades latency-on-contention for fewer `database is locked`
errors; tune it to your write pattern.

**The content-hash dedup path is the one exception to "raw `database is
locked`."** `create_thought(deduplicate=True)`, `get_or_create()`,
`upsert_by_hash()` and `bulk_store(deduplicate=True)` open their probe-and-row
window with `BEGIN IMMEDIATE` when the connection has no transaction open,
instead of letting the probe's `SELECT` open an
implicit deferred transaction, so lock contention surfaces at the start of the
window rather than only once the eventual `INSERT`/`UPDATE` needs the lock,
which is where a deferred transaction would otherwise invite the classic
embedded-SQLite deadlock. The busy timeout above still applies to each
attempt; on top of it, the call retries a bounded number of times with a
short backoff and, only once that is exhausted, raises `WriteContentionError`
(a subclass of `EngravaError`) instead of leaking `sqlite3.OperationalError`.
Retrying the call outright is safe: nothing was read or written before the
lock was acquired.

At the top level, for the single-row calls (`create_thought(deduplicate=True)`,
`get_or_create()` and `upsert_by_hash()`), the lock is released again as soon
as the row is written, before auto-embed or the `on_store` hook run, so a slow
or stalled embedding call cannot hold the file's write lock hostage. Nested
inside the caller's own `suspend_auto_commit()` window, `_write_lock` stays
held through auto-embed and the hook too: see [Many async tasks, one
store](#many-async-tasks-one-store) for why.

**`upsert_by_hash()`'s hit branch can run a subclass override inside this
window.** Whether it is the exploratory probe's hit or the
decisive probe's hit (see [Many async tasks, one store](#many-async-tasks-one-store)),
the hit branch updates the matched row by calling the public, overridable
`update_thought` when a mutable field differs (otherwise it returns the stored
row untouched), before the window closes, so `update_thought`
is called there while `_write_lock` and the in-process `_dedup_lock` are
held. The
exploratory hit never reaches the pre-insert preparation seam; the decisive hit
comes after the seam has already run once for the call. The restriction on an
`update_thought` override is also stated in [Extension hooks
section 1B.3](extension-hooks.md#1b3-a-pre-existing-restriction-update_thought-on-upsert_by_hashs-hit-branch):
an override reached this way must not
call back into
`create_thought(deduplicate=True)` / `get_or_create` /
`upsert_by_hash` / `bulk_store(deduplicate=True)` on the same task
(`_dedup_lock` is not reentrant, so a second acquisition on
the same task raises `DedupLockReentryError` rather than deadlocking: see
below).

**The probe-and-row window excludes a second exposure, in-process: a
concurrent, unrelated write from a *different task on this same instance*
(`record_access()`, `update_thought()`, a delete, ...) cannot land while the
window is open.** Landing there, it would join the window's transaction, be
made durable a little earlier than that other task's own commit would have if
this call's write succeeded, and be rolled back along with this call's own work
if it failed: the "riding along" exposure. A connection has exactly one
transaction, so once another task's write had joined this one there would be no
way to tell the two apart when deciding what to commit or roll back. The
probe-and-row window runs under the same task-reentrant `_write_lock`
every other guarded write does, so a different task's write cannot even
start until the window has closed. The lock does not reach **across
connections**: a second store's write still can land in the window, which is
exactly [Multiple stores, one
database file](#multiple-stores-one-database-file)'s subject.
**`bulk_store(deduplicate=True)` does not share this property, by design.**
Its insert loop, and (when auto-embed is on)
the batch embedding call it makes afterwards, if any record qualifies, run inside a single
`suspend_auto_commit` transaction (see
[Many async tasks, one store](#many-async-tasks-one-store)), so the write lock
taken for the first row's probe is held until the whole batch commits at the
end: across every row's insert *and* across the batch embedding call. That is
the span the lock would cover without `BEGIN IMMEDIATE`: the first `INSERT` in
the loop takes SQLite's RESERVED lock implicitly and holds it for exactly as
long, because `bulk_store` is documented as one
all-or-nothing transaction per batch when it owns that transaction outright
(see the [API reference](api-reference.md) for the nested-caller case, where
a caught row error still commits the batch's successful prefix, and a caught
embedding failure (which only fires after every row is already inserted)
commits the whole batch instead; the lock is held for the same span either
way). `BEGIN IMMEDIATE` only moves *when* the
lock is acquired (to before the first row's probe instead of at the first
row's insert); it does not change how long the lock is held.

One case uses the caller's existing transaction: a caller already
holding an open transaction on the connection through means this store does
not manage (a raw `BEGIN` issued directly against it, with nothing written
yet). This store cannot open a second `BEGIN` inside an already-open
transaction, so it cannot acquire the cross-connection write lock up front in
that case, and falls back to whatever atomicity the caller's own transaction
provides. It still gets the in-process `_write_lock` (a
different task on *this* instance still cannot land inside the window); only
the cross-connection ordering is unavailable here. Nothing in `bulk_store` or
`suspend_auto_commit` triggers this (both are covered by the paragraph
above); it can only arise from direct, unmediated use of the underlying
connection.

## Multiple stores, one database file

**Engrava does not currently support more than one store *writing* the same
database file**: whether those stores are in two processes or are two
connections inside one process.

That is a statement about engrava, not about SQLite. WAL (by default) and
`PRAGMA busy_timeout=5000` are configured, and they do exactly what they say: the
*file* tolerates several connections, readers do not block the writer, and SQLite
serialises the writers so the database itself is never corrupted. What they
cannot do is make engrava's own multi-statement operations correct across
connections, because every mechanism that orders those operations lives on a
single store object and stops at its boundary:

1. **An update landing in the window is rejected, not silently discarded.**
   The read-modify-write window described above does not stop at the store: a
   second store's edit can still land inside it, since no *in-process* lock
   could ever reach across a connection boundary, but the `revision` guard
   lives in the database itself, not in a lock, so it closes this window
   anyway: the first store's own guarded write reads `revision` fresh at write
   time, finds the second store's committed bump, matches no row, and raises
   `StaleDataError` instead of overwriting. This is not a support statement:
   multiple writers on one file remain outside what
   this store is built and tested for (below), and a caller still needs a
   retry idiom for `StaleDataError`.
2. **`deduplicate=True`, `get_or_create()`, `upsert_by_hash()` and
   `bulk_store(deduplicate=True)` do not duplicate across stores.** The
   in-process `asyncio.Lock` is still per store instance, but the
   probe-and-row window itself opens with `BEGIN IMMEDIATE` (see
   [Busy timeout](#busy-timeout)) as soon as no transaction is already open on
   the connection, including the first row of a `bulk_store` batch, which
   covers the whole batch under that same lock even though `bulk_store` defers
   every row's own commit to the end. A second store reaching the same window
   while it is open cannot even start its own transaction, so the two cannot
   both probe unlocked and both insert. Ordinary contention is waited
   out; only past a bounded number of retries does the second store raise
   `WriteContentionError` instead of getting a turn. The one case this does not
   cover (a caller holding a raw, unmediated transaction on the connection)
   is the same residual gap named under [Busy timeout](#busy-timeout).
3. **The audit journal's sequence numbers collide.** When journaling is enabled,
   appends are serialised by an `asyncio.Lock` keyed on **the connection**. A
   second store has a second connection and therefore a different lock: in
   another process, where no lock could be shared at all, but equally in this
   one. Two stores journaling the same database can race the journal's monotonic
   `sequence_number`. The writer makes at most **five total attempts**: the
   first plus up to four retries on a `UNIQUE` collision; if contention
   persists past that it raises:

   ```
   RuntimeError: Failed to append journal entry after 5 attempts due to sequence contention
   ```

   That error is the loud symptom of this topology. The first of the three
   raises `StaleDataError` (above) rather than staying silent; the second is
   not a failure in the case this store manages: only the raw-transaction
   fallback described above fails the same way, silently.

**Opening an older database from several processes at once is supported.** The
first open after an upgrade migrates, and workers started together can all find
the database behind. The fresh bootstrap, every core migration step, every
extension migration and the preparation of a sqlite-vec index take the write
lock first and decide from what they read under it, so each step runs once
between the workers: the one that takes the lock migrates, and the others wait
and find the work done. The schema check of a database whose schema is already
current (core and extension migrations) takes no write lock. In WAL mode it
therefore does not wait for a writer; under a rollback-journal writer that
holds the file exclusively it can still wait for its reads, under the same
budget as below. Preparing a sqlite-vec index is not part of that check: a
store configured with `sqlite-vec` takes the write lock for it on every open,
whether it rebuilds a stale index or finds a current one and only adds the rows
it lacks and drops its orphans, and it waits for a peer's lock under the same
budget (a store class that does not keep the index current, and a database
that has no index-currency counters, count nothing: their open adds the rows
the index lacks and drops its orphans). Each extension migration still commits on its own, so
the migrations that succeeded stay applied when a later one fails.

The wait for a peer's lock is bounded by one budget per migrating open (60
seconds, counted from the start of the connection setup). It covers the
connection setup, the schema reads, taking and ending the write lock of each
bootstrap and migration step, the read and the write lock of the sqlite-vec
index preparation, and the time SQLite itself spends waiting inside those
statements: each attempt's busy timeout is cut to what is
left of the budget, never above the connection's own, and the connection's own
timeout is back when the open ends. Work done while the lock is held runs with
the connection's own timeout and is not charged: in rollback-journal mode a
large migration step or index rebuild can wait for readers to finish when it
spills its cache, up to that timeout each time, and if a reader outlasts it the
step is rolled back and the open fails. An open with `migrate=False` waits
under a budget only for its sqlite-vec index preparation, and the journal check
that `journal.verify_on_open` adds is not budgeted: a busy database there fails
after the connection's own busy timeout. The cut is applied when each attempt starts: if the event loop is held
by other code between that point and the statement, that one attempt can still
wait up to the timeout it was given; the time is charged and the next attempt
gets none. A peer that holds the lock past the budget makes the open raise
`WriteContentionError` naming the step, with no transaction left open, and a
later open carries on from there. SQLite gives waiters no turn order, so a peer
that takes the lock again and again can use the budget up across several steps;
the open succeeds whenever its own cumulative wait fits. This covers the open
only: the writers that follow are still bound by the one-writer rule above.

Several things *do* survive a second connection, and they are worth knowing so
the rule is not read as broader than it is: **reading** (any number of
processes may read one file under WAL); the **relative `confirmation_count`
bump**, evaluated by SQLite against the stored row rather than derived from a
prior read; and, through the `BEGIN IMMEDIATE` window described above, **the
dedup probe-and-insert itself**: not racy, whether it lands as a fresh
insert or a confirmation bump.

Across connections, revision guards reject stale writes: a guarded write
raises `StaleDataError` when the row's `revision` changed since that
call's own read, and a later call that reads the new `revision` succeeds. The
guarded writes are `update_thought`, `restore_thought`, `update_edge` and
`update_action`, and the calls that write through them (`invalidate_thought`,
`invalidate_edge` and the matched-row branch of `upsert_by_hash`). A caller that
holds a [revision token](#the-caller-held-token) across calls can also detect a
change since its own earlier read, and `delete_thought` and `delete_edge` are
guarded only when given one. A lock held by another connection is a different
failure: `WriteContentionError` when the cross-connection write lock cannot be
taken, `WriteLockTimeoutError` when a task cannot get this store's own write
lock.

A guarded write that finds the write lock taken does not give up at the first
refusal. When the call opened its own transaction, a busy failure of the guarded
`UPDATE` runs the same statement again, with the same revision guard, until the
connection's `busy_timeout` has elapsed since the first attempt. If the other
writer committed meanwhile, the next attempt matches no row and the call raises
`StaleDataError`, so the loser of a race is told the row changed. It gets
`WriteContentionError` only when the lock stayed taken for the whole
`busy_timeout`, with `attempts` set to the number of attempts made. From the first
attempt to its return or raise, the guarded write lasts under twice the
`busy_timeout`, because each attempt can itself wait up to `busy_timeout` in
SQLite's busy handler; the bound does not cover what a call does after its commit,
such as an auto-embed provider call. Inside a transaction you opened yourself or a
`suspend_auto_commit()` window the transaction is yours: there is one attempt, a
busy failure is `WriteContentionError` with `attempts == 1`, and the retry is
yours. The dedup window keeps its own retry policy, described above. For every path that has no such guard, treat **one writer per database
file** as the contract. If you need multiple independent writers, give each its
own database (next section).

## A read-only reader beside a writing application

A second process that only reads a database another application writes should
open it with [`open_read_only()`](api-reference.md#open-a-store-from-a-path)
instead of opening it read-write. Its connection is a SQLite `mode=ro`
connection: it takes SQLite's read locks like any reader, so under WAL it never
blocks the writer and sees a consistent snapshot, and it never writes the
database's content, switches the journal mode or migrates the schema. This is
the supported shape for the "many readers" half of the model above; it is not a
second writer, so it does not fall under the single-writer limit in
[Multiple stores, one database file](#multiple-stores-one-database-file).

- **The `-shm` requirement.** A reader of a WAL database must be able to open the
  shared-memory file (`-shm`) beside it. While the writer holds the database open
  the file exists, and a reader that can open it (the same user, or the same group
  access) works from a directory it cannot write. If the
  writer has closed it cleanly, `-shm` and `-wal` are gone, and in a directory the
  reader cannot write SQLite cannot create them: `open_read_only()` raises
  `ReadOnlyOpenError`. Make the directory writable by the reader, switch the
  database to the rollback journal, or start the reader while the writer is
  running. It never falls back to `immutable=1`, which takes no locks and would
  read a database a writer later changes inconsistently.
- **Sidecar files.** In a writable directory the reader may create `-shm` and
  `-wal` itself. That is SQLite's locking, not a content write.
- **A writer's changes after the open.** The reader sees each commit the writer
  makes as it happens, as any WAL reader does; it does not need to reopen. It
  never builds or repairs a vector index: a vector search uses an existing
  sqlite-vec index only while it is current, and otherwise reads the `embedding`
  table (see [Deployment](deployment.md#serving-a-database-read-only)).
- **A schema behind this build** raises `SchemaVersionError` with reason
  `"behind_head_read_only"`; the reader never migrates.

## Per-service isolation

`EngravaManager` runs **one database file per named service**, each with its own
connection and its own lock. This is the supported way to isolate writers (per
tenant, per worker, per logical partition):

```python
from engrava import EngravaManager, load_config

config = load_config("engrava.yaml")
async with await EngravaManager.from_config(config.services) as mgr:
    store_a = await mgr.get_store("tenant_a")  # tenant_a.db
    store_b = await mgr.get_store("tenant_b")  # tenant_b.db
```

Because each service is a separate file, writes to `tenant_a` never contend with
writes to `tenant_b`, and each can be backed up or deleted independently. See the
[scoping section](guides/migrating-from-other-memory.md#filtering-scoping--multi-tenancy)
for when to choose per-service isolation over in-store filtering.

For MCP, run one server per role, each with its own database path (see
[Examples: MCP client configuration](../examples/README.md#mcp-client-configuration)).

## Summary

| Scenario | Supported? | Notes |
|---|---|---|
| Many async tasks, one store, one loop | yes | The normal case: share the store. The rows below qualify it. |
| Many readers (WAL) | yes | Readers never block the writer. |
| One writer at a time | yes | SQLite serialises writes. |
| Two tasks editing **different** fields of one row | yes | An update writes only the columns it owns, and the write lock serialises the two calls end to end, so the second one's `revision` guard always matches. |
| A competing guarded write landing between one call's own read and write | yes (rejected) | `revision` bumps on every guarded write automatically (within the signed 64-bit range); a write that lands in that window (a same-task nested call, or a second store on the file) makes the guard match no row, and the call raises `StaleDataError` rather than landing partially or silently. |
| Two tasks editing the **same** field of one row | yes | Last write wins (that is the correct outcome for two genuine edits), but each call's own read and write cannot be corrupted by the other landing mid-operation. |
| Two tasks moving one row through its state machine | yes | Each transition is validated against the row the *previous, now-completed* call actually left: a forbidden composite move is rejected instead of silently landing. |
| Two auto-embed provider calls for the same thought complete out of order | yes (rejected) | Each completion re-checks the thought's current `essence`/`content` against what it embedded before installing the vector; a completion for now-superseded content is dropped instead of overwriting a newer vector. |
| `suspend_auto_commit()` with another writer on that store | yes | The window holds a task-reentrant lock for its duration; a different task's write waits and does not join the window's transaction. |
| `supersede_thought()` (close, insert and edge as one write) | yes, for one caller | The three writes and their journal entries succeed or fail together, in a savepoint of their own, at the top level and inside the same task's `suspend_auto_commit()` window. The successor's follow-up is `create_thought()`'s: after the commit at the top level, before the window's commit inside one. This is a single-caller guarantee on the transaction behaviour above and adds nothing for concurrent writers: tasks on one store are serialised by the write lock as for every guarded write, and two stores writing one file stay unsupported. |
| One store across multiple event loops | no | The store's `asyncio.Lock`s bind to one loop; one store per loop. |
| Many processes reading the same file | yes | WAL supports concurrent readers. |
| Many stores/processes **writing** the same file | no | Not supported: one writer per file; use `EngravaManager`. |

## See also

- [Deployment](deployment.md): process model, files on disk, graceful shutdown
- [Known Limitations](known-limitations.md): the aiosqlite proxy and write-safety notes
- [Error handling and recovery](error-handling.md): what to do when a write fails
- [Audit Trail](audit-trail.md): the journal whose lock is discussed above
