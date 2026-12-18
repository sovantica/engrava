# Audit Trail (hash-chain journal)

Engrava can record changes to your thought-graph in an append-only,
hash-linked **journal**: a **tamper-evident thought/edge journal** (not a
whole-database audit). Each entry captures one mutation (insert / update /
delete of a **thought** or **edge**, or an **action `status`/`verification_status`
transition**) as a before/after delta, cryptographically chained to the previous
entry with SHA-256. See [What gets recorded](#what-gets-recorded) for the exact
scope (embeddings and action *creation* are not covered).

> **Read the [Security model](#security-model--guarantees) before relying on this
> for compliance.** The chain detects accidental corruption and naive edits, but
> it is a *keyless* chain stored in the same database file: see the boundary
> below.

## Enabling the journal

Journaling is **off by default** (zero overhead when disabled: the
`journal_entry` table exists but is never written to). Turn it on in a
configuration file, in a configuration object, or with the constructor keyword.

In `engrava.yaml`:

```yaml
database:
  path: "./engrava.db"

journal:
  enabled: true
```

```python
from engrava import SqliteEngravaCore

async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    assert store.journal is not None  # journaling is active
```

Or with a configuration object passed to `open_store` (the manual
`SqliteEngravaCore(conn, journal_enabled=True)` constructor takes the same
switch):

```python
from engrava import EngravaConfig, JournalConfig, open_store

config = EngravaConfig(journal=JournalConfig(enabled=True))
async with open_store("engrava.db", config=config) as store:
    assert store.journal is not None  # the journal is on
```

`store.journal` returns the `JournalWriter` when journaling is enabled, or
`None` when it is off, so a quick `if store.journal is not None:` guards any
journal-specific code.

## What gets recorded

When journaling is enabled, the store records a journal entry **automatically**
on the thought and edge mutations below (and on an action state-transition); you
do not call the journal yourself. The recorded `mutation_type` values are:

| `mutation_type` | When |
|---|---|
| `INSERT_THOUGHT` | `create_thought()` |
| `UPDATE_THOUGHT` | `update_thought()` |
| `DELETE_THOUGHT` | `delete_thought()` (only when a row was actually deleted) |
| `INSERT_EDGE` | `create_edge()` |
| `UPDATE_EDGE` | `update_edge()` and `invalidate_edge()` (only when a column changes) |
| `DELETE_EDGE` | `delete_edge()` (only when a row was actually deleted) |
| `UPDATE_ACTION` | `update_action()`: only when an action's `status` / `verification_status` actually changes |

> The first six values are members of the `MutationType` enum; `UPDATE_ACTION` is
> a stored `mutation_type` **string** emitted by `update_action()`: the enum
> itself is not extended. `mutation_type` is a free-text column, so verification
> covers the entry regardless.

Each entry's `delta` is a `{"before": ..., "after": ...}` dictionary: inserts
have `before: null`, deletes have `after: null`, and updates carry both sides.

> **Recorded precisely: what the chain does and does not cover.** The journal
> covers **thought and edge mutations** (insert / update / delete) and **action
> state-transitions** (`update_action`). It does **not** record: embeddings
> (`store_embedding`), **action *creation*** (`create_action`: only an action's
> later transitions are journaled, not its initial insert), or read-derived
> access telemetry (`access_count` / `last_accessed_at`, which is regenerable
> and deliberately outside the chain). So this is a **tamper-evident
> thought/edge/action-transition journal**, not a whole-database audit: verify
> the parts it covers, and do not assume coverage of the embedding or
> action-creation tables. This also matters for backups: see
> [Backup note](#backup--retention-note).

**TTL expiry is recorded.** `cleanup_expired()` (and the auto-cleanup it
triggers) goes through the same journaled paths, so expiry of a thought is
captured according to the configured TTL strategy:

- **archive** strategy -> an `UPDATE_THOUGHT` entry (the thought's
  `lifecycle_status` flips to `ARCHIVED` and `expires_at` is cleared; the delta
  carries the before/after).
- **delete** strategy -> a `DELETE_THOUGHT` entry (`after: null`).

An archive that a `BEFORE UPDATE` trigger vetoed (`RAISE(IGNORE)`) did not happen, and neither
path journals it: neither `cleanup_expired()` nor Memory Hygiene's archive stage appends an
`UPDATE_THOUGHT` entry for a row whose update changed nothing. The row keeps its previous lifecycle status.

(The separate `engrava gc` CLI command, which physically purges already-archived
rows, also appends its own `DELETE_THOUGHT` entry per row it deletes (in
the same transaction as the delete) when `--config` names an `engrava.yaml`
with `journal.enabled: true`. Without `--config`, or with journaling disabled,
nothing is journaled: `gc` builds its own connection and only wires a journal
writer onto it when told to. `gc --expired`'s TTL pass is journaled the same
way `cleanup_expired()` above already is, through the store it builds for
that pass.)

Deleting a thought also removes its incident edges, embeddings, and actions
through database cascades (and purges its vector-index row). When deletion goes
through a journaled store path, it records `DELETE_THOUGHT` (and an `UPDATE_THOUGHT`
for each REFLECTION the delete retires): cascade-removed edges get no `DELETE_EDGE`,
and cascade-removed embeddings, actions, and vector-index rows receive no
separate journal entry. Embedding/vector mutations and action creation/deletion
are outside journal coverage generally; only action status and verification
transitions are covered. Call `delete_edge()` explicitly when an individually
journaled edge deletion is required.

**Below core schema 12 there is no such cascade.** The `ON DELETE CASCADE` on
`edge`, `embedding` and `action` arrives with the core-12 migration.
`delete_thought` does not rely on it: it issues its own deletes for the thought's
rows in those three tables, in the same savepoint as the parent delete, which runs
first. See
[Deletion on a database that has not been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated)
for what `engrava migrate` cleans up on a database that already holds dangling
`embedding` rows.

## The `JournalEntry` schema

Each entry is an immutable `JournalEntry`:

| Field | Type | Meaning |
|---|---|---|
| `entry_id` | `str` | Stable UUID for this entry |
| `sequence_number` | `int` | Monotonic, gapless position in the chain (starts at 1) |
| `mutation_type` | `str` | One of the `MutationType` values above |
| `target_id` | `str \| None` | The affected `thought_id` / `edge_id` |
| `delta` | `dict` | `{"before": {...}, "after": {...}}` diff |
| `parent_hash` | `str \| None` | SHA-256 of the previous entry (`None` for the first entry) |
| `entry_hash` | `str` | SHA-256 of this entry's canonical content |
| `created_at` | `str` | ISO-8601 UTC timestamp |

The `entry_hash` of an entry written by 0.8.0 or later (**hash format 2**) is the lowercase hex
SHA-256 of the UTF-8 bytes of one compact JSON array: the format tag `"engrava-journal"`, the format
version `2`, and every column of the row but the hash itself, in this order:
`["engrava-journal", 2, sequence_number, entry_id, mutation_type, target_id, delta, parent_hash, created_at]`,
written with `json.dumps(..., ensure_ascii=True, separators=(",", ":"), allow_nan=False)`. `delta` there
is the exact text stored in the `delta` column (a `json.dumps(delta, sort_keys=True)` object dump), not its
decoded value, and `target_id` and `parent_hash` are JSON `null` when absent. Every element is a JSON
string, an integer or `null`, so different values of the hashed columns give different preimages: no text can move across a field
boundary, and an absent `target_id` differs from an empty one. The preimage is ASCII whatever the
database's text encoding is, so the hash of a row is the same in all three.
`JournalWriter.compute_entry_hash(...)` (a static method) computes it from the stored column values, for
callers who want to recompute a hash independently. This vector pins the format, and the block asserts it:

```python
import hashlib
import json

from engrava import JournalWriter

preimage = json.dumps(
    [
        "engrava-journal",
        2,
        1,
        "0b1f5e0a-7c4d-4a53-9a30-2f6f4f7d8c11",
        "INSERT_THOUGHT",
        "t1|part",
        '{"after":{"essence":"a"},"before":null}',
        None,
        "2026-01-01T00:00:00+00:00",
    ],
    ensure_ascii=True,
    separators=(",", ":"),
    allow_nan=False,
)
assert preimage == (
    '["engrava-journal",2,1,"0b1f5e0a-7c4d-4a53-9a30-2f6f4f7d8c11","INSERT_THOUGHT",'
    '"t1|part","{\\"after\\":{\\"essence\\":\\"a\\"},\\"before\\":null}",null,'
    '"2026-01-01T00:00:00+00:00"]'
)
digest = hashlib.sha256(preimage.encode("utf-8")).hexdigest()
assert digest == "f1c6dab2db7256ee75f1b111b635a641622848ea10a357320feeaed537fb48b2"

# The library computes the same value from the stored column values.
assert digest == JournalWriter.compute_entry_hash(
    sequence_number=1,
    entry_id="0b1f5e0a-7c4d-4a53-9a30-2f6f4f7d8c11",
    mutation_type="INSERT_THOUGHT",
    target_id="t1|part",
    delta_text='{"after":{"essence":"a"},"before":null}',
    parent_hash=None,
    created_at="2026-01-01T00:00:00+00:00",
)
```

Rewriting any column of a format-2 entry, `entry_id` and `created_at` included, or rewriting the stored
`delta` text to an equal JSON value (other whitespace, key order or escapes), fails verification unless
the hashes from there on are recomputed.

An entry written before 0.8.0 (**hash format 1**) keeps the hash it was written with. Nothing rewrites it at
upgrade: a rehash would change every hash (and any head you recorded) and would bless whatever the file
holds at that moment. Its hash is the canonical string
`"{sequence_number}|{mutation_type}|{target_id}|{json(delta, sort_keys)}|{parent_hash}"` (an absent
`target_id` or `parent_hash` written as the empty string) via `JournalWriter.compute_hash(...)`, also a
static method. Verification still accepts such an entry, counts it in `legacy_entries`, and holds it to
format 1's limits, which are measured, not theoretical: a file edit can move text across a field boundary
of an entry the store wrote (the store accepts a `thought_id` that contains `|`, so
`("INSERT_THOUGHT", "t1|part")` can be edited to `("INSERT_THOUGHT|t1", "part")` and still verify);
`entry_id` and `created_at` are outside the hash; and the hash binds the decoded value of `delta`, not its
stored text.

> **Every column of a format-2 entry is tamper-evident. A format-1 entry's field boundaries, `entry_id`
> and `created_at` are not.** In format 2, `sequence_number` and `parent_hash` bind an entry's position in
> the order, and `entry_id`, `created_at`, `mutation_type`, `target_id` and the stored `delta` text bind what
> it says and when: change any of them without recomputing the affected hashes and verification fails.
> The three limits above hold for entries written before 0.8.0 only, and
> `JournalIntegrityResult.legacy_entries` says how many entries a walk accepted in format 1, so a result with
> `valid=True` and a count above `0` is to be read at that prefix's strength. A format-2 chain may follow a
> format-1 prefix (the first new entry links to the last old one); a format-1 entry after a format-2 one
> fails verification. Treat a format-1 entry's `created_at` as an informative timestamp, not as evidence of
> when a mutation happened. See [Security model & guarantees](#security-model--guarantees).

## Querying history

Use `store.journal.get_entries(...)` to read the trail. All filters are
optional; results are ordered by `sequence_number` ascending.

```python
# Up to 100 journal entries with this target ID (of any entity type):
history = await store.journal.get_entries(target_id="thought-001")
for entry in history:
    print(entry.sequence_number, entry.mutation_type, entry.created_at)

# Only deletions, since a timestamp, capped:
deletions = await store.journal.get_entries(
    mutation_type="DELETE_THOUGHT",
    since="2026-01-01T00:00:00+00:00",
    limit=500,
)
```

| Parameter | Default | Meaning |
|---|---|---|
| `target_id` | `None` | Filter by the affected entity ID |
| `mutation_type` | `None` | Filter by mutation type string |
| `since` | `None` | ISO-8601 lower bound on `created_at` (inclusive), compared by instant; a value without an offset is read as UTC, and a value that cannot be read as a UTC instant raises `ValueError` |
| `limit` | `100` | Maximum entries returned. An integer from `0` to `9223372036854775807`: `0` returns an empty list, a value outside that range raises `ValueError`, and a `bool` or a non-integer raises `TypeError`, before any query runs |

> **`since=` is a convenience filter, not an audit boundary.** It compares `created_at >= since` on the
> stored timestamps and checks no hash. Rewriting an entry's `created_at` **across** a window's lower bound
> removes it from **or adds it to** that window, and the query cannot tell. A full `verify_journal()`
> detects such an edit on a format-2 entry (its hash binds `created_at`) and cannot on a format-1 entry (see
> [the schema note above](#the-journalentry-schema)), so verify first, and do not treat "nothing since T"
> as proof that nothing happened since T, nor an entry's presence in the window as proof that it happened
> after T. A rewrite that stays inside one particular window leaves membership in that window unchanged, but
> it still changes the timestamp `get_entries` returns to the caller and may change membership under other
> lower bounds. Use `since=` to narrow a report over a journal that has just verified; when it holds
> format-1 entries, anchor a time-bounded claim on chain-covered fields instead: record the
> `(sequence_number, entry_hash)` you saw at T and audit forward from that sequence number.

**A row that cannot be read raises.** A text column that is not valid text in the database's encoding or
holds a BLOB, a `delta` that is not JSON, or a `sequence_number` that is not an integer makes `get_entries`
raise `CorruptRecordError` with `record_kind="journal_entry"`. It names `record_id` (the entry's id, or
`None` when the id is itself the unreadable column), `columns` and `cause_types`, and never the stored text.
`verify_journal()` reports the same row as a failed verification instead (see
[Verifying integrity](#verifying-integrity)).

## Verifying integrity

Verification walks the whole chain in order, recomputes every hash, and checks
the parent-hash linkage, returning a `JournalIntegrityResult`. It reads the
journal in pages of 1000 entries, up to the highest sequence number present when
the walk started, so memory does not grow with the journal: an entry appended
during the walk is past that bound and is not checked, and a journal replaced
from another connection during the walk (an `engrava restore` on a live store)
can report a mismatch, so run it again. There are three
ways to run it, all backed by the same walk:

| Entry point | Use it when |
|---|---|
| `store.verify_journal()` | You have a store and want a one-call check. **Verifies the on-disk chain even when journaling is currently disabled** (see below). |
| `store.journal.verify_integrity()` | You are already holding the `JournalWriter` (only available while journaling is enabled). |
| [`engrava verify`](cli.md#verify) | From the shell / CI / a pre-backup hook: exit `0` = intact, `1` = broken or missing database. |

```python
result = await store.verify_journal()
if result.valid:
    print(f"Chain OK - {result.entries_checked} entries verified.")
else:
    print(
        f"Tampering or corruption detected at sequence "
        f"{result.first_invalid_sequence}: {result.error_message}"
    )
```

| Field | Type | Meaning |
|---|---|---|
| `valid` | `bool` | `True` if every hash and link checks out |
| `entries_checked` | `int` | Number of entries verified |
| `first_invalid_sequence` | `int \| None` | Sequence of the first broken entry, or `None` |
| `error_message` | `str \| None` | Description of the first error, or `None` |
| `legacy_entries` | `int` | How many of the entries the walk accepted were written in hash format 1 (before 0.8.0); `0` for a journal written by 0.8.0 or later |

An empty journal verifies as `valid=True` with `entries_checked=0`.

**How the walk reads an entry.** An entry is in format 2 when its stored hash equals
`compute_entry_hash` over its stored row. Otherwise it is accepted as format 1 when its stored hash equals
`compute_hash` and no format-2 entry came before it in the walk. A format-1 entry after a format-2 one fails
with its own message, and the parent link is checked across the change of format. `valid=True` with
`legacy_entries` above `0` means that prefix carries format 1's limits (see
[the schema note](#the-journalentry-schema)). [`engrava verify`](cli.md#verify) names the count in its
text output when it is above `0`, and carries `legacy_entries` in its JSON output.

**An unreadable row fails the walk, and the walk never raises for what a row holds.** A text column that is
not text (a BLOB, or NULL outside `target_id` and `parent_hash`) or does not decode in the database's text
encoding, or a `delta` that is not JSON (an integer past Python's digit limit and nesting past the recursion
limit count), gives `valid=False` with `first_invalid_sequence` set to that row and an `error_message` that
names the sequence and the column, never a stored value. A `sequence_number` that is not an integer gives
`valid=False` with `entries_checked=0` and no `first_invalid_sequence`, before any row is read. A failed
result can therefore carry `entries_checked=0`: read `valid` first, and do not take that count for an empty
journal.

**What this check proves.** Verification proves that every journal row still on
disk has self-consistent hashed content and links to the preceding row that was
walked. It detects an in-row journal mutation that changes the hash preimage, a
changed parent link, or a mid-chain deletion/reordering when the affected hashes
have not been recomputed. It does **not** provide any of these separate guarantees:

- **Chain length / tail completeness.** Removing a self-consistent suffix leaves
  a valid prefix, so `verify_journal()` cannot know that newer entries once
  existed. Detect this with an externally retained high-water mark and tail
  anchor, such as the expected `(sequence_number, entry_hash)` at a checkpoint.
- **Timestamps and ids of format-1 entries.** In format 1 `created_at` and `entry_id` are outside the hash
  preimage, so a chain of such entries whose timestamps have all been rewritten verifies exactly like an
  untouched one: for those entries the walk proves the order and the content, not when they were written.
  A format-2 entry binds both, so rewriting either fails verification; the stamp is still only what the
  writer's clock read.
- **Live-table reconciliation.** The verifier reads `journal_entry`; it does not
  compare the current thought, edge, embedding, or action tables with the latest
  journal deltas. A direct edit to a live thought or edge row is outside this
  check unless the edit also changes a journal row or breaks the SQLite file.

**Verification is independent of the current `journal.enabled` state.** Entries
are recorded only while journaling is on, but once written they stay in the
`journal_entry` table. `store.verify_journal()` (and `engrava verify`) audit
whatever chain is on disk, so a database that had journaling enabled in an
earlier session and reopened with it **off** (`store.journal is None`) is still
fully auditable. (`store.journal.verify_integrity()` is unavailable in that case
because `store.journal` is `None`; use `store.verify_journal()`.)

**Run verification on a schedule** (e.g. before each backup, during incident
response, or as a periodic monitoring check) rather than only ad hoc: that is
what turns the chain from a passive structure into an active control.

### Verifying automatically on open

Set `journal.verify_on_open: true` to run the walk **once, when the store is
opened** through `SqliteEngravaCore.from_config(...)`. The check runs after the
schema is ensured and **raises `JournalIntegrityError`** (a subclass of
`EngravaError`, carrying `first_invalid_sequence` and `error_message`) instead of
returning a store when the chain does not verify: a fail-closed startup gate.

```yaml
journal:
  enabled: true
  verify_on_open: true   # refuse to open on a broken chain
```

```python
from engrava import JournalIntegrityError, SqliteEngravaCore

try:
    async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
        ...
except JournalIntegrityError as exc:
    # Startup aborted: the on-disk journal did not verify.
    print(f"broken at sequence {exc.first_invalid_sequence}: {exc.error_message}")
```

`verify_on_open` is **independent of `enabled`** (a recorded chain is checked
even if journaling is now off) and **defaults to `false`**. Leave it off unless
you want the gate: the walk is `O(entries)`, so on a large journal it adds a
one-time cost to every open. For periodic rather than on-open checking, call
`store.verify_journal()` / `engrava verify` on a schedule instead.

## Worked example

```python
import uuid

from engrava import (
    EngravaConfig,
    JournalConfig,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
)

config = EngravaConfig(journal=JournalConfig(enabled=True))
async with open_store(":memory:", config=config) as store:
    note = ThoughtRecord(
        thought_id=str(uuid.uuid4()),
        thought_type=ThoughtType.OBSERVATION,
        essence="User prefers email over phone",
        content="Stated during onboarding call.",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="human",
    )
    await store.create_thought(note)
    await store.update_thought(note.thought_id, essence="User strongly prefers email")

    # Two entries were recorded automatically (INSERT_THOUGHT, UPDATE_THOUGHT).
    entries = await store.journal.get_entries(target_id=note.thought_id)
    assert [e.mutation_type for e in entries] == ["INSERT_THOUGHT", "UPDATE_THOUGHT"]

    # The chain verifies.
    result = await store.journal.verify_integrity()
    assert result.valid and result.entries_checked == 2
```

## Security model & guarantees

The journal is a **keyless** SHA-256 integrity chain stored **in the same
SQLite file** it protects. `verify_integrity()` recomputes each entry's hash
from that entry's own stored data: there is no secret key, HMAC, signature, or
external anchor.

**What it protects against (in scope):** the **ordering and content** of the entries still on disk. For an
entry written by 0.8.0 or later (hash format 2) that is every column of the row but the hash itself,
`entry_id` and `created_at` included: all of them are in the hash preimage, so none can be changed without
breaking the chain unless the affected hashes are recomputed. For an entry written before 0.8.0 (hash
format 1) it is the five fields of that format's preimage, with the limits below.

**Format 2.** The preimage is a compact JSON array of the format tag, the version and every column but the
hash (see [the schema note](#the-journalentry-schema)). Every element is a JSON string, an integer or
`null`, so the encoding itself marks where each field ends and different values of the hashed columns give
different preimages. That holds for
every entry, including one a caller writes through `JournalWriter.append()` directly, and the stored `delta`
text is hashed as it is stored.

**Format 1.** The preimage joins five fields with `|` and no escaping, writing an absent field as the empty
string. Its limits are measured: a file edit can move text across a field boundary of an entry the store
wrote (the store accepts a `thought_id` that contains `|`, so `("INSERT_THOUGHT", "t1|part")` edited to
`("INSERT_THOUGHT|t1", "part")` keeps the hash); `entry_id` and `created_at` are not in the preimage; and
verification re-serialises the stored `delta` before hashing it (`json.loads` in, `json.dumps(...,
sort_keys=True)` out), so a format-1 entry binds the delta's **decoded value**, not its stored bytes:
rewriting the blob's key order, whitespace, or escaping without changing the value it decodes to verifies
clean. Nothing the delta *says* can change that way, but do not read a matching hash as proof that the stored
bytes are the ones originally written. `legacy_entries` counts the entries a walk accepted in this format.

**A direct `append()` call also sits outside the store's in-process write lock**
(see [Concurrency](concurrency.md#many-async-tasks-one-store)): a separate,
non-security concern worth knowing here too: every mutation the store journals
on your behalf runs the append under the same lock as the write it describes,
but `JournalWriter` does not hold that lock itself. Appending directly through
`store.journal` can still land inside another task's open transaction-deferral
window and be rolled back with it. Let the store journal its own mutations.

- **Accidental corruption inside the retained journal rows**: a change to the hash
  preimage or to parent linkage makes verification fail.
- **Naive journal tampering**: someone who edits a hashed column in a way that changes
  the hash preimage, deletes from the middle, or reorders a journal row *without*
  recomputing the affected chain: the break is detected at the first inconsistent entry.

**What it does NOT protect against (out of scope):**

- **Self-consistent tail removal.** The retained prefix still verifies. An
  external high-water mark or tail anchor is required to prove expected length.
- **Timestamps and ids of format-1 entries.** In format 1 neither `created_at` nor `entry_id` is in the hash
  preimage. Rewriting every `created_at` in a journal written in that format (backdating the whole trail)
  leaves a chain that verifies as `valid=True`; a format-2 entry binds both, so the same rewrite fails
  verification. Either way `get_entries(since=...)` reads the stored timestamps without checking a hash: a
  rewrite that moves an entry across its lower bound changes that window's contents in either direction
  (downward hides the entry from the window, upward plants it inside one it did not belong to), and only a
  full verification reveals the edit on a format-2 entry. A timestamp-based claim about a journal that holds
  format-1 entries ("no deletions in the last 24 hours", or "this deletion happened during the incident")
  rests on data the chain does not protect for those entries. Anchor time claims on the chain-covered
  `(sequence_number, entry_hash)` pair recorded at a known point instead.
- **Direct edits to live records.** Verification does not replay the journal or
  reconcile thought/edge/action state against it.
- **A chain-aware actor with write access to the database file.** Because the
  chain is keyless and self-contained, anyone who can write to the `.db` can
  edit an entry **and** recompute every subsequent hash, producing a fully
  self-consistent chain that passes `store.verify_journal()` (or the enabled
  writer's `store.journal.verify_integrity()`) with `valid=True`. The
  journal is **not** forgery-proof against an adversary (including the agent
  process itself) who controls the file.

If you need genuine, multi-party tamper-evidence, treat the in-file chain as one
layer and add at least one of:

- **Restrict write access**: store the `.db` on a volume only the trusted
  writer process can modify (OS file permissions / ownership).
- **Anchor the chain externally**: periodically export the latest
  `(sequence_number, entry_hash)` to an append-only / WORM store, a signed log,
  or another system out of the writer's control. A later integrity walk plus a
  match against that checkpoint adds the length/tail expectation the in-file
  walk does not possess.
- **Verify on a schedule**: run `store.verify_journal()` from a separate
  monitored process so a detected mismatch raises an alert. This store-level
  entry point also works when journaling is currently disabled.

State this boundary plainly to stakeholders: Engrava's journal gives you
**integrity detection for accidental damage and unsophisticated edits**, not
cryptographic non-repudiation against a file-level adversary.

## Backup & retention note

The logical snapshot/restore path (`engrava snapshot` / `engrava restore`)
covers the thought / edge / embedding / action tables: it does **not** include
the `journal_entry` table. A snapshot is therefore **not** a backup of the audit
trail. What restoring from one leaves the target's journal holding depends on
how it was restored: a fresh target starts with no journal at all, and `restore
--clear` empties `journal_entry` along with the data it wipes so the chain does
not outlive the data it described. A restore without `--clear` merges into the
target, and if that target's journal is non-empty, a merged-in record that
collides with an existing row (on a primary key or a `UNIQUE` constraint) is
refused outright: the whole restore rolls back, so nothing from that snapshot
is written, not even the records that would have inserted cleanly. This is the
**journalled-merge collision gate**. Restoring a snapshot back into the
journalled database it came from (one thought, one matching `INSERT_THOUGHT`
journal entry) fails with exit code `1` and:

```text
Error: Restore refused: snapshot line 2 collides with an existing row (matching primary key or UNIQUE constraint), and the target's journal_entry table is not empty. Replacing that row would leave the audit trail describing data this merge discarded, while 'engrava verify' kept reporting the chain as valid. Re-run with --orphan-journal-entries to allow the merge and accept that gap, or with --clear to discard the journal along with the data.
```

The gate is conservative, not precise: it refuses *any* such
collision once a journal exists, including one on a row the journal never
described anything about: it does not try to work out which collisions are
actually dangerous. It never triggers when the target's journal is empty,
which is the overwhelmingly common case since journalling is opt-in and the
CLI never enables it itself; an ordinary merge restore into an unjournalled
target is never refused by this gate.

Pass `--orphan-journal-entries` to allow the merge anyway, accepting that the
journal may end up describing data the merge just discarded. Under that
override, the merged-in records are inserted directly and are not themselves
journalled, and a journalled row can be orphaned even when none of the
snapshot's IDs collide with anything the journal describes. Within the stock
core schema, two paths do that: an incoming edge with a fresh `edge_id` but
the same `(from_thought_id, to_thought_id, edge_type)` triple as a journalled
edge replaces it through the table's UNIQUE constraint on that triple; and
replacing a thought whose own ID **does** collide cascades the delete, by
foreign key, to that thought's edges, embeddings, and actions: rows whose IDs
never appeared in the snapshot. An action only has a journal entry to orphan
once it has been updated at least once: `create_action` writes no journal
entry, only `update_action` does, so a freshly created action that was never
updated cascades away with nothing stale left behind. A database that carries
an extension-installed or user-defined trigger on these tables can open
further routes that need no collision at all: the extension migration runner
executes a migration's SQL verbatim, including `CREATE TRIGGER` (see
[Extensions](extensions.md#migration-files)), so an `AFTER INSERT ON thought`
trigger that deletes some other row can orphan that row's journal entry on a
restore insert that collides with nothing the target holds. In every case the
journal entries describing the earlier row stay behind unchanged; `verify`
still reports the chain as **valid** even though it no longer matches what the
database holds, confirmed against the collision above: restoring it under
`--orphan-journal-entries` still leaves `engrava verify` reporting journal
integrity OK, with 1 entry verified. `restore --clear` sidesteps all of this
by discarding the journal along with the data it described, rather than
letting the two disagree. To preserve the journal, back
up the database file itself (see the upgrade/backup guidance), and note that
hard-deleting an audited thought still leaves its content in the journal's
`before`/`after` delta: relevant when handling erasure requests.

## See also

- The [Enabling the journal](#enabling-the-journal) section above is the
  canonical reference for the `journal.enabled` configuration flag; the general
  [Configuration](configuration.md) guide covers the rest of `engrava.yaml`.
- [API Reference](api-reference.md): the broader public API (the journal
  classes `JournalWriter` / `JournalEntry` / `JournalIntegrityResult` and the
  `MutationType` enum are documented on this page).
