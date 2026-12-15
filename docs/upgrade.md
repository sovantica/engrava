# Upgrade Guide

Most users can run `pip install --upgrade engrava` safely. Database migration is
automatic on the first `ensure_schema()` call (which `from_config()` makes for
you), and the upgrade path is validated in CI before minor releases.

## What Happens During Upgrade

- Core schema migration runs automatically on the first `ensure_schema()` call.
- Existing data is preserved; migrations are forward-only.
- Extension schema migrations are also applied when an installed extension
  declares them.

In practice, most applications do not need a separate migration step. If your
app already calls `ensure_schema()` during startup, that call performs the
upgrade.

## Rolling upgrades (multiple workers)

If several processes share one database file, whether you can do a **rolling**
upgrade (start new-version workers while old-version workers are still running)
depends on whether the new version changes the schema.

How migrations work: the core schema is versioned by SQLite's `PRAGMA
user_version`. On the first `ensure_schema()`, Engrava runs each pending
`vN -> vN+1` step in turn (forward-only). **Almost every step is one atomic
transaction**: its DDL/DML and the `PRAGMA user_version` stamp that marks it
done run inside a single explicit `BEGIN` / `COMMIT`, so a step that raises
partway is rolled back in full: the database comes back exactly as it was
before that step began, and the version is never stamped over a partial
change. The step that adds foreign keys to `edge`, `embedding` and `action`
(`user_version` 11 to 12) must toggle `PRAGMA foreign_keys` off and back on
around rebuilding those three tables, and that pragma is a documented no-op
while a transaction is open: a constraint confirmed unchanged across SQLite
versions from 3.31 (2020) through current releases. So it turns enforcement
off before its transaction begins and back on after it ends, and inside the
transaction the three table rebuilds, the repair of the edge index and the
version stamp commit together or not at all: it is one atomic unit like the
rest, and a failure leaves the original tables and the old version in place
with enforcement restored.

Every step is also **idempotent**: it checks its own postcondition and skips
work already done, and `PRAGMA user_version` is written and committed only
after a step returns successfully. That is what makes re-running
`ensure_schema()` after any failure safe: the retry redoes the whole step from
the unchanged pre-failure state, and a step that raises never redoes completed
work or double-applies anything. Most steps are **additive**
(new columns, tables, and indexes), but some rebuild a table in place (create
a new table, copy rows, drop the old, rename), so the on-disk shape of a
table can change across a migration.

Several workers that start together and find the database behind all succeed:
each step takes the write lock first and decides from the version it reads
under it, so the worker that takes the lock migrates and the others wait and
find the work done. See
[Concurrency](concurrency.md#multiple-stores-one-database-file).

What that means for a rolling deploy:

- **Patch upgrades do not change `user_version`** (e.g. `0.3.0 -> 0.3.1`).
  From 0.7.0 onward a release gate enforces this: the pipeline compares the
  core schema stamp against the last released tag and **blocks the PyPI
  publish** when the schema moved on a patch-only bump. Before 0.7.0 it was a
  rule the project followed, checked by nothing. Old and new workers are
  expected to run side by side on a patch upgrade on that basis.

  One limit worth knowing: it covers the recorded **core** schema version
  only. The gate itself runs inside the release pipeline's `prepare` step,
  before the git tag, the push, and the GitHub Release are created, so a
  release that violates the rule is refused before any of those exist. If
  you want certainty rather than a policy before rolling workers across a
  release, compare `PRAGMA user_version` before and after the upgrade
  yourself.
  `ensure_schema()` also applies any pending **extension** schema migrations,
  tracked separately in `extension_schema_migrations`, which a `user_version`
  comparison does not reveal; check an installed extension's own migration
  history too before trusting mixed-version workers are safe.
- **Minor upgrades that run migrations are not guaranteed to be
  backward-readable.** Once the first new-version worker calls `ensure_schema()`
  and a table is rebuilt, an old-version worker may no longer match the new
  on-disk shape. Do **not** run old and new workers concurrently across such an
  upgrade.

Recommended procedure for a schema-changing (minor) upgrade:

1. **Back up** the database (see [Before You Upgrade](#before-you-upgrade)).
2. **Quiesce writers**: stop the old workers (or take a brief maintenance
   window) so no old-version process writes during the migration.
3. **Run the migration once**: let a single new-version process call
   `ensure_schema()` (or run `engrava migrate`) to completion.
4. **Start the new workers** against the migrated database.

When you are unsure whether a target release changes the schema, treat it as
schema-changing and follow the quiesce procedure: it is always safe. The
[compatibility matrix](#compatibility-matrix) notes which listed upgrades change
the schema.

## Before You Upgrade

These steps are recommended, not required:

```bash
# Back up, then upgrade. The sqlite3 CLI's .backup command uses SQLite's
# online backup API, so the copy is consistent and includes changes still
# in the WAL. `test -f` comes first because the sqlite3 CLI creates an
# empty database at a path that does not exist. Each step runs only if the
# one before it succeeded.
test -f my-data.db &&
  sqlite3 my-data.db ".backup my-data.db.bak" &&
  pip install --upgrade engrava
```

- Create a copy of the SQLite database file before the upgrade. In WAL mode a
  bare `cp` of just the `.db` can miss data still in the `-wal` file: use
  `.backup` (above), or copy `my-data.db` together with `my-data.db-wal` and
  `my-data.db-shm`. See [Backup & Recovery](backup-and-recovery.md) for all the
  WAL-safe options.
- Review [CHANGELOG.md](../CHANGELOG.md) for breaking changes and database notes.
- If you ship custom extensions, make sure their schema migrations are included
  in the version you are about to install.

## After You Upgrade

Use the CLI to confirm the upgraded database opens correctly:

```bash
engrava --db my-data.db info
engrava --db my-data.db migrate
```

- `engrava info` confirms the database is readable and reports current counts.
- `engrava migrate` is safe to run after upgrade; it re-checks that schema is up to date.
- `engrava gc` is optional if you want to remove archived or expired data after
  the upgrade. Under SQLite's default `auto_vacuum=NONE`, `gc`
  deletes rows but does **not** shrink the database file: freed pages return
  to SQLite's free-list. To reclaim file size, run `VACUUM`. See
  [Data lifecycle: reclaiming disk space](data-lifecycle.md#reclaiming-disk-space).

  **If the upgraded install dropped the vector extra, `gc` will refuse rather
  than run.** A database that carries an `embedding_vec` table from an earlier
  run *with* `sqlite-vec` cannot be collected without it: a `gc` pass that is
  about to physically delete stops **before deleting anything** and exits `1`
  with `Install 'engrava[vec]' and retry`, because removing the rows without
  removing their vectors would strand those vectors in the index. The same
  refusal follows any other reason `sqlite-vec` fails to load: an unsupported
  build, an OS error, a SQLite error, not only a missing extra. Reinstall as
  `pip install 'engrava[vec]'` and retry. `--dry-run` is never refused, and
  neither is a pass that finds no expired rows or no archived rows to collect;
  a `delete`-strategy expiry pass whose expired rows are all pinned deletes nothing, keeps them
  and is not refused; and `gc --expired` under the default
  `ttl.strategy: archive` stops after archiving only when it actually archived
  something, and with no expired rows falls through to the archived-collection
  pass, which *is* refused when there are archived rows to collect. See
  [CLI reference: `gc`](cli.md#gc).

## If Migration Fails

Migration errors should include the failing SQL or the extension responsible for
the failure.

Recommended recovery order:

1. Restore from your `.bak` copy.
2. Re-run the upgrade in a clean virtual environment.
3. Open an issue with the error message, `engrava info` output, and whether the
   failure happened in core schema migration or an extension migration.

When reporting the problem, redact file paths and application-specific content
if needed, but keep the SQL error and schema version details intact.

## Downgrade Policy

Downgrades are not supported for `0.x` releases. Migrations are forward-only.

If you must move data into an older version, use an export/import flow instead
of opening the upgraded database file directly. Take the snapshot **before**
you upgrade, with the version that wrote the database, and restore it with the
version it came from:

```bash
engrava --db my-data.db snapshot -o backup.snapshot.jsonl
engrava --db new-old-version.db restore -i backup.snapshot.jsonl
```

Do not rely on an older release to refuse an upgraded database. A 0.7.x build
refuses a schema-22 database with `SchemaVersionError`, but a 0.6.x build reads
the schema version and still permits a database newer than its own head: it
opens a schema-22 database and writes to it, with nothing marking the file as
one it does not understand.

> **Note:** a snapshot exports thoughts, edges, embeddings, and actions, but
> **not** the audit journal (`journal_entry`). `new-old-version.db` above is a
> fresh target, so it starts with an empty journal regardless. That is specific
> to a fresh target, though: restoring the same snapshot with `--clear` into an
> *existing* journalled database empties its journal too. Restoring without
> `--clear` merges in, and if that target's journal is non-empty, refuses any
> record that collides with an existing row (primary key or `UNIQUE`
> constraint), rolling the whole restore back: see the [0.6 to 0.7
> notes](#06---07) below if you have a scripted merge restore into a
> journalled database. `--orphan-journal-entries` allows the merge anyway and
> restores the prior behaviour, where it can orphan journal entries even when
> no incoming ID collides with what the journal already describes: a
> duplicate `(from_thought_id, to_thought_id, edge_type)` triple replaces an
> existing edge, and replacing a thought cascades to that thought's own
> edges, embeddings, and actions: neither needs its own ID to collide. The
> journal entries describing the earlier row stay behind, and `verify` still
> reports the chain as **valid**. If you need the audit history preserved,
> take a physical file backup instead: see [Backup &
> Recovery](backup-and-recovery.md).

## Compatibility Matrix

| From | To | Supported | Notes |
|---|---|---|---|
| 0.2.0 | 0.3.0 | Yes | No schema change (`user_version` unchanged). **No `0.2.2` release exists**: `git tag`, `CHANGELOG.md` (whose 0.3.0 entry compares directly against `v0.2.0`), and the upgrade-path CI spec (which pins the immediately-preceding released version, not `0.2.2`) all agree there is no intermediate release; go directly from `0.2.0` to `0.3.0` |
| 0.3.0 | 0.3.1 | Yes | Patch-level upgrade; no schema change (`user_version` unchanged): safe to roll across workers |
| 0.3.x | 0.4.0 | Yes | **Schema-changing** minor upgrade: adds the valid-time columns (additive, zero data loss). Back up first and follow the [rolling-upgrades](#rolling-upgrades-multiple-workers) note |
| 0.4.x | 0.5.0 | Yes | **Schema-changing** minor upgrade (`user_version` 14 -> 18), although the library API is drop-in. **Breaking for MCP-server users only:** the `engrava[mcp]` extra and the in-engrava `engrava-mcp` command are removed: the server moved to the standalone [`engrava-mcp`](https://github.com/sovantica/engrava-mcp) package (see the 0.4 -> 0.5 note) |
| 0.5.0 | 0.6.0 | Yes | **Schema-changing** minor upgrade (`user_version` 18 -> 20), with two additive columns. Default retrieval now excludes archived thoughts, and wrong-dimension query vectors raise a typed error. An edge `decay_multiplier` of `0.0` no longer reads back as `1.0`, and a later update no longer rewrites it to `1.0`: values a 0.5.x update already overwrote stay overwritten. Back up, quiesce shared-store workers, migrate once, and review the [0.5 to 0.6 notes](#05---06) |
| 0.6.x | 0.7.0 | Yes | **Schema-changing** minor upgrade (`user_version` 20 -> 21): every `thought` / `edge` / `action` row gains a `revision INTEGER NOT NULL DEFAULT 0` column, and stored timestamps are rewritten into one canonical UTC form with no instant changed; `EngravaMetrics.schema_version` separately moves `1 -> 2`; and `engrava --format json info` loses its `schema_version` key in favor of `metrics_schema_version` + `database_schema_version` (see below). `update_thought`, `restore_thought`, `update_edge` and `update_action` now check and increment `revision` atomically on every guarded write (within the signed 64-bit range), so a write that lands after another guarded write touched the same row (including from a second connection or process) raises `StaleDataError` instead of silently overwriting; `update_edge` and `update_action` could never raise it before. No public method signature changed. **Behaviour change:** when the resolved recency weight is `0.0` **and** a cognitive-cycle reference (`current_cycle`, explicit or via `cycle_provider`) is present, the query-less fallback path now treats recency as fully off instead of still decaying by cycle, which can change result order for stores with heterogeneous thought priorities. `recency_now` (transaction-time) callers are unaffected; that axis was already correct. Also in this release: three new `EngravaError` subclasses (`WriteContentionError`, `WriteLockTimeoutError`, `DedupLockReentryError`) can now come out of the dedup and guarded-write paths; a new public override seam, `prepare_thought_for_insert()`, restores pre-insert customization that `get_or_create()` / `upsert_by_hash()` had silently stopped routing through an overridden `create_thought()`; `gc --dry-run` now names everything the real run deletes (edges, embeddings, and actions, not only orphaned edges); reconciliation, the vector-index purge and search now resolve a vector through its `thought` row, and `delete_thought` issues its own deletes for a thought's `edge`, `embedding` and `action` rows; a corrupt or truncated database file now makes the CLI exit with an error instead of hanging; and `restore` now refuses an `embedding` row with an empty `owner_type`/`owner_id`, a non-ISO-8601 `created_at`, or a non-positive `dimension`: every such row was already invalid on every prior release, so this only ever rejects a snapshot that already carried a broken record; and a merge restore (no `--clear`) into a target whose `journal_entry` table is non-empty now refuses any record that collides with an existing row and rolls the whole restore back instead of replacing it, unless `--orphan-journal-entries` is also given: journaling is opt-in and the CLI never enables it, so this only reaches a target that already has journaling on. Also in this release, the dreaming clustering cohesion gate (`cluster_quality_cohesion_threshold`) now divides by both vectors' norms instead of using a raw dot product, moving the score for most non-unit-vector providers. Review the [0.6 to 0.7 notes](#06---07) |
| 0.7.0 | 0.7.1 | Yes | Patch-level upgrade; no schema change (`user_version` unchanged): safe to roll across workers. Every change is a defect fix, and each one changes what some caller sees: a MindQL extension handler receives a `SELECT`-only accessor instead of the live connection; a MindQL `WHERE` with a dangling `AND`, or nested more than 256 levels deep, raises; `engrava gc` keeps pinned and protected-priority rows unless `--include-pinned` is given, and TTL never expires a pinned row; `top_k` above the per-arm pool returns a full page; a directly constructed store, or one `EngravaManager` builds with neither `base_config` nor `default_search`, applies recency weight `0.1` when given a recency reference; and `EngravaManager` gains `base_config` to build fully configured stores. Review the [0.7.0 to 0.7.1 notes](#070---071) |
| 0.7.1 | 0.7.2 | Yes | Patch-level upgrade; no schema change (`user_version` unchanged), safe to roll across workers. When a `suspend_auto_commit()` block fails and its rollback fails too, the store is now quarantined before its write lock is released, so a waiting or later operation that reaches the database through it raises `ConnectionQuarantinedError` (`close()` excepted). A derivation that finds its derived thought or provenance edge already stored no longer leaves the store holding the write lock. numpy is no longer capped below 2.3, and Python 3.14 is supported. Review the [0.7.1 to 0.7.2 notes](#071---072) |
| 0.7.2 | 0.8.0 | Yes | **Schema-changing** minor upgrade (`user_version` 21 -> 22): no table or row changes, but the migration adds three thought indexes, which takes time and grows the file in proportion to the number of thoughts and adds a little to each write. It also adds six triggers (an `AFTER DELETE` and an `AFTER INSERT` trigger on each of `thought`, `edge` and `action`) and seeds `revision_floor` in `_metadata` with `-1` where it is missing, so a row with a non-`NULL` id created again under the id of a deleted one starts above the highest revision the delete triggers recorded, up to the signed 64-bit maximum. A 0.7.x build refuses a 22 database with `SchemaVersionError`, so do not run old and new workers side by side. Back up, quiesce writers and migrate once; to go back, restore a snapshot taken before the upgrade. **engrava now requires click 8.2.0 or later** (it declared 8.1.0 before). **Scopes are enforced and stay apart:** a thought write with an off-grammar `metadata["scope"]` raises `ValueError`, and deduplication, derived records, the bounds of a filtered search and dreaming each work inside one scope. **A thought or edge whose stored metadata or provenance cannot be decoded** raises `CorruptRecordError`, and `engrava snapshot` and `engrava export` refuse it. **With `manifests.discover` set, a broken installed extension now fails store creation** with `ConfigError`, where it was skipped with a warning. **A bare keyword query** with a hyphenated or underscored word now also matches the word's parts; quote the word for an exact match. **Rows that tie on a listing's order now come back in a fixed order** (given non-`NULL` ids), so tied rows can move and the first dreaming run after the upgrade can promote and cluster differently. **Revision tokens** are new and opt-in: a write that passes the token from an earlier read raises `StaleDataError` if the row's `revision` moved since. **New:** `open_store()` and `open_read_only()` open a store from a path, and `supersede_thought()` replaces a fact in one call and adds the `SUPERSEDES` edge type. Also changed, by name: engine-owned fields and `confirm_thought()`, `remember()` defaults, zero-weight arms, negative paging values, string statuses, the strict vector threshold, wrong-width vectors, self-edges and TTL validation, an unknown `visibility` on a listing, unknown field names on an update, a refused write's transaction, the REFLECTIONs a hard delete retires, `ReadOnlyEngrava` errors, metrics schema 3, and two deprecated import paths. Review the [0.7.2 to 0.8.0 notes](#072---080) |

For any upgrade not listed, the rule of thumb is: **patch** upgrades within a
`0.x.*` line do not change the schema and are low-risk; **minor** upgrades
(`0.X` to `0.(X+1)`) may run schema migrations: back up first and read the
[rolling-upgrades](#rolling-upgrades-multiple-workers) note below.

## Version Notes

### 0.8.0 -> 0.8.1

A patch release: no schema change (`user_version` stays 22), safe to roll across workers. The fixes come first;
the first-session changes after them make a first session say what it did.

**Dreaming's label-propagation clusters no longer depend on the order the dream edges are read in.** The node
list now starts from the sorted thought ids before the seeded shuffle, and the clusters come back ordered by
their smallest member. With the same store contents and seed a run gives the same clusters; this holds while the
store has at most 5,000 `ASSOCIATED` dream edges per scope partition, the most one run reads. The first dreaming
run after the upgrade can compose clusters differently from the runs before it, once, for an existing store.
Downstream review of reflections built from clusters should expect that change.

**Under the `delete` strategy, the expiry pass skips loading `sqlite-vec` when every expired row is pinned.** It
keeps those rows, reports `Cleaned up 0 expired thoughts (strategy: delete).` and the
pinned-kept line, and does not itself refuse a store whose `embedding_vec` index it cannot load. The archived
pass that follows is unchanged: if an archived thought is eligible for collection, it still needs the module, and
the command exits `1` when the module cannot load. An expiry pass that finds an unpinned expired row is also
unchanged and is still refused without the module.

**`engrava restore` refuses a thought or edge metadata or provenance payload that `engrava snapshot` would refuse under the same Python integer digit limit,** with the table, column and line, and rolls back (see [Backup & Recovery](backup-and-recovery.md#logical-snapshot-and-restore)).

**`engrava restore --re-embed` keeps the vector width the configuration declares.** With the sqlite-vec backend, the
width is `extensions.vector.dimension` of the configuration you pass with `--config`. A provider that declares a
different width is refused before anything is cleared or embedded, exit `1`, naming both widths; a provider that
learns its width on its first call is refused at the first vector of another width, which names the thought, and the
restore rolls back. In 0.8.0, a single-file restore could exit `0` with embeddings the configured server could not open. With
`--service NAME --clear --re-embed` the sqlite-vec index is built from the replacement corpus inside the restore
transaction, so a service that held embeddings of another width restores, and a failure while building the index
rolls the whole restore back. With the NumPy backend the configured dimension is still ignored.

**`restore --re-embed` sends each batch of up to 128 thoughts to the provider in one call** instead of one call per
thought. A provider may split a batch into several requests. The text embedded for each thought is unchanged. A
provider that returns a number of vectors different from the batch size now fails the restore, exit `1`.

**`OpenAICompatibleProvider` checks every response against its own request.** A batch above the per-request cap is
sent as several requests; each response must carry the indices `0..n-1` of the request it answers, once each, in any
order, or the provider raises `RuntimeError`. Before, only the total count was compared, so a short response
followed by a long one paired vectors with the wrong inputs. This also applies to `bulk_store`.

**`engrava migrate` now says whether it upgraded the schema.** It prints `Schema upgraded: <path> (<from> -> <to>)`
when this invocation applied a migration, and `Schema up to date: <path>` when it did not, including on a fresh
database and when another process upgraded it first. The range names the steps this invocation committed; steps
another process committed in between are not in it, and steps that do not follow one another are listed one range
each, for example `19 -> 20, 21 -> 22`. Scripts that matched `Schema up to date` after an upgrade should match
either line, or read `engrava info`.

**A thought insert that a `BEFORE INSERT` trigger vetoes now raises `EngravaError`.** A trigger on `thought` that
ends with `RAISE(IGNORE)` skips the row without an error, and in 0.8.0 the insert paths still reported success: they
returned the thought, wrote its journal entry, embedded it, ran `on_store` and derivation, and (for `restore`) advanced
the restore epoch, for a row that does not exist. Now `create_thought()`, `remember()`, MindQL `CREATE THOUGHT`, the
miss paths of `create_thought(deduplicate=True)`, `get_or_create()` and `upsert_by_hash()`, `bulk_store()` and
`supersede_thought()` raise `EngravaError` (the exact class, with the thought id in the message) for a Python caller to
catch. `engrava remember` and `engrava query 'CREATE THOUGHT ...'` print that message and exit `1`.

What is undone is the unit that raised, defined by transaction ownership: the insert's own savepoint, which removes
the row's journal entry and any write the vetoing trigger itself made (no embedding, hook call or derived child
follows), and, for `bulk_store()`, the
whole batch when the call owns the outermost `suspend_auto_commit()` window. It is not everything the call touched:
a nested `bulk_store()` whose caller catches the error can commit its successful prefix, and a write that a
`prepare_thought_for_insert` override made before the insert savepoint, or an effect of a hook outside the database,
can survive. A vetoed derived child is not an error: derivation goes on, and the child is in none of the `created`,
`reused` and `skipped` tallies. A snapshot thought that a trigger skips fails `engrava restore` (exit `1`, naming the
snapshot line and the thought id) and rolls the whole restore back, `--clear` deletions included, with the restore
epoch unchanged. A deduplication hit is unchanged.

**Who is affected.** Extensions that use a `BEFORE INSERT` veto as a filter on stored thoughts: where they got a
thought back that was never stored, they now get an error, and their callers need a `try`/`except EngravaError`.
Downstream review: re-test the paths above against your triggers. The error and its limits are described under
[Persistence boundaries](error-handling.md#persistence-boundaries).

**`bulk_store()` called from inside another `bulk_store()` (an `on_store` hook, say) no longer re-enables per-row
auto-embedding for the outer batch** when the inner batch ends or fails; the outer batch still embeds in its one
batch call after its insert loop, when it has anything to embed.

**A MindQL `WHERE` is limited to 256 conditions and 10,000 `IN` values, and one too large for the connection raises
`MindQLParseError`.** This covers `FIND` and `COUNT`, and `EXPLAIN` of them. A clause with more than 256 conditions
(comparisons, `IN` conditions and valid-time predicates, counted over the whole clause) or more than 10,000 `IN`
values across its lists now raises `MindQLParseError` before anything runs, whether the text is parsed or a
`MindQLQuery` is built by hand. A clause that is within those limits but too large for the connection's own SQLite
limits (a lowered expression-depth or variable limit) raises `MindQLParseError`, `query is too large for this
database connection (...)`, when the statement is executed, instead of a raw `sqlite3.OperationalError`. A `SELECT`
passthrough still raises the raw error. Only those two size failures change: any other error from a `FIND` or
`COUNT` keeps its existing handling.

Before, SQLite refused a large query with a raw `sqlite3.OperationalError`, at thresholds that depended on the
query's shape and the SQLite build: about 1,000 simple comparisons, about 250 `valid_between` predicates, or 32,767
bound values on a default build. Some queries above 256 conditions or 10,000 `IN` values ran; they are refused now,
a deliberate narrowing to one stated limit in place of the build's. A clause of up to 256 temporal predicates now
runs, where it could fail before. A `FIND` or `COUNT` whose `WHERE` is within the limits either runs or raises
`MindQLParseError`, for the number of conditions, the number of `IN` values, expression depth and bind count. Other
SQLite or driver limits are outside that guarantee and propagate as before: for example `too many terms in ORDER BY
clause` for thousands of repeated sort keys, or the driver's `OverflowError` for an integer above 2^63 - 1 in an `IN`
list. Downstream review: a caller that catches `sqlite3.OperationalError` around a large `FIND` or `COUNT` should
catch `MindQLParseError` too.

**A CLI extension scan that fails no longer hides the extension commands for the rest of the process.** In 0.8.0, once
an entry point of the `engrava.cli` group raised a `CorruptRecordError` while loading, the CLI reported it
(`corrupt_record`) as before, but the same process then listed and resolved no extension command again, even after the
cause was repaired: the next lookup answered `No such command`. The group now publishes the discovered commands
together once the whole scan has succeeded, so a failed scan leaves nothing registered. With extensions enabled, the
next listing or lookup of an unregistered command retries the scan. This assumes the group's `commands` is a `dict` or
a mapping with dict semantics: keys compared by ordinary string equality, values stored as given, and an `update()`
that calls nothing on the stored values. An entry point that lists the group while it loads is still loaded once.
Retrying a failed scan matters to callers that reuse the CLI group, including `click.testing.CliRunner`.

**A MindQL extension handler's own `sqlite3.OperationalError` is no longer replaced when its text cannot be read.**
`execute` inspects every `OperationalError` to translate the driver's UTF-8 decode failure into `CorruptRecordError`.
If the error an extension command's handler raised had a `__str__` that itself raised, the caller received that
exception instead of the handler's error. The handler's error now propagates unchanged. A `CorruptRecordError`, a
cancellation and any other non-`Exception` raised while reading the text are not converted either. A handler error
whose text looks like the decode failure is still reported as `CorruptRecordError` with the source unknown.

**`engrava --config <file> recall` refuses a database with pending extension migrations instead of applying them.**
In 0.8.0 a configured `recall` on a database at the current core schema opened the store the way a write does, so it
applied the pending migrations of every extension the configuration lists and recorded them in the database it was
only asked to read. Now it checks the core schema version and the extension migration status on the connection it
then searches with, reading one snapshot inside one read transaction that it rolls back before the search, and when any migration is still to apply it exits `1` with one ASCII line
on stderr naming the pending migration files, and nothing on stdout. `engrava --config engrava.yaml recall QUERY --json`
refuses with the same plain line, as the schema-version refusals do. The database is not changed by the refusal. A manifest whose recorded history disagrees with its files (an edited applied file, a summary that does not
match, files removed) fails as an unexpected error, exit `1`, the same way it failed when `recall` tried to apply it.

**Who is affected.** Anyone who ran `recall --config` on a database whose extensions had never been migrated, and
relied on that run to migrate them. Apply the migrations with `ensure_schema()` on a store opened with the manifests
(`SqliteEngravaCore.from_config()` does it), or run a configured write command such as
`engrava --config engrava.yaml remember TEXT` once, then run `recall` again. Once the migrations are applied, `recall`
behaves as before. See [Schema-version checks](cli.md#schema-version-checks).

**A migration-history filename or checksum stored as a BLOB is reported as corrupt bookkeeping, not as drift.**
When the extension migration runner loads an extension's migration history, which it does for a manifest that
declares at least one migration file, it now checks the SQLite storage class of each row's `migration_file` and
`checksum` in `extension_schema_migrations`. A value stored as a BLOB, even one holding the right bytes, raises
`ExtensionMigrationError` with `Corrupt migration bookkeeping: <field> is stored as <class>, not TEXT.` (here
`<class>` is `blob`, as SQLite's `typeof()` names it). 0.8.0 reported the same row as historical drift: a checksum
mismatch, or a filename shown as `b'...'`. The new message tells a damaged stored value apart from an edited or
renamed migration file. A manifest that declares no migration files does not load the history: as in 0.8.0, it
counts the recorded migrations and reports any as a downgrade. The other text columns, such as the history's
`extension_version` and the summary's `migration_file`, are not checked for their storage class, with one exception:
the same error, for `extension_version`, now refuses a legacy summary row (a database from before the migration
history) whose `extension_version` is stored as a BLOB, when the runner would otherwise adopt the legacy prefix: the
row records at least one applied migration and no more than the manifest declares. 0.8.0 adopted that prefix and
recorded the text `b'...'` in the new history. In each case where this error is raised, a configured write and a
configured `recall` both fail, exit `1`, as an unexpected `ExtensionMigrationError`. A legacy row the runner would not
adopt is handled as in 0.8.0: with a recorded count of zero the declared files are pending, and a count above the
declared files is reported as a downgrade.

**Behaviour change: the stderr text of two `engrava query` failures.** A MindQL mutation that fails with
`ThoughtNotFoundError` (for example `DELETE THOUGHT 'absent'`) or with `InvalidRevisionTokenError` (for example an
`EXPECT REVISION` token that cannot be decoded) used to print
`query: <database>: unexpected ThoughtNotFoundError: ...` (or `unexpected InvalidRevisionTokenError: ...`). It now
prints `Query error: Thought not found: <id>` (or `Query error: Invalid revision token: ...`) on stderr. The exit code
stays `1` and stdout stays empty. The change covers only these two error types. A script that matched the old text
needs the new one. See [`query`](cli.md#query).

**First-session changes.** None of the changes from here to the end of this section changes a search result, a
stored value or a JSON payload, and none changes an exit code except that spellings refused before (see **Case**
below) now succeed.

**A search that did not use vector similarity now says so.** A hybrid search (`search_hybrid()`, `recall()`, and both
methods of `ReadOnlyEngrava`) raises a `UserWarning`, once per process for each of two notices:

- No embedding provider, a non-blank text query, no `query_vector`, and a vector weight above `0` (the default is
  `0.55`): the vector arm is skipped. The warning names `search.default_vector_weight: 0` (for calls that pass no
  `vector_weight`) and `vector_weight=0` as the two ways to silence it.
- A provider or your own `query_vector` was used, the vector arm found nothing, and the store holds no `embedding`
  row at all. A store that holds any vector never gets this warning, and neither does a degenerate query vector.

**Who is affected.** Anyone who searches with a text query on a store with no provider (a plain install, a `lexical`
profile), and anyone whose provider has not embedded anything yet. A test run with `-W error` fails on the warning;
filter it with `warnings.filterwarnings("ignore", message="Vector search ")`, or set the vector weight to `0`. The
warning points at your own call, not at engrava. A worker process forked after the parent warned warns once itself;
the default warning filter can hide that second warning at a call site the parent already reported.

**`engrava recall` prints a note instead.** After a successful `recall`, one line on stderr per cause (the same two
conditions), after the results. stdout, `--json` and the exit code are unchanged, a failed `recall` prints neither
line, and the other commands never print one. A script that reads stderr of `recall` as empty now sees the line. The
wording is in the [CLI reference](cli.md#notes-on-stderr).

**Help pages.** `engrava <command> --help` for `remember`, `recall`, `link`, `verify`, `query`, `snapshot`, `restore`
and `gc` no longer shows implementation notes, double backticks or `:class:` markup, and says what each command does
in plain words (`remember` reads stdin with `-`; `recall` exits `3` for a missing database; `snapshot` and `restore`
use the default service when `--service` is not given).

**Case.** `remember --type`, `remember --priority` and `link --type` accept any letter case (`supersedes`, `p1`,
`observation`); the stored value is the upper-case one. An unknown edge type is still refused, now quoted as typed. A spelling that was
refused with exit `2` before (`--type observation`, `--priority p1`, `link --type
supersedes`) now succeeds with exit `0`: a script that relied on the refusal sees the
different exit code.
The global `--format` option stays lower-case.

**`verify` on an empty journal.** The text output of a valid chain with no entries adds one sentence: journal
recording is opt-in, and `journal.enabled: true` in `engrava.yaml` turns it on. The JSON output and the exit code do
not change.

### 0.7.2 -> 0.8.0

**Behaviour change: a zero `fts_weight` or `vector_weight` now skips that arm entirely, not just its score
contribution.**

**Who is affected.** Any caller or config that sets `fts_weight=0.0` or `vector_weight=0.0` on a `search_hybrid()`
call, directly, or through `recall()` with a `SearchConfig` whose `default_fts_weight` or
`default_vector_weight` is `0.0`.

**What changed.** The zeroed arm's query used to still run: `search_fts()` or `search_similar()` was still
called, its hits still entered the candidate set (contributing nothing to the score, but ranked on the other
signals and occupying a candidate slot), and the arm still appeared in `backends_used`: only the *score* contribution was redistributed
away. Now the arm is skipped outright: its query is never issued, and it never appears in `backends_used`. With
`vector_weight=0.0` specifically, the query text is also never embedded (no provider call, no query-prefix
check), and an explicit `query_vector` is neither read nor checked: not for a degenerate value, not for a
dimension mismatch.

**What you see.** The skipped arm brings no candidates and is gone from `backends_used`. When the other arm is
unavailable too (no FTS5 or an empty query; or no embedding provider and no explicit vector), the call serves the
query-less window, which does not match the query text. To keep an arm's hits as candidates, give it a small
positive weight instead of `0.0`.

**Behaviour change: the query-less window now weighs recency like the main path.**

**Who is affected.** Any caller reaching the query-less fallback (no FTS5/vector arm active, including through
the change above) with a positive `recency_weight`, a recency reference, and an active priority or graph
weight.

**What changed.** The fallback used to add the *raw* recency decay to a row's score before adding the weighted
priority term, instead of first multiplying the decay by the same redistributed recency weight the main
(FTS/vector-active) path already applies to its own recency signal. The redistributed weight is `1.0` (no
change) only when recency is the only active signal there; with priority or graph also active it is smaller, so
scores change, and with priority active the ranking order can change too.

**Behaviour change: a search or recall given `recency_now` judges expiry at that instant.**

**Who is affected.** Any caller that passes a `recency_now` other than the present moment to `search_hybrid()`
or `recall()` (or to the read-only view's versions of them) and has thoughts with an `expires_at`.

**What changed.** The recency score already used `recency_now`, but each expiry filter of the call still compared
`expires_at` with the host clock. Now every `expires_at` comparison of the call (the FTS arm, the vector arm, the
query-less window and graph expansion) uses `recency_now`, whatever the recency weight: a thought counts as
expired when its `expires_at` is at or before that instant. A call without `recency_now` compares with one
host-clock instant read when the call begins, instead of a separate read in each arm. Edge validity
(`valid_until`) and the direct `search_fts()` and `search_similar()` calls are unchanged.

**What you see.** A search or recall given a `recency_now` in the past can return a thought that has expired
since, and drops a thought that expires before that instant; one given a later `recency_now` drops a thought
that is still live now but expires before it.

**Behaviour change: new journal entries are hashed over every column but the hash, and an unreadable journal row fails verification.**

**Who is affected.** Anyone who recomputes journal hashes with `JournalWriter.compute_hash()` or reads the journal
table directly, and anyone who relies on `verify_journal()` or `engrava verify` over a journal with a damaged row.

**What changed.** Entries written by 0.8.0 use a second hash format: a compact JSON array of a format tag, the version
and every column of the row but the hash itself, so a file edit of `entry_id`, `created_at`, a field boundary or the
stored `delta` text now fails verification. Entries written before it keep their hashes and verify as before; nothing
rewrites them and there is nothing to run. `JournalIntegrityResult` has a new last field, `legacy_entries`, the number
of entries a walk accepted in the older format, and `engrava verify` names it when it is above 0.
`JournalWriter.compute_hash()` is unchanged and computes the older hash; `JournalWriter.compute_entry_hash()` computes
the new one. A journal row that cannot be read (invalid text, a BLOB in a text column, a `delta` that is not JSON, a
`sequence_number` that is not an integer) is now `valid=False` instead of an exception, and `journal.get_entries()`
raises `CorruptRecordError` with `record_kind="journal_entry"` for it. A failed result can carry `entries_checked=0`:
read `valid` first.

**New, additive: a metadata filter on listing, endpoint filters and paging on edges, and three column filters on
search.**

**Who is affected.** Nobody who does not pass a new keyword: every new parameter defaults to `None` / `0`, and
the `None` / default path is byte-identical to today's.

**What is new.** `list_thoughts(filters=...)` and `count_thoughts(filters=...)` take the same typed
`MetadataFilter` `search_hybrid()` already accepts, applied before `LIMIT`/`OFFSET`, so a
filtered count covers the matching rows across every page, under the same filter. `list_edges(endpoint_filters=...)`
keeps an edge only when *both* endpoints' own `metadata` match; `list_edges(offset=...)` skips the first `offset`
matching rows before applying `limit`. `search_hybrid()`
and `recall()` gain `thought_type=`, `lifecycle_status=` and `priority=` (the same exact-equality semantics
`list_thoughts` already has for those three columns), applied pre-ranking at every site `filters` already
reaches. `ReadOnlyEngrava` and the read protocol gain the same parameters.

**New, additive: a valid-time filter on search and listing, and a `visibility`-column filter on search.**

**Who is affected.** Nobody who does not pass a new keyword: every new parameter defaults to `None`, and the
`None` path runs the same SQL and returns the same results as before.

**What is new.** `search_hybrid()`, `recall()`, `list_thoughts()` and `count_thoughts()` take
`valid_time=`, a `ValidTime` built with `ValidTime.at(t)`, `ValidTime.within(start, end)` or
`ValidTime.between(start, end)`, which means what MindQL's `valid_at`, `valid_within` and `valid_between` mean. On
search it is applied before ranking, in every arm, the query-less window, the graph signal and the
`CONSOLIDATED_FROM` expansion, so the top results are filled from the thoughts that pass; on listing it is applied
before `LIMIT` and `OFFSET`. `within` and `between` raise `ValueError` for a reversed window, which MindQL accepts.
`search_hybrid()` and `recall()` also take `thought_visibility=` and `exclude_thought_visibility=`, filters on the
thought's own `visibility` column with the semantics of `list_thoughts(visibility=, exclude_visibility=)`; they are
not the existing `visibility=`, which reads `$.visibility` and `$.owner` from `metadata`. `ValidTime` is exported
from `engrava`, and `ReadOnlyEngrava` and the read protocol gain the same keywords. See
[Scoped retrieval](search.md#scoped-retrieval) and
[the same predicates on search and listing](bitemporal.md#the-same-predicates-on-search-and-listing).

**Behaviour change: `list_thoughts()` and `count_thoughts()` refuse a `visibility` that is not a `ThoughtVisibility`,
and `count_thoughts()` takes `visibility=` and `exclude_visibility=`.**

**Who is affected.** Code that passes `visibility=` or `exclude_visibility=` to `list_thoughts()` with anything but a
`ThoughtVisibility` member or one of the strings `"private"`, `"selective"` and `"public"`: a typo, an empty string, a
different case, bytes or a number. Nobody else: the new `count_thoughts()` keywords default to `None`, and a call
that passes neither keyword is unchanged.

**What changed.** `count_thoughts()` and `ReadOnlyEngrava.count_thoughts()` take `visibility=` and
`exclude_visibility=`, filters on the thought's own `visibility` column with the semantics `list_thoughts()` has, so
`count_thoughts(visibility=v, ...)` counts the rows `list_thoughts(visibility=v, ...)` pages over
(a row the listing cannot decode is counted, and the listing raises on it). Both calls now check the two values first, before any query: a value that is not a `ThoughtVisibility` or one of its three
strings raises `ValueError`, and the message starts with the argument's name. `list_thoughts(visibility="nonsense")`
used to return an empty list, and `exclude_visibility="nonsense"` returned every thought. `search_hybrid()` and
`recall()` already refuse such a value for `thought_visibility=` and `exclude_thought_visibility=`.

**What you see.** A `ValueError` where a call used to return an empty list or the unfiltered rows. A stored
`visibility` outside the three values, which only hand-written SQL or a malformed snapshot can leave in a file, can no
longer be named with `visibility=`, because the value that would name it is refused. `count_thoughts()` still counts
such a row, with or without `exclude_visibility=`, and MindQL reaches it by name: `FIND thoughts WHERE visibility = 'x'` and
`COUNT thoughts WHERE visibility = 'x'`.

**What to do.** Pass a `ThoughtVisibility` member or one of its strings. To reach a stored value outside the enum,
use MindQL.

**Behaviour change: `list_edges`'s tie order is now deterministic.**

**Who is affected.** Any caller reading more than one row of `list_edges()` where two or more rows share the
same `created_cycle`. Their relative order used to be unspecified: in practice it followed whichever `edge_type`
index SQLite's query planner happened to pick.

**What changed.** The order is now `created_cycle DESC, edge_id DESC` (a full, explicit tie-break) instead
of `created_cycle DESC` alone, whose tie order silently followed the query plan (by `to_thought_id` on a
fully-indexed schema, by `from_thought_id` without that index).

**What you see.** Rows that tie on `created_cycle` can come back in a different relative order than before.
Dreaming's LPA clustering builds its adjacency map by walking `list_edges()` in this order, so a dreaming run on
a store whose dream edges tie on `created_cycle` can group nodes into different clusters on the first run after
this upgrade. The order is now fixed for fixed edge ids, where it followed the query plan; clustering is still not
reproducible across runs, because the edges a run creates get random ids. If your own code paginates
`list_edges()` and depends on tied rows keeping their previous relative order, re-check it against the new,
explicit order.

**New, additive: `list_thoughts(order_by=...)`, and `updated_at` and `created_at` in MindQL.**

**Who is affected.** Nobody who does not pass the new keyword: `order_by` defaults to `'updated_cycle'`, the
order `list_thoughts` always had.

**What is new.** `list_thoughts(order_by=...)` takes `'updated_cycle'` (the default), `'updated_at'` or
`'created_at'` and lists newest first by that key, so a caller whose rows all carry cycle `0` can list "most
recent first" by wall time. Any other value raises `ValueError`. `ReadOnlyEngrava` and the read protocol gain the
same keyword. MindQL's `thought` table gains `updated_at` and `created_at`, which `FIND` can sort on and
compare as text (values in the canonical UTC form sort as text in time order). See
[Order and paging](api-reference.md#order-and-paging) and [MindQL](mindql.md#order-by).

**Behaviour change: rows that tie on a listing's order now come back in a fixed order (given non-`NULL` ids).**

**Who is affected.** Any caller that reads more than one row of `list_thoughts()`, of `get_edges(..., limit=n)`
or of a MindQL `FIND`, where two or more rows share the order key (the same `updated_cycle` for
`list_thoughts`, the same `weight` for `get_edges`, the same sort keys or no `ORDER BY` for `FIND`). Their
relative order used to be unspecified: it followed whichever index or scan SQLite's query planner picked.

**What changed.** `list_thoughts` now ends every order with `thought_id` descending, `get_edges` with a limit
orders by `weight DESC, edge_id DESC`, and every `FIND` ends its order with the table's id column, descending
(unless your `ORDER BY` already names it, in which case your direction stands; and on `thought`, after a last sort
key `updated_cycle`, the id takes that key's direction, so `ORDER BY updated_cycle ASC` ends with `thought_id ASC`).
Rows that do not tie keep their order.

**What you see.** Tied rows can come back in a different relative order than before, and, given non-`NULL` ids,
`limit`/`offset` pages now partition the selected rows while those rows and their order do not change between calls. A `FIND` with no `ORDER BY` returns its
first rows by id descending. The bounded candidate reads of dreaming (`candidates_limit`) take the highest
ids among rows that tie on `updated_cycle`, so on a store with more eligible candidates than the bound, the
first run after this upgrade can promote different thoughts and form different clusters (and so store
different reflections) than the last run before it. The same holds when the whole pool fits the bound but
the promotion caps leave fewer slots than there are tied candidates: the highest ids among the tied ones are
promoted, highest id first, where before the choice followed the unspecified order. `get_edges(limit=n)` keeps the highest ids among
edges of equal weight when the bound cuts a tied run.

**Behaviour change: a lifecycle or action status given as a string is now checked like the enum.**

**Who is affected.** Direct Python callers of `evolve()` on a `ThoughtRecord` or `ActionRecord`, or of
`update_thought()` or `update_action()`, that pass a status as a `str` or `bytes` instead of a `LifecycleStatus`
or `ActionStatus` member. The MCP tools already declared the enum and enforced the check, so they are unchanged.

**What changed.** The state-machine check used to run only when the target was an enum member, so a status
given by name skipped it: a `DONE` thought took `lifecycle_status="ACTIVE"`, a `PLANNED` action took
`status="CONFIRMED"`. Now the name is read as the member the field would store, and the change goes through the
same check. An illegal change raises `InvalidTransitionError` where it used to be stored, and a rejected call
writes nothing. Restating the current status as a string raises too, on both models' `evolve()` and through
`update_thought()`, as it already did for the enum; `update_action()` keeps ignoring a status that equals the
stored one. A value the field rejects (for example `"done"`) still raises a `ValidationError` on the status field.

**What you see.** A call that used to store an illegal status now raises. Pass a legal next status, and leave
the status out of a change that does not move it.

**Behaviour change: `update_thought()` and `update_edge()` refuse the engine-owned fields, and `confirm_thought()`
records a confirmation.**

**Who is affected.** Any caller that passes `confirmation_count`, `access_count`, `last_accessed_at` or
`action_outcome_score` to `update_thought()` or `update_edge()`. The usual case is
`update_thought(id, confirmation_count=n + 1)`, the "your own logic" path the guides used to mention.

**What changed.** The engine owns those four fields: confirmations are recorded by deduplication hits and by
`confirm_thought()`, accesses by `record_access()` and retrieval, and `action_outcome_score` is derived from the
thought's actions. A call that names any of them now raises `EngineOwnedFieldError` before anything is read or
written, whatever the value (even one equal to the stored value), so a refused call changes and journals nothing.
`update_thought()` used to store such a value and bump the revision; `update_edge()` used to accept it and drop it
silently, because an edge has none of these fields. `updated_at` stays caller-settable, and creating a record
with these fields set is unchanged. `ReadOnlyEngrava` blocks the new `confirm_thought()` like every other write,
and `EngravaCoreProtocol` declares it, so a custom store written against that protocol needs the method to keep
passing `isinstance(store, EngravaCoreProtocol)`.

**What to do.** Replace `update_thought(id, confirmation_count=n + 1)` with `confirm_thought(id)`, which records
one confirmation against the stored count and returns the stored record. There is no caller replacement for the access
fields (they are engine telemetry) or for `action_outcome_score` (it is derived): drop them from the call.

**Behaviour change: `update_thought()` and `update_edge()` refuse a field name the record does not have.**

**Who is affected.** Any caller that passes `update_thought()` or `update_edge()` a name that is not a field of the
record, usually a typo such as `update_thought(id, prioritty="P1")`. A store subclass whose records declare an input
alias for a field, when the caller passes the alias instead of the field name, is affected too.

**What changed.** A typo used to succeed: `update_thought()` moved `updated_at` and the revision without writing
anything you asked for, and `update_edge()` dropped the name silently. An input alias could apply the change. Either
call now raises `ValueError`, naming the record type
and every unknown name, sorted, never a value, and writes and journals nothing. The accepted names are the fields of
the record the store read, so a store subclass whose `_row_to_thought` returns a record subclass keeps that subclass's
extra fields. An input alias is not a field name. The call still reports an engine-owned field, a malformed token, an
absent record, a stale token and a damaged record it does not repair first; the unknown name is reported next, ahead of
the `created_at` guard, the lifecycle transition and the field checks.

**What to do.** Correct the name. A subclass whose records declare an input alias overrides `update_thought()` (see
[Subclassing SqliteEngravaCore](extensions.md#subclassing-sqliteengravacore)).
`ThoughtRecord.evolve()` still returns a copy, and now refuses a name it does not know in the same way, with
`ValueError`.

**Behaviour change: deduplication hits and `confirm_thought()` no longer refresh `updated_at`.**

**Who is affected.** Any caller that reads `updated_at` as "the last time this thought was seen", and any store that
deduplicates and uses transaction-time recency or the hygiene minimum-inactivity gate.

**What changed.** A confirmation used to overwrite `updated_at` without bumping `revision`, which could replace a
value the caller had set. It now writes `confirmation_count` only. Two effects follow:

- Opt-in transaction-time recency (`search_hybrid(..., recency_now=...)`, and the query-less window that orders by
  `COALESCE(updated_at, created_at)`): a thought that is seen again no longer ranks fresher.
- The hygiene minimum-inactivity gate (measured from `last_accessed_at`, then `updated_at`, then `created_at`): a
  never-read thought that keeps being confirmed is no longer protected by those confirmations.

Cycle-based recency, the default, is unaffected, because confirmations never wrote `updated_cycle`. Hygiene's
keep-score still counts confirmations through its default `confirmation` signal.

**What to do.** Nothing, unless you relied on one of those two effects. An edit with `update_thought()` refreshes a
thought for transaction-time recency, which reads `updated_at`. Recording an access with `record_access()` protects
the thought from hygiene archival while that contact is recent, because the inactivity gate reads `last_accessed_at`
first; an edit protects it only for a thought that has never been read, because `updated_at` is consulted only while
`last_accessed_at` is empty. An access alone does not refresh transaction-time recency.

**Fix: a new thought under the id of a deleted one no longer inherits that thought's vector.** If a delete left the
old `embedding` row behind (an older build on a schema without the cascade, a delete with foreign keys off, or a
database whose schema stamp claims more than its tables have), inserting a thought with that id now removes the row
in the same write, and its `embedding_vec` vector too when the store's active vector backend is sqlite-vec; an id that
never had a vector is unaffected. See
[known limitations](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated).

**Behaviour change: a snapshot records a restore epoch, and a restore can store a higher revision than the
snapshot holds.**

**Who is affected.** Anyone who runs `engrava snapshot` and `engrava restore`, reads a snapshot's header, or
compares a restored row's `revision` with the value in the snapshot file.

**What changed.** A snapshot's metadata header gains a `restore_epoch` field: a counter kept in the database's
`_metadata` table, `0` until a restore has written into the database. Every `engrava restore` that commits raises the
target's epoch to one above both its own value and the snapshot's. A 0.7.x restore ignores the new field, and a 0.7.x
snapshot, which lacks it, restores as before and advances the epoch like any other. The schema version does not
change. A restore also writes revisions above the target's, while those stay below `2^63 - 1`: an incoming thought,
edge or action whose id the target held when the restore began, and a repeated copy of an id within one
snapshot, come back above the earlier revision. Every restored thought, edge or action comes back at or
above the snapshot's revision, and one written at or below the target's revision floor (the
highest revision recorded when a `DELETE` removed a row, including the deletes made by `--clear`)
starts above the floor when its id is not `NULL`, for revisions up to the signed 64-bit maximum.

**What you see.** A restored row's `revision` can be higher than the one in the snapshot file. Nothing else in a
restore's output changes. A restore takes longer, because keeping revisions moving forward costs two extra
statements for every thought, edge and action record. In one measurement, 20,000 thoughts took about 70% longer to
restore into an empty database, and about a third longer onto rows the database already held.

**Behaviour change: `ReadOnlyEngrava` rejects every store write with `ReadOnlyViolationError`, and forwards
`execute_mindql` without extensions.**

**Who is affected.** Code that calls `invalidate_thought()`, `invalidate_edge()`, `run_hygiene()`, `consolidate()`,
`retire_orphan_reflections()` or `flush_access_buffer()` on a `ReadOnlyEngrava`, or `execute_mindql()` on one.

**What changed.** Those six calls used to raise `AttributeError`, because the view only blocked the writes that
`EngravaCoreProtocol` declares. They now raise `ReadOnlyViolationError` naming the method, take the same arguments
as on the store, and never reach the wrapped store. `execute_mindql()` used to raise `AttributeError` too. It now
runs a read command on the wrapped store with access tracking suppressed, as long as `extensions` is omitted, `None`
or empty. A mutation plan, and a non-empty `extensions` map, raise `ReadOnlyViolationError` before anything runs.

**What to do.** Nothing, unless you caught `AttributeError` from one of those calls: catch
`ReadOnlyViolationError` instead.

**New: a caller-held token guards a thought write against a change made since the read.**

**Who is affected.** Nobody has to change anything: the token is opt-in, and a call without it behaves exactly as
before. It is for code that reads a thought, works for a while, and writes back later.

**What changed.** `get_thought_versioned(thought_id)` returns the thought with a `RevisionToken` in a
`Versioned(record, token)` envelope, and `update_thought()`, `restore_thought()`, `invalidate_thought()` and
`upsert_by_hash()` take a keyword-only `expected_revision`. With a token, the write raises `StaleDataError` if the
thought's `revision` moved since the read, or if an `engrava restore` into the database completed since then. A token that is
malformed, or was issued for another thought, raises the new `InvalidRevisionTokenError`. Omit the keyword, or pass
`None`, and nothing changes. With a token, `upsert_by_hash()` runs only its first probe and never inserts: a miss
raises `StaleDataError`. `Versioned`, `RevisionToken` and `InvalidRevisionTokenError` are exported from `engrava`.

**What to do.** To use it: read with `get_thought_versioned()`, write with `expected_revision=versioned.token`, and
on `StaleDataError` read again (see [the caller-held token](concurrency.md#the-caller-held-token)). Treat the token as
opaque. Code that implements the protocols itself has two things to add: `EngravaReadProtocol` declares
`get_thought_versioned()`, so a custom read store needs it to keep passing `isinstance(store, EngravaReadProtocol)`,
and `EngravaCoreProtocol` declares the keyword on `update_thought()`, `restore_thought()` and `upsert_by_hash()`. A
subclass that overrides `update_thought()` should accept `expected_revision` and pass it on.

**New: the same token guards edge and action writes.** `get_edge_versioned(edge_id)` and
`get_action_versioned(action_id)` return the edge or action with a `RevisionToken`, and `update_edge()`,
`invalidate_edge()` and `update_action()` take a keyword-only `expected_revision`. With a token, `StaleDataError` is
raised if the edge's or action's `revision` moved since the read, or if an `engrava restore` into the database
completed since then. A call
that changes nothing is checked first: under a stale token `update_edge()` and `update_action()` raise instead of
returning, and under a current token they behave as before; an `invalidate_edge()` that repeats the stored
`valid_until` leaves a held token valid. Omit the keyword, or pass `None`, and nothing changes. `update_edge()`
used to accept an `expected_revision=` argument and ignore it; it now reads it as a token, so a value that is not a
token raises `InvalidRevisionTokenError`. Code that implements the protocols itself has two more things to add:
`EngravaReadProtocol` declares `get_edge_versioned()` and `get_action_versioned()`, and `EngravaCoreProtocol`
declares the keyword on `update_edge()` and `update_action()`. A subclass that overrides `update_edge()` or
`update_action()` should accept `expected_revision` and pass it on. See
[the caller-held token](concurrency.md#the-caller-held-token).

**New: `get_thoughts()` reads many thoughts by id in one call.**

**Who is affected.** Existing callers need no change. Code that implements `EngravaReadProtocol` itself must add
`get_thoughts` to keep satisfying the protocol, and a subclass of the store that overrides `get_thought()` has one thing
to check.

**What changed.** `get_thoughts(thought_ids)` on `SqliteEngravaCore` and `ReadOnlyEngrava` returns one entry per input
id, in input order, with `None` where a thought is not found. It reads every chunk of ids first, then maps the rows,
then stages the accesses once, then runs the `on_retrieve` hooks, so it differs from a loop of `get_thought()` calls in
the ways [Reading many thoughts by id](api-reference.md#reading-many-thoughts-by-id) lists. A single `str` or `bytes`
instead of a sequence, or an element that is not a `str`, raises `TypeError`. The README example and the API reference use it; the other examples still loop
`get_thought()`, which stays correct.

**What to do.** To use it: replace a loop that fetches the ids a search returned with one call, and pair the result
with the hits by position. `EngravaReadProtocol` now declares `get_thoughts()`, so a custom read store needs it to keep
passing `isinstance(store, EngravaReadProtocol)`. A subclass that overrides `get_thought()` (an access check, an audit
line) is not consulted by `get_thoughts()`, as with `get_thought_versioned()`: override `get_thoughts()` too.

**New: a delete can be made conditional on the caller's token.** `delete_thought()` and `delete_edge()` take the same
keyword-only `expected_revision`, with a token from `get_thought_versioned()` or `get_edge_versioned()`. The delete
raises `StaleDataError` if the row is gone or its `revision` moved since the read, or if an `engrava restore`
into the database completed since then (an absent row is stale there, not `False`). A trigger that vetoes the delete returns `False` as
before, but only while the row is still at the token's revision and the restore epoch is unchanged. Without the keyword
nothing changes, including the delete of an absent id and the TTL and hygiene deletes, bar one fix: an unconditional
`delete_edge()` whose trigger vetoes the delete now undoes the trigger's writes (see the fix near the end of these
notes). `EngravaCoreProtocol` declares the keyword on both methods, so
a subclass that overrides either delete should accept `expected_revision` and pass it on. See
[the caller-held token](concurrency.md#the-caller-held-token).

**Behaviour change: negative limits, offsets and `top_k`, negative signal weights, and names with a trailing newline
are refused.**

**Who is affected.** Code that passes a negative `limit`, `offset` or `top_k`, or a `bool` or a non-integer where one
of them is expected; a negative weight in `dreaming.signals` or `hygiene_policy.signal_weights`; a service name or a
manifest path that ends in a newline; or `--top-k` below 1 to the two benchmark commands.

**What changed.** SQLite reads a negative `LIMIT` as no limit, so `list_thoughts(limit=-1)`, `list_edges(limit=-1)`
and `search_fts(top_k=-1)` used to return every row, and the other searches sliced their candidate lists with a
negative bound and dropped the last items. A `bool` was read as `0` or `1`, and a float ended in a raw `sqlite3`
error. Now `list_thoughts`, `list_edges`, `get_edges`, `recall`, `search_similar`, `search_fts`, `search_hybrid`,
`search_reflections_only` and `JournalWriter.get_entries` raise `ValueError` for a negative `limit`, `offset` or
`top_k`, or one above `9223372036854775807` (SQLite's largest integer, which used to fail inside the driver), and
`TypeError` for a `bool` or a non-integer, before any query runs. `search_hybrid()` applies the same check to
`fts_top_k` and `vector_top_k`. `limit=0` and `top_k=0` still return an empty result, `offset=0` is the first page,
and `get_edges(limit=None)` still returns every edge.
`get_edges(limit=True)` used to raise `ValueError`; it now raises `TypeError`. A negative signal weight now raises
`ConfigError` naming the signal and the value; the scorers divide each active weight by the sum of the active
weights, which is only a set of shares for non-negative weights, and `0` stays valid. A service name or a manifest
path with a trailing newline used to pass its pattern and is now refused. The benchmark commands reject `--top-k 0`
and negative values as a usage error.

**What you see.** An exception where a call used to return too many or too few rows.

**New: open a store from a path in one `async with`, read-write or read-only.**

**Who is affected.** Nobody who does not call the new functions: the manual constructor and
`SqliteEngravaCore.from_config()` are unchanged.

**What is new.** `engrava.open_store(database)` opens a read-write store on a database path, with no configuration
file and no hand-opened connection: `async with open_store("memory.db") as store:`. It applies the same pragmas and the
same migration as `from_config()`, and it takes `config=`, `embedding_provider=` and the other store keywords.
`engrava.open_read_only(database)` opens an existing database through a SQLite `mode=ro` connection and yields a
`ReadOnlyEngrava`. It never switches the journal mode, migrates, creates the database file or writes database content:
a database whose schema is behind this build raises `SchemaVersionError` with the new reason `"behind_head_read_only"`
(open it once read-write first), a missing file raises the new `ReadOnlyOpenError`, and so does a WAL database in a
directory the process cannot write while no writer holds it open. A read-only open uses the NumPy vector backend, or
the sqlite-vec index when `vector_backend` is `sqlite-vec` and the index can be told current (see the sqlite-vec index
note below). Both are async context managers only; there is no awaited form. A configuration passed to either opener,
or to `EngravaManager`, needs no `database_path`: the field is optional and `None` by default (a configuration loaded
from YAML still carries one), so a strictly typed caller that reads `config.database_path` must handle `None`. See
[Open a store from a path](api-reference.md#open-a-store-from-a-path) and
[Serving a database read-only](deployment.md#serving-a-database-read-only).

**New: the read-only view forwards the reads a read-only consumer needs, with the store's full keywords.**
`ReadOnlyEngrava` gains `count_thoughts()`, `search_reflections_only()`, `consolidated_member_ids()`,
`consolidated_source_statuses()`, `reflections_consolidated_from()`, `thought_exists_by_source()` and the read-only
properties `fts_match_failure_count` and `vector_arm_degradation_count`. Its `search_hybrid()` now accepts
`include_reflections`, `priority_weight`, `graph_weight`, `graph_edge_decay` and `reflection_boost`, and its
`get_edges()` accepts `limit`, as the store's methods do. `SchemaVersionError` is now picklable.

**Behaviour change: a positive reflection cap keeps one reflection slot.** For a small `top_k`, `top_k * cap` rounds
down to zero slots (it does for a `top_k` of 3 or less under the shipped cap), so the best-matching reflection was always
evicted. A cap above zero now allows `max(1, int(top_k * cap))` slots; a cap of exactly zero still allows none. Only a
search whose cap rounds down to zero slots changes, and only when a reflection ranks inside the window. See
[Querying reflections](search.md#querying-reflections).

**Behaviour change: the vector threshold is strict.** A vector candidate is kept only when its similarity is strictly
greater than `threshold`, in both the numpy arm and the sqlite-vec arm. At the default `0.0` a stored vector orthogonal
to the query (cosine exactly `0`), or pointing away from it, is no longer returned, so it no longer pads the result of a
small store; `search_hybrid()` and `recall()` lose those rows from their vector arm too, and a ranked list can come back
shorter. For any other threshold, only a candidate scoring exactly the threshold is dropped. Dreaming's edge creation
passes `edges.min_similarity` as the threshold, so a neighbour scoring exactly that value no longer gets an edge. To keep
zero-cosine rows from `search_similar()`, pass a negative `threshold`.

**Behaviour change: a self-edge is refused, and self-edges and invalidated edges give no graph boost.**
`create_edge()` with the same thought as both endpoints, and `update_edge()` moving an endpoint so that both are the
same thought, now raise `ValueError` (naming `from_thought_id` and `to_thought_id`) and write nothing; `engrava link`
with the same id for `FROM` and `TO` exits `2` with the error kind `invalid_endpoints`, before the database is opened. A self-edge already stored stays readable and still takes
`update_edge()` and `invalidate_edge()`, but it no longer contributes to the graph boost (it used to count twice, once
per direction). An edge whose `valid_until` is at or before now no longer contributes either; an edge valid until a
future instant, or with no end, boosts as before. Both are left out before the `max_neighbors_per_candidate` cap, so they
no longer take a neighbour slot from a valid edge. Rankings with `graph_weight` above `0.0` can change where such edges
exist.

**Behaviour change: the reflection-source expansion no longer follows or counts an ended lineage edge.** A
`CONSOLIDATED_FROM` edge whose `valid_until` is at or before the time of the search no longer pulls its source into the
result and no longer counts toward `graph_expansion_reflection_source_ceiling`, so a reflection that only the ended edge
pushed over the ceiling is now expanded. A search over a store with no ended lineage edge returns what it did before.

**Behaviour change: `expires_after_seconds` is validated.** `create_thought()`, `get_or_create()` and `upsert_by_hash()`
raise `ValueError` naming the argument, before anything is looked up or written, unless it is a positive `int` (not a
`bool`) whose expiry fits a `datetime`. `0` and negative values used to store an already-expired thought, `True` was
read as one second, and a value such as `10**12` surfaced as a bare `OverflowError`. A float such as `60.0`, which was
accepted before, now raises `ValueError` too: pass `60`. The check also runs on a
content-hash hit, which used to ignore the argument; the hit itself is unchanged and returns the existing row with its
own `expires_at` (the TTL applies only to a row the call inserts). Code that relied on a negative TTL to create an
expired thought can pass a past `expires_at` on the record instead.

**New: `EdgeNotFoundError`.** `update_edge()` and `invalidate_edge()` raise `EdgeNotFoundError` for an id that names no
edge, where they used to raise a bare `ValueError("Edge not found: ...")`. It is both an `EngravaError` and a
`ValueError`, so an existing `except ValueError` keeps working and the message is unchanged; a handler that catches
`EngravaError` now also catches it. A malformed `valid_until` still raises a plain `ValueError`, and `delete_edge()` is
unchanged (`False` for an absent id, `StaleDataError` with a token).

**Behaviour change: a real `run_hygiene()` sees recent reads.** The call now flushes the access buffer before it reads
its candidates, so a thought read a moment ago counts as accessed instead of looking inactive. A dry run writes nothing
and leaves the buffer as it was, and scores the stored rows with the buffered reads laid over them, so its
`would_evict` matches what an identical real run archives. A store with access tracking off is unaffected. See
[Memory Hygiene](memory-hygiene.md).

**Behaviour change: `remember()` stores an `OBSERVATION` at `P2` from source `"agent"`, and takes those fields as
keywords.**

**Who is affected.** Anyone who stores thoughts with `remember()` or `engrava remember` and then reads their
type, priority or source, lists or filters by them, runs dreaming, or ranks with the priority signal.

**What changed.** `remember()` used to store every thought as a `NOTE` at `P3` with source `"remember"`, and took
only `text`, `metadata` and `deduplicate`. It now also takes `thought_type`, `priority`, `lifecycle_status` and
`source`, keyword-only, and the defaults are `OBSERVATION`, `P2`, `ACTIVE` and `"agent"`. A value the record
refuses (an unknown type or priority name, an empty `source`) raises `ValidationError` before anything is written.
`EngravaCoreProtocol` and `ReadOnlyEngrava` declare the same parameters. A deduplication hit still returns the
stored row with a confirmation recorded; the keywords of the repeated call do not change it. The
`engrava remember` command changes the same way: `--type` now defaults to `OBSERVATION` (was `NOTE`) and
`--priority` to `P2` (was `P3`); its source label stays `engrava-cli-remember`.

**What you see.** Rows stored from 0.8.0 on are `OBSERVATION` thoughts at `P2`. Default dreaming promotes only
`OBSERVATION` thoughts and seeds its clusters from them, so these rows are now promotion candidates and seed
clusters, which a `NOTE` never did. The priority signal scores a `P2` thought 0.6 and a `P3` thought 0.3, so a
new row ranks higher than the same row stored before. Rows already in a database keep their values. Code that
lists every `OBSERVATION` to find what an extractor or dreaming derived will now find the stored sources too.

**What to do.** Nothing, if the new defaults suit you. To keep the old values, pass
`thought_type=ThoughtType.NOTE, priority=Priority.P3, source="remember"` to `remember()`, and
`--type NOTE --priority P3` to `engrava remember`.

**Behaviour change: a vector of the wrong width is refused, and a mismatched `sqlite-vec` configuration fails at
open.**

**Who is affected.** Code that writes a vector whose length is not the store's declared embedding dimension, in
practice through an embedding provider whose output width differs from its `dimension`; and configurations that pair
the `sqlite-vec` backend with a provider declaring another dimension (`extensions.vector.dimension` defaults to 384).

**What changed.** `store_embedding()` now compares `len(vector)` with the declared dimension (the vector backend's,
otherwise the provider's `dimension`) before any write and raises `VectorDimensionMismatchError`, for every
`model_name`, dreaming's centroids included. On the NumPy backend such a vector used to be stored and then skipped or
rejected by searches; on `sqlite-vec` the write failed with a raw `sqlite3.OperationalError`. Auto-embed (in
`create_thought()`, `update_thought()` and `bulk_store()`) reports the refusal like a provider failure: a `WARNING`
naming the thought, then the error, or `EmbeddingGenerationError` under `require_embedding`; a `bulk_store()` batch
that owns its transaction persists nothing. A store with no vector backend and no provider, or whose provider
exposes no public `dimension`, declares no dimension and behaves as before, except for a dreaming centroid (see the
item on centroid widths below). Opening a store whose
backend is `sqlite-vec` with a provider that declares a different `dimension` (`from_config()`, `open_store()` or
`EngravaManager`) now raises `ConfigError` naming both values, before the file is written; the NumPy backend ignores
the configured dimension and is not checked, and neither is a provider that does not know its dimension yet (the
built-in Ollama, OpenAI-compatible and Hugging Face providers built without a `dimension` raise the new
`EmbeddingDimensionUnknownError`, a `RuntimeError`, from `dimension` until their first embedding; a custom provider
whose `dimension` is not known before its first embedding should raise it): its first write is checked instead. A
provider whose batch call returns a different number of vectors than texts now makes `bulk_store()` raise
`EmbeddingProviderContractError` (it used to raise a bare `ValueError` from `zip()`). `VectorDimensionMismatchError`
gains `thought_id`, and `EmbeddingProviderContractError` gains `expected_count` and `returned_count`.

**What you see.** An exception where a mis-sized vector used to be stored or fail inside SQLite, and an open that
fails on a mismatched `sqlite-vec` configuration instead of the first write. Vectors of the wrong width that an older
build already stored stay where they are.

**New, additive: embedding coverage in `metrics()` and `engrava info`. `EngravaMetrics.schema_version` moves
`2 -> 3`.**

**Who is affected.** Code that compares `EngravaMetrics.schema_version` or the CLI's `metrics_schema_version` with
`2`, a type checker that reads the field as `Literal[2]`, and anything that persists or parses a serialized
snapshot or the JSON of `engrava info`.

**What is new.** `EngravaMetrics` has a new last field, `embeddings`: an `EmbeddingCoverage` with `eligible`,
`embedded` and `missing` counts and the `model_name` and `dimension` the store recorded for its vectors, or `None`
when the store has no embedding provider and holds no embedding row (an unmeasured snapshot carries `None` too, and
runs no SQL). A thought is eligible unless it is a REFLECTION whose `source_type` is `DREAMING` or that has an outgoing
`CONSOLIDATED_FROM` edge; it is embedded when it owns at
least one vector of its own. `engrava info` prints an `Embeddings:` line when the section exists, and its JSON gains
an `embeddings` key (`null` when there is none). The field is appended after `measured`, so a positional
`EngravaMetrics(...)` call keeps its meaning. The shape version moves `2 -> 3` because a field was added; see
[Observability](observability.md) and [Embeddings](guides/embeddings.md#finding-and-closing-the-gap).

**What to do.** Update a literal `2` to `3`, or better, stop pinning it; a consumer that reads known keys only needs
no change.

**New, additive: `backfill_embeddings()`.**

**Who is affected.** Nobody who does not call it. It is a new method on the store; the read-only view refuses it
with `ReadOnlyViolationError`, and it is not on `EngravaCoreProtocol`.

**What is new.** `await store.backfill_embeddings(batch_size=64, limit=None)` embeds the eligible thoughts that own no
vector, oldest first, and returns an `EmbeddingBackfillResult` with the IDs `embedded`, the IDs that `failed` with
their error type, and the count `remaining`. It closes the gap a failed auto-embed can leave: an eligible thought
without a vector, which semantic search misses. A second run does not repeat what the first embedded. See [Embeddings](guides/embeddings.md#finding-and-closing-the-gap)
and [Embedding Operations](api-reference.md#embedding-operations).

**Behaviour change: `OpenAICompatibleProvider.embed_batch` splits a batch that exceeds the API's request limits.**

**Who is affected.** Callers that embed more than 2,048 texts, or more than 300,000 tokens' worth of text, in one
batch with `OpenAICompatibleProvider`, directly or through `bulk_store()`; and anything that counts the requests
the provider sends.

**What changed.** The provider sent the whole batch in one request, so a batch over the API's limits failed with a
`400` and a `bulk_store()` of long texts rolled back. It now cuts the batch into consecutive requests of at most
`max_inputs_per_request` texts (default `2048`) and `max_tokens_per_request` tokens (default `300000`), and returns
the vectors in input order. A text counts as its UTF-8 byte length, which is never below its token count for a
byte-level tokenizer, so a request cannot go over the limit but is cut about four times as often as a token count
would need for English text. A single text over the limit goes in a request of its own, and the API's error surfaces.
An empty batch now sends no request (it used to send one with no input).

**What you see.** A batch that used to fail with a `400` now succeeds; a batch within the limits is cut where it
used not to be, so the same call can send more requests. `ConfigError` names a limit given as anything but an
integer of at least `1`.

**Behaviour change: dreaming scores every candidate, whatever the promotion cap.**

**Who is affected.** Anyone who reads `ConsolidationResult.scores` or `skipped_gate_count`, or the per-candidate scores
a consolidation run logs, on a pool where more candidates qualify than `max_promoted_per_run` allows.

**What changed.** The promotion loop used to stop at the first qualifying candidate beyond the cap, so the rest of the
window was never scored while `candidates_evaluated` still counted it. It now keeps scoring and only stops promoting.
Which thoughts are promoted does not change: nothing after the cap was promoted before either.

**What you see.** `len(result.scores) == result.candidates_evaluated`, and `skipped_gate_count` now covers the whole
window.

**Behaviour change: dreaming no longer consolidates the members of an active reflection again, unless that would
leave a new member out.**

**Who is affected.** Anyone running dreaming on a store that keeps growing, and anything that counts or reads the
`REFLECTION` thoughts it creates.

**What changed.** A thought with an inbound `CONSOLIDATED_FROM` edge from an `ACTIVE` `REFLECTION` of its own scope (the
reflection's `metadata.scope` equals the thought's; a missing key matches a missing key) is left out of later
clusters before the size check and the idempotence hash, but only when the members that remain still number at least
`min_cluster_size`. If the exclusion would leave at least one but fewer than `min_cluster_size`, the excluded members
are kept and the whole cluster consolidates as before, so a lone new neighbour of an already-reflected group still gets
a reflection (one that overlaps the earlier one). If it would leave none, the cluster is skipped. The exact-hash check
is unchanged, so a retired reflection still deduplicates an unchanged member set. Reflections that dreaming creates
carry no `scope` key, so they count for members that have none. See
[Dreaming](dreaming.md#members-of-an-active-reflection).

**What you see.** Fewer overlapping reflections on a growing store: where several new neighbours used to mint a second
reflection over largely the same members, the next pass makes one over the new members only. A single new neighbour of
a group that already has a reflection still gets one, over the whole cluster. The run reads one more edge list per
eligible cluster member. Reflections already stored are not touched.

**Behaviour change: the cohesion gate refuses clusters it cannot measure, and scores extreme magnitudes correctly.**

**Who is affected.** Anyone whose embeddings can carry a `nan` or `inf`, a zero vector, vectors of two widths, or
components near `1e200` or `1e-200`; and anyone calling `cluster_cohesion_score()` or `is_low_cohesion()` directly.

**What changed.** The cosine now divides each vector by its largest absolute component first, so finite input of any
magnitude gives its true cosine. A pair whose squares overflowed used to score `nan`, which compared as not low and
admitted the cluster; a tight cluster of tiny vectors used to score `0.0` and was refused. Before any cosine is
computed, every embedding is checked, a lone one included: a non-finite component, a zero vector, or a second width
makes the cluster unmeasurable. `cluster_cohesion_score()` returns `nan` for it and logs the reason at `DEBUG`;
`is_low_cohesion()` reports `is_loose=True` whatever the threshold, and dreaming counts it with the cohesion
rejections and logs the reason instead of a score. With `cluster_quality_gating_enabled=False` the same check still
runs before the centroid is built, so such a cluster is skipped (reason at `DEBUG`) instead of raising `IndexError` or
getting a truncated centroid. A zero vector no longer scores `0.0` against a valid one.

**What you see.** Clusters holding such embeddings are no longer admitted (non-finite, mixed width) or scored by
accident (zero vector, tiny or huge magnitudes). A `cluster_quality_cohesion_threshold` tuned on ordinary embeddings
is unaffected.

**Behaviour change: a reflection whose centroid could not be written is rolled back.**

**Who is affected.** Anyone whose centroid write can fail during dreaming, for instance on a store that refuses a vector
of the wrong width.

**What changed.** A failed centroid write used to be logged at `DEBUG` and ignored: the reflection stayed without its
centroid, got its lineage edges, was counted, and its source hash made every later pass skip the cluster. It is now
undone as a failed `create_thought` is: the reflection thought is deleted (the enclosing transaction is not rolled
back, so earlier clusters and the caller's own writes stay), no edge is written, the cluster is not counted in
`reflections_created`, and the next pass tries it again. A delete that itself fails logs a `WARNING`. A
`CorruptRecordError` propagates instead of being undone.

**Behaviour change: a backfill recognises a derived child stored without its provenance edge by its id.**

**Who is affected.** Producers that return `DerivedRecord(attach_provenance_edge=False)` (or
`StructuralSplitProducer(attach_edges=False)`) and a caller that runs `derive_existing()` over the whole store.

**What changed.** `derive_existing()` recognised a derived child by its outgoing `DERIVED_FROM` edge only, so a child
stored without one was treated as a source and the producer ran over it on every backfill. It now also skips a thought
whose id is the content address of its own content, which is how the seam names a child.

**What you see.** Such a child counts as a clean skip (all-zero `DeriveResult`) and its producer is not called, so a
backfill's `created`, `reused` and `skipped` totals fall by what it used to derive from those children. After a
child's content is edited its id no longer matches and a backfill treats it as a source again. A thought you gave its
content address on purpose is skipped by a backfill the same way; the automatic on-store trigger is unchanged. See
[Backfilling an existing store](extension-hooks.md#1a6-backfilling-an-existing-store-derive_existing).

**Behaviour change: a dreaming centroid of the wrong width is refused on a store with no declared dimension.**

**Who is affected.** Stores with no vector backend and no provider that declares its `dimension` (a store that only
ever received raw vectors) that run dreaming or call `store_embedding()` with the dreaming centroid model name.

**What changed.** The centroid tag skips the embedding identity lock, and with no declared dimension nothing else held
its width, so a width-4 centroid could be stored beside width-3 embeddings (a corpus `engrava restore` then refuses).
`store_embedding()` now compares such a centroid with the width the store holds: the `embedding_dimension` lock, else
one stored embedding row of any kind, and raises `VectorDimensionMismatchError` when it differs, before anything is
written. A store with neither takes any width, as before. An ordinary embedding is unchanged. This completes the
wrong-width refusal above for stores that declare a dimension.

**What you see.** In dreaming, the refused centroid takes the rollback described above: the reflection is deleted and
the cluster is retried on the next pass.

**Requirement: click 8.2.0 or later.** engrava now requires click 8.2.0 or later. It declared 8.1.0 before, a version
no test ran against. Every runtime dependency floor is now tested in CI. If you pin click below 8.2, raise the pin
before you upgrade.

**New, additive: `supersede_thought()` replaces a fact in one call, with a new `SUPERSEDES` edge type. Schema change: `user_version` 21 -> 22.**

**Who is affected.** Nobody who does not call the verb, with four exceptions that apply to every 0.8.0 upgrade: the
first read-write open (or `engrava migrate`) stamps the database 22 and rebuilds the thought indexes (see the schema
step), and a 0.7.x build then refuses it; code that enumerates `EdgeType` meets a new member; and a snapshot taken
once the verb has been used can hold an edge a 0.7.x build cannot read.

**What is new.** `supersede_thought(predecessor_id, successor, *, at=None, expected_revision=None)` closes the
predecessor's valid time at `at` (now when omitted), stores `successor` valid from `at`, and links the two with a
`SUPERSEDES` edge from the successor to the predecessor. The three writes and their journal entries succeed or fail
together, at the top level and inside your own `suspend_auto_commit()` window. It returns a `SupersessionResult`; a
refused call raises `SupersessionError` before writing anything. `EngravaCoreProtocol` declares the verb and
`ReadOnlyEngrava` blocks it. A `SUPERSEDES` edge gives no graph boost and a superseded thought stays searchable.
See [Supersede a fact](bitemporal.md#supersede-a-fact).

**The schema step.** `user_version` 21 -> 22 changes no table or row. `edge.edge_type` is free text, so a 21 database
already stores the new type, and the version is what keeps 0.7.x builds out (a 0.6.x build does not check it): a 0.7.x build that opens a 22 database
raises `SchemaVersionError` (`newer_than_head`) instead of failing on the first `SUPERSEDES` edge it reads. The step
refuses, and leaves the version at 21, a database whose `edge` table carries a `CHECK` constraint on `edge_type`,
which no release has shipped. The step also creates six triggers, `thought_revision_floor_delete`,
`thought_revision_floor_insert`, `edge_revision_floor_delete`, `edge_revision_floor_insert`,
`action_revision_floor_delete` and `action_revision_floor_insert`, and seeds the `revision_floor` value in `_metadata`
with `-1` where it is missing (an existing value is kept, and a database without `_metadata` gets neither the value nor a
trigger). Each delete trigger raises that value to the revision of the row it removes, when that is higher, and each
insert trigger moves a new row with a non-null id whose revision is at or below it above the floor, so a row created
again under the id of a deleted one (with a non-null id) starts above the highest revision the delete triggers recorded,
up to the signed 64-bit maximum, and a [revision token](concurrency.md#the-caller-held-token) read before the delete is refused. While
the value is `-1`, an insert at revision `0` or above is left as it is. Deletes made before the step are not recorded, which loses nothing
a caller holds, since tokens exist only from this release. A database without an `edge` or `action` table gets the
triggers of the tables it has.

**The thought indexes.** The same step adds `idx_thought_cycle_id` on
`thought(updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at)`, `idx_thought_type_cycle_id` on
`thought(thought_type, updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at)` and `idx_thought_type_id` on
`thought(thought_type, thought_id DESC, lifecycle_status, expires_at)`, keeps `idx_thought_updated_cycle`, and creates
`idx_thought_type` again after them (same definition), so SQLite still prefers it for the scan of a source within a
type. A listing now ends its order with `thought_id`, and the new indexes hold that whole order for some combinations
of order and filter: those are read in index order with no sort, whatever share of the thoughts the type is. The
trailing `lifecycle_status` and `expires_at` let SQLite reject an expired row, and a row of the wrong status, on the
index entry without reading the table, and make a count over a type an index-only read (about five times faster than
in 0.7.2). The combinations are listed in [Performance](performance.md#sqlite-tuning--hot-path-indexes); every other
one can still read more rows and sort them. Two classes cost more than in 0.7.2: a sort on a column with no index under
a `thought_type` equality, on a store that was analysed and where most thoughts have that type, is slower than the
table scan 0.7.2 used (about ten times with small rows, five to six times with 500-byte rows; a store never analysed,
which is the usual one, reads the same index as 0.7.2 and costs the same); and a selective filter on a column the indexes do
not carry (`visibility`, `priority`, a provenance or metadata filter) is applied to every row read in index order, so
when few rows match it can cost a few times what 0.7.2 spent: with ten of 100,000 thoughts private,
`list_thoughts(thought_type="OBSERVATION", visibility="private")` took 0.05 s in 0.7.2 and 0.22 s now. The step runs in
one transaction with the stamp, so a failure leaves version 21 and no new index. A `thought` table that lacks a column an
index names (a very old or hand-rolled schema) skips the indexes that need it, as the step that added the first two does.
It reads the whole `thought` table. On
a store of 100,000 thoughts (a 110 MB file, 36-character ids) it took between 0.55 and 0.65 seconds on SQLite 3.46 and
3.53 on a small server, and the file grew by 18 MB (17 percent), 0.2 MB of it free pages that later writes reuse;
`VACUUM` brings the growth to 17 MB. The five indexes also cost on writes: in plain SQL, inserting 100,000 such thoughts
took about 1.6 times as long as with 0.7.2's two, and changing `updated_cycle` on 10,000 of them about 3 times as long;
through `create_thought()`, `update_thought()` and a status change, whose other work dominates, creating took 4 to 15
percent longer, a status change up to 10 percent longer, and updating showed no measurable change. Disk speed, row size
and cache change those numbers, so run the migration on a copy first.

**Going back to 0.7.x.** Restore, into a 0.7.x database, a snapshot taken **before** the upgrade. A snapshot taken
after 0.8.0 opened the database records schema 22 and, once `supersede_thought()` has run, can contain a `SUPERSEDES`
edge that 0.7.x cannot read. Setting `user_version` back by hand is not a rollback.

**What to check.** Code that lists or switches over every `EdgeType` member (a validator, a filter in a UI, a `match`
with no default case) now meets `SUPERSEDES`; `engrava link --type` accepts it too. A lineage edge is an ordinary
edge: `update_edge()` and `delete_edge()` can change or remove it, and the rule that a thought has at most one
successor holds only while lineage edges are left alone.

**Behaviour change: with `manifests.discover` set, a broken installed extension now fails store creation.**

**Who is affected.** Anyone who sets `manifests.discover: true` (`EngravaConfig.extension_discover`) and has an
installed package in the `engrava.extensions` entry-point group whose entry point fails to load (its module or
factory raises) or yields something other than an `ExtensionManifest`.

**What changed.** The store used to skip such an entry point with a `WARNING` log and carry on with the manifests
that did load, so a store could come up silently without an extension's hooks and migrations. Discovery still runs
only when a store is built, never while an `EngravaConfig` is built, but the store itself now runs it (the config
resolver no longer does) and runs it strictly: the first broken entry point raises a `ConfigError` that names the
entry point and the cause, before the schema is written. `discover_manifests()` called directly keeps its lenient
default (skip with a `WARNING`) and gains a keyword-only `strict=False`; `strict=True` raises the same error. The
module moved to `engrava.infrastructure.extension_discovery`, so its logger is now named
`engrava.infrastructure.extension_discovery` instead of `engrava.extensions.discovery`.

**What you see.** A `ConfigError` from `from_config()` where a warning in the log used to be. A store with no
broken extension is unchanged.

**What to do.** Repair or uninstall the broken extension. To keep the old leniency, leave `manifests.discover`
off and pass `manifests=discover_manifests()` to the store yourself. Update any log filter keyed on the old logger
name.

**Deprecated: `resolve_manifests(..., discover=True)`, and the `engrava.extensions.discovery` and
`engrava.extensions.vector_sqlite_vec` import paths.**

**Who is affected.** Code that passes `discover=True` to `resolve_manifests()`, or imports either module by its
old path.

**What changed.** `resolve_manifests(..., discover=True)` still appends the discovered manifests, skipping a broken
one with a warning, but it now emits a `DeprecationWarning`; `discover=False`, the default, is unchanged and warns
nothing. Importing `engrava.extensions.discovery` (now `engrava.infrastructure.extension_discovery`) or
`engrava.extensions.vector_sqlite_vec` (now `engrava.infrastructure.sqlite.vector_sqlite_vec`) emits one
`DeprecationWarning` naming the new path. Each old path is still the very same module object as the new one, so a
patch applied through either is observed through the other, and `import engrava` imports neither. They are removed
in a later minor release, after the downstream packages that still use them have moved.

**What to do.** Import `discover_manifests` from `engrava`, and `SqliteVecSearchBackend` from `engrava` or from the
new module path. Replace `resolve_manifests(paths, discover=True)` with `manifests.discover` in the configuration,
or with the paths' manifests followed by `discover_manifests()`.

**New, additive: `extensions.dreaming.implementation` names the dreaming implementation.**

**Who is affected.** Nobody who does not set it: the default is `engrava.extensions.dreaming.DreamingExtension`,
the implementation a store built from configuration always used.

**What is new.** A dotted path the store imports when it is created with dreaming enabled, calls with the
`DreamingConfig`, and requires to build a consolidator. A path that cannot be resolved raises a `ConfigError`
naming it at store creation; with `enabled: false` it is never imported. See
[Replacing the implementation](dreaming.md#replacing-the-implementation).

**What changed underneath.** `from_config()` attaches the consolidator through `attach_dreaming_extension()` and
infrastructure no longer imports the dreaming module. The private `_dreaming_extension` attribute remains the slot
behind that method and carries no compatibility promise; write through `attach_dreaming_extension()`.

**Behaviour change: a bare keyword query with a hyphenated or underscored word matches more documents.**

**Who is affected.** Anyone who runs `search_fts()`, `search_hybrid()` or `recall()` with a query that contains a word
with `-` or `_`, such as `metrics-router`, `snake_case` or `2026-10-29`, whenever the bare normalization adds a part,
on the first attempt or on the retry. That covers a plain query (no quotes, no uppercase `AND`/`OR`/`NOT`, no column
filter) and an unclosed quote (`"well-architected` takes the bare path on the first attempt). It also covers a query
FTS5 rejects, because its bare retry now adds the parts and groups: a quoted phrase with stray punctuation, a
dangling boolean such as `well-architected AND`, a column filter such as `content:well-architected`.

**What changed.** The index keeps `-` and `_` inside a token, so a query for `metrics-router` used to match only the
token `metrics-router` and missed text written `metrics router`. The word is now searched as written and by its
parts: `metrics-router` becomes the exact token plus `metrics` and `router` as extra `OR` terms. A trailing `*` stays
on the whole word and goes on the last part too.
An expert query (quoted phrases, uppercase booleans, column filters) whose normalized expression FTS5 accepts,
the index and the schema are unchanged.

**What you see.** More documents match such a query. A thought found only through the parts comes after every thought
that the query's own words match, and when both kinds are returned its score is at most half of theirs (scaled down
when needed, so it may not be a raw BM25 value). When parts are added, among the thoughts the query's own words match
an added part counts at half: such a thought scores its BM25 over those words plus half its BM25 over the added
parts, and keeps its BM25 over the own words when it holds no part. In a query of several words, a thought that holds the parts and
another query word matches the query's own words, so it can still rank above the thought that holds the exact token.
The order is the keyword arm's; in `search_hybrid()` and `recall()` the final order also weighs the other signals. The
rule runs one way: a query for `metrics router` still does not find `metrics-router`. To keep exact matching, quote
the word (`"metrics-router"`). See [Keyword query syntax](search.md#keyword-query-syntax-fts).

**Behaviour change: a thought write that stores an off-grammar `scope` now raises.**

**Who is affected.** Any caller that writes `metadata["scope"]` with a value outside
`^[a-z0-9][a-z0-9_.:-]{0,63}$`: a number, a boolean, an object, the empty string, or a string with an
uppercase letter, a space or another character the pattern does not allow, or longer than 64 characters. A list was
already refused anywhere in metadata, and still is. A store that never writes a `scope` key (or writes `null`) is not
affected.

**What changed.** `create_thought()`, `remember()`, `get_or_create()`, `upsert_by_hash()` and `bulk_store()` used to
store those values. They now raise `ValueError`, naming the value, and write nothing (`bulk_store()` rolls the batch
back, as for any other validation error). `update_thought()` does the same when the call passes `metadata`; an update
that passes none, such as a priority change, leaves a stored off-grammar scope as it is. Edge metadata is not checked,
and `engrava restore` does not check the scope of a snapshot's rows. Rows that are already stored are not rewritten.
`engrava remember` with a `--meta` value the store refuses (an off-grammar `scope`, or metadata over the size limit) now
exits `2` as `invalid_metadata`, before the database is opened. Oversized or non-UTF-8 metadata used to exit `1` as
`unexpected_error`; any other off-grammar scope was accepted (exit `0`). See [Memory scopes](concepts.md#memory-scopes).

**What you see.** A write that used to succeed raises `ValueError`. To list the rows that already hold an off-grammar
scope, run this against the store file; a row whose `metadata_json` is not valid JSON is skipped, as it has no scope
to read:

```sql
WITH scopes AS (
  SELECT thought_id,
         (SELECT type FROM json_each(metadata_json) WHERE key = 'scope' LIMIT 1) AS kind,
         (SELECT value FROM json_each(metadata_json) WHERE key = 'scope' LIMIT 1) AS scope
  FROM thought
  WHERE json_valid(metadata_json)
)
SELECT thought_id, scope
FROM scopes
WHERE kind IS NOT NULL
  AND kind <> 'null'
  AND NOT (
    kind = 'text'
    AND length(scope) BETWEEN 1 AND 64
    AND instr(scope, char(0)) = 0
    AND scope GLOB '[a-z0-9]*'
    AND scope NOT GLOB '*[^a-z0-9_.:-]*'
  );
```

A listed row keeps working, and it is never matched by deduplication (see below). To repair one, call
`update_thought(thought_id, metadata=...)` with metadata that gives it a valid scope, or leaves the key out.

**Behaviour change: deduplication by content hash stays inside a scope.**

**Who is affected.** Any caller that stores the same content under different `metadata["scope"]` values and relied on
one row serving both, through `get_or_create()`, `create_thought(deduplicate=True)`, `bulk_store(deduplicate=True)` or
`upsert_by_hash()`. A store that uses one scope, or none, behaves as before.

**What changed.** The hash lookup used to match any row with the same content. It now matches only a row of the
candidate's own scope; the absent key and `null` are one default scope.

**What you see.** Identical content in two scopes is two rows. `get_or_create()` from one scope no longer returns
another scope's row or records a confirmation on it, `create_thought(deduplicate=True)` inserts instead of
confirming it, and `upsert_by_hash()` from one scope no longer overwrites, or re-tags, another scope's row. A row that
holds an off-grammar scope is never matched. A row whose stored metadata or
provenance cannot be read back as a thought (hand-written SQL or a restored snapshot can leave one) is skipped too,
and the lookup goes on to the next row with that content, instead of aborting the write.

**Behaviour change: a derived record takes its source's scope, and a derived child in a non-default scope has a new id.**

**Who is affected.** Producers of derived records ([the derived-records seam](extension-hooks.md#1a-derived-records-extension-seam))
on a store that uses scopes, and any producer whose records set `metadata["scope"]`.

**What changed.** A derived child used to take the scope its record's `metadata` named, and its id was the content
address of its content, so identical content derived in two scopes was one row. A child now takes its source's scope.
A record that sets a different `scope`, and a source that holds a scope outside the grammar, are a
`DerivedRecordError`, raised or logged per `DeriveGates.on_error`. In the default scope the id is unchanged; in any
other scope it is a scoped content address in a namespace of its own. Reusing an existing row now needs its scope to
equal the source's, with or without the provenance edge; otherwise it is an identity collision, and no edge is
attached.

**What you see.** In a non-default scope, the next derivation of a source writes its child at a new id. The child an
earlier release wrote stays where it was, still reachable, with its edge; a backfill still recognises it as a derived
record. Identical derived content in two scopes is two rows, and every `DERIVED_FROM` edge joins two thoughts of one
scope. A store that uses only the default scope sees no change unless a record sets `scope`.

**Behaviour change: a stored metadata document that repeats a key is read first-wins.**

**Who is affected.** Only a row written by hand, in SQL: a Python `dict` has no repeated key, so the store never
writes one.

**What changed.** A thought's or an edge's stored `metadata_json` was decoded with Python's JSON decoder, which keeps
the *last* value of a repeated key, while SQLite's `json_extract` (behind every metadata filter and the by-hash
lookup) keeps the *first*. The metadata now keeps the first value of a repeated key, at every depth, so a record agrees
with every filter and lookup on the same row. A repeated `scope` key could otherwise put one row in two scopes.

**What you see.** `get_thought()` and the other reads return the first value of a repeated key where they used to
return the last. Nothing is rewritten: the row stays as stored until an update passes `metadata`. A row with a NUL
byte followed by more text still cannot be decoded, as before; the by-hash lookup of deduplication now skips it, like
any other malformed row, instead of selecting it and failing.

**Behaviour change: a metadata filter on one top-level key matches the key exactly.**

**Who is affected.** Only a row whose metadata has a key that starts with the filtered key and goes on with a NUL
character (`scope` and `scope` followed by NUL, say). The store accepts such a key; nothing else is affected.

**What changed.** SQLite's path lookup reads the longer key as the shorter one, so a filter on `$.scope` could select a
row whose decoded `scope` was another value, or none, and deduplication could confirm, or an upsert re-tag, a row of
another scope. A `FieldPredicate` on a one-key path (`$.k`) now matches the key exactly, and the first value of a
repeated key counts. So do the `visibility` and `owner` keys of a `VisibilityQueryFilter` and the collapse key of a
search. The by-hash lookup of deduplication uses the same match, so a filter, the lookup and the decoded record agree.
A path with more than one segment, or an index, is read as before (see
[Known limitations](known-limitations.md#metadata-paths-below-the-top-level)). A row whose text has no NUL escape is
read as it always was.

**What you see.** Such a row is selected by a filter on the key it really has, and no longer by the shorter key.

**Behaviour change: a filtered search no longer lets a row the filter excludes shape the result.**

**Who is affected.** Callers of `search_hybrid()` or `recall()` that pass `filters=` (a `$.scope` filter,
say) on a store whose graph has edges between included and excluded rows, or whose REFLECTIONs have members
the filter excludes. A search without a filter, and a store with no such edge or member, is not affected.

**What changed.** Two bounded counts ran before the filter. The graph signal kept each candidate's best
`max_neighbors` edges and dropped the excluded neighbours afterwards, so an edge to a row in another scope could
take a slot from an included neighbour. The reflection-source expansion counted every `CONSOLIDATED_FROM` source
of a REFLECTION against `graph_expansion_reflection_source_ceiling`, so one source in another scope could make an
in-scope REFLECTION ineligible. The filter now applies to the neighbour inside the fetch, before the cap, and
only sources that pass it count toward the ceiling.

**What you see.** A filtered result can differ from before: an in-scope row can gain a graph boost it lost to a
foreign edge, and an in-scope REFLECTION can seed the expansion again. BM25's corpus statistics stay store-wide, so
documents of another scope can still reorder an in-scope keyword result; see
[Scoped retrieval](search.md#scoped-retrieval).

**Behaviour change: dreaming consolidates one scope at a time.**

**Who is affected.** Stores that hold more than one scope: thoughts whose `metadata["scope"]` differ, a REFLECTION
in a scope, or a legacy `scope` value outside the grammar. A store whose ACTIVE, CREATED and DONE thoughts all sit
in the default scope consolidates as before: the same promotions, edges, clusters and reflections, and the same
neighbour search for dream edges (a configured `vec0` index still serves it; the one difference is below, in the
item on the sqlite-vec fetch). It reports the same result plus the
new `partitions` field. The one difference is the P1 budget, which is now the default scope's own size, so
ARCHIVED thoughts of a named scope no longer count toward it.

**What changed.** A run used to treat every ACTIVE thought as one pool. It now takes one scope partition at a
time, the default scope first and then each scope name in name order, and every stage reads only that partition:

- the candidate window (`candidates_limit`), the redistributed signal weights and `DreamingContext.total_thoughts`;
- the promotion budgets: `max_p1_fraction` applies to each partition's own size and P1 count, and
  `max_promoted_per_run` to each partition;
- the neighbours of a dream edge (the search carries the scope filter before `top_k`), the clusters (the LPA path
  reads only edges whose two endpoints are in the partition, before the edge read's 5,000-edge limit), and the
  reflection content statistics;
- the early-stop guard, which remembers one count per partition.

Each REFLECTION now carries its partition's scope in `metadata["scope"]` (none for the default scope), its
idempotence hash covers the scope for a named scope (a default-scope hash is unchanged, so no existing reflection
is created again), and the idempotence lookup sees only REFLECTIONs of the same scope. A partition whose scope is
outside the grammar is skipped, with one `INFO` line per run that names how many; consolidation resumes once
their scope is valid (the query under the write-time check above lists the thoughts whose scope is outside the
grammar). A thought whose `metadata` cannot be decoded is not a scope: the run raises `CorruptRecordError` naming
it (see [A damaged stored record](error-handling.md#a-damaged-stored-record)).

**What you see.** With several scopes, a scope's promotions, edges, clusters and reflection text no longer depend
on the others. Work and promotions grow with the number of scopes in use, because every partition spends its own
budgets: `max_promoted_per_run: 20` and three scopes can promote up to 60 thoughts in one run. A run's
`ConsolidationResult` sums the counts over the partitions, keeps one store-wide `p1_fraction_after`,
and fills `active_signal_weights` and `flat_signals` only when exactly one partition ran (each
`PartitionOutcome` in the new `partitions` list has its own); the summary log adds one line per partition when
more than one ran. A legacy default-scope REFLECTION over members of a named scope no longer suppresses that
scope's own REFLECTION. See [One scope at a time](dreaming.md#one-scope-at-a-time).

**Behaviour change: the orphan sweep and the centroid rebinding count only members in the REFLECTION's scope.**

**Who is affected.** Stores with REFLECTIONs and more than one scope: a thought moved to another scope after a
REFLECTION was built over it, or a REFLECTION that an earlier release built, with no `scope`, over members of a
named scope.

**What changed.** The sweep (`retire_orphan_reflections()`, run by every consolidation and by Memory Hygiene's GC
stage) kept a REFLECTION while one source was `ACTIVE`, whatever its scope. A source is now live only while it is
`ACTIVE` and in the REFLECTION's scope, and the [orphan sweep](dreaming.md#orphan-sweep) counts only live sources.
When `update_thought()` re-embeds a source, the REFLECTION's centroid is now averaged from the vectors of the
sources in its scope, and left as it is when none of them has one.

**What you see.** The next sweep archives a REFLECTION whose members all moved to another scope, and a legacy
default-scope REFLECTION whose members all sit in named scopes. A mixed legacy REFLECTION that still has one live
default-scope member stays, and so does a pinned one or one at a protected priority. Retirement archives, and
`restore_thought()` reverses it.

**Behaviour change: a hard delete retires the REFLECTIONs the deleted thought fed.**

**Who is affected.** Stores that run dreaming with reflections and hard-delete a thought that a REFLECTION
summarises: through `delete_thought()`, the TTL `delete` strategy, Memory Hygiene's GC stage or `engrava gc`.

**What changed.** The REFLECTION used to stay `ACTIVE` while any other member of its cluster was live, so it kept
ranking for the deleted text. The delete now archives every unprotected `ACTIVE` REFLECTION with a
`CONSOLIDATED_FROM` edge to the thought, in any scope and whoever created it, in the same atomic step as the
delete. The REFLECTION's `revision` rises by one (within the signed 64-bit range), and with the journal on an `UPDATE_THOUGHT` entry is appended. A pinned REFLECTION, or
one at a priority in `protected_priorities`, is not retired, so it keeps the deleted member's text. A trigger that
refuses the retirement refuses that thought's delete: `delete_thought()` returns `False`, the TTL `delete`
strategy keeps the thought and still counts it in `expired_count`, Memory Hygiene's GC does not count it in
`gc_count`, and the archived-collection pass of `engrava gc` exits `1` having deleted nothing (a TTL pass that
ran first under `gc --expired` stays committed). No return type changed.

**What you see.** Rankings change after a delete: the retired REFLECTION no longer comes back from search, with or
without `include_archived=True`. Its row still holds the text and stays readable through `get_thought()`,
`list_thoughts()` and MindQL, so this is retirement, not erasure; delete the retired REFLECTION too to remove it
(`engrava gc` collects it). The next dreaming run can form a new REFLECTION from the remaining members. See
[Dreaming: Orphan sweep](dreaming.md#orphan-sweep).

**Custom stores: `DreamingStoreProtocol` gained members and keywords.**

**Who is affected.** Code that implements `DreamingStoreProtocol` itself (a store other than `SqliteEngravaCore`,
or a wrapper that forwards to one) and runs the dreaming extension on it.

**What changed.** The protocol gains `scope_partitions(*, lifecycle_status="ACTIVE")`, which returns the
distinct `ScopeKey`s (from `engrava.domain.scope`) of the thoughts in a status, and these keywords:
`filters` on `list_thoughts()` and `count_thoughts()`, `endpoint_filters` on `list_edges()`, `filters` on
`search_similar()`, and `filters` on `thought_exists_by_source()`. Each filter is a `MetadataFilter`; a store
that ignores one would let a scope's reads see other scopes' thoughts. `SqliteEngravaCore` already took the
first three; `search_similar(filters=)`, `thought_exists_by_source(filters=)` and `scope_partitions()` are new
on it, and `ReadOnlyEngrava` and `EngravaReadProtocol` (for `search_similar`) carry them too.

**What you see.** A store without these members fails when the extension calls them. See
[One scope at a time](dreaming.md#one-scope-at-a-time).

**Behaviour change: a stored record whose payload cannot be decoded is named by a typed error, and `snapshot` and `export` refuse it.**

**Who is affected.** Only a database holding a thought or edge whose `metadata_json` or `provenance` SQLite accepts but
Engrava cannot turn into its record (invalid UTF-8, JSON that is not an object, a nested array, an integer past Python's
digit limit, a provenance that is not a provenance object). Such a row can come from a hand-edited or damaged file, or
from a restored snapshot. Nobody else sees a difference.

**What changed.** Every read that hydrates such a row used to fail with a bare decoding or validation error that named
no row and could quote the stored text, and a write could change it. It now raises `CorruptRecordError`, naming the kind,
id, columns and cause types and never the stored text, and every write that reads the row to change it, other than a repair
and the exceptions the error-handling page lists, raises it too; that page also says what a call writes before it refuses. `update_thought()` and `update_edge()` with a replacement for every damaged
column, `delete_thought()` and `delete_edge()` stay usable as the repair. The by-hash duplicate scan skips a damaged
candidate and, unless its `metadata_json` is not valid JSON, logs one WARNING per row and call. MindQL and a search with a `collapse_key` raise it for a value the driver cannot
decode. `engrava snapshot` and `engrava export` raise it at the first damaged record and leave no output file, where
they used to fail with a driver error that quoted the value or, for a payload stored as a BLOB, write it as base64 (a
snapshot taken before 0.8.0 that holds such a payload restores it as base64 text, which reads then name as damaged).
The CLI reports it as the error kind `corrupt_record` (exit `1`). A real `engrava gc` pass (`--dry-run` does not check) whose eligible thoughts include a damaged one refuses
before it deletes anything.
A dreaming run no longer skips a thought whose `metadata` cannot be decoded: it raises, naming the thought, at
discovery or when the thought's scope partition is read. The orphan sweep raises for a damaged REFLECTION or member
too, before it writes anything (for damage present when it starts). The centroid rebind that follows an `update_thought()` that re-embeds a member makes the
same check, but it rides on a write that has already succeeded: if the initial check finds damage, it writes no
centroid and logs one WARNING naming the record.

**What you see.** A healthy store behaves as before. For a damaged one, run the check in
[A damaged stored record](error-handling.md#a-damaged-stored-record) to list the records, then repair or delete each, or
`restore` a snapshot taken before the damage.

**Fix: an Engrava exception survives `pickle` and `copy`.** Most of them used to raise `TypeError` or arrive
with the message formatted twice. They now keep their type, message and attributes, so an error raised in a
worker process reaches the parent unchanged. See [error handling](error-handling.md).

**Fix: vector search on the NumPy backend picks its top results faster, and a dreaming run no longer adds
search-latency samples.** Results are unchanged: same ids, scores and order, ties included. The searches a dreaming
run (`consolidate()` or `DreamingExtension.run_consolidation()`) makes while it links promoted thoughts used to count
in `search_latency`; they no longer do.

**Fix: two processes that open the same older database at once now both succeed.** The one that takes the write
lock migrates and the other waits and finds the work done, where a migration step could run twice or the second open
could fail with `database is locked` or a constraint error. A fresh database is bootstrapped in one transaction, so a
failed bootstrap leaves the file empty at version 0, and the foreign-key step (`user_version` 11 to 12) is one atomic
unit. A wait for a peer's lock that outlasts one 60-second budget per open raises `WriteContentionError` naming the
step. See [Concurrency](concurrency.md#multiple-stores-one-database-file).

**Fix: the sqlite-vec index knows whether it is current, and a read-only open can use it.**

**Who is affected.** Stores that use `vector_backend: sqlite-vec`. Every database gets the new triggers, so a
store on the NumPy backend pays their small write cost too (see below).

**What changed.** The migration to schema 22 adds three triggers on `embedding` that add one to the
`embedding_generation` value in `_metadata` for every insert, update and delete, whoever makes it (the library, a
foreign-key cascade or SQL from outside), when the change is attempted and before it is made. It seeds that value with `0` and `vector_index_generation` with `-1`. A
write that mirrors its changes into the `embedding_vec` index sets `vector_index_generation` to
`embedding_generation`, in the same transaction, only if the index was current when the write began and the table
took exactly the changes the write mirrored. An attempted change that something then vetoes is still counted, so the
store reads as not current until the next read-write open rebuilds the index. The value is never set above
`embedding_generation`. The index is current exactly when its table exists and the two values are equal. User-defined
triggers on engrava's internal tables (`embedding` included), and direct writes to `_metadata` or `embedding_vec`, are not
supported, and the values make no promise under them; plain SQL writes to `embedding` without such triggers are covered.

The same migration adds six triggers on `thought`, `edge` and `action` (`thought_revision_floor_delete`,
`thought_revision_floor_insert`, `edge_revision_floor_delete`, `edge_revision_floor_insert`,
`action_revision_floor_delete` and `action_revision_floor_insert`) and seeds a third `_metadata` value, `revision_floor`,
with `-1` where it is missing. They keep a row with a non-`NULL` id created again under the id of a deleted one above
the highest revision a delete trigger recorded, up to the signed 64-bit maximum (see
[the caller-held token](concurrency.md#the-caller-held-token)); the sqlite-vec index does not read them. As with the
counters, user-defined triggers on engrava's internal tables and direct writes to `_metadata` or to `revision` are not
supported, and the floor makes no promise under them; a plain SQL `DELETE` of a row is covered, a raw `REPLACE` is not.

- A read-write open with `sqlite-vec` rebuilds a stale index. It empties the `vec0` table, refills it from the live
  `embedding` rows a thousand at a time and sets the second value to the first, in one write transaction. A failure
  part-way rolls everything back and the next open tries again. An index that is current is not rebuilt. Workers that
  start together wait for the first one's rebuild under the open's 60-second budget, which the migration shares, and
  find the index current; a wait that outlasts the budget raises `WriteContentionError` with `operation` set to
  `sqlite-vec index rebuild` (or `sqlite-vec index setup` for the read that tells whether the database counts), leaves
  no transaction open, and the next open tries again. A busy database never makes the open fall back to the earlier
  behaviour; only a database that has no such counters does. A read-write open takes the write lock for its index on
  every open, also when the index is current, under the same budget.
- Every sqlite-vec search reads the two values, the nearest vectors and their owners in one statement. When the
  values differ it answers from the `embedding` table with NumPy, so a stale index is never served. This also closes
  a race in which a write committed between the two reads of the old search could give a distance to the wrong thought.
- A read-only open with `vector_backend: sqlite-vec` uses the index when the database carries the two values, the
  index table exists at the configured `dimension` and the extension loads. It never creates, fills or repairs the
  index. Otherwise (a database that is busy while the open looks included) it uses NumPy, as before, and logs one
  line saying why.
- Deleting a thought removes the vector of every `embedding` row it owned. It removed one of them, so a thought
  stored under several `embedding_id` values left vectors behind.
- A store class that does not keep the index current, and a database that lacks the two values, keep the earlier
  behaviour: nothing is counted, the open adds the rows the index lacks and drops its orphans, and a read-only
  open uses NumPy.

**What you see.** A write made on the NumPy backend, SQL from outside, `engrava gc` and a snapshot restore make the
index stale until the next read-write open with `sqlite-vec` rebuilds it; sqlite-vec searches use NumPy in between and
their results stay right. This repairs a defect in 0.7.x: re-embedding a thought on the NumPy backend, or deleting one
there and creating another that reused its `embedding` rowid, left the old vector in the index, and the next sqlite-vec
open kept it, so a search for the old vector could return the new thought.

- **One rebuild after the upgrade.** The first read-write `sqlite-vec` open after the upgrade rebuilds the index. On a
  shared 8-core host with 100,000 vectors of 384 dimensions the rebuild took about 3 seconds, where the backfill of
  the same rows by the previous open took about 56 seconds. Until then read-only searches use NumPy, as in 0.7.x.
- **Cost of the triggers.** Medians of three or more runs on the same host, 384 dimensions. 5,000 `store_embedding` calls took
  4.9 to 5.5 seconds on NumPy before the change and 5.2 to 5.6 after (inside the spread between runs), and 8.6 to
  9.0 seconds before and 9.8 to 10.2 after on sqlite-vec, where each write also reads and settles the two values.
  A `restore --clear` of 5,000 thoughts with embeddings took 4.19 seconds before and 4.29 after, into a database
  with a sqlite-vec index 4.33 before and 4.50 after. That is about 20 microseconds per row on NumPy and about
  200 microseconds per row on sqlite-vec.

**Fix: a refused write leaves the caller's transaction as it found it, in two more cases.**

**Who is affected.** Callers that keep a transaction open around the call, their own or a `suspend_auto_commit()`
window: those with a `BEFORE DELETE` trigger on `edge` that writes and then vetoes the delete, and those that catch
a refused `create_thought(deduplicate=True)`, `get_or_create()`, `upsert_by_hash()` or `confirm_thought()`.

**What changed.** An unconditional `delete_edge()` whose trigger vetoed the delete (`RAISE(IGNORE)`) left the
trigger's writes in the caller's transaction, and the caller's commit made them durable. They are now undone, as
`delete_thought()` and the conditional `delete_edge()` already did. The call still returns `False` and journals
nothing. A dedup call that failed having written nothing, inside an empty `suspend_auto_commit()` window, left its
write reservation held until the window exited, so another connection waited. It now closes the transaction it opened
before it raises. A failure after the call's own write, a cancellation of the call's body, and a store that replaces
`update_thought` keep the old behaviour.

**What you see.** A veto leaves no trace of the trigger's writes, inside a window too. A caught refusal in an empty
window no longer holds the write lock, and the window's later writes work as before. See
[Concurrency](concurrency.md#the-caller-held-token).

**Behaviour change: a cycle provider that raises now surfaces as `CycleProviderError`.**

**Who is affected.** Code that configures a `cycle_provider` whose `current_cycle()` can raise, and that catches the
provider's own exception type around `search_hybrid()`, `recall()`, `run_hygiene()` or `consolidate()`.

**What changed.** The provider's exception used to propagate from those calls as itself. It now arrives as
`CycleProviderError`, raised from the original; the message names the provider's type and leaves out the original's
text. A cancellation, `KeyboardInterrupt`, `SystemExit`, and a `CycleProviderError` or `CorruptRecordError` the
provider raises itself still propagate unchanged. A provider that returns an invalid value was already refused with
`CycleProviderError`. An explicit `current_cycle` argument never calls the provider.

**What you see.** Catch `CycleProviderError` where you caught the provider's exception, and read its `__cause__` for
the original. See [Error Handling](error-handling.md).

**Fix: the command line's failure path reports instead of printing a traceback.**

**Who is affected.** Scripts that read the CLI's stderr or its log output, and anyone previewing `engrava gc --expired
--dry-run` under `ttl.strategy: archive`.

**What changed.** `snapshot` and `restore` given a `--config` that cannot be opened or read (a directory, a file that
is not UTF-8) exit `1` with one line naming the subcommand and the path, where they printed a raw traceback. An
extension that fails to load is logged as one warning with a description and a plain file, line and function stack,
not a full traceback. Under `ttl.strategy: archive`, `gc --expired --dry-run` with expired rows to archive no longer
prints a "Would delete" line for archived thoughts, because the real run skips that step (the preview assumes the
archive goes through; a trigger that vetoes every archive makes the real run differ). Messages for ordinary
errors read as before.

**What you see.** See [CLI](cli.md) and [Data lifecycle](data-lifecycle.md).

**Behaviour change: the library logs a failure as a description and a stack, and a quarantine reason no longer quotes
the exceptions.**

**Who is affected.** Anything that reads the library's failure logs for cleanup and "log and carry on" failures, or
reads `exc_info` off those records, and anything that matches the text of a `ConnectionQuarantinedError` message.

**What changed.** Fourteen library log calls that carried a full traceback now carry the exception's type and text and a
plain file, line and function stack instead, and their records have no `exc_info`: a connection that fails to close
during cleanup, a store's `async with` that fails to close while the body's exception propagates, a close that fails
under a pending cancellation, a derived record or its producer failing under `on_error="log"`, a failed rollback of a
sqlite-vec index update, a service manager's failed close or failed in-flight creation, and an extension manifest that
fails to load. Each message keeps its leading text, so a search for it still finds it. An exception whose `__str__`
raises is described by a fixed placeholder, and a `KeyboardInterrupt` raised while describing one propagates instead of
being absorbed by the logging module. The six places that quarantine a connection after a failed unwind now use a
fixed reason that names the failed step. It no longer quotes the original error and the unwind error, which stay on the
exception chain of the call that triggered the quarantine, and an exception whose `__repr__` raises no longer stops the
quarantine.

**What you see.** Read the type and text of a logged failure from the message, not from `exc_info`. See
[Error Handling](error-handling.md).

**Fix: a cancelled write no longer leaves a transaction open, and no longer quarantines a store whose worker
answers.**

**Who is affected.** Callers that cancel write calls on a store that outlives them: a request timeout,
`asyncio.timeout()`, `wait_for()`, a task group, or Ctrl-C.

**What changed.** A call cancelled while its `BEGIN` was still queued on the connection's worker left a
transaction nobody owned, and with `BEGIN IMMEDIATE` it held the write lock until a later write happened to commit
it. A call cancelled while its `RELEASE` was queued quarantined the store, which ended it. `record_access()`,
`flush_access_buffer()` and the first-call embedding identity write, whose transaction the driver opens, left a write
transaction open in the same way, and so did `record_access()` on an id that does not exist and a batch that failed
midway, with no cancellation at all: they now roll back the transaction they opened before the error propagates. Each call now waits for the statements it queued, for at most
`close_timeout_seconds` counted once per write unit (a call with nested units can spend one bound per unit), and
undoes only what ran: a transaction it opened is
rolled back, a savepoint it created inside your transaction is removed, and a write that ran inside your own
`suspend_auto_commit()` window stays in the window. A second `KeyboardInterrupt` or `SystemExit` raised while a call
unwinds now propagates as itself, where it used to become the cause of the first error. The cleanup helper behind the
migration and the CLI no longer lets a step's own `CancelledError` skip the steps after it.

**What you see.** A cancelled write leaves no transaction of its own open and the store usable, provided the worker
answers within `close_timeout_seconds`. The transaction counts as the call's own only when none was open before it.
Inside your own `suspend_auto_commit()` window that catches the cancellation, a write that had already run (a
released write, or a completed `record_access()` or `flush_access_buffer()`) stays in the window and becomes durable
if the window commits, and a deduplicating call cancelled during its duplicate probe keeps the transaction it opened
until the window ends. The other stated exceptions are unchanged: a cancellation that lands during the commit is
indeterminate, for a single call too, and an unwind statement that genuinely fails still quarantines the store, except
in the few rollbacks that propagate such a failure as before (see the Concurrency page linked below). A
worker that does not answer quarantines it with a reason that names the unit and the statement. The call that
triggers the quarantine raises its cancellation or its original error; the store's later guarded calls raise
`ConnectionQuarantinedError`. See
[Concurrency](concurrency.md#a-cancelled-write-call-leaves-the-connection-as-it-found-it) and
[Error Handling](error-handling.md#terminal-connection-quarantine).

**New, with two behaviour changes: MindQL changes one thought, edge or action by id, `engrava query` resolves its
database like `remember` does, and `ReadOnlyEngrava` refuses mutation plans.**

**Who is affected.** Anyone who matches on `MindQLCommand` exhaustively, registers a MindQL extension command named
`CREATE`, `UPDATE`, `DELETE` or `INVALIDATE`, wraps a store in `ReadOnlyEngrava` and passes it parsed queries, or runs
`engrava --config FILE query ...` without `--db`. Nobody else needs to change anything: every existing `FIND`, `COUNT`,
`SELECT` and extension query parses and runs as before.

**What is new.** `parse()` accepts `CREATE`, `UPDATE`, `DELETE` and `INVALIDATE` over a thought or an edge, and `CREATE`
and `UPDATE` over an action, each naming one entity by id, with `SET` assignments, `AT` for an invalidation and an
optional `EXPECT REVISION`. `SqliteEngravaCore.execute_mindql()` checks the plan again (a `MindQLQuery` can be built by
hand) and makes the one domain call for it, with the journal entries, hooks, embedding work and refusals of the Python
call and no transaction of its own. The result is one outcome row: `command`, `entity`, `id` and `revision`. See
[Mutations](mindql.md#mutations). `MindQLCommand` gains the members `CREATE`, `UPDATE`, `DELETE` and `INVALIDATE`, and
`MindQLQuery` gains `entity_id`, `assignments`, `valid_until` and `expected_revision`, with the new top-level
`MindQLAssignment`. `MindQLExecutor` stays read-only and raises `MindQLParseError` for a mutation command.

**What changed.**

- The four verbs are reserved ahead of extensions, so an extension cannot capture one. An `extensions` map that
  registers one of the four now raises `MindQLParseError` from `execute_mindql()` and from `MindQLExecutor.execute()`
  before anything runs. Rename the extension command.
- A `match` over `MindQLCommand` that is exhaustive now needs the four new members.
- `ReadOnlyEngrava.execute_mindql()` raises `ReadOnlyViolationError`, naming the command, for a plan whose command is a
  mutation. It does so before it looks at the rest of the call, and nothing reaches the wrapped store.
- `engrava query` resolves its database as `remember` and `recall` do: `--db` or `ENGRAVA_DB`, then the `database.path`
  of `--config`, then `./engrava.db`. A read with `--config` and no `--db` now reads the database that file names, where
  it used to read `./engrava.db`, and a `--config` that cannot be loaded is an error in that case. With `--db` nothing
  changes. A mutation takes the write schema gate, then writes through a bare store at that path, or, under `--config`,
  through the store that file configures; opening it runs the pending migrations of the extensions the file lists.

**What you see.** A statement that used to be a parse error now runs and prints its outcome row. See [CLI](cli.md#query).

**Behaviour change: the sqlite-vec arm fetches one widened pool and fills it, and the reflection cap keeps the best of
a tie.**

**Who is affected.** Stores that use `vector_backend: sqlite-vec`, for the first three changes below. The last one
applies on both backends.

**What changed.**
- A collapsed `search_hybrid()` or `recall()` query used to fetch the product of the two widenings, capped at 500 rows,
  so the defaults fetched 500. It now fetches one pool, the larger of the two widenings: 200 at the defaults. A fetch
  smaller than before can change, on any store, which rows survive a distance tie at the edge of the window: of
  600 rows at one distance, the collapsed query used to pick from the 500 it fetched and now picks from the 200.
- A request for more than 500 rows used to fetch 500 whatever it asked for. It now fetches what it asks for, so
  `search_similar(top_k=600)` returns 600 rows on a store that holds them, as the NumPy backend does. A fetch above the
  4096 rows sqlite-vec accepts goes to the exact NumPy scan.
- When expired, archived or retired rows nearest the query filled the fetched window, the query returned fewer than
  `top_k` rows, or none. It now answers with the exact NumPy scan and returns what the NumPy backend returns, at the
  cost of one scan of the eligible embeddings; it can repeat, because archived rows keep their vectors in the index
  under the `archive` TTL strategy. A window the index exhausted, or whose farthest row the `threshold` rejected, is
  used as it is. A dreaming run on a sqlite-vec store can gain edges it lacked, for a promoted thought whose nearest
  rows are mostly such rows: it forms the edges the NumPy backend forms.
- `reflection_topk_cap` used to evict the best-placed reflection of a score tie first. It now evicts the worst-placed
  first and keeps the best-placed: the freshest on the query-less path, the first by thought id where cosine ties.
  The number evicted, the backfill and the order of the survivors do not change, and neither do results whose scores
  differ.

**What you see.** A collapsed sqlite-vec query's default window shrinks from 500 rows to 200; a full window that
leaves fewer live rows than requested costs one exact scan more (a window the index or the threshold cut short does
not). Results change only where a
fetch window was short of live rows, above 500 rows, at a distance tie on its edge, or in a reflection score tie. The
two backends still score similarity differently (float32 against float64); see
[Known limitations](known-limitations.md#sqlite-vec-pre-v1-status) and
[Performance](performance.md#where-the-cost-is).

**Fix: a vetoed TTL archive is no longer journaled, hygiene evaluates each candidate once, and the orphan sweep skips a
reflection another writer changed. New: a warning when dreaming's clustering edge read is full.**

**Who is affected.** Anyone who audits the journal for `UPDATE_THOUGHT` entries after `cleanup_expired()` on the
`archive` strategy with a `BEFORE UPDATE` trigger on `thought` that vetoes with `RAISE(IGNORE)`; anyone who writes to a
store while `run_hygiene()` or a dreaming run scans it; anyone who reads the logs of a store with 5,000 or more dream
edges in one scope partition. On a store with no veto, no concurrent writer and fewer than 5,000 such edges, every
result, row and journal entry is what it was.

**What changed.**

- `cleanup_expired()` on the `archive` strategy appends an `UPDATE_THOUGHT` entry only for a row its update changed.
  A row a trigger vetoed used to get one although it kept its lifecycle status; Memory Hygiene's archive stage never
  did. A test
  or tool that expected that entry must stop expecting it. `expired_count` still counts the expired candidates, vetoed
  rows included, under both strategies, and a write the trigger made before it vetoed is still committed.
- `run_hygiene()` evaluates each candidate once. A write between two pages of the candidate scan could hand the same
  thought over twice and count it twice in `candidates_evaluated` and in the signal weights. A row a concurrent write
  moves out of the pages still to be read can still be missed by that pass, as before; a later pass over a stable store
  sees it.
- The orphan-reflection sweep, inside `run_hygiene()` and in a dreaming run, skips a reflection that another writer
  archived, or moved to `CREATED` or `DONE`, between the sweep collecting it and re-reading it before the retirement.
  It used to raise `InvalidTransitionError` (`ARCHIVED -> ARCHIVED`). The sweep's count leaves a skipped reflection
  out. A write that lands after that re-read can still make the retirement raise, as before.
- Dreaming's clustering logs one `WARNING` per scope partition and run when its edge read returns exactly its limit of
  5,000 edges: older edges may have been left out of clustering. Which clusters form, and so which reflections, does not
  change.

**What you see.** No `UPDATE_THOUGHT` entry for a vetoed TTL archive, no `InvalidTransitionError` for a reflection
another writer moved out of `ACTIVE` before the sweep re-read it, and, on a store at the edge limit, a `WARNING` from the `engrava.extensions.dreaming` logger.

**Behaviour change: an edge edit that changes nothing no longer appends a journal entry.**

A no-op `update_edge()` and an `invalidate_edge()` that repeats the stored `valid_until` used to append an
`UPDATE_EDGE` entry whose `before` and `after` were equal. They now write nothing, append nothing and commit nothing,
as `update_action()` already did, so a reader that counted those entries sees fewer. A call that changes a column, or
replaces a damaged `metadata`, appends its entry as before.

**Behaviour change: a store closes the embedding provider it built, the three remote providers time out and
Ollama retries.**

**Who is affected.** Code that opens a store with an `embeddings:` section (`from_config`, `open_store` or
`open_read_only` with a `config`, `EngravaManager`) and keeps using the provider after the store closed; code that
passes a provider; code that uses `OllamaProvider`, `OpenAICompatibleProvider` or `HuggingFaceProvider` directly; code
that catches the exception an Ollama call raises.

**What changed.**

- `OllamaProvider`, `OpenAICompatibleProvider` and `HuggingFaceProvider` have an idempotent `await provider.aclose()`
  that releases the client the provider built (`HuggingFaceProvider` has no connection of its own to close). The provider can be used again afterwards: it
  builds a new client when it next needs one. A store closes the provider it resolved from configuration when it closes, when an open fails after the
  provider was resolved, and in `engrava restore --re-embed`; the wait is bounded by `close_timeout_seconds` and
  shielded from your cancellation, so a `close()` of a store that owns a provider can take up to four times
  `close_timeout_seconds` (120 seconds at the default) where it took three. A provider you pass in is never closed by
  a store: close it yourself.
- `OllamaProvider` retries a transient failure exactly as `OpenAICompatibleProvider` does (`max_attempts`, default
  `3`, and `base_retry_delay_s`, default `1.0`, are new keyword arguments), through one shared loop. A server that is
  down now fails after the two delays, about 3 seconds, instead of at once. A transport failure that persists across
  every attempt is now a `RuntimeError` chained to the `httpx` exception, where the `httpx` exception itself used to
  propagate: code that caught `httpx.TimeoutException` or `httpx.ConnectError` around an Ollama call should catch
  `RuntimeError` and read `__cause__`, and `backfill_embeddings()` records `RuntimeError` for such a failure.
- The three remote providers take a keyword-only `timeout`: `60.0` seconds for `OpenAICompatibleProvider` and `120.0`
  for `OllamaProvider`, the values they used, and `120.0` for `HuggingFaceProvider`, which had none. `timeout` is passed to `InferenceClient`. If the inference
  request times out, `HuggingFaceProvider` propagates the exception raised by `huggingface_hub`. `timeout=None` keeps
  the unbounded wait. For a model named by id, `huggingface_hub` may look the model up first; `timeout` is not passed
  to that lookup. Pass an endpoint URL as `model_name` to skip it.
- `HuggingFaceProvider.embed_batch` makes its requests one await at a time, so cancelling the awaiting task stops the
  batch after the request in flight, where it used to send every remaining request.

**What you see.** Nothing, for a store you close and a provider you pass. A remote provider the store resolved from configuration,
taken from it before it closed, has had its client released, and builds a new one when it next needs one. See
[Deployment: Graceful shutdown](deployment.md#graceful-shutdown) and the [embeddings guide](guides/embeddings.md#providers).

**Behaviour change: the embedding-mismatch messages name a way out, and a reflection centroid no longer leans toward
its longest member vectors.**

**Who is affected.** Code or scripts that match the tail of the `EmbeddingModelMismatchError` message or of the
`engrava restore` mismatch error; a database whose REFLECTIONs were formed by an embedding provider that does not
return unit-length vectors (the Ollama, OpenAI-compatible, Hugging Face and callback providers; the
sentence-transformers provider does).

**What changed.**

- `EmbeddingModelMismatchError` keeps its type, its attributes and its first sentence. The tail used to read "Use a
  new database or matching provider." and now reads "Use the matching provider, or move the data: snapshot it, then
  restore with --clear --re-embed into a database configured with the new provider."
- The `engrava restore` mismatch error keeps its exit code (`1`) and the two identities it names, and the text after
  them depends on the state. A mismatch in the target's own embedding rows names `--clear --clear-identity`,
  `--clear --skip-embeddings` and `--clear --re-embed`, because `--re-embed` and `--skip-embeddings` alone do not
  repair a target that is inconsistent on its own. A mismatch in a row of the snapshot names `--skip-embeddings` and
  `--clear --re-embed`. Both messages used to say "Use --re-embed ... or --skip-embeddings", and `--re-embed` is
  refused on a target that holds embeddings unless `--clear` is given.
- `compute_centroid` scales each member vector to unit length before it averages (a zero member stays zero), then
  normalises the mean as before, so a member contributes its direction and not its magnitude. Members that already
  have unit length give the same centroid. `EmbeddingProviderProtocol` no longer promises unit-length vectors.

**What you see.** A REFLECTION formed, or re-bound after one of its members is re-embedded, by 0.8.0 from a provider
that does not normalise has a different centroid. Active REFLECTION embeddings take part in ordinary vector search, so
a REFLECTION can rank differently in `search_similar()`, in `search_hybrid()` and `recall()` with a vector weight above
`0.0`, and in `search_reflections_only()`, and consolidation expansion, where it is enabled, can start from different
REFLECTIONs. Dreaming's own neighbour search for dream edges (`search_similar()` from each promoted thought) also sees
active REFLECTION centroids, so a later dreaming run can form different dream edges and, through the LPA clustering that
reads those edges, different or no new REFLECTIONs. A centroid already stored changes only when it is re-bound. A
provider that returns unit-length vectors is unaffected.

**Behaviour change: `close()` on a store built with the manual constructor waits for the close a quarantine started.**

**Who is affected.** Code that builds `SqliteEngravaCore(conn)` over its own connection and calls `store.close()`,
or leaves `async with store:`, after the store was quarantined. Nobody else: a store that never quarantined, and a
store that owns its connection (`from_config`, `open_store`, `EngravaManager`), close as before.

**What changed.** Quarantine closes the connection of a manual-constructor store too, even though it is yours.
`close()` used to return at once with that close still running. It now waits for it, for at most
`close_timeout_seconds` (30 seconds by default), as `close()` on an owned store does, and raises
`ConnectionQuarantinedError` when the wait expires. A failure of that close is not raised by this call. On aiosqlite
0.22 a close of the connection that you issue while quarantine's close is running never returns, so the order is
now: close the store, then close the connection once `store.close()` has finished its wait. After a
`ConnectionQuarantinedError` from `store.close()` leave the connection to quarantine's close, and after a
cancellation of it call `store.close()` again before closing the connection. Leaving `async with aiosqlite.connect(...)` closes the connection unconditionally, so the snippets in
[Deployment: Graceful shutdown](deployment.md#graceful-shutdown), the [API reference](api-reference.md#sqliteengravacore)
and the [extension guide](extensions.md#using-hooks) close the store first and the connection after it.

**What you see.** A `close()` after a quarantine takes as long as the close of your connection takes, up to
`close_timeout_seconds`, where it used to return at once, and it can raise `ConnectionQuarantinedError`. A shutdown
that closes the connection without closing the store first, or after `store.close()` raised
`ConnectionQuarantinedError`, or was cancelled and not called again, can still hang on aiosqlite 0.22; see
[Known limitations](known-limitations.md#aiosqlite-proxy-architecture).

**Behaviour change: a revision-guarded update that loses a race reports `StaleDataError`, not contention it never waited out.**

**Who is affected.** Code that runs `update_thought`, `restore_thought`, `update_edge` or `update_action` while
another connection or process writes the same file, and that handles `WriteContentionError` or `StaleDataError` from
them. Nobody who has one writer per file.

**What changed.** The guarded `UPDATE` used to run once, and a busy failure of that one statement became
`WriteContentionError` with `attempts == 1`, even when it came within a few milliseconds and SQLite's busy handler
had not waited. When the writer that won the race committed a moment later, the loser was told to retry. A caller that
passed no `expected_revision` re-read the row on that retry and wrote over the winner's change. Now, when the call
opened its own transaction, a busy failure runs the same statement again, with the same revision guard, until the
connection's `busy_timeout` has elapsed since the first attempt. A winner that committed meanwhile makes the next
attempt match no row, and the call raises `StaleDataError`. The guarded write, from its first attempt to its return
or raise, lasts under twice the `busy_timeout`. Inside a transaction you opened yourself or a
`suspend_auto_commit()` window nothing changes: one attempt, then `WriteContentionError` with `attempts == 1`.

**What you see.** In a race, the loser raises `StaleDataError` where it sometimes raised `WriteContentionError`.
`WriteContentionError` from a guarded update now means the lock stayed taken for the whole `busy_timeout`, and
`attempts` is the number of attempts made. See [Concurrency](concurrency.md#multiple-stores-one-database-file) and
[Error handling](error-handling.md).

**Behaviour change: `gc` keeps a thought a delete trigger kept, with its children, and both `gc` passes say what a
trigger refused. `CleanupResult` gains `applied_count` and `vetoed_count`.**

**Who is affected.** Databases with a `BEFORE DELETE` trigger on `thought` that refuses a delete with
`RAISE(IGNORE)`, or a `BEFORE UPDATE` trigger that refuses the TTL archive; and any caller that reads
`expired_count` from `cleanup_expired()` or the `Cleaned up N` line of `gc --expired` as the number of rows changed.

**What changed.** The archived pass of `engrava gc` deleted the edges, embeddings, actions and vectors of every
eligible thought, then the thoughts, so a thought a trigger kept lost its children and was reported as
"protected". It now deletes a thought's children only when the thought itself is deleted, and an edge only when one
of its two ends is deleted: an edge between two surviving thoughts stays. The `DELETE_THOUGHT` journal entries
cover only the rows deleted. The archived pass prints a third count, `Kept N archived thoughts because a trigger
refused the delete.`, only when it is not zero. `CleanupResult` has two new fields, both defaulting to `0`:
`applied_count` (rows actually archived or deleted) and `vetoed_count` (expired rows that still exist unchanged
because a trigger refused the archive or delete, or, under `delete`, because the pass rolled the candidate back
when a trigger refused the retirement of a REFLECTION it fed). `expired_count` keeps its meaning, the expired
candidates processed, so `expired_count >= applied_count + vetoed_count`; a candidate another connection removed
after the candidate read is in neither new count. `gc --expired` now prints `Cleaned up` with `applied_count` and a
line for `vetoed_count` when it is not zero.

**What you see.** A kept thought keeps its edges to surviving thoughts, its embedding, actions and vector. A
`gc --expired` run that used to say `Cleaned up 3` with one row refused now says `Cleaned up 2` and reports one
refused row. Exit codes are unchanged: a refusal is not an error, and a refused REFLECTION retirement in the
archived pass still exits `1`. Code that wants the number of rows changed reads `applied_count`; code that
constructs a `CleanupResult` keeps working.

**Behaviour change: `ThoughtRecord.evolve` and `ActionRecord.evolve` refuse a keyword that is not a field.**

**Who is affected.** Code that passes `evolve` a name the model does not have, usually a typo such as
`thought.evolve(essnce="x")`, or a leftover argument that was never a field.

**What changed.** `evolve` used to ignore such a name and return a copy without the change, so a typo looked like a
successful edit. It now raises `ValueError` naming every keyword that is not a field of the model, before it builds
anything, as `update_thought` already does. An input alias is not a field name. A call with valid names behaves as
before. `ReadOnlyEngrava(store)` also names what a refused store lacks: each missing member of
`EngravaReadProtocol` and, separately, a missing `suppress_access_tracking()`; the exception is still `TypeError`.

**Change: the exact NumPy vector search holds about one copy of the embeddings per query, and scores a large pool in a worker thread.**

**Who is affected.** Stores that run the default NumPy vector backend, or any search a metadata or column filter sends
to it. Nothing needs to change.

**What changed.** The scan used to hold about five times the eligible embeddings at once (a joined byte string, a
float64 matrix and full-size temporaries). It now decodes and scores the rows in chunks of about 4 MiB, each row on its
own, so a score does not depend on the other rows. A pool of 1,048,576 float32 components or more (about 4 MiB of vectors)
is scored in a worker thread, off the event loop; a smaller one is scored inline, as before. A search over 10,000
vectors of 384 dimensions peaked at 79.6 MB above its start before the change and 28.6 MB after, against 15.4 MB of
embeddings.

**What you see.** Scores agree with 0.7.2's to within 1e-12. Ids and order are the same as in 0.7.2 wherever distinct
scores are at least 1e-9 apart and the `threshold` is at least 1e-9 from every score; a row within rounding of the
`threshold` is kept or dropped by its new score, and equal scores of different vectors are exempt. Rows with identical
vectors now score identically and break their tie by id; rows that tied in 0.7.2 with different vectors can now differ
in the last digit, so their order, and which of them a `top_k` or a `threshold` keeps, can change. See [Performance](performance.md#the-brute-force-ceiling-and-how-to-pass-it).

**Behaviour change: the access buffer flushes itself at three quarters full, warns at a bounded rate and keeps the
latest `last_accessed_at`.**

**Who is affected.** Stores with access tracking on (dreaming enabled) that read more distinct thoughts between two
flushes than the buffer's cap of 10,000, and anyone who reads `last_accessed_at`.

**What changed.** A buffer holding three quarters of its cap schedules one background flush, so counts are no longer
evicted read after read; the read itself neither waits nor writes. `close()` waits for a flush in flight inside its
flush budget (see [Deployment](deployment.md#if-the-worker-never-answers)). Eviction warnings are limited to one per
60 seconds and carry the number evicted. A flush and `record_access()` set `last_accessed_at` to the later of the
stored and the new time, so it no longer moves backwards. See
[Dreaming](dreaming.md#access-tracking-the-frequency-substrate).

**Behaviour change: TTL cleanup keeps an archived row's markers and works in batches of 500.**

**Who is affected.** Code that gives an already `ARCHIVED` row an `expires_at` and relies on `cleanup_expired()` to
clear its hygiene markers; code that relies on a large `cleanup_expired()` being one transaction under one hold of
the write lock; and any reader of `UPDATE_THOUGHT` entries for TTL archival.

**What changed.** Under the `archive` strategy a row that is already `ARCHIVED` now loses only its `expires_at`
(and gains a `revision`); `archived_at_cycle` and `archived_at` stay, so hygiene garbage collection can still collect
a row it archived. A row that was not archived is archived with `NULL` markers, as before, and the library still has
no call that reclaims such rows: `engrava gc` is the bulk reclaim. When `cleanup_expired()` opens its own
transaction it now works in batches of at most 500 candidates in `thought_id` order. Each batch is one
failure-atomic unit with its journal entries, committed before the next, and the write lock is released between
batches, so another writer can land between them. A batch that fails raises, and the batches before it stay
committed. Inside your own transaction or `suspend_auto_commit()` window it is one unit as before, and a call made
while its task already holds the write lock (the cadence cleanup after a matched `upsert_by_hash()`) keeps that
lock until it returns. `now` is fixed once for the call and the result sums every batch.

**What you see.** The journal entry for such a row has its markers in the `after` image. A backlog of expired rows
no longer holds the write lock for its whole length.

**Behaviour change: journal verification reads the journal in pages of 1000.**

**Who is affected.** Callers of `verify_journal()`, `journal.verify_integrity()` and `engrava verify` on a large
journal.

**What changed.** The walk used to load every entry, with its before and after snapshots, in one read. It now reads
the highest sequence number, then walks pages of 1000 entries up to it, so memory does not grow with the journal. The
result for a journal that does not change during the walk is the same. An entry appended during the walk is past the
bound and is not checked; a journal replaced from another connection during the walk (a `restore` on a live store)
can report a mismatch, so run the verification again.

### 0.7.1 -> 0.7.2

A patch release: no schema change (`user_version` unchanged), safe to roll across workers.

**A failed rollback now quarantines the store.** When the body of a `suspend_auto_commit()` block raises, the store
rolls back the outermost transaction. If that rollback failed too, 0.7.1 released the write lock with the
transaction state unknown, and a write already waiting on the lock, or any later write, could commit the abandoned
writes together with its own. 0.7.2 quarantines the store before it releases the lock: the waiting write, and every
later operation that reaches the database through that store, raises `ConnectionQuarantinedError` (`close()` catches it
from its flush); a call that
returns without touching the database, such as `search_fts()` with an empty query, returns as before. The body's
exception still reaches the caller, with the rollback error as its `__cause__`. If the rollback was cancelled, the
cancellation propagates instead. A rollback that succeeds behaves as before.

**What to do.** Handle it as the other quarantine causes: close the store, open a new one, and inspect durable
state before you repeat any write. See [Error handling](error-handling.md#transaction-context-behavior).

**Re-deriving a thought no longer leaves the database locked.** With a derived-record producer configured, a
derivation that found its derived thought, or its provenance edge, already stored left the transaction it had
opened still open in 0.7.1. That happened when `derive_existing()` ran again on a thought, and when a new thought's
producer returned content already stored without a provenance edge. The store then held SQLite's write lock until
its next commit, and writes from other connections failed with `database is locked`. 0.7.2 closes that transaction
with a rollback; a transaction the caller already holds is left as it was. Stores without a producer are not
affected.

**numpy is no longer capped below 2.3.** No numpy below 2.3.2 ships a wheel for Python 3.14, so on 3.14 the cap
made every install compile numpy from source. Without the cap, an upgrade on any Python version may also move
numpy to 2.3 or later. The floor, 1.26.0, is unchanged, and a pin your own project sets still applies. For
development, the `dev` extra now needs mypy 2.4.0 or later and declares httpx itself.

**Python 3.14** is tested in CI and listed in the package classifiers. `requires-python` is unchanged.

### 0.7.0 -> 0.7.1

A patch release: no schema change (`user_version` unchanged), safe to roll across workers. Every change below is a
defect fix, but each one changes what some caller sees.

**Breaking change for MindQL extension authors: a custom command's handler no
longer receives the live connection.** `MindQLExtension.handler`'s first
argument used to be the raw `aiosqlite.Connection` the store runs on, which
let a handler run any SQL through it (including writes, DDL, and `PRAGMA`)
through what was documented as a read-only query language. The handler now
receives a `ReadOnlyAccessor` wrapping that connection: its only capability is
`execute()`, which accepts a single `SELECT` statement (the same guard the
`SELECT` passthrough already enforced) and returns a restricted cursor
(`fetchone`, `fetchall`, `fetchmany`, async iteration, and `description`: no
`execute()`-family method, no `connection`). A handler that only reads
through a single parameterised `SELECT` (the shape every documented example
already used) works unchanged; a handler that wrote through the connection
it used to receive now raises `MindQLParseError` (for anything that is not a
`SELECT`) or `AttributeError` (for a write attempted through the returned
cursor, which carries no `execute()`-family method either). No schema
migration is involved. See [Extensions](extensions.md) and
[Extension hooks](extension-hooks.md#3-custom-mindql-verb) for the updated
handler contract, and [MindQL](mindql.md#extension-commands) for the
accessor's read-only guarantee.

**Behaviour change: MindQL's `WHERE` parser rejects two shapes it used to run.**
- A leading, trailing or doubled `AND` (`FIND ... WHERE source = x AND`) used to be dropped silently, so the query
  ran without it. It now raises `MindQLParseError`.
- A `WHERE` nested more than 256 parentheses deep now raises `MindQLParseError`. Before, such a query parsed up to
  Python's recursion limit, and deeper input raised `RecursionError`.

Also in this release:
- `AND` and `OR` are recognised only as whole words outside a quoted value. A value ending in one, followed by a
  boolean operator, used to fail to parse: `source = vendor OR priority = 1`. It now parses.
- A quoted value that contains `AND` or `ORDER BY` is read as a value, not as grammar.
- A doubled quote inside a single-quoted value is one literal quote, SQL-style. `source = 'O''Brien'` used to match
  the raw text `'O''Brien'` and now matches `O'Brien`. The same value inside an `IN (...)` list used to raise, and
  now parses.

See [MindQL](mindql.md).

**The `SELECT` passthrough's single-statement check reads SQL the way SQLite does.** It used to reject any `;`
left after blanking single-quoted literals. A `SELECT` with a `;` inside a comment or a quoted identifier is now
accepted, and the one statement may be followed by `;`, whitespace and comments. A second statement hidden behind a
quote inside a comment, which the old check let through, is now refused. The same check guards an extension
handler's `ReadOnlyAccessor.execute()`.

**`EngravaManager` can build fully configured stores.** It used to give each service's store only the PRAGMAs,
the embedding provider and the vector backend, so the journal, TTL, metrics, extension manifests, access tracking,
hygiene policy, derive gates, dreaming, hooks and `require_embedding` never reached a manager-built store. Two new
optional keywords fix this: `base_config` applies a full `EngravaConfig` to every store the manager builds, and
`embedding_provider_factory` supplies a caller-built provider per service. `EngravaManager.from_config()` also
accepts a full `EngravaConfig`. Without `base_config`, the manager wires a store as before. A store it builds
with neither `base_config` nor `default_search` has no `SearchConfig`, so the recency default change below reaches
it too; with `base_config`, a store takes `base_config.search`. The CLI's `snapshot` and
`restore` commands now pass the loaded configuration to the manager as `base_config`. See
[Configuration](configuration.md) and [Deployment](deployment.md).

**`top_k` above the per-arm pool returns a full page.** `fts_top_k` and `vector_top_k` used to cap each arm's
candidates below `top_k`, so `search_hybrid()`, and `recall()` through it, returned fewer results than matched once
`top_k` passed the pool size (50 by default). Each arm's pool is now at least `top_k`. A `top_k` at or below the
pool is unaffected.

**The VS Code MCP example loads as shipped.** `examples/mcp-client-config.vscode.json` nested its servers under an
`mcp` key, which `.vscode/mcp.json` does not read. It now holds the `servers` object at the top level, with
`"type": "stdio"`. See [Examples](../examples/README.md).

**Behaviour change: `engrava gc` keeps pinned and protected-priority archived
rows by default, instead of deleting every `ARCHIVED` row unconditionally.**
No schema migration is involved.

**Who is affected.** Anyone who runs `engrava gc` (with or without
`--expired`) against a store that pins thoughts, or configures
`hygiene_policy.protected_priorities`, and expects every `ARCHIVED` row to be
removed. `gc` now deletes only `ARCHIVED` rows that are neither `pinned` nor at
a protected priority (`P1` unless `--config` names an `engrava.yaml` with a
different `hygiene_policy.protected_priorities`), and reports how many it kept
for that reason. Pass `--include-pinned` to restore the previous unconditional
behaviour. `--dry-run` reports both the would-delete and would-keep counts.
See [Data lifecycle: Running cleanup](data-lifecycle.md#running-cleanup).

**Also in this release:** `gc --expired`'s TTL pass (`cleanup_expired()`,
reached directly, through the TTL cadence, or through `gc --expired`) now
skips a `pinned` row regardless of an expired TTL, so a store-wide default TTL
no longer overrides pinning. A skipped row is counted in the new
`CleanupResult.pinned_kept_count` field instead of `expired_count`; it is `0`
whenever nothing pinned is past its TTL, and existing keyword construction of
`CleanupResult` is unaffected. A protected-priority row is **not** exempt from
TTL and still expires. When
`--config` names an `engrava.yaml` with `journal.enabled: true`, `gc` (both the
archived-collection pass and the `--expired` TTL pass) now also journals what
it deletes or archives, where it previously journaled nothing regardless of
that setting: see [Audit Trail](audit-trail.md#what-gets-recorded). The
orphan-REFLECTION sweep that runs during dreaming consolidation and before
Memory Hygiene's own GC stage now also respects pinning and protected
priorities, and retires a dreaming-sourced REFLECTION whose entire source cluster was
hard-deleted (previously it stayed `ACTIVE` indefinitely in that case): see
[Dreaming: Orphan sweep](dreaming.md#orphan-sweep). No public method
signature changed.

**Behaviour change: a directly constructed store (no `SearchConfig`) now
resolves an omitted `recency_weight` to `0.1`, not `0.0`.** No schema
migration is involved.

**Who is affected.** Anyone who calls `search_hybrid()` (directly, or
through `recall()`, which never passes an explicit `recency_weight` of its
own) with a recency reference (a cognitive cycle, `current_cycle` explicit
or via `cycle_provider`, or a transaction-time `recency_now`) on a store
built `SqliteEngravaCore(conn, ...)` with no `search_config` argument (which includes a store
`EngravaManager` builds with neither `base_config` nor `default_search`) and
(for a direct `search_hybrid()` call) does not pass an explicit
`recency_weight`. That one construction path used to carry
its own literal (`0.0`) for this default; every other path (a default
`SearchConfig()`, an explicit `SearchConfig(...)`, or `from_config` with no
override) already resolved it to `0.1`. An explicit per-call
`recency_weight` to `search_hybrid()` still wins, exactly as before. So does
an explicit `SearchConfig` you built with a different value for that same
setting. `search_reflections_only()` is **not** affected: it takes no
per-call `recency_weight` and consults no `cycle_provider`, and its own
recency fallback already resolved to `0.1` before this release.

**What changed.** The two defaults disagreed with each other and with the
documented default (see [Hybrid Search](search.md#signal-model)). Now every
construction path reads this weight from the same place (`SearchConfig`'s
own field default), so an omitted `search:` YAML section and `search: {}`
resolve identically too. Because recency is active whenever a
recency reference is present **and** the resolved weight is above `0.0`, a
direct-constructor store that calls `search_hybrid()` (or `recall()`) with
`current_cycle`, a `cycle_provider` or `recency_now` now activates the recency signal where it previously
stayed silent, which can reorder results and change the raw scores
`HybridSearchResult` reports: the same two kinds of effect
[the 0.6 to 0.7 fallback-path change](#06---07) below describes, from the
opposite direction (recency turning on instead of off).

**What to do.** If you relied on a direct-constructor store ranking without
recency by default, pass `recency_weight=0.0` per call to `search_hybrid()`
(`recall()` has no such per-call override) or construct with
`search_config=SearchConfig(default_recency_weight=0.0)` (or the equivalent
`default_recency_weight: 0.0` in `from_config`'s `search:` section) to keep
the previous ranking on either method.

### 0.6 -> 0.7

**Behaviour change: the dreaming clustering cohesion gate now computes a
true cosine similarity instead of a raw dot product.** No schema migration
is involved.

**Who is affected.** Anyone running the dreaming consolidation loop with
`gates.cluster_quality_enabled` on. Two populations, executed separately:

- Any provider whose vectors are not close to unit length:
  `HuggingFaceProvider`, `OllamaProvider`, `OpenAICompatibleProvider`, and
  `CallbackProvider` all return whatever magnitude the remote model or
  user callback produces, and the score can move by a large, provider-
  and pair-dependent amount (see the disagreement case below, an old
  score of `1.5` dropping to a true cosine of `~0.29`).
- `SentenceTransformerProvider` output, and any other already-near-unit
  vector, is not exempt: it moves too, by a smaller amount that is still
  not negligible. Executed: a pair whose components were originally
  rounded to `float32` precision (`0.6000000238418579`,
  `0.800000011920929` against `[1.0, 0.0]`, the value a `[0.6, 0.8]`
  direction normalises to in single precision, once that native
  `float32` output is widened to Python's `float`) scores
  `0.6000000238418579` under the old raw-dot-
  product formula and `0.6000000095367428` here, a difference of about
  `1.4e-8`. That is roughly a hundred million times the size of a single
  `float64` rounding step, because the source of the discrepancy is not
  `float64` rounding at all: it is the residual imprecision the vector
  already carried from being rounded to `float32` before this function
  ever sees it, which only becomes visible once the norm is recomputed
  in double precision. A `cluster_quality_cohesion_threshold` set
  anywhere in `(0.6000000095367428, 0.6000000238418579)` (not only a
  value sitting exactly on one of the two scores) flips this specific
  pair's contribution.

**What changed.** `cluster_cohesion_score()` (backing the
`is_low_cohesion` gate and its `cluster_quality_cohesion_threshold`) used
to compute the mean pairwise **dot product** of member embeddings,
documented as a cosine similarity on the assumption that every provider's
vectors are L2-normalised. That assumption held for one shipped provider
and not the others, so for the rest the gate's score varied with vector
magnitude, not just direction: two members embedded by the same provider
could look "more cohesive" than another pair purely because that provider
happened to produce longer vectors for them, independent of topical
similarity. The gate now divides by both vectors' norms
(`dot(a, b) / (||a|| * ||b||)`), which approximates the cosine similarity
the documentation and the gate's name have always claimed, for every
provider: see below for where floating-point arithmetic, not any
provider's magnitude, still keeps this from being exact.

**Where the fix lives, and why.** Normalisation was added at the gate
(`_pairwise_cosine_similarity`, in
`engrava/extensions/dreaming_cluster_quality.py`), not at the embedding
provider boundary. Normalising at the boundary would change what every
other consumer of a provider's vectors sees (vector-index storage, dedup
similarity, any future direct dot-product caller) for a fix scoped to one
gate; normalising only inside the gate keeps every other embedding
consumer byte-identical to before.

**Zero-length vectors.** A zero vector has no direction, so its cosine
with anything is undefined. `_pairwise_cosine_similarity` returns `0.0`
for that pair, deliberately, rather than raising or guessing a value: the
conservative choice for a *cohesion* gate, since a zero vector normally
signals an embedding failure or empty input, and treating it as similar to
anything would let a broken vector prop up a cluster's score. This is not
an observable behaviour change by itself: the old raw-dot-product formula
already produced `0.0` for any pair involving a zero vector too, since a
dot product against the zero vector is trivially zero regardless of the
other vector's direction. What changes is that this is now a stated
policy rather than an accident of the arithmetic: if a future change
altered how the non-zero-vector case is computed, the zero-vector case
would no longer coincidentally agree with it unless someone remembered
this paragraph.

**Non-finite and overflowing input can now land a cluster on the other
side of the gate: executed, two directions.** Neither direction was
designed; both are accidents of the arithmetic, on the old formula and
the new one alike, and this release does not attempt to make either side
"correct." That is a separate, filed decision. It only documents what
actually happens.

- A member vector containing `nan` or `inf`, paired with a member vector
  whose own norm is exactly (or underflows to) zero, now scores `0.0`
  instead of `nan`. Executed: `[nan]` paired with `[0.0]` scored `nan`
  under the old raw-dot-product formula (`nan * 0.0` is `nan`) and
  scores `0.0` here: the zero-norm check on the *other*, genuinely-zero
  vector fires before the `nan` in the first vector is ever examined.
  `[inf]` paired with `[0.0]` does the same, for the same reason (`inf *
  0.0` is also `nan`). Because `nan < cohesion_threshold` is `False` but
  `0.0 < cohesion_threshold` is `True` for the default `0.40`, a cluster
  containing this pair moves from **admitted** (old formula) to **rejected**
  (this release).
- An anti-parallel pair whose magnitudes overflow `float64` now scores
  `nan` instead of a signed infinity. Executed: `[1e200]` paired with
  `[-1e200]` scored `-inf` under the old raw-dot-product formula
  (`1e200 * -1e200` overflows to `-inf` directly), correctly rejected,
  since `-inf` is below any threshold, and scores `nan` here, because
  both norms overflow to `inf` and `-inf / inf` is `nan`. Because `nan <
  cohesion_threshold` is `False`, this cluster moves from **rejected**
  (old formula) to **admitted** (this release), the opposite direction from
  the case above.
- Not every overflowing pair changes: an orthogonal pair whose components
  also overflow (`[1e200, 0.0]` against `[0.0, 1e200]`) scores `0.0`
  under both formulas (the dot product itself is `0.0`, so the division
  is `0.0 / inf`, not `inf / inf`) and stays rejected either way.

**Your `cluster_quality_cohesion_threshold` was tuned against a different
function, on every provider: check which direction before assuming a
regression, even on `SentenceTransformerProvider`.** The default (`0.40`)
was calibrated on `SentenceTransformerProvider` output; the executed
`float32`-precision case above (a `~1.4e-8` shift) shows that provider is
not exempt, though the shift there is far smaller than on a
non-normalising provider. For a provider whose vectors are not close to
unit length, the relationship between the old score and the new one is
exact: `raw_dot_product = ||a|| * ||b|| * true_cosine`. That means
the direction of the shift for any one pair depends on **both** the
product of that pair's norms and the **sign of its cosine**, not on the
norm product alone, so different pairs in the same corpus, under the same
provider, can move in opposite directions:

- `||a|| * ||b|| > 1` (common for a model whose native output is not
  scaled to unit length) **with a positive cosine**: the old score reads
  higher than the true cosine: reported cohesion **drops** after the
  upgrade (the executed disagreement case below is exactly this shape: an
  old score of `1.5`, outside the `[-1, 1]` range a cosine can even take,
  drops to a true cosine of `~0.29`).
- `||a|| * ||b|| > 1` **with a negative cosine**: the old score reads
  lower (more negative) than the true cosine: reported cohesion
  **rises** after the upgrade.
- `||a|| * ||b|| < 1` **with a positive cosine**: the old score reads
  lower than the true cosine: reported cohesion **rises** after the
  upgrade.
- `||a|| * ||b|| < 1` **with a negative cosine**: the old score reads
  higher (less negative) than the true cosine: reported cohesion
  **drops** after the upgrade. (Executed: `[0.5, 0]` paired with
  `[-0.5, 0]`, norm product `0.25 < 1`, old score `-0.25`, new score
  `-1.0`: cohesion drops, not rises, because the pair is negatively
  correlated; norm product alone would have predicted a rise.)

A single corpus commonly contains both positively- and negatively-
correlated pairs, so it can move in both directions at once under one
provider. Computing your provider's typical vector norms tells you which
norm-product regime you are in, but not which way any given pair's score
moves: that also needs the sign of its cosine, which is exactly what
this change starts to account for.

**What to do.** Re-run your cohesion threshold calibration against the
new score on a representative sample of your own clusters, whichever
provider you are on. On `SentenceTransformerProvider` the shift is small
(the executed case above moves a `0.6`-ish score by `~1.4e-8`) but not
zero, so a threshold that happens to sit within that gap can flip; on a
non-normalising provider the shift can be much larger and does not have
a single expected direction: do not infer one from typical norms alone,
since pairs in your corpus can move oppositely (see above). Separately,
if any of your embeddings can be `nan`, `inf`, or large enough to
overflow `float64` when squared, review the non-finite/overflowing
section above: this release can flip a cluster from admitted to rejected
or the reverse for those specific input shapes, independent of your
provider's typical magnitude.

**Breaking behaviour change: a resolved recency weight of zero now fully
disables cognitive-cycle recency, including on the query-less fallback path.**
No schema migration is involved.

**Who is affected.** Two conditions, both required: the resolved
`recency_weight` is `0.0`, **and** a cognitive-cycle reference is present: an
explicit `current_cycle`, or one resolved through a configured
`cycle_provider`. The resolved weight is `0.0` in three cases: an explicit
`recency_weight=0.0`; a directly constructed `SqliteEngravaCore` with no
`SearchConfig` at all, which resolves an *omitted* `recency_weight` to `0.0`:
those callers are affected without ever passing the argument, so do not rule
yourself out just because your code never mentions `recency_weight`; or a
supplied `SearchConfig` whose `default_recency_weight` is `0.0`. (A default
`SearchConfig()` and `from_config` with no override both resolve to `0.1`, not
`0.0`: only construction with no `SearchConfig` object at all defaults to
`0.0`, which is exactly why an omitted argument can mean "off" on one
construction path and "on" on another.) Within that population, the change
is on the *fallback* path: FTS inactive or skipped, and vector search
inactive, for that particular query. **Two separate things change there, on
two separate conditions, and they are not the same population:** result
*order* changes only on a store where another signal is also active
(commonly `priority_weight`, which defaults to `0.05`); the raw per-row
*score* `HybridSearchResult` reports changes regardless of whether any other
signal is active at all: see the executed, zero-other-signal case below.

**Who is not affected: `recency_now` callers, on both counts, executed.**
If you use `recency_now` (transaction-time recency) instead of
`current_cycle`, this change does not reach you: order or score. Executed
directly with identical inputs: the `transaction_now` path returns the same
scores in the same order on 0.6.x and 0.7. A resolved weight of `0.0` with no cognitive-cycle reference
present at all (no explicit `current_cycle`, no configured `cycle_provider`)
was likewise already a no-op on both versions: there is no reference for
the cycle-decayed score to gate.

**What changed.** On 0.6.x, a resolved `recency_weight` of `0.0` correctly
kept `'recency'` out of `HybridSearchResult.backends_used`, but the fallback
path still computed a cycle-decayed score for each row (when a cognitive-cycle
reference was present) and used it as that row's score ahead of the sort: the
weight gated the label, not the number. On 0.7, the cognitive-cycle axis is
genuinely inert whenever the resolved weight is `0.0`: every row on this
path gets a flat `0.0` *recency contribution* to its score, matching the
transaction-time axis, which was already correct on 0.6.x. The row's
*total* score is this flat `0.0` only when nothing else contributes to it:
see the split below for what happens when another signal, such as priority,
is also active.

**Why this can reorder results, not just shrink a score.** The fallback path
adds every active signal's contribution and re-sorts. With the recency term no
longer contributing anything, whichever row has the higher priority boost can
now win outright: previously, a fresh-but-low-priority row could still beat a
stale-but-high-priority one on the strength of an undecayed recency score that
a resolved weight of `0.0` was supposed to have turned off.

Concrete example, on defaults (`current_cycle=100`, `recency_half_life=50`,
`priority_weight=0.05`), with the recency weight resolved to `0.0`:

| Row | 0.6.x score (leaked recency) | 0.7 score (fixed) |
|---|---|---|
| fresh, `Priority.P4` (`updated_cycle=100`) | `1.0` (**won**) | `0.0` |
| stale, `Priority.P2` (`updated_cycle=0`) | `0.85` | `0.6` (**wins now**) |

**The scores themselves change even with no other signal active at all:
order does not, but a reader who trusts the number is still affected.**
Executed directly (`priority_weight=0.0` too, so nothing else contributes):
the same two rows above, with every other weight at `0.0`, score `[1.0,
0.25]` on 0.6.x and `[0.0, 0.0]` on 0.7: the raw, un-weighted cycle-decayed
value the fallback path used to return as each row's score, unconditionally,
whenever a cognitive-cycle reference was present. Order is unchanged (both
rows keep the same relative position: `1.0`/`0.25` and `0.0`/`0.0` both rank
the fresher row first), so a caller that only reads relative order is
unaffected here; a caller that reads, thresholds on, or logs the actual
`HybridSearchResult` score is affected even with every other signal off,
because `1.0` and `0.25` are not `0.0` and `0.0`.

**What to do.** If your recency weight resolves to `0.0` (by omitting
`recency_weight` on a directly constructed store, by passing it explicitly, or
through a zero `SearchConfig.default_recency_weight`) **and** you also supply
a cognitive-cycle reference (an explicit `current_cycle`, or a configured
`cycle_provider`): re-check result *order* after upgrading on any query that
has heterogeneous thought priorities, another signal active, and falls
through to the FTS-inactive/vector-inactive fallback path: it may now favor
priority where it previously favored an unintended recency leak. Separately,
and regardless of whether another signal is active: re-check any code that
reads, thresholds on, or logs the raw fallback-path score itself. On 0.7 the
*recency contribution* to that score is always exactly `0.0` where it used
to leak a cycle-decayed value, but the score's *total* only drops to `0.0`
when nothing else contributes to it (no other active signal, as above);
otherwise the total keeps whatever other contribution was already part of
it, unchanged, as the `0.85` to `0.6` stale row in the table shows: its
recency term went to `0.0`, its `0.6` priority contribution did not move.
If you actually want cycle-decayed ranking, give the resolved
`recency_weight` a positive value instead of relying on the previous
behavior. If you use `recency_now` instead of `current_cycle`, none of this
applies to you.

**Typed break: `EngravaMetrics.schema_version` moves from `Literal[1]` to
`Literal[2]`.** No *database* migration is involved: this is the metrics
snapshot value-object returned by `await store.metrics()`, not the SQLite
core schema (`PRAGMA user_version`), which is unaffected by this change.

**Why the version moved.** `EngravaMetrics` gained a new field, `measured:
bool`, so a caller can tell a genuinely empty, measured store apart from the
zero-filled placeholder `metrics()` returns when `MetricsConfig.enabled` is
`False`. Nothing else in the snapshot stated that either way: `storage.db_bytes`
reads `0` for a disabled store and for a measured in-memory one, and
`search_latency.sample_count` reads `0` for a disabled store and for a
measured store that has served no searches: see
[Observability: Configuration](observability.md#configuration) for the
measured numbers behind both. Adding a field is a shape change, so the version
moves with it.

**Who is affected.** This reaches more callers than the `Literal` type alone
suggests:

- Code that pattern-matches or asserts on `schema_version == 1` (or the
  `Literal[1]` annotation itself) breaks at type-check time or at runtime,
  whichever it does.
- Code that **persists** a serialized `EngravaMetrics` snapshot (to a file,
  a message queue, a metrics store's own history) and later deserializes it
  expecting exactly the old field set is affected too, even though it never
  wrote or checked `schema_version` itself: a snapshot written before this
  upgrade has no `measured` key, and a snapshot written after does.
- A script that only shells out to `engrava info` (or `engrava --format json
  info`) and parses its output is affected too, even though it never imports
  `engrava` or the `EngravaMetrics` type at all: the CLI's JSON gains the
  `measured` key right along with the library object. Its `schema_version`
  key does **not** simply move to `2` the same way: this release removes
  that key outright; see the next break below for what replaces it.
- Code that only reads individual fields (`m.thoughts.total`, `m.storage.db_bytes`,
  etc.) without inspecting `schema_version` is unaffected.
- A **subclass of `EngravaMetrics`** that appends its own field (nothing in
  the public API prevents this; the class is not sealed) shifts that field
  one slot further out in its own positional order. A positional call built
  against the subclass's previous field count now silently binds its last
  argument to the new `measured` instead of the subclass's own field, with no
  error either way.
- A **keyword-based reconstructor or copy adapter**: code that rebuilds an
  `EngravaMetrics` from the six previously-named fields it knows about
  (`EngravaMetrics(schema_version=..., snapshot_timestamp=..., thoughts=...,
  edges=..., storage=..., search_latency=...)`) now silently produces
  `measured=False` on every rebuilt copy, including one built from a snapshot
  that was itself genuinely measured. Any such adapter that is meant to
  preserve a real measurement must be updated to carry `measured` through
  explicitly.
- A **whole-object validator** that checks `asdict(snapshot)` against an
  expected key set (e.g. `assert set(asdict(m)) == {...}`) now rejects every
  snapshot over the unexpected `measured` key: without persisting anything,
  constructing positionally, checking `schema_version`, or going through the
  CLI, so this is not the same population as any bullet above or below.

**What to do.** Update any `Literal[1]` annotation or `schema_version == 1`
check to `2`. If you persist snapshots, branch on `schema_version` (or on the
presence of the `measured` key) when reading old records back, and prefer
checking `measured` over trusting an all-zero snapshot as a real reading:
see [Observability: Configuration](observability.md#configuration). If you
parse `engrava --format json info` output in a script, update it too: it
gains the new `measured` key and, separately, its `schema_version` key is
gone; see the next break for what replaces it. Also
review any consumer that constructs `EngravaMetrics` positionally (directly
or through a subclass), depends on its field order, rebuilds one from named
keywords, validates its key set, or unpacks `**asdict(snapshot)` into a
function typed for the old field set: that last case raises an
unexpected-keyword error immediately rather than persisting or silently
accepting anything, so it is not the same population as the bullets above.

**Typed break: `engrava --format json info` loses its `schema_version` key.**
`info` used to build its JSON output from `**asdict(metrics)`, so this key
was always `EngravaMetrics.schema_version` (the metrics snapshot's own
shape version), never the database's. An operator reading `Schema version:`
in the text output, or `schema_version` in the JSON, had every reason to
read it as the database's `PRAGMA user_version`; it was not. This release
fixes that instead of carrying it forward with a new `measured` key
alongside it.

**What changed.** `engrava --format json info` now reports
`metrics_schema_version` (what `schema_version` used to mean) and
`database_schema_version` (the database's stamped `user_version`, the same
number [Schema-version checks](cli.md#schema-version-checks) gates on) as two
separate keys; `schema_version` itself is gone. The text output's `Schema
version:` line is now `Metrics schema version: 2 (database schema version:
21)`: both numbers named and shown, never one number under an ambiguous
label.

**Who is affected.** Any script that parses `engrava --format json info` and
reads `data["schema_version"]` breaks with a `KeyError` immediately, which is
the least-bad failure mode here: it fails loudly rather than silently
comparing a metrics-snapshot version against a database-version expectation
(or vice versa). A script that only greps the text output for `Schema
version:` also breaks, now finding `Metrics schema version:` instead. Code
that reads other `info` fields (`thoughts`, `edges`, `storage`,
`search_latency`, `measured`, `db_path`) is unaffected.

**What to do.** Update `data["schema_version"]` to `data["metrics_schema_version"]`
if that is what you meant, or to `data["database_schema_version"]` if you were
actually trying to read the database's own schema version, which is the
version [`engrava migrate`](cli.md#migrate) acts on, not the metrics
snapshot's. Update any text-output grep for `Schema version:` to `Metrics
schema version:`.

**New exception types: `WriteContentionError` and `WriteLockTimeoutError`.**
Neither class existed on 0.6.0; both are new `EngravaError` subclasses,
exported from the package root. No schema change is involved.

**Who is affected.** Anyone whose exception handling names specific engrava
exception types around one of the guarded write paths under real
concurrency, **including a caller that also has a broader `EngravaError`
(or bare `except Exception`) handler in the same `try`**, since which
handler actually runs depends on clause **order**, not on which one is more
specific (see below). The two new types fire in different circumstances and
are not interchangeable:

- `WriteContentionError` comes from two places. The first is the dedup
  probe-and-insert window: `create_thought(deduplicate=True)`, `get_or_create`, `upsert_by_hash`, and
  `bulk_store(deduplicate=True)` per row: sharing the same internal
  dedup-insert path `create_thought(deduplicate=True)` uses, not a call to
  the public `create_thought()` itself: a caller branching on the error's
  `operation` field sees `"create_thought"` from `bulk_store` too (that
  shared path's fixed label), never `"bulk_store"`. `bulk_store`'s whole batch runs
  inside one transaction, so only its *first* row opens this window; every
  later row in the same batch shares the window the first row already holds
  rather than opening its own. It is raised only after `PRAGMA busy_timeout`
  has already waited out ordinary contention on a `BEGIN IMMEDIATE` attempt
  *and* the store's own bounded retries with backoff are exhausted, so it
  signals genuine, sustained cross-connection contention, not a transient
  collision. On 0.6.x the same contention could instead produce a duplicate
  row (two connections both probing the content hash, both missing, and both
  inserting) or leak a raw `sqlite3.OperationalError` (a class outside the
  `EngravaError` hierarchy) depending on timing. The second is the four
  revision-guarded updates (`update_thought`, `restore_thought`, `update_edge`,
  `update_action`): in 0.7 their guarded `UPDATE` makes one attempt and turns a
  busy error into `WriteContentionError`. 0.8.0 changes this; see the
  0.7.2 -> 0.8.0 section.
- `WriteLockTimeoutError` is broader: it comes from the task-reentrant write
  lock now held across every guarded write path's read-validate-write-commit
  span, not only the four dedup methods above. It usually means a task was
  spawned and awaited from inside another task's own `suspend_auto_commit()`
  window (an out-of-contract deadlock this now ends by raising rather than
  hanging forever), but it can also mean the acquire-timeout bound is
  configured too small for a genuinely slow embedding provider, since
  `bulk_store`'s batch embedding call holds the lock for the whole,
  network-bound round trip. The two causes are not distinguishable from the
  exception alone.

**Who is not affected.** A store never used from more than one task or
connection at a time never exercises `WriteContentionError`'s path: that
one requires genuine cross-connection contention. `WriteLockTimeoutError` is
not fully excluded by single-task use: `write_lock_acquire_timeout_seconds`
takes no validation, and with a non-positive configured value (`0`, or
negative) a task that does not already hold the write lock raises it
immediately, even with nothing else contending. A task that already holds the
lock re-enters it without waiting, so its call proceeds. See the
`flush_access_buffer()` reproduction later in this section for measured
numbers. A default or positive timeout does not raise it for a single task
on a single connection.

**The population that matters most here has two shapes, and the fix differs
by shape.** Before this release, sustained dedup contention surfaced as a
raw `sqlite3.OperationalError`, a class **outside** the `EngravaError`
hierarchy. A caller retrying on that specific type (`except
sqlite3.OperationalError: retry()` around one of the four methods above)
was catching and retrying it directly.

- **A caller with *only* that `sqlite3.OperationalError` handler, and no
  broader `except EngravaError` or bare `except Exception` anywhere in the
  same `try`:** the retry stops firing, because the store now retries
  internally first and raises the unrelated-hierarchy `WriteContentionError`
  instead, and nothing in this caller's `try` matches it. This population's
  contention failure now propagates uncaught.
- **A caller with *both* a broader handler (`except EngravaError` or a bare
  `except Exception`) and the `sqlite3.OperationalError` retry handler:**
  Python tries `except` clauses in the order they are written and runs the
  *first* one that matches, not the most specific one.
  `WriteContentionError` **is** both an `EngravaError` and an `Exception`,
  so whichever broader clause is written first intercepts it before the
  `sqlite3.OperationalError` clause below is ever reached. The retry does
  not raise and does not run uncaught: it silently never runs at all, and
  whatever the broader handler does runs in its place. **This is the case
  our own advice, followed literally, would still leave broken if
  incomplete:** adding a `WriteContentionError` handler after an existing
  broader one changes nothing, because the earlier, broader clause still
  matches first, regardless of whether that broader clause names
  `EngravaError` or is a bare `except Exception`.

**What changed.** The dedup window now opens with `BEGIN IMMEDIATE` instead
of an implicit deferred transaction, so cross-connection contention surfaces
at the window's start rather than mid-transaction or not at all; and every
guarded write path now serialises across tasks on one lock per store
instance, with a bounded wait rather than an unbounded one.

**What to do.** Add an `except WriteContentionError:` handler around the
four methods above to retry contention, and **place it before any broader
handler in the same `try` that could match it: a named `except
EngravaError`, or a bare `except Exception`.** Python runs the first
`except` clause that matches, not the most specific one, and
`WriteContentionError` is both an `EngravaError` and an `Exception`; either
one, written earlier, intercepts it and makes a later, more specific clause
dead code: there is no handler shape for which position stops mattering.
Separately: an existing `except sqlite3.OperationalError:` handler left
exactly where it is does not need reordering relative to a broader handler:
it no longer matches this failure at all (`WriteContentionError` is not a
`sqlite3.OperationalError`), so it now falls through to whatever broader
handler is present, in either order. Retrying on `WriteContentionError` is
safe outright: the transaction never started, so nothing was read or
written under it. A `WriteLockTimeoutError` from a store with a slow
embedding provider and large batches may just need a higher
`write_lock_acquire_timeout_seconds`; one from anywhere else is worth
checking for a task spawned and awaited from inside a `suspend_auto_commit()`
window on the same store instance: see
[Concurrency](concurrency.md#a-deadlock-this-store-cannot-resolve-raises-it-does-not-hang).

**A different task's write no longer joins an open `suspend_auto_commit()`
window.** On 0.6.x the window belonged to the store instance, not to the task
that opened it: a write issued by any task while it was open joined its
transaction, a rollback of the window discarded that write too, and the task
that issued it was never told. On 0.7 `suspend_auto_commit()` holds the write
lock for its whole duration, so a different task's guarded write waits until
the window has closed and then commits or rolls back on its own. The same lock
keeps a different task's write out of the dedup probe-and-row window, which it
would otherwise join in the same way. See
[Concurrency](concurrency.md#suspend_auto_commit-is-a-real-exclusive-window).

**Guarded writes of different tasks no longer interleave.** On 0.6.x a
different task's whole operation could land between one guarded call's read and
its write. On 0.7 it cannot start until the first call's write lock is
released, so a second task's read inside `update_thought()`,
`restore_thought()`, `update_edge()` or `update_action()` observes the first
task's committed result, a competing cycle stamp no longer rejects an unrelated
edit merely because the two calls' reads and writes straddled each other, and a
lifecycle transition is validated against what the most recently completed call
left behind.

**Overriding `create_thought()` no longer runs on three insert paths: override
`prepare_thought_for_insert()` for that instead.** No schema change.

**What a 0.6 user gets.** On `0.6.x`, `get_or_create()`'s and
`upsert_by_hash()`'s miss branch, and each item in `bulk_store()`'s insert
loop, all called the virtual `self.create_thought(...)`, so an override
sitting on top of the public method ran on all three as well as on direct
calls. Other paths that write a thought row, such as derived-record children,
never called it. On the released
`0.7.0`, none of the three do: `get_or_create()` / `upsert_by_hash()`'s miss
branch and `bulk_store()`'s per-item insert all reach internal primitives
directly, never the public `create_thought()` method, so a `create_thought()`
override now runs **only** on a direct `create_thought()` call (or through
`remember()`, which makes one). A hit on `get_or_create()`
was already routed through `_increment_confirmation()`, not `create_thought()`,
on `0.6.x`, so it is not affected;
`upsert_by_hash()`'s hit branch calls the separately-overridable
`update_thought()` instead when a mutable field differs, under locks that
override can't safely nest into:
  see [Concurrency](concurrency.md#busy-timeout) and
[Extension hooks section 1B.3](extension-hooks.md#1b3-a-pre-existing-restriction-update_thought-on-upsert_by_hashs-hit-branch)
for what that means for an `update_thought` override. The decisive probe, which
`0.7.0` adds together with the pre-insert seam, reaches the same hit branch, so
an `update_thought` override can also be called from there.

**What to do.** Move validation or persisted enrichment out of a
`create_thought()` override and into `prepare_thought_for_insert()`, the one
override point that covers `create_thought`, `get_or_create`, `upsert_by_hash`,
`bulk_store` and `remember` uniformly, running before the decisive duplicate
probe and any row write (not before *any* probe: `get_or_create()` /
`upsert_by_hash()` run their own exploratory probe first), with no lock this
call itself holds. See
[Extension hooks section 1B](extension-hooks.md#1b-pre-insert-preparation-seam) for
the full contract, including its exact invocation count per entry point (a
stable `get_or_create()` / `upsert_by_hash()` hit costs zero seam calls,
consistent with it never having called `create_thought()` on `0.6.x` either).
Keep only one canonical implementation: retaining both an old
`create_thought()` override and the new seam risks running your logic twice
on a direct `create_thought()` call.

**A direct `create_thought(deduplicate=True)` call is not simply unaffected
either: a miss there used to run the override twice, and now runs it
once.** On `0.6.x`, `create_thought(deduplicate=True)`'s own miss
branch re-entered `self.create_thought(thought, deduplicate=False)` (the
same virtual call an override sits on top of), so a call arriving with
`deduplicate=True` reached the override once for the original call and once
more for that internal recursive re-dispatch. Executed directly, with a
metadata-stamping override recording each call's own `deduplicate` argument:
a single `create_thought(deduplicate=True)` miss produced `[True, False]` on
`v0.6.0`: the override ran twice, each time appending to a persisted counter
that reached `2`. On the released `0.7.0` it produces `[True]`: the override
runs once, and the same counter reaches `1`. Anyone whose override is not
idempotent (increments a counter, appends to a log, emits a metric) sees that
effect halve on this specific call shape; anyone whose override is idempotent
(sets a fixed value) sees no observable difference here, only on the
`get_or_create()` / `upsert_by_hash()` / `bulk_store()` paths above.

**Who is not affected.** Anyone calling plain `create_thought()` (with
`deduplicate` omitted, `False`, or a hit under `deduplicate=True`) sees no
change: those paths call the override exactly as many times as before. A
subclass that does not override `create_thought()` has nothing to lose on any
path; migrating straight to `prepare_thought_for_insert()` (rather than first
adopting, then abandoning, a `create_thought()` override) has nothing to
migrate away from either.

**A no-op `upsert_by_hash()` match now takes the cross-connection write
reservation when the connection has no transaction open; `0.6.0` took none.**
No schema change. That is the general `BEGIN IMMEDIATE` change documented
above (see the `WriteContentionError` section), so a no-op `upsert_by_hash()`
match can now raise `WriteContentionError` under cross-connection contention
where `0.6.0` did not. The no-op branch writes nothing, so it rolls back only
a transaction its own probe opened and leaves any other open transaction
alone.

**What to do.** Nothing beyond the `WriteContentionError` handler described
above; it applies to a no-op match as to any other `upsert_by_hash()` call.

**A journal insert rejected with `RAISE(ABORT)` undoes the dedup confirmation
bump.** No schema change.

**Who is affected.** Anyone journaling writes (`journal_enabled=True`) who
relies on the journal for a complete audit trail, and who deduplicates via
`create_thought(deduplicate=True)` or `get_or_create` against existing
content, with or without any concurrency at all; a single task on a single
connection reaches this. `_increment_confirmation()` (the dedup-hit branch)
used to commit the `confirmation_count` bump on its own, then append to the
journal afterward with no further commit of its own. If the connection
closed (or anything else ended the session) before some *later*, unrelated
write happened to flush that pending journal insert, the confirmation bump
was durable and its `UPDATE_THOUGHT` journal entry was not. Executed
directly: a dedup hit followed immediately by closing the connection left
`confirmation_count` bumped but only the original `INSERT_THOUGHT` entry in
`journal_entry` on 0.6.x-shaped code; 0.7.0 left both the bump
and its `UPDATE_THOUGHT` entry.

**Who is not affected.** Anyone not journaling (`journal_enabled=False`,
the default): there is no journal entry to lose either way. A later commit on the same
connection made the pending journal entry durable. Closing the connection first lost it.

**What changed.** `_increment_confirmation()` now performs the `UPDATE`, read-back, and
journal append inside one savepoint before calling `_maybe_commit()`. If the journal insert
fails with `RAISE(ABORT)`, the savepoint undoes the confirmation bump. The caller can catch
that error inside `suspend_auto_commit()` and commit the window's other writes on
normal exit.

**What to do.** If you journal and deduplicate, nothing to change: this is
a fix, not a new obligation. If you have tooling that reconciled a
0.6.x journal against `confirmation_count` values and treated a missing
`UPDATE_THOUGHT` entry after a dedup hit as evidence of corruption or
tampering, it was more likely this gap; that reconciliation logic no longer
needs to special-case it going forward.

**`suspend_auto_commit()` now rolls back on cancellation, and a nested
window commits and rolls back only at the outermost exit.** No schema
change. These are two separate fixes to the same context manager, and the
first one reaches plain, non-nested callers (including an ordinary
`bulk_store()` call), not only nested usage.

**Who is affected.** Two groups:

- **Anyone whose `suspend_auto_commit()` block can be cancelled, nested or
  not.** This includes a single, non-nested `bulk_store()` call driven under
  `asyncio.wait_for`, a timeout wrapper, or a task group that cancels
  siblings on one member's failure.
- Code that opens a *nested* `suspend_auto_commit()` window on the same
  task (one batch method calling into another that also wraps its writes
  in `suspend_auto_commit()`, on the same store instance) and relies on the
  inner call's own exit to commit or roll back anything.

**Who is not affected.** A single, non-nested `suspend_auto_commit()` block
that runs to completion, or raises an ordinary `Exception`, sees no change:
it always committed on clean exit and rolled back on an ordinary exception,
and still does. **It is not unaffected under any `BaseException` that is not
an `Exception`**: cancellation is the practical case (see below), but
`SystemExit` and `KeyboardInterrupt` share the identical gap, for the
identical reason (`except Exception` on 0.6.x, `except BaseException` on
0.7). Executed directly: a single, non-nested block that ran one write and
then raised `SystemExit` left the write neither committed nor rolled back on
0.6.x-shaped code (`in_transaction` stuck `True`, the row visible only
within that still-open transaction); the identical block on 0.7.0
rolled the write back cleanly.

**What changed.** On 0.6.x, `suspend_auto_commit()` caught only `Exception`.
`asyncio.CancelledError` does not derive from `Exception`, so a cancellation
landing inside the block (nested or not) skipped both the `except` and the
`else` branch entirely: no rollback ran, `_skip_auto_commit` was still reset
to `False` in `finally`, and the transaction was left open (`in_transaction`
stuck `True`) rather than resolved either way. The `finally` reset was not
conditioned on a *clean* exit either: it ran whether the block below it
returned normally or raised anything at all, including an ordinary
exception the *caller's own code* went on to catch outside `suspend_auto_commit`
itself. So a nested inner call whose ordinary exception the outer body
catches still reset auto-commit for the rest of the outer block on its way
out, letting a subsequent outer write commit immediately and standalone,
ahead of anything that happened later, a cancellation included. Layered on
top of that, a clean inner exit made a separate mistake: its own `else`
branch committed the whole (still-open, outer-owned) transaction early,
regardless of nesting. On 0.7, the block catches `BaseException` around the
yielded body, and nesting is tracked by a depth counter rather than a flag:
only the **outermost** call's own exit from that body (clean, an ordinary
exception, or a cancellation of the body) decides whether to commit or roll
back, unconditionally and at any nesting depth; an inner call's own exit, of
any kind, only decrements the depth and touches no transaction state. **This
covers a cancellation of the block's own work, not a cancellation of the
commit that follows it.** The outermost call's own `commit()` runs in the
`else` branch, after the guarded body has already returned (outside the
`except BaseException` that protects the body) on both 0.6.x and 0.7 alike.
Executed directly: cancelling right as that `commit()` call is completing
leaves one committed row with `in_transaction` already `False`, on both
versions; this method has never rolled back a cancellation that lands in
that specific window.

**What to do.** Do not carry over an assumption from 0.6.x about what a
nested batch left committed after an inner failure or an outer cancellation:
on 0.6.x this depended on exactly where in the nested sequence the failure
landed and on the *kind* of exit each inner call took, not only on whether
the whole batch ultimately raised. On 0.7, a nested `suspend_auto_commit()`
batch is atomic at the outermost boundary **only for a failure that actually
escapes the outermost call's own body** (propagates all the way out of
every nested level without being caught by intervening application code),
in which case nothing commits and the whole batch rolls back, regardless of
how deep the failure originated. **An inner exception or cancellation that
your own code catches before it reaches the outermost body does not roll
anything back**: the outermost body still exits cleanly and still commits
everything written so far, inner rows included. Executed directly: an inner
cancellation caught by the outer body's own `try`/`except`, with the outer
body then continuing to its own clean exit, left both the inner row and the
outer row committed. **This also does not cover a cancellation landing after
the body finishes, while the outermost call's own final `commit()` is in
flight**: that narrow window is unguarded on both 0.6.x and 0.7, and a
cancellation there can still leave the batch committed. Re-verify any code
that inspects or manually finishes a connection's transaction state, or that
assumes a caught inner failure implies a rollback, against this rule rather
than against 0.6.x's behavior.

**A `bulk_store()` call nested inside a caller's own `suspend_auto_commit()`
window silently drops automatic derivation.** No schema change.

**Who is affected.** Anyone with the derived-records seam enabled
(`DeriveGates(enabled=True)`) who calls `bulk_store()` from inside their own,
already-open `suspend_auto_commit()` window on the same store instance.
`bulk_store()` dispatches derivation itself, locally, right after its own
inner `suspend_auto_commit()` block exits (gated on `self._skip_auto_commit`
being `False`, meaning "durable now"). On 0.6.x, *any* `suspend_auto_commit`
exit, inner or outer, reset that flag to `False` unconditionally, so by
the time `bulk_store()`'s own dispatch loop ran, the flag already read
`False` even though the caller's outer window was still open, and dispatch
proceeded. On 0.7, the flag is a depth counter that only reaches `0` when
the **outermost** window closes, so with an outer window still open,
`bulk_store()`'s dispatch loop correctly sees itself as "not yet durable"
and skips every dispatch in the loop, **and nothing ever retries them**:
there is no second pass when the outer window eventually closes. Executed
directly with a real structural-split producer: a single-thought
`bulk_store()` call nested inside an outer `suspend_auto_commit()` window
produced the source thought plus 2 derived children and 2 `DERIVED_FROM`
edges on 0.6.x-shaped code; on 0.7.0, only the source thought
persisted: no children, no edges, and no error of any kind.

**Who is not affected.** A `bulk_store()` call made directly, with no
`suspend_auto_commit()` window open anywhere in the same task's call stack,
dispatches derivation normally on both versions: this is `bulk_store()`'s
ordinary, documented case. **"Not wrapped in an explicit
`suspend_auto_commit()` call" is not the same condition, and undercounts the
affected population**: `bulk_store()` always opens its own window
internally, and an `on_store` hook fires *inside* that window on each row,
so a hook that reacts to a stored thought by calling `bulk_store()` again is
nesting, exactly as if the caller had wrapped it explicitly, even though the
hook's own source never mentions `suspend_auto_commit()`. Executed directly,
with a real structural-split producer: a direct, non-nested `bulk_store()`
call for a multi-paragraph thought derived 3 children as expected; the
identical call issued from inside an `on_store` hook fired by an outer
`bulk_store()` call for a different thought derived 0. A store with the
derived-records seam disabled is unaffected either way, since dispatch is a
no-op regardless of nesting.

**What changed.** This is a side effect of the same depth-counter fix
documented above: correctly deferring "durable now" to the outermost
window's close, for a call path (`bulk_store`'s own post-exit dispatch
loop) that was never updated to defer *its* dispatch to that same outermost
close instead of its own.

**What to do.** Do not call `bulk_store()` from inside your own
`suspend_auto_commit()` window if you need its automatic derivation: call
it outside any such window, where its own inner window is the outermost one
and dispatch fires normally. If you already have code that does this
nested, its derived records are silently missing on 0.7 with no exception
raised; find every newly-created thought from such a call and drive
derivation for it explicitly via `derive_existing()`, the documented
backfill entry point.

**`gc --dry-run` understated what the real run deletes.** No schema change.

**Who is affected.** Anyone who ran `gc --dry-run` before an actual `gc` and
used its message to decide whether to proceed. **If you approved a `gc` run
on the strength of the old dry-run wording, you approved deleting more than
it showed you.**

**Who is not affected.** What `gc` actually deletes has not changed: only
the dry-run and `--help` text describing it.

**What changed.** The dry run and the command's own help text described `gc`
as removing archived thoughts and their *orphaned* edges. The real run has
always done more: it deletes every edge touching an archived thought
(orphaned or not), that thought's embeddings and its actions, then
reconciles the vector index. The dry run now says so: "Would delete N
archived thoughts, plus their edges, embeddings, and actions", matching the
rest of the documentation. **The destructive run's own output did not
change and still does not say this**: run against a database with one
archived thought carrying an edge, an embedding, and an action, it prints
exactly `Collected 1 archived thoughts.`: nothing about the edge, the
embedding, or the action it also deleted. Only the dry run and the prose
documentation describe the full set; the real command's own output still
reports just the thought count.

**What to do.** Re-read [CLI reference: `gc`](cli.md#gc) before your next
collection if edges, embeddings, or actions on an archived thought matter to
you independently of the thought itself: the old dry run would not have
told you they were going.

**Reconciliation, the vector-index purge and search now resolve a vector through
its `thought` row.** No schema change of its own, but it interacts with whether
your database has run the core-12 migration.

**Who is affected.** Anyone running a database that has not run `engrava
migrate` past core schema 12, with a `sqlite-vec` backend active. On such a
database on `0.6.0`, deleting a thought (via `delete_thought`, the TTL
`delete` strategy, or hygiene GC) purged the thought's own vector immediately,
but the reconcile pass that runs on the next sqlite-vec-enabled open could read
the still-present `embedding` row as proof the thought was live and put the
vector back, after which the deleted id could reappear as an ordinary
search-similar candidate. Separately, and regardless of schema version:
`gc` and `restore` now refuse outright and exit `1` on any database that is
not exactly on this build's head schema version, but the recovery action
differs by direction. **Below** head, the refusal names `engrava migrate`.
**Above** head (a database written by a newer engrava), `engrava migrate`
cannot help and refuses too (`SchemaVersionError`'s `"newer_than_head"`
reason); the refusal instead says to upgrade engrava itself before opening
that database. **If a `gc` that used to run cleanly on an unmigrated
database now exits non-zero, that is this refusal working as intended, not
a regression in what it collects.** Read commands (`info`, `verify`,
`export`, `snapshot`, a `query` that parses as `FIND`/`COUNT`/`SELECT`)
still run on a behind schema, but now warn on stderr rather than staying
silent about it; above head, a read command refuses exactly like a
destructive one.

**Who is not affected.** A database already migrated to core-12 or later
avoided the resurrection path only when the *deleting connection* also had
`PRAGMA foreign_keys=ON`: the cascade that removes the `embedding` row is a
per-connection setting, not a property of the schema file. `from_config()`
sets it explicitly, and so does an ordinary, transaction-free call to
`ensure_schema()`, including a no-op call against an already-current
schema, but `PRAGMA foreign_keys` is itself a no-op inside an open
transaction, so an `ensure_schema()` call made on a connection that already
has one open leaves enforcement exactly as it was, silently. A caller
who instead constructs `SqliteEngravaCore(conn)` directly and skips
`ensure_schema()` on that connection (plausible against a file a different
process already migrated) inherits SQLite's foreign-keys-off default, and
the old, cascade-reliant `delete_thought()` left the `embedding` row behind
there exactly as it would below core-12. Executed both ways at schema 20: a
thought and its embedding created and migrated on one connection, then
deleted with a bare `DELETE FROM thought` on a second connection that never
called `ensure_schema()`, left the embedding row in place (`remaining=1`,
`foreign_keys=0`); the identical delete on a connection that had called
`ensure_schema()` (or used `from_config()`) removed it (`remaining=0`,
`foreign_keys=1`). Independently of schema version or FK state: a store with
no `sqlite-vec` backend active was never able to serve the vector arm that
made the id reappear. Read commands against an already-current schema see no
new warning; destructive commands against one see no new refusal.

**What changed.** Reconciliation (`sync_embeddings`) now backfills a vector
only for an `embedding` row whose owner id matches a row in `thought`, and
the vector-index purge and search's own eligibility check require that
`thought` row too. `delete_thought` (and the TTL and hygiene delete paths)
now issue their own deletes for the thought's `edge`, `embedding`, and
`action` rows, in the same savepoint as the parent delete, which runs
first, rather than depending on the core-12 `ON DELETE CASCADE`. Schema
version checks are also new: destructive commands, `remember` and `link`
refuse a database outside the head version, read commands warn below it and
refuse above it (`recall` with `--config` refuses below it too), and the new
`SchemaVersionError` (exported from the package root) is what `ensure_schema()`,
`from_config()`, `EngravaManager.get_store()`, and `engrava migrate` raise
when a database is a populated schema below the bootstrap floor, an empty
but older-shaped schema below that same floor, or stamped above this
build's head version.

**What to do.** Run `engrava migrate` if you have not already, on any
database below head that you plan to run `gc` or `restore` against. If the
refusal instead says the database is *newer* than this build's head
version, `engrava migrate` will not resolve it: that database was written
by a newer engrava, and the fix is to upgrade engrava, not to migrate. If a
database accumulated dangling `embedding` rows from deletions made
under an older engrava build, on a schema still below core-12:
`engrava migrate` purges them as part of the core-12 step. See
[Known Limitations: Deletion on a database that has not
been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated)
for the full mechanism.

**`ConnectionQuarantinedError` is now reachable from a plain `delete_thought()`
call, with the derived-records seam disabled.** No schema change.

**Who is affected.** Anyone whose `delete_thought()` (or the TTL `delete`
strategy, or hygiene GC) hits **any failure the store cannot cleanly unwind**
while deleting a thought's `edge` / `embedding` / `action` rows, not only a
cancellation. Two distinct, independently-executed triggers both reach the
same outcome:

- **A cancellation landing during the savepoint's `RELEASE`.** aiosqlite's
  worker thread can complete that `RELEASE` on the connection even though
  the awaiting coroutine observes a cancellation instead of the release's
  success; the store's own unwind (`ROLLBACK TO` the savepoint) then fails
  because the savepoint it targets has already been consumed.
- **An ordinary, non-cancellation failure that also leaves the unwind unable
  to complete: no cancellation and no derivation involved at all.**
  Executed directly: an `ON DELETE` trigger that vetoes the edge delete with
  `RAISE(ABORT, ...)` makes the initial delete fail with `IntegrityError`. A
  trigger fires on table operations, not on a transaction-control
  statement, so it cannot itself deny the subsequent `ROLLBACK TO`: the
  mechanism that can is an authorizer callback (`set_authorizer`, on
  `sqlite3.Connection` and on `aiosqlite`'s wrapper of the same hook)
  refusing that statement. Executed directly: the denial surfaces as
  `DatabaseError("not authorized")`. Either way, the store cannot prove
  the deletes were undone. `delete_thought` raises the original
  `IntegrityError`, exactly as it should, and the *next* guarded call on
  that instance raises `ConnectionQuarantinedError`.

Both cases produce `ConnectionQuarantinedError` on the *next* guarded call,
not on the `delete_thought()` call itself (which raises whatever the
original failure was). On `0.6.0`, `ConnectionQuarantinedError` was
reachable only through a failed derived-record compensation rollback: a
caller who never enabled that seam had a real reason to treat this error as
something that could not happen to them.

**Who is not affected.** A `delete_thought()` (or TTL delete, or hygiene GC)
call whose child-row savepoint unwind either never has to run (nothing
failed) or runs and completes cleanly never reaches this path, seam enabled
or not.

**What changed.** `delete_thought` (and the TTL delete strategy, and hygiene
GC) gained the explicit child-row deletion described above, wrapped in a
`SAVEPOINT` whose release sits inside the guarded region, so a failure or
cancellation delivered while awaiting it reaches the store's unwind. When
that unwind attempt fails (through a race with a cancellation, or an
ordinary error that also defeats the `ROLLBACK TO`), it quarantines the
connection rather than guessing at a consistent state, as the
derived-record compensation path does. The two paths (derivation
compensation, and this one) now share one outcome (`ConnectionQuarantinedError`
on the next guarded call) from independent triggers.

**What to do.** Treat `ConnectionQuarantinedError` as reachable from any
`delete_thought()`, TTL-delete, or hygiene-GC call whose child-row deletes
can fail to unwind cleanly (whether from a cancellation racing the
savepoint release, an installed trigger's delete veto paired with an
authorizer denying the follow-on `ROLLBACK TO`, or any other failure that
leaves the `ROLLBACK TO` itself unable to complete), not only from
derived-record-enabled stores. A trigger veto alone is not enough: it fails
the initial delete, but `ROLLBACK TO` still succeeds unless something else
(the authorizer, or another unwind failure) also blocks it. On catching
`ConnectionQuarantinedError`, replace the store instance: it is terminal
by design, the same as before this change.

**Child deletion stays atomic with the parent delete.** No schema change.
On `0.6.0`, `delete_thought()` was one `DELETE FROM thought`. On `0.7.0`
the store deletes the children explicitly (see the entry above on deleted
vectors): the parent delete and the child deletes run inside one savepoint,
which is rolled back when the parent delete did not remove a row that
existed.

**Who is affected.** Anyone whose delete-time policy is a `thought`-table
trigger. **What changed** below lists the differences from `0.6.0`.

**Who is not affected.** A database with nothing installed on the `thought`
table that can fail, skip, or stop matching the parent delete never
exercises any of this, on `0.6.0` or `0.7.0` alike.

**What changed, relative to `0.6.0`.**

- **Ordering.** A `BEFORE DELETE ON thought` trigger (including a
  `WHEN EXISTS (...)` guard that reads a child row) sees the children
  present when it fires, exactly as on `0.6.0`: the parent delete, and the
  explicit child deletes that now follow it inside the same savepoint, have
  not run yet.
- **The enforcement-off sweep.** `delete_thought` (and the TTL `delete`
  strategy, and hygiene GC) issue their own deletes for `edge`, `embedding`,
  and `action` rows rather than depending on the core-12
  `ON DELETE CASCADE`, as the entry above on deleted vectors describes: on
  `0.6.0`, a connection without `PRAGMA foreign_keys=ON`, or a database
  below core-12, left these rows orphaned behind a deleted thought.
- **What `RAISE(IGNORE)` does.** A
  `BEFORE DELETE ON thought BEGIN SELECT RAISE(IGNORE); END` trigger
  silently suppresses the parent delete: no exception,
  `delete_thought() == False`, exactly as it would against `0.6.0`'s single
  statement, and `0.7.0` reaches the same
  outcome for the children: the store checks, inside the same savepoint and
  immediately before the parent `DELETE`, whether the row existed at all. If
  it did, a delete that still matched zero rows is not treated as "already
  gone": the savepoint is rolled back instead of running the child sweep,
  so the still-live parent keeps its children. A genuinely nonexistent
  `thought_id` takes the other branch: the child deletes run for that id,
  removing the orphaned `edge`, `embedding`, and `action` rows a schema
  without a cascade may have left for it. Verified against `RAISE(ABORT)`,
  `RAISE(FAIL)`, `RAISE(IGNORE)`,
  and a `WHEN EXISTS` guard, with `PRAGMA foreign_keys` both on and off,
  through `delete_thought()`, `cleanup_expired()`'s `delete` strategy, and
  hygiene GC.
- **TTL cleanup stops acting on a delete that did not happen.** The
  `delete` strategy of `cleanup_expired()` now checks the parent delete's
  own outcome before purging the thought's vector or appending a
  `DELETE_THOUGHT` journal entry, so a suppressed parent delete no longer
  purges a live vector or records journal history for a thought that is
  still there; `0.6.0` did not check that outcome before either step.
  One inaccuracy is unchanged from `0.6.0`: `expired_count` is not the
  number of rows actually removed, so it does not discriminate a
  suppressed delete from a successful one. Check `delete_thought()`'s own
  return value, not the TTL count, when that distinction matters.
- **An unconditional `RAISE(ROLLBACK, ...)` trigger** still ends the whole
  surrounding transaction rather than just this delete, as on `0.6.0`.
  It protects the children when it fires,
  at the same cost as always: an unrelated write earlier in the same
  transaction does not survive either. Do not wrap the call in your own
  `SAVEPOINT` expecting to rescue that unrelated work: the trigger's own
  rollback removes your savepoint before your `except` block can use it.

**What to do.** If delete-time policy is installed as a
`thought`-table trigger: `RAISE(ABORT)`, `RAISE(FAIL)`, `RAISE(IGNORE)`, and
a `WHEN EXISTS` guard are all handled correctly by the store and need no
caller-side workaround. An unconditional `RAISE(ROLLBACK, ...)` still trades
away the whole transaction when it fires, so prefer one of the other three
forms, or move the check earlier, before calling `delete_thought()` at all,
if that cost is not acceptable.

**Connection cleanup on failure and cancellation is fixed: not only in the
CLI.** No schema change. This reaches every caller of the library, not just
the CLI: `SqliteEngravaCore.from_config()`, `EngravaManager.get_store()`,
`close()`, and `close_all()` all changed, and the change is not limited to
corrupt-file opens.

**Who is affected.** The real axis is not "shutdown", and not cancellation
either: it is **whether a failure during construction or close reaches a
cleanup that runs to completion and preserves the original error, whether
or not a cancellation is involved**, with one residual limit: a *second*
cancellation delivered to `_close_quietly` while it is already draining a
first one can still abandon the close before it completes (see "What
changed" below). The four cases below all involve an ordinary `Exception`
cleanup failure, or at most a single cancellation, and are unaffected by
that residual:

- Anyone who has pointed (or might point) an engrava CLI command at a
  corrupt or truncated database file. This bug shipped in 0.5.0: `_open_db`
  opened the connection and ran its setup `PRAGMA`s with no exception
  handling at all, so a `DatabaseError` from a corrupt file raised while the
  code that would have closed the connection sat only on the success path,
  and aiosqlite's connection-worker thread is not a daemon, so the
  interpreter could not exit: the command printed nothing and never
  returned. A direct `from_config()` or `EngravaManager.get_store()` call
  did not hang on this: at `v0.6.0`, both already wrapped construction in
  `except Exception: await db.close(); raise`, so the same plain
  `DatabaseError` was already caught, the connection already closed, and the
  error already propagated.
- Anyone whose process can be cancelled while closing a store: **including
  one backed by a perfectly healthy database.** `close()` flushes the
  access-tracking buffer before closing the connection; a cancellation
  landing during that flush used to propagate immediately, skipping the
  connection close below it and leaking the same non-daemon worker thread as
  the corrupt-file case, on a database with nothing wrong with it.
  `EngravaManager.close_all()` had the matching gap across multiple stores: a
  cancellation while closing one store used to abandon the rest, worker
  threads and all, instead of finishing their closes first.
- **Anyone whose `from_config()` or `get_store()` call can be cancelled
  during construction: on a perfectly healthy database, with nothing to do
  with shutdown.** A timeout wrapped around either call (`asyncio.wait_for`,
  a cancelled parent task) can land after the connection opens but before
  construction finishes. Executed directly against both versions: a
  cancellation raised mid-construction leaves the connection open (`close()`
  never reached) on 0.6.x-shaped code (`except Exception`, which does not
  match `asyncio.CancelledError`); 0.7.0 (`except BaseException`)
  reaches `close()` before re-raising the cancellation.
- **Anyone whose `from_config()` construction fails with an ordinary error
  whose own cleanup *also* fails: no cancellation anywhere in it.** On
  0.6.x, construction's `except Exception: await db.close(); raise` let a
  failure in `db.close()` itself replace the original error, because the
  bare `raise` is never reached when the statement before it raises. 0.7.0
  routes that close through `_close_quietly`, which swallows (and logs)
  its own failure so the original error's `raise` is always reached.
  Executed directly: construction raising `ValueError` with cleanup raising
  `OSError` surfaced the `OSError` on 0.6.x-shaped code and the original
  `ValueError` on 0.7.0. A caller whose error handling branches on
  which exception type it catches, for this exact combination, sees a
  different type now: on a perfectly healthy database, with no cancellation
  involved at all.

**Who is not affected.** A process whose database file is healthy
(non-corrupt, non-truncated), whose store lifecycle (construction *and*
close, whether one store directly or several through `EngravaManager`) is
never reached by a cancellation, **and** whose cleanup never itself fails
during a construction error, sees no behavior change on that path.

**What changed.** Opening a connection (in the CLI, in `from_config()`, and
in `EngravaManager`'s service construction) and entering the block that
guarantees its close are now one step, so a failure while opening (including
the `sqlite3.DatabaseError` a corrupt or truncated file raises, or
an `asyncio.CancelledError` reaching that same span) always reaches the
close instead of leaking an unclosed connection. `close()` now defers a
cancellation arriving during the access-buffer flush until the connection is
actually closed, rather than letting it skip the close. `close_all()`
finishes closing every remaining store when one of them is cancelled,
re-raising the cancellation only afterward. Cleanup is also routed through a
shared `_close_quietly` helper that catches `Exception` and logs it rather
than raising, so an ordinary close failure during cleanup never replaces
the original error that triggered the cleanup: on any construction
failure, cancelled or not. **A single cancellation landing
during `_close_quietly`'s own `await conn.close()` (the same suspension
point this whole change is protecting) no longer aborts the close.**
The close now runs as its own task, shielded from that first
cancellation; on catching it, `_close_quietly` explicitly awaits the same
task again, unshielded, but a second throw into that await only happens
on an explicit second `cancel()`, so the close is held open until it has
actually completed before the cancellation is allowed to propagate. **A
second cancellation delivered while that second await is in flight is not
covered**: an unshielded `await` on a task propagates the awaiting
coroutine's own cancellation into that task, so this one genuinely
interrupts `conn.close()` mid-flight, abandons the close, and replaces
whatever error (including a construction failure the cleanup exists to
protect) is currently propagating with this new `CancelledError`. The
residual is narrower than before, not gone: it now takes two
cancellations arriving in that specific window, not one, and it is
tracked separately, not in scope for this note.

**What to do.** Nothing, unless a script wrapped CLI invocations in its own
timeout-and-kill logic to work around the old hang: that workaround is no
longer necessary, though it remains harmless. A script that inspected the
process's exit code will now see an immediate non-zero exit instead of an
indefinite hang. A library caller that wraps `from_config()`, `get_store()`,
or a store's `close()` / `close_all()` in a timeout, or whose surrounding
task can otherwise be cancelled during any of those calls, no longer needs
its own workaround for a leaked connection worker in the ordinary case:
construction and close alike now close the connection before a single
cancellation propagates. **One window survives**: a *second* cancellation
delivered to the cleanup's own `await conn.close()` while it is already
draining a first one, described above, still escapes before that close
completes, so the worker can leak there. The exposure is narrowed to that
double-cancellation window, not removed; reaching it takes two independent
cancellation requests landing on the same task, not one. **Neither
`TaskGroup` nor `asyncio.timeout()` does that on its own**: verified by
reading both directly: `Timeout._on_timeout()` calls `task.cancel()` from a
single scheduled callback with no reschedule, and `TaskGroup._abort()`
cancels each child once and then guards itself on its own `_aborting`
flag, never calling `cancel()` again on a task it has already aborted. A
task that swallows that one cancellation and keeps running is left
running, not cancelled a second time, confirmed directly: made to
swallow it, a task under either just hangs past the deadline instead of
being cancelled again. What would actually reach this window is a caller
that itself issues a second, independent `cancel()` on the same task (a
manual cancel-then-force-cancel escalation is the shape) but no call
site in this codebase does that, so no example is given here; verify that
any caller you have in mind genuinely calls `cancel()` twice before
assuming it is exposed. If your
error handling for a `from_config()` failure branches on the *type* of the
raised exception, re-check it against the original construction error, not
whatever a coincidentally-failing cleanup used to surface in its place.

**Three exception classes are now importable from the package root.**
`ReferentialIntegrityError`, `DuplicateEdgeError`, and `CoreMigrationError`
no longer require `from engrava.domain.exceptions import ...`; they import
directly from `engrava`, like every other exception in the reference table.
The troubleshooting entry documenting the old import failure is gone along
with it.

**A hook that calls back into dedup no longer deadlocks: a resolved defect,
in the reader's favour.** No schema change.

**Who is affected.** Anyone whose `on_store` hook (or anything else reached
during the insert pipeline of `create_thought(deduplicate=True)`,
`get_or_create()`, or `upsert_by_hash()`) itself awaits one of those same
three methods on the same store instance, from the same task; a hook that
records its own enrichment as a separately deduplicated thought is the
concrete shape. On `0.6.x`, `_dedup_lock` (a plain, non-reentrant
`asyncio.Lock`) was held for the whole outer call, insert pipeline and
`on_store` included, because the miss branch of all three methods recursed
back into the public `create_thought()` from inside that lock's own `async
with` block. A same-task re-entry into any of the three then blocked on a
lock the same task already held and could never release first: an
unconditional hang, not a race.

**Executed directly, guarded by a bounded wait so the hang could be observed
rather than actually blocking forever:** a hook that, on a miss, awaits
`get_or_create()` against different, already-existing content (so the
inner call is a hit and does not recurse into the hook again) stalled past
the bound on each of the three entry points (`create_thought(deduplicate=True)`,
`get_or_create()`, and `upsert_by_hash()`) on `v0.6.0`.
The identical setup completed normally, on all three entry points, on
`0.7.0`.

**A spawned-and-awaited callback on a different task is also fixed.** On
`0.6.x`, a callback into one of the three entry points from a task the hook
spawns and awaits hit `_dedup_lock` for the same reason the same-task case
did. Executed directly, guarded by the same
bounded wait as above: a hook that spawns a task to await `get_or_create()`
against different, already-existing content and then awaits that task stalled
past the bound on all three entry points (`create_thought(deduplicate=True)`,
`get_or_create()`, and `upsert_by_hash()`) on `v0.6.0`, and completed
normally on all three on `0.7.0`.

**Who is not affected.** A hook that reaches none of the three dedup entry
points again on the same store instance (directly, or through a wrapper such
as `bulk_store(deduplicate=True)`) did not reach `_dedup_lock` a second time,
so it did not hang *on that lock* on `0.6.x`, whether the callback runs on the
same task or one it spawns and awaits. **Such a hook can
still fail on `0.7.0`, on a different lock.** `_write_lock` guards writes
beyond the three dedup methods, and a spawned task gets none of the same-task
reentrancy that closes the gap above: a hook that spawns a task to call plain
`create_thought()` (not touching `create_thought(deduplicate=True)`,
`get_or_create()`, or `upsert_by_hash()`) from inside an enclosing
`suspend_auto_commit()` window raises `WriteLockTimeoutError` on `0.7.0`, the
same residual mechanism the next paragraph describes. Executed directly: that
hook, armed inside an open `suspend_auto_commit()` window with a short
`write_lock_acquire_timeout_seconds`, raised `WriteLockTimeoutError` rather
than completing or hanging past the bound.

**A residual write-lock risk remains under an enclosing lock-holding
window.** Outside such a window, both `_dedup_lock` and `_write_lock` are
released before `on_store` runs (see "What changed" below), which is why the
spawned-task shape above completes on `0.7.0`. The residual risk is that the
*calling* task already holds `_write_lock` across the whole call (the
concrete case is an outer `suspend_auto_commit()` window) because a task
spawned and awaited from inside that window cannot reuse its parent's
task-reentrant grant, and blocks on the lock its parent task is holding.
Executed directly on `0.7.0`: the same spawn-and-await hook, driven from
inside an open `suspend_auto_commit()` window, raised `WriteLockTimeoutError`
instead of completing: the task-reentrant write-lock hazard documented
elsewhere in this file. A non-positive `write_lock_acquire_timeout_seconds`
(`0`, or negative; the setting takes no validation) is a separate risk: a task
that does not already hold the write lock raises `WriteLockTimeoutError`
immediately, even against a free lock, with no enclosing window required: the
same gap documented above and in the `flush_access_buffer()` reproduction
later in this section.

**What changed.** Serialising the dedup probe-and-insert window narrowed
`_dedup_lock`'s scope to end where the probe-and-insert span ends, before
`_finish_create_thought()` (and therefore `on_store`) runs, rather than
wrapping the entire call. This was not aimed at reentrancy; it is a side
effect of the same restructuring documented above (the miss branch calling
the internal insertion step directly instead of recursing through the
public method), which happened to move `on_store` outside the lock's scope
entirely.

**What to do.** Nothing: this is a fix, not a new obligation. If you
previously worked around the hang (routing such a hook's dedup call through
a separate store instance, or avoiding the recursive call shape entirely),
the workaround is no longer necessary, though it remains harmless. If a test
or monitor was built around detecting this specific hang (a timeout that
was expected to fire), it will no longer fire for this reason.

**`flush_access_buffer()` now takes the store's write lock, so it can wait for
it and raise `WriteLockTimeoutError`.** No schema change.

**Who is affected.** Anyone with access tracking enabled
(`access_tracking_enabled=True`) whose `flush_access_buffer()` call (explicit,
or the automatic one at a consolidation cycle boundary or on
`close()`) can run while a different task holds the store's write lock. In
`v0.6.0` the flush took no lock. It now waits for the lock and raises
`WriteLockTimeoutError` when it cannot take it within
`write_lock_acquire_timeout_seconds`. A flush with nothing buffered returns `0`
without asking for the lock. Otherwise a non-positive value (`0`, or negative)
raises at once, even against a free lock; a task that already holds the lock
re-enters it without waiting and does not raise.

**What changed.** The flush drains the buffer only after it holds the lock, so
a call that raises `WriteLockTimeoutError` has taken nothing out of the buffer.

Executed directly on 0.7.0: one access event buffered, a different
task holding the write lock open (via its own `suspend_auto_commit()` window)
for longer than a `write_lock_acquire_timeout_seconds` of `0.2`, then
`flush_access_buffer()` called: it raised `WriteLockTimeoutError` and the
event was still buffered; once the window closed, a retry returned `1` and the
row's `access_count` was `1`. With `write_lock_acquire_timeout_seconds=0`, one
buffered event and no other task, two consecutive `flush_access_buffer()`
calls each raised `WriteLockTimeoutError`, the event was still buffered, and
the persisted `access_count` stayed `0`; the identical setup with `0.001`
returned `1` and persisted the count.

**What to do.** Retry the flush when it raises `WriteLockTimeoutError`, and
raise `write_lock_acquire_timeout_seconds` if access tracking runs on a store
whose other tasks hold long `suspend_auto_commit()` windows. `close()` catches
and logs a flush failure, so a `close()` whose flush times out on the lock
writes nothing.

**`restore` now refuses an `embedding` row that is not a valid domain record:
not only one whose `model_name`/`dimension` disagree with the target.** No
schema change.

**Who is affected.** Almost no one. Restore now constructs the same
`EmbeddingRecord` `store_embedding()` has always built, so it also enforces
that record's own constraints: a non-empty `owner_type`, a non-empty
`owner_id`, an ISO-8601 `created_at`, and a `dimension` greater than zero.
Every one of those constraints already existed in the domain model before
this change: `store_embedding()` was never able to write a row violating
them. A database can hold a row that fails one of them when SQL or an earlier
restore inserted it without validation, which is the gap this release closes for
restore, and a snapshot can carry one from such a database or one edited by hand. Checked directly against every
tagged release `v0.2.0` through `v0.6.0`: none of them validates an
`embedding` row's content on restore, only its column types, so any of them
could have written such a row from a sufficiently adversarial or corrupted
input snapshot, and `snapshot` re-exports whatever is stored without
re-validating it, so the defect propagates forward through repeated
restore/snapshot cycles once introduced. A snapshot produced from a database
that has only ever been written through `store_embedding()` / `create_thought()`
never contains such a row, on any released version.

**Who is not affected.** Anyone restoring a snapshot whose `embedding` rows
came from normal use: the vast majority. This does not reject a valid
snapshot from an older release; every `embedding` row a supported write path
can produce already satisfies these constraints today and always has.

**What changed.** Before this release, restore compared the snapshot's
embedding `model_name` with the target's embedding model and inserted each
`embedding` row as the snapshot declared it, typed but not otherwise checked.
It now builds the `EmbeddingRecord` `store_embedding()` builds, so it rejects
the four defects above and a row whose `dimension` does not match its own
`vector_blob` length.

**What to do.** If a restore now fails naming an invalid embedding record,
the flagged row was already invalid, not something this release broke.
Inspect it with `--skip-embeddings` (import everything else, then re-embed
the affected thoughts yourself) or `--re-embed` (regenerate every vector
from the target's own provider) instead of the plain vectors; either avoids
importing the bad row at all. If you must recover the original vector
first, edit the offending line in the snapshot file directly (it is plain
JSONL) before restoring.

**The entries above are not a complete inventory of what changed.**
A reader whose store is subclassed, hooked, wrapped in `suspend_auto_commit()`,
or driven from more than one task in a combination not covered above should
test that exact combination directly: treating its absence from this list
as a clean bill is not a conclusion this section supports.

**A merge restore into a journalled target can now refuse instead of
silently replacing data: the journalled-merge collision gate.** No schema
change.

**Who is affected.** Anyone who has journaling on (`journal.enabled: true` in
config, or a store constructed with `journal_enabled=True`) and restores a
snapshot **without `--clear`** into a target whose `journal_entry` table
already has rows, where an incoming record collides with one already there
on a primary key or a `UNIQUE` constraint. The concrete shape is a scripted
or periodic restore that merges overlapping or repeated snapshots into a
long-lived journalled store: that restore, run again the way it always was,
now fails instead of completing.

**Executed, on a database with one journalled thought:** restoring that same
database's own snapshot back into itself, with no `--clear` and no override:

```text
Error: Restore refused: snapshot line 2 collides with an existing row (matching primary key or UNIQUE constraint), and the target's journal_entry table is not empty. Replacing that row would leave the audit trail describing data this merge discarded, while 'engrava verify' kept reporting the chain as valid. Re-run with --orphan-journal-entries to allow the merge and accept that gap, or with --clear to discard the journal along with the data.
```

exit code `1`, and nothing from the snapshot is written: the whole restore
rolls back, not only the colliding line. The identical restore with
`--orphan-journal-entries` added prints `Restored 1 records from backup.jsonl`
and exits `0`, matching 0.6.x behaviour exactly.

**Who is not affected.** Anyone who has never enabled journaling (the
default, and the CLI never turns it on for you) never has a non-empty
`journal_entry` table, so the gate's condition is never met and every restore
behaves exactly as before. A restore that always passes `--clear` is also
unaffected: `--clear` empties `journal_entry` before the gate is evaluated,
so the check sees an empty table and never triggers, the same as it always
did. And a merge restore whose incoming records never collide with anything
already in the target (the common case for a snapshot restored into a
different, disjoint database) sees no refusal either, journalled or not.

**What changed.** Before this release, a merge restore inserted every record
with `INSERT OR REPLACE` unconditionally, so a collision silently replaced
the existing row (or, for a thought, cascaded to its edges, embeddings, and
actions) regardless of whether the target's journal already described it.
Now, while `journal_entry` is non-empty and neither `--clear` nor
`--orphan-journal-entries` is given, every incoming record is written with a
plain `INSERT` instead, so SQLite itself refuses the collision. The gate is
conservative, not precise: it refuses *any* such collision once a journal
exists, including one on a row the journal never actually described: it
does not try to work out in advance which collisions are safe.

**What to do.** If your restore fails with the message above and you have
weighed the resulting audit gap (the journal will describe data the merge
just replaced, though `verify` keeps reporting it as valid), add
`--orphan-journal-entries` to the same invocation to restore the previous
behaviour unchanged. If instead the target should be replaced wholesale, use
`--clear`, which empties the journal along with the data and never hits this
gate. Either way, this only ever fires on a target you already chose to
journal; see [Backup & Recovery](backup-and-recovery.md#logical-snapshot-and-restore)
and [Audit Trail](audit-trail.md#backup--retention-note) for the full
mechanism the override accepts.

**`restore` rebuilds the full-text index.** On `0.6.0`, a `restore` that resolved a collision with
`INSERT OR REPLACE` left the replaced row's full-text entry behind, so a keyword search could return an unrelated
thought. On `0.7.0`, `restore` rebuilds the full-text index inside its own transaction after every merge or `--clear`.
A database that an older build already restored into keeps its stale entries until its index is rebuilt: see
[Troubleshooting](troubleshooting.md#keyword-search-returns-a-thought-after-restore-that-does-not-contain-the-word).

**Logger name change: the vector-search backend's logger moved with the module.**
No schema change, and no behaviour change to search itself: only where its log
records appear.

- `engrava.extensions.vector_sqlite_vec` was re-homed to
  `engrava.infrastructure.sqlite.vector_sqlite_vec` (it was a SQLite adapter, not
  an extension); the old import path keeps working via an alias.
- The module's logger, `logging.getLogger(__name__)`, moved with it: it now
  reports as `engrava.infrastructure.sqlite.vector_sqlite_vec` instead of
  `engrava.extensions.vector_sqlite_vec`. The alias does not cover this: a
  logger's name comes from the real module's `__name__`, not the path used to
  import it.
- **What to do:** update any log-based alerting rule or dashboard filter keyed
  on the old logger name to the new one; otherwise those records stop
  appearing with no error or warning.

**A real row-version guard on the four update paths, and a new `revision`
column behind it.** **Schema change:** `user_version` 20 to 21, additive:
`thought`, `edge` and `action` each gain `revision INTEGER NOT NULL DEFAULT 0`
(not `embedding`, which carries no revision of its own). The migration runs
automatically on the next `ensure_schema()` / factory open; no backfill step
is needed, since the default already gives every pre-existing row `revision =
0`, identical to a freshly inserted one.

**What changed.** `update_thought` and `restore_thought` already carried a
version guard, but it compared `updated_cycle`: a cognitive-recency signal
nothing in the store ever advanced on its own, so an ordinary concurrent edit
passed it silently. That guard now compares and increments `revision`
instead, and the engine bumps it on every guarded write automatically (within
the signed 64-bit range), with no caller action required to arm it. `update_edge` and `update_action` gain
the same guard for the first time: before this release, neither could ever
raise `StaleDataError` under any circumstance.

**Who is affected.** Anyone relying on the previous silence: a competing edit
that used to land unnoticed (whether from a second task nested inside a
caller-owned hook on the same store, or, for the first time, from a
**second connection or process writing the same database file**) now makes
the guarded write raise `StaleDataError` instead. Code that never saw a
conflict because conflicts were invisible needs a retry idiom: re-read the
row, recompute the intended change, and reissue the call: do not replay the
original arguments against the stale read. See
[Concurrency](concurrency.md#optimistic-concurrency-and-staledataerror) for
the full contract.

**What did not change.** No public method gained, lost, or renamed a
parameter: `revision` is not a field on any domain model and is not
returned by `model_dump()` or any read path; it is an internal column the
guarded `UPDATE` statements alone read and write. There is still no
caller-supplied expectation to pass (no `expected_revision` argument on any
method): a caller cannot yet assert "reject this write unless the row is
still exactly the one I read"; only the engine's own automatic bump is
enforced. `create_thought` / `create_edge` / `create_action` are unaffected:
a newly inserted row simply starts at `revision = 0`.

**Stored timestamps are rewritten into one canonical UTC form.** The same
`user_version` 20 to 21 migration also rewrites stored timestamp text; it adds no
column of its own.

**What changed.** Engrava now stores every timestamp it accepts in one form,
`2026-07-01T00:00:00+00:00`: a value with an offset is converted to UTC, and a
value without one is read as UTC. On 0.6.x a value without an offset was stored
exactly as written and compared as text, so `2026-07-01 00:00:00` sorted before
every `2026-07-01T...` value of the same day, and a basic-format
(`20260701T000000`) or week-date (`2026-W27-3`) value sorted after every
extended value of the same year. An `expires_at` in those forms expired early, or
not until the next calendar year, and valid-time comparisons could match the
wrong rows.

**What the upgrade does.** The migration reads the stored values in
`thought.created_at`, `updated_at`, `last_accessed_at`, `expires_at`,
`valid_from`, `valid_until` and `archived_at`, and in `edge.valid_from` and
`valid_until`, that are not already in the canonical shape, and rewrites each
one it can read as an instant into that form. No instant changes, only the
text. A value that already has the canonical shape is not re-read, even if it
names an impossible date. Of the values it reads, one that cannot be read as an
ISO-8601 instant is left as it is and counted in one warning from the
`engrava.infrastructure.sqlite.engrava_core` logger, which names the affected
columns and their counts but not the values. The rewrite does not bump
`revision`, does not re-stamp `updated_at`, and writes no journal entry, so the
journal's hash chain still verifies.

**The same form applies to timestamps you pass in.** `cleanup_expired(now=...)`
and the journal's `get_entries(since=...)` compare their argument by instant,
reading a value without an offset as UTC, and raise `ValueError` for a value
they cannot read as a UTC instant; on 0.6.x the argument was compared as text.
MindQL `valid_at` / `valid_within` / `valid_between` literals are read the same
way (see [Bi-temporal model](bitemporal.md)). `engrava restore` writes a
snapshot's thought and edge timestamps in the canonical form, so a snapshot taken
on 0.6.x restores into the same form the upgrade produces; a value it cannot read
is restored as it was.

**Who is affected.** Anyone who stored timestamps without an offset or in a
non-extended ISO-8601 form: after the upgrade, expiry and valid-time comparisons
follow the real instant, with no action needed. Anyone who reads the database
file directly, or compares stored timestamp text outside engrava, now sees the
canonical form. Anyone passing a `now=` or `since=` value that cannot be read as
a UTC instant now gets `ValueError`.

**What to do.** Nothing, for the upgrade itself. If the warning above appears,
find the values in the named columns that are not ISO-8601 timestamps and repair
them.

**`store_embedding()`'s base row write and its vector-index update are now one
failure-atomic unit, and the embedding-identity check now runs on every call
instead of only the first.** No schema change.

**What changed.** `store_embedding()` now wraps the `embedding` row write and
the vector backend's index update (when a vector backend is configured) in
the same savepoint the four update paths above already use, so a failure in
the index update (e.g. a vector rejected by the vector backend) no longer
leaves the row write pending for a later, unrelated commit on the same
connection to pick up. Separately, `_ensure_embedding_model_lock` no longer
skips its comparison after the first call on a store instance: the stored
model name, dimension, and document-prefix fingerprint are now compared
against every embedding write and every `verify_embedding_model()` call, not
cached as "already verified" after the first one.

**Who is affected.** Anyone who kept one long-lived store instance around
while pointing it at a rotating or growing set of embedding models or
dimensions, relying on the mismatch check never firing again after the first
successful write. The next write with a different model name, dimension, or
document prefix now raises `EmbeddingModelMismatchError` instead of being
accepted silently, except the internal `dreaming-centroid` write, which is
exempt from this check. Anyone using a single model/dimension per store
instance sees no behaviour change from the identity check.

**What to do.** If a store instance is intentionally reused across different
embedding configurations, construct a new store instance (or a new database)
per configuration instead, or catch `EmbeddingModelMismatchError` and handle
the switch explicitly (re-embed, or route to a different store).

### 0.5 -> 0.6

Version 0.6 is a **schema-changing minor upgrade**. Do not roll it across old and
new workers sharing one database file. Back up the database, stop the 0.5
workers, let one 0.6 process run `ensure_schema()` (or `engrava migrate`) to
completion, and then start the 0.6 workers. The migration is automatic and
forward-only.

The core schema advances from `user_version = 18` to `user_version = 20` in two
additive steps:

| Step | Change | Existing-row behavior |
|---|---|---|
| 18 -> 19 | Adds `edge.metadata_json` | Existing edges read back `metadata == {}`. |
| 19 -> 20 | Adds nullable `thought.archived_at` | An older hygiene-archived row has no wall-clock timestamp and fails closed: it is not auto-GC-eligible while the wall-clock restore window is active. |

Neither step drops a table or rewrites user content. The columns are added
automatically with a neutral default or `NULL`. A physical pre-upgrade backup is
still required because downgrades and reverse migrations are unsupported.

Review these behavior changes before deployment:

- **Archived thoughts leave default retrieval.** `search_similar`, `search_fts`,
  `search_hybrid`, and `recall` now exclude `LifecycleStatus.ARCHIVED` rows by
  default. Pass `include_archived=True` for an archive-search call, or use
  `restore_thought(...)` to return a thought to `ACTIVE`. `list_thoughts` and
  `count_thoughts` retain their lifecycle-neutral behavior unless you filter
  them explicitly. This includes a thought that the TTL `archive` strategy
  archives: once expired, it drops out of default search too.
- **Query-vector dimensions fail loudly.** `search_similar` and the vector arm
  reject a vector whose length does not match the store dimension with
  `VectorDimensionMismatchError` (an `EngravaError` subclass). Code that caught
  the previous incidental `ValueError`, or relied on a wrong-dimension all-zero
  vector returning `[]`, must catch the typed error instead. All-zero or
  non-finite vectors, and empty ones on a store that declares no embedding
  dimension, remain a graceful empty result and increment
  `vector_arm_degradation_count`.
- **Custom embedding providers must expose a public `dimension`.**
  `EmbeddingProviderProtocol` has always required it, but nothing checked it at
  construction and the 0.5 core read it at exactly one site, off the query path,
  so a provider that kept the value privately (`self._dimension`, no public property)
  worked on 0.5 for as long as nothing called `verify_embedding_model()`, which
  is that site. 0.6 reads it on **every** vector search, before any comparison:
  unless a `sqlite-vec` backend is configured, whose own `vec0` table declares
  the dimension and is consulted first. Such a provider now raises
  `EmbeddingProviderContractError` (an `EngravaError` subclass) naming the
  provider class and the missing member:

  ```text
  embedding provider 'MyProvider' does not expose the required
  EmbeddingProviderProtocol member 'dimension'. Add a public 'dimension'
  property to 'MyProvider' — a private attribute such as '_dimension' does not
  satisfy the protocol.
  ```

  The fix is to add the property:

  ```python
  @property
  def dimension(self) -> int:
      return self._dimension
  ```

  The check is **lazy**: constructing a store with such a provider still
  succeeds, and a store that never searches by vector (and never calls
  `verify_embedding_model()`) is unaffected. Call `verify_embedding_model()`
  after construction to fail at startup instead; it raises the same typed error.
  This is not a contract change: the protocol required the member before 0.6;
  only the point at which it is read, and the error you get, have changed.
- **An edge stored with `decay_multiplier = 0.0` read back as `1.0` on 0.5.x.**
  The column held the value you wrote, but the decode tested it for truthiness
  and substituted the `1.0` default, so a deliberate `0.0` never survived the
  read. Because `update_edge` rebuilds the whole record from that read and
  writes every column back, any later change to such an edge (a new `weight`,
  or an `invalidate_edge` call closing its valid-time interval) persisted `1.0`
  over the stored `0.0`, unless that same call set `decay_multiplier` itself.
  0.6 decodes the column on presence rather than truthiness, so `0.0` now
  round-trips as written. **Upgrading does not restore a value that was already
  overwritten**: where a 0.5.x update replaced a stored `0.0`, the database now
  holds `1.0`, and 0.6 reads that `1.0` back faithfully. If you set
  `decay_multiplier = 0.0` on any edge deliberately, check those edges after
  upgrading and set the value again where it now reads `1.0`.
- **Malformed FTS syntax gets one safe retry.** A failed expert `MATCH`
  expression is retried through bare-query normalization, when that leaves a
  term, before the FTS arm is dropped; every failed first attempt increments
  `fts_match_failure_count`.
- **Recency has two explicit modes.** Existing `current_cycle` behavior remains,
  with an optional runtime `cycle_provider`. Callers without a cognitive cadence
  can select transaction-time recency with `recency_now`; supplying both explicit
  references raises `RecencyModeConflictError` rather than combining clocks.
- **A runtime `cycle_provider` is passive.** It supplies a cognitive cycle only
  when the call passes neither explicit reference, so an explicit `recency_now`
  wins; it is a runtime object and is never read from YAML.
- **Configuration validation is uniform.** Invalid values in supported config
  sections are rejected consistently whether the store is built from YAML or
  through the corresponding typed construction path. Fix invalid legacy values
  rather than relying on a path that previously skipped validation.
- **Enabled hygiene gains conservative wall-clock guards.** Memory Hygiene is
  still off by default. For a store that already enabled it in 0.5, omitted new
  fields resolve to a seven-day minimum inactivity age and a 30-day wall-clock
  restore window; archival also requires an active usage-history signal. Pass a
  fixed `now` when replaying a selection, and review the new defaults before the
  first 0.6 hygiene run. Existing hygiene archives without `archived_at` fail
  closed and are not auto-GC'd while the wall-clock window is active.

The new edge-metadata, derived-record, cycle-provider, and transaction-time
recency surfaces are additive. Existing stores do not enable automatic
derivation or a cycle provider merely by being migrated.

The derived-records seam adds `DerivedRecordProducerProtocol`, `DeriveGates`,
`DeriveResult`, an explicit `derive_existing()` backfill, and the deterministic
`StructuralSplitProducer` with paragraph and fixed-window modes. It reuses
ordinary thought and edge storage and needs no new schema table.

### 0.4 -> 0.5

The library upgrade is drop-in: `pip install --upgrade engrava` and your normal
startup. The schema migration runs automatically on the first `ensure_schema()` call as usual.

**Schema change (additive, zero data loss).** 0.5 steps the core schema from
`user_version = 14` to `user_version = 18` in four migrations:

| Step | Change | Existing-row behavior |
|---|---|---|
| 14 -> 15 | Adds the composite `edge(edge_type, to_thought_id)` lookup index | Query-plan improvement only; no row changes. |
| 15 -> 16 | Adds nullable `thought.action_outcome_score` and `idx_action_source_thought` | Existing thoughts have no action-outcome aggregate until linked terminal actions produce one. |
| 16 -> 17 | Adds nullable `thought.provenance` plus session/actor JSON expression indexes | Existing thoughts have no captured provenance. |
| 17 -> 18 | Adds `thought.pinned` and nullable `thought.archived_at_cycle` | Existing thoughts read as `pinned=False`; no row is treated as hygiene-archived. |

All four steps run automatically, in order, on first `ensure_schema()`:
each is committed on its own (there is no single transaction spanning all
four; `user_version` advances one step at a time as each step succeeds). They
add columns or indexes without dropping or rewriting user content.

Memory Hygiene is default-off. Merely calling `ensure_schema()` on an upgraded
database adds the columns but does not archive or delete records.

As with every schema-changing open, back up the database and quiesce other
writers before the first open (see
[Rolling upgrades](#rolling-upgrades-multiple-workers)).

**Breaking change for MCP-server users.** The Model Context Protocol server moved
out of `engrava` into its own package, **`engrava-mcp`**. Removed from `engrava`
in 0.5.0:

- the `engrava[mcp]` optional-dependency extra, and
- the in-engrava `engrava-mcp` console command.

Plain `pip install engrava` carries no MCP dependency on either release: on
0.4 the server's dependencies came only with the `engrava[mcp]` extra.

**Migrate as follows:**

| Before (0.4) | After (0.5) |
|---|---|
| `pip install "engrava[mcp]"` | `pip install engrava-mcp` (or `uvx engrava-mcp`) |
| `engrava-mcp` (installed by engrava) | `engrava-mcp` (installed by the `engrava-mcp` package) |
| client `mcp.json`: `command: engrava-mcp` | client `mcp.json`: `command: uvx`, `args: ["engrava-mcp"]` |

- **Watch out:** `pip install "engrava[mcp]"` against engrava 0.5 **does not fail**:
  pip ignores the now-unknown extra and installs bare `engrava`, so you may think
  the server was installed when it was not. Install `engrava-mcp` instead.
- Update any pinned requirement strings (`engrava[mcp]>=...`) to depend on
  `engrava-mcp`, not just reinstall.
- **Store config is unchanged:** the server still reads `ENGRAVA_MCP_CONFIG`
  (an `engrava.yaml`) or `ENGRAVA_DB_PATH`, and `ENGRAVA_MCP_READ_ONLY` still gates
  the write tools.
- `engrava-mcp` depends on `engrava>=0.5`, so if an app on engrava 0.4.x and an
  `engrava-mcp` share one database file, upgrade the app to 0.5 too.
- Don't run the old in-engrava `engrava-mcp` and the new `engrava-mcp` package
  against the same store at once during the cutover.

See the [`engrava-mcp` package](https://github.com/sovantica/engrava-mcp) for the
full server documentation (install, client config, tools/resources/prompts,
read-only mode).

### 0.3 -> 0.4

Version 0.4 introduces a second time axis: **valid time** (`valid_from` /
`valid_until`), the period during which a fact is true in the world, alongside
the existing transaction time (`created_at`). See
[The Bi-temporal Model](bitemporal.md) for the full feature, the four query
predicates, and `invalidate`. From an upgrade standpoint, the change is
**additive and automatic**:

**The migration runs on the first `ensure_schema()` call, with zero data loss.** The first time a
0.4 process calls `ensure_schema()` (most apps already do this at startup), the
core schema steps forward from `user_version = 12` (the 0.3 schema) to
`user_version = 14` in **two additive steps** (12 to 13 adds the valid-time
columns and their indexes; 13 to 14 adds the hot-path indexes), each committed
on its own as it succeeds, not as one shared transaction across both.
`pip install --upgrade engrava` plus your normal startup is all that
is required:

```bash
pip install --upgrade engrava
# your app's existing ensure_schema() call performs the migration on first open
```

What the migration does:

- **Adds two nullable columns** (`valid_from` and `valid_until`) to both the
  `thought` and `edge` tables, plus supporting indexes. Nothing is dropped or
  rewritten beyond adding columns; **no row is lost or modified in content**,
  and the row counts are unchanged.
- **Backfills existing thoughts conservatively.** A thought that has a recorded
  `created_at` gets `valid_from` backfilled from it (its valid-time lower bound
  starts where its transaction time started). `valid_until` is always left open
  (`NULL`).
- **Leaves legacy rows and all edges open-from.** A thought with no `created_at`
  (a legacy row) keeps `valid_from = NULL`. **Every existing edge** keeps both
  bounds `NULL`: the edge table has no calendar timestamp to source a date
  from, so the migration honestly leaves them open rather than fabricating one.
- **Adds four hot-path indexes.** A second additive step creates indexes that
  back the equality filters and the sort column hit on every common read
  (edges by their target thought, a thought's embedding by owner, listing
  thoughts in recency order, and filtering thoughts by type). This is a
  pure index addition: **no row is read, modified, or removed**, and the row
  counts are unchanged. The connection is also opened with `synchronous=NORMAL`
  and `busy_timeout=5000` (a PRAGMA-only change with no on-disk effect). Like
  the valid-time step, it runs automatically on the first `ensure_schema()` call with zero data loss.

**Structured (MindQL) queries are unchanged.** A query that uses no temporal
predicate behaves exactly as it did on 0.3. And because a `NULL` bound is treated
as an **open interval end** (unbounded start or unbounded end), the open-from rows above still match
`valid_now` and `valid_at` queries: an un-dated fact is treated as "valid since
the beginning of time", not as "excluded". So adopting valid time is incremental:
you can start annotating new facts whenever you like, and the old ones keep
surfacing in temporal queries until you choose to bound them.

**Search behavior changes (no migration, but worth knowing).** Two 0.4 fixes to
keyword/full-text search are not schema changes but do change results:

- **Bare full-text queries now `OR`-match** instead of `AND`-matching, so a
  natural-language query that returned *nothing* on 0.3 (because no document
  contained *every* word) may now return results. This is the intended fix; if you
  relied on strict all-words matching, use uppercase `AND` or a quoted phrase
  explicitly. See [Keyword query syntax](search.md#keyword-query-syntax-fts).
- Stored embeddings are **not** re-computed by the upgrade: the full-content
  embedding fix and the `max_seq_length` fix take effect only when a thought is
  re-written (re-created, or its `essence`/`content` updated), at which point it is
  re-embedded with the corrected input. Existing vectors are untouched until then.

> **Honest note about edges.** Because the upgrade cannot invent a `valid_from`
> for an edge that never had a date, every edge migrated from 0.3 carries
> `valid_from = NULL`. That is the correct "open lower bound", so those edges
> still match `valid_now` / `valid_at`. They will **not** match `valid_between`
> (which requires real bounds on both ends) until you set their bounds
> explicitly. This is expected, not a defect.

**New in 0.4 (additive, opt-in).** Thoughts and edges gain two optional,
nullable ISO-8601 fields, `valid_from` and `valid_until`; an open bound means
unbounded. Four MindQL `WHERE` predicates query valid time (`valid_now`,
`valid_at`, `valid_within`, `valid_between`), and `invalidate_thought()` /
`invalidate_edge()` close an interval without deleting. A REFLECTION inherits
the valid-time extent of its members. `execute_mindql()` is a store-level
convenience that runs a parsed `MindQLQuery` against the store's own
connection.

**MCP server.** 0.4 shipped an optional Model Context Protocol server behind an
in-tree `engrava[mcp]` extra. As of 0.5 the server moved to its own package,
[`engrava-mcp`](https://github.com/sovantica/engrava-mcp) (`uvx engrava-mcp`); the
`engrava[mcp]` extra and the in-engrava `engrava-mcp` command are removed. See the
0.4 to 0.5 notes below for migration.

This is a schema-changing minor upgrade, so follow the
[rolling-upgrades](#rolling-upgrades-multiple-workers) procedure (back up,
quiesce writers, migrate once, start new workers) if you run multiple processes
against one database file.

### 0.3.0 -> 0.3.1

- Patch release: **no schema change** (`user_version` stays at its 0.3.0 value),
  so it is safe to roll across multiple workers without a quiesce.

### 0.2.0 -> 0.3.0

- **No code or schema change.** 0.3.0 changes packaging, documentation and
  release metadata only: the library code is identical to 0.2.0, so no
  migration runs and nothing in your code needs to change.
- The graph, dream-edge and reflection settings are the same in both releases,
  so an existing database sees no difference. `SearchConfig` `default_graph_weight`,
  `graph_edge_decay` and `max_neighbors_per_candidate` default to `0.0`, `0.5`
  and `5`, and `SearchConfig.reflection_boost` defaults to `1.0`;
  `DreamingConfig.edges` defaults to `enabled=True`, and dream edges appear on
  the next consolidation run, with no retroactive edge creation for historical
  data; REFLECTION clustering (`run_consolidation()` creating
  `ThoughtType.REFLECTION` meta-thoughts) runs unless
  `DreamingGates.enable_reflections = False` is set, and likewise creates
  REFLECTIONs on the next consolidation run, with no retroactive clustering.
- The reflection surface is available in both releases: the `DreamingGates`
  fields `min_cluster_size`, `cluster_similarity_threshold`, `cluster_algorithm`
  and `enable_reflections`, `ConsolidationResult.reflections_created`, the
  `search_hybrid()` keywords `include_reflections` (`True` when omitted) and
  `reflection_boost` (the configured value when omitted), and the
  `search_reflections_only()` and `thought_exists_by_source()` helpers.
- `ConsolidationResult.reflections_created` is `0` unless a run creates REFLECTIONs, in both releases.
- Extension schema migration tracking is now part of the upgrade path.
- Upgrade-path CI validates the previous release against a wheel built from
  `HEAD`, not a fixed version pair or an editable checkout. That wheel still
  carries `HEAD`'s own `pyproject.toml` version (the release pipeline bumps
  the version later, in its own separate build), so it is not the exact
  wheel that gets published, only the same source tree.
  `ENGRAVA_UPGRADE_FROM_SPEC` is bumped on every release so the job always
  exercises last-released -> `HEAD`.
- Release notes and `CHANGELOG.md` now carry a dedicated `Database Changes`
  section for schema-affecting releases.

## Release Communication Rule

Any release that changes schema behavior must include a `Database Changes`
section in [CHANGELOG.md](../CHANGELOG.md) and in GitHub release notes.
