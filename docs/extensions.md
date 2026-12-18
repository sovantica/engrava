# Extensions

engrava provides lifecycle hooks, derived-record producers, embedding providers,
MindQL commands, and package manifests for extending the store without modifying
core code. This page covers the package-level patterns; the complete hook and
derived-record contracts are in [Extension hooks](extension-hooks.md).

## EngravaHooksProtocol

Lifecycle-hook implementations satisfy `EngravaHooksProtocol`:

```python
from engrava import (
    EngravaHooksProtocol,
    ThoughtRecord,
    ScoringContext,
    MindQLExtension,
)

class MyHooks(EngravaHooksProtocol):
    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Called after a thought is persisted. Return the (enriched) thought."""
        return thought

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Called after a thought is loaded from DB. Return the (enriched) thought."""
        return thought

    async def score_function(
        self, thought: ThoughtRecord, context: ScoringContext
    ) -> float:
        """Custom relevance score (reserved - not currently called by core)."""
        return thought.confidence or 0.5

    async def decay_function(
        self, thought: ThoughtRecord, elapsed_cycles: int
    ) -> float:
        """Decay multiplier used by an enabled Memory Hygiene pass."""
        return 1.0

    def mindql_extension_registry(self) -> dict[str, MindQLExtension]:
        """Reserved - not called by core, and not how MindQL verbs are wired."""
        return {}
```

> Core invokes `on_store`, `on_retrieve`, and `decay_function`.
> `decay_function` is called once per candidate when an enabled `run_hygiene()`
> pass reaches archive scoring; its return is clamped to `[0.0, 1.0]`, and a
> non-finite value fails safe to `1.0`. It is not a search or promotion hook.
> `on_store` fires as soon as a thought row is inserted: inside `bulk_store`
> that is per item, before the batch's own commit, so it can fire for a row
> that a later error in the same batch then rolls back. `on_retrieve` only
> covers reads through `get_thought`, `get_thought_versioned`,
> `get_thoughts` and `list_thoughts`; `update_thought`,
> `restore_thought`, `invalidate_thought`, and the read-back inside
> `get_or_create` / `upsert_by_hash` do not call it. `score_function` and
> `mindql_extension_registry()` are reserved and not called by core, and
> MindQL verbs are **not** wired through a manifest passed to the store either;
> the store uses a manifest only to apply its schema migrations. The one consumer
> of `mindql_extensions` is the `engrava` CLI, which discovers verbs through
> the `engrava.extensions` entry-point group. See
> [Available extension hooks](extension-hooks.md). Subclass
> `DefaultEngravaHooks` if you only want to override selected methods.

## Using Hooks

Pass hooks when creating a store (the store wraps an open connection):

```python
import aiosqlite
from engrava import SqliteEngravaCore

hooks = MyHooks()
# Abbreviated for brevity: see "Graceful shutdown" in deployment.md for the
# full shape, which also handles a failure. Close the store, then the
# connection, and only once store.close() has returned normally.
conn = await aiosqlite.connect("my.db")
conn.row_factory = aiosqlite.Row
store = SqliteEngravaCore(conn, hooks=hooks)
await store.ensure_schema()
# on_store / on_retrieve now run during CRUD; decay_function runs only when
# this store executes an enabled Memory Hygiene pass.
await store.close()
await conn.close()
```

## Default Hooks

If no hooks are provided, `DefaultEngravaHooks` is used. `on_store`,
`on_retrieve`, and `decay_function` are pass-throughs that return their input
unchanged. `score_function` is the one exception: it returns a priority-based
default score (`P1` maps to `4.0` ... `P4` to `1.0`), not a neutral value: harmless
because core never calls it, but not a no-op if you invoke it directly.

## Custom MindQL Commands

A custom command is an `MindQLExtension`. Its `handler` is an async callable
that the executor invokes with two positional arguments (a `ReadOnlyAccessor`
wrapping the store's connection and the parsed argument list) and returns a
`list[dict[str, object]]`. The accessor's only capability is `execute()`, which
runs a single `SELECT` statement; see [Extension Commands](mindql.md#extension-commands)
for the full read-only contract. The `MindQLExtension` fields are
`command_name`, `handler`, `description`, and `category` (there is no
`help_text` field):

```python
from engrava import MindQLExtension, ReadOnlyAccessor


async def _handle_stats(
    db: ReadOnlyAccessor,
    args: list[str],  # noqa: ARG001 - STATS takes no args
) -> list[dict[str, object]]:
    cursor = await db.execute(
        "SELECT thought_type, COUNT(*) AS n FROM thought GROUP BY thought_type"
    )
    rows = await cursor.fetchall()
    return [{row["thought_type"]: row["n"]} for row in rows]


STATS_COMMAND = MindQLExtension(
    command_name="STATS",
    handler=_handle_stats,
    description="Show thought statistics",
)
```

Then run it through the executor, passing the command in `extensions=` and
telling `parse()` which verbs are registered:

```python
from engrava import MindQLExecutor, parse

executor = MindQLExecutor(conn, extensions={"STATS": STATS_COMMAND})
result = await executor.execute(parse("STATS", known_extensions={"STATS"}))
```

## Dreaming Extension

The built-in `DreamingExtension` performs periodic memory consolidation:

```python
from engrava import DreamingExtension, DreamingConfig, DreamingGates

config = DreamingConfig(
    enabled=True,
    candidates_limit=100,
    promote_threshold=0.6,
    gates=DreamingGates(
        min_confirmations=2,
        min_age_cycles=1,
        max_promoted_per_run=20,
    ),
)

dreaming = DreamingExtension(config=config)
result = await dreaming.run_consolidation(store, current_cycle=42)
print(f"Promoted {result.promoted_count} thoughts")
```

`min_confirmations` applies only when `allow_zero_confirmation` is false.

The weighted-score cutoff is `DreamingConfig.promote_threshold`;
`DreamingGates` controls eligibility (confirmations, age, per-run cap, and the
clustering/quality thresholds). See [Dreaming](dreaming.md) for the full
configuration surface.

### Custom Signals

`DreamingSignalProtocol` is a callable protocol: implement `__call__(thought,
ctx)` returning a score in `[0.0, 1.0]`. There is no `name`/`weight` attribute
or `score()` method; a signal's weight is set separately in
`DreamingConfig.signals`, and the instance is wired in via
`DreamingExtension(config, custom_signals={...})`.

```python
from engrava import DreamingContext, DreamingExtension, DreamingConfig, ThoughtRecord
from engrava import Priority


class ImportanceSignal:
    """Custom scoring signal - must be callable as (thought, ctx) -> float."""

    def __call__(self, thought: ThoughtRecord, ctx: DreamingContext) -> float:
        if thought.priority == Priority.P1:
            return 1.0
        if thought.priority == Priority.P2:
            return 0.7
        return 0.3


# Register the signal AND give it a weight in the signals map, or it never runs.
dreaming = DreamingExtension(
    config=DreamingConfig(enabled=True, signals={"importance": 0.3}),
    custom_signals={"importance": ImportanceSignal()},
)
```

## Extension Manifest

For distributing extensions as packages, use `ExtensionManifest`:

```python
from pathlib import Path
from engrava import ExtensionManifest

manifest = ExtensionManifest(
    name="my-engrava-plugin",
    version="1.0.0",
    hooks_class=MyHooks,
    mindql_extensions=[],
    schema_migrations=[
        Path("migrations/001_initial.sql"),
        Path("migrations/002_add_tags.sql"),
    ],
)
```

### Migration files

Place SQL migration scripts alongside your extension package using the
convention `NNN_slug.sql` (e.g. `001_initial.sql`, `002_add_tags.sql`).
The runner sorts files lexicographically and applies them in order:

```
my_extension/
|-- __init__.py
|-- hooks.py
|-- manifest.py          # exports MANIFEST
+-- migrations/
    |-- 001_initial.sql
    +-- 002_add_tags.sql
```

Each `.sql` file should contain valid SQLite DDL or DML.  Use
`CREATE TABLE IF NOT EXISTS` to keep migrations idempotent.

### Migration file resolution

Relative paths in `schema_migrations` are resolved in this order:

1. **Absolute path**: used as-is (CI / developer override).
2. **`manifest.package_root` is set**: joined with `package_root`
   (useful for test fixtures or non-installable manifests).
3. **Default**: resolved via `importlib.resources.files` against the
   top-level package that contains `hooks_class`.  Works correctly for
   installed wheels, editable installs, and zipapps.

```python
from pathlib import Path
from engrava import ExtensionManifest

# Default (importlib.resources - recommended for distributed packages)
manifest = ExtensionManifest(
    name="my-plugin",
    version="1.0.0",
    hooks_class=MyHooks,
    schema_migrations=[Path("migrations/001_initial.sql")],
)

# Absolute path (CI / local dev)
manifest = ExtensionManifest(
    name="my-plugin",
    version="1.0.0",
    hooks_class=MyHooks,
    schema_migrations=[Path("/abs/path/to/001_initial.sql")],
)

# package_root override (test fixtures)
manifest = ExtensionManifest(
    name="my-plugin",
    version="1.0.0",
    hooks_class=MyHooks,
    schema_migrations=[Path("migrations/001_initial.sql")],
    package_root=Path(__file__).parent,
)
```

### Loading extensions with migrations

Pass manifests explicitly to `SqliteEngravaCore`.  Schema migrations are
applied automatically during `ensure_schema()`:

```python
import aiosqlite
from engrava import SqliteEngravaCore

# Abbreviated for brevity: see "Graceful shutdown" in deployment.md for the
# full shape, which also handles a failure. Close the store, then the
# connection, and only once store.close() has returned normally.
db = await aiosqlite.connect("my.db")
db.row_factory = aiosqlite.Row
store = SqliteEngravaCore(db, manifests=[manifest])
await store.ensure_schema()
# migrations/001_initial.sql and 002_add_tags.sql are now applied
await store.close()
await db.close()
```

Or use the opt-in discovery helper to load all installed extensions into a
library-created store:

```python
from engrava import SqliteEngravaCore, discover_manifests

store = SqliteEngravaCore(db, manifests=discover_manifests())
await store.ensure_schema()
```

> **Library boundary:** the `SqliteEngravaCore` constructor does not scan entry
> points by itself. A caller who builds the store by hand opts in by calling
> `discover_manifests()`. A store built from a configuration (`from_config()`)
> discovers when `manifests.discover: true` is set: the store itself calls
> `discover_manifests(strict=True)` once, at creation, after it has loaded the
> declared `manifests.paths`, and wires both lists in, so their schema
> migrations run during `ensure_schema()`. Building an `EngravaConfig` only
> records the setting; it scans nothing.

`discover_manifests` lives in `engrava.infrastructure.extension_discovery` and is
exported from `engrava`. The old `engrava.extensions.discovery` import path
still resolves to the same module, but importing it emits a `DeprecationWarning`
and it is removed in a later minor release.

#### A broken installed extension

An entry point that fails to load (its module raises on import, its factory
raises) or that yields something other than an `ExtensionManifest` is a broken
extension. What happens depends on who is discovering:

- A store built with `manifests.discover: true` fails to be created. The
  `ConfigError` names the entry point and the cause, and it is raised before
  the schema is created or any extension migration runs.
- `discover_manifests()` called directly keeps its lenient default: the entry
  point is skipped with a `WARNING` log and the rest are returned.
- `discover_manifests(strict=True)` raises the same `ConfigError` the store
  does, for a caller that wants a broken extension to stop its own startup.

`resolve_manifests(paths, discover=True)` is deprecated: it still appends the
discovered manifests, skipping a broken one with a warning, but it emits a
`DeprecationWarning` and is removed in a later minor release. Set
`manifests.discover` and let the store discover, or call `discover_manifests()`
and concatenate the result.

### YAML configuration

Manifests can also be declared in `engrava.yaml`:

```yaml
# Explicit dotted paths
manifests:
  - "my_plugin.manifest:MANIFEST"

# Auto-discover via entry points
manifests:
  discover: true

# Both
manifests:
  discover: true
  paths:
    - "my_plugin.manifest:MANIFEST"
```

### CLI discovery and its disable control

The `engrava` CLI has two additional discovery paths that are independent of
the library opt-in above:

- root CLI help and resolution of an otherwise unknown command scan the
  `engrava.cli` entry-point group and load values that provide Click commands;
  built-in commands resolve without that scan;
- the built-in `engrava query` command also scans `engrava.extensions`, loads
  manifests, and registers their `mindql_extensions` for that query.

These CLI scans do not pass discovered manifests to a store and therefore do
not apply their schema migrations. They do import and execute installed Python
entry-point code. The global `--no-extensions` option prevents both scans,
including during root help, built-in commands, and `query`. Set
`ENGRAVA_DISABLE_EXTENSIONS=1` for the equivalent process-level control. This
does not disable explicit manifest paths or library-side discovery configured on
an application-created store. Run the CLI in an environment containing only
trusted packages; use the Python API with explicit manifests when you need an
allow-listed extension set. See [Security and Trust Boundaries](security.md).

### Version tracking

The runner uses two bookkeeping tables:

- `extension_schema_migrations` is append-only history keyed by extension name
  and one-based migration index. Each row records the filename, a SHA-256
  content checksum, timestamp, and extension version at apply time.
- `extension_schema_versions` is a one-row summary containing the latest
  applied count, filename, timestamp, and extension version.

Migration identity is the unique basename in lexicographic order. After a file
has been applied, its position, basename, and SQL content are immutable: add a
new later migration instead of editing, renaming, reordering, or inserting a
file before history. Duplicate basenames are rejected even when their paths
differ.

Runner behavior at startup:

| State | Action |
|---|---|
| No history or summary (fresh install) | Prepare and apply all migration files |
| History is a valid prefix of the current files | Re-verify every applied filename/checksum, then apply only the pending suffix |
| History covers every current file | No-op after drift verification |
| Recorded count exceeds the current file count | Raise `ExtensionMigrationError` (downgrade detected) |
| History is non-contiguous or disagrees with the summary | Raise `ExtensionMigrationError` (bookkeeping corruption) |
| A history filename or checksum is stored as a BLOB, not TEXT, and the manifest declares migration files | Raise `ExtensionMigrationError`: `Corrupt migration bookkeeping: <field> is stored as <class>, not TEXT.` (since 0.8.1; 0.8.0 reported it as drift) |
| Applied filename, order, or checksum changed | Raise `ExtensionMigrationError` before pending SQL runs |

When the runner loads an extension's history, which it does for a manifest that
declares at least one migration file, it reads each row's `migration_file` and
`checksum` in `extension_schema_migrations` together with its SQLite storage
class. A value stored as a BLOB is corrupt bookkeeping even when its bytes spell
the right text: the error names the column as `<field>` and the class as
`typeof()` reports it (`blob`), so a damaged stored value is not mistaken for an
edited or renamed migration file. A manifest that declares no migration files
does not load the history; it counts the recorded migrations, and any recorded
migration is a downgrade. Other text columns, such as the history's
`extension_version` and the summary's `migration_file`, are not checked for
their storage class, except the legacy summary's `extension_version` below.

Databases created by older Engrava versions may have only the summary row. On
the first run with checksum history, the runner adopts the first recorded
number of current files as the baseline and stores their current checksums.
Because no older checksum exists, this cannot detect edits made before adoption;
drift detection for those files is prospective from that point onward. When the
runner would adopt that prefix (the summary records at least one applied
migration and no more than the manifest declares), a summary row whose
`extension_version` is stored as a BLOB is refused with the same
`Corrupt migration bookkeeping` error for `extension_version`; 0.8.0 adopted it
and recorded the text `b'...'` in the history. A row it would not adopt is
handled as before: a recorded count of zero leaves every declared file pending,
and a count above the declared files is a downgrade.

Every pending file is read, split into complete semicolon-terminated SQLite
statements, checksummed, and checked for forbidden transaction-control commands
before the first pending migration runs. The runner owns transaction state;
`BEGIN`, `COMMIT`, `END`, `ROLLBACK`, `SAVEPOINT`, and `RELEASE` statements are
rejected.

Each migration file runs in its own savepoint together with its history append
and summary update. A failure rolls back that file's SQL and bookkeeping, then
raises `ExtensionMigrationError` with the extension and filename. Successfully
completed earlier files have already been committed and remain applied; the
pending set is not one all-or-nothing transaction. Re-running resumes from the
first unapplied file after the problem is corrected by adding/fixing a migration
that has not yet been recorded.

An open of a database whose migrations are all recorded takes no write lock:
it reads the history once, outside any transaction, finds every file recorded
and matching the manifest, and returns. In WAL mode it does not wait for a
writer then; under a rollback-journal writer that holds the file exclusively
the read can still wait, under the open's budget. When anything is pending, the history, the summary and the drift checks are read
again under the write lock, as is each pending file's own application, so two
processes that open one database with pending migrations both succeed and each
file runs once: the process that takes the lock applies it, and the other finds
it recorded and skips it. A peer that holds the lock past the open's 60-second
budget makes the open raise `WriteContentionError` naming the setup or migration step.

Use a WAL-safe backup before applying migrations. Checksums protect migration
history from accidental drift; they do not authenticate an extension publisher
or make untrusted SQL safe.

## Subclassing SqliteEngravaCore

For deeper customization, subclass `SqliteEngravaCore` and override
the template methods:

```python
import aiosqlite

from engrava import SqliteEngravaCore, ThoughtRecord

class ExtendedStore(SqliteEngravaCore):
    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        """Override to produce a richer model type."""
        # Add custom field mapping here
        return super()._row_to_thought(row)
```

This is the recommended pattern for adding domain-specific fields to
the thought model without forking the core.

`update_thought` takes the field names of the record type `_row_to_thought`
returns, extra fields of a record subclass included, and refuses any other
name, an input alias too, so a subclass that declares an alias for a field
overrides `update_thought`.
