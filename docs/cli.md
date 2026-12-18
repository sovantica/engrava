# CLI reference

Engrava ships an `engrava` command-line tool for inspecting, querying, and
maintaining a database without writing code. This page documents every command
and option.

```bash
engrava [GLOBAL OPTIONS] COMMAND [ARGS]...
```

## Global options

These apply to every command and go **before** the command name:

| Option | Values / type | Default | Description |
|---|---|---|---|
| `--db` | path | `./engrava.db` | Path to the SQLite database. Falls back to the `ENGRAVA_DB` env var, then see the precedence below. |
| `--config` | path | none | Path to `engrava.yaml`. Falls back to the `ENGRAVA_CONFIG` env var. |
| `--format` | `table` \| `json` \| `csv` | `table` | Output format for commands that print records. |
| `--verbose` | flag | off | Emit DEBUG logs from Engrava modules to stderr for this invocation. Command data on stdout keeps its selected format. |
| `--no-extensions` | flag | off | Prevent loading both `engrava.cli` and `engrava.extensions` entry points. `ENGRAVA_DISABLE_EXTENSIONS=1` provides the same control. |
| `--help` | flag | none | Show help and exit (works on the root and on every command). |

**Environment variables.** `ENGRAVA_DB` and `ENGRAVA_CONFIG` are CLI fallbacks for
`--db` and `--config` respectively. An empty flag value falls through to its
variable: `--db ""` selects a non-empty `ENGRAVA_DB`, and `--config ""` selects a
non-empty `ENGRAVA_CONFIG`. For a command that acts on one database, a non-empty
`--db` wins, then a non-empty `ENGRAVA_DB`; for `remember`, `recall`, `link` and
`query` a configured `database.path` comes before `./engrava.db` (see
[Store resolution](#store-resolution-remember--recall--link)). `snapshot` and
`restore` may select a service database instead; see
[Service resolution](#service-resolution).
`ENGRAVA_DB_PATH` is engrava-mcp's variable and the CLI does not read it. To work
on the database engrava-mcp uses, pass that file's path with `--db`, or set
`ENGRAVA_DB` to it and leave out `--db` (a non-empty `--db` still wins).
`ENGRAVA_DISABLE_EXTENSIONS=1` activates `--no-extensions` before command
resolution, including for root help and built-in commands.

```bash
export ENGRAVA_DB=/data/engrava.db
engrava info                       # uses /data/engrava.db
engrava --db other.db info         # flag overrides the env var
```

## Commands

| Command | Purpose |
|---|---|
| [`info`](#info) | Show a metrics snapshot for the database. |
| [`verify`](#verify) | Verify the audit journal's hash chain. |
| [`query`](#query) | Run a MindQL query. |
| [`remember`](#remember) | Store a thought in one call and print its id. |
| [`recall`](#recall) | Search for thoughts relevant to a query and print ranked results. |
| [`link`](#link) | Create a typed edge between two thoughts. |
| [`snapshot`](#snapshot) | Export thoughts, edges, embeddings, and actions to a JSONL snapshot (not the audit journal). |
| [`restore`](#restore) | Restore a database from a JSONL snapshot. |
| [`gc`](#gc) | Garbage-collect archived thoughts (and optionally expired ones). |
| [`migrate`](#migrate) | Run pending schema migrations. |
| [`export`](#export) | Export thoughts to a portable JSON file. |

## Extension discovery

The executable discovers installed CLI extensions lazily. Built-in commands are
resolved without scanning `engrava.cli`. Root help scans that entry-point group
so installed commands appear in the command list, and an otherwise unknown
command triggers the scan so an installed extension command can resolve.

The built-in `query` command performs a second scan of
`engrava.extensions`. It loads each discovered manifest and registers its
`mindql_extensions` for that query. This query-time scan does not apply manifest
schema migrations (a mutation under `--config` opens the configured store, which
runs the migrations of the extensions that file lists: see [`query`](#query)).

Both scans import and may execute code from installed packages. Failed entry points are skipped with a warning
log, except one that raises a damaged-record error: that stops the command (`corrupt_record`, exit `1`), and the next
lookup scans again. Put `--no-extensions` before the command, or set `ENGRAVA_DISABLE_EXTENSIONS=1`, to prevent
**both** entry-point groups from being scanned or loaded:

```bash
engrava --no-extensions --help
ENGRAVA_DISABLE_EXTENSIONS=1 engrava --db memory.db info
engrava --no-extensions --db memory.db query "SELECT thought_id FROM thought LIMIT 5"
```

This control is specific to automatic CLI entry-point loading. It does not
disable explicit manifest paths or library-side `manifests.discover` settings
used by an application-created store. Continue to install only trusted packages;
see
[Security and Trust Boundaries](security.md#extensions-hooks-and-migrations).

`--verbose` enables DEBUG logging for the `engrava` logger hierarchy for the
duration of the command. Logs go to stderr, leaving JSON/CSV/table command data
on stdout.

## Service resolution

The `--service` option on `snapshot` and `restore` resolves the same way in both
commands:

| `--service` | Services config loaded? | Result |
|---|---|---|
| `--service NAME` (explicit) | either | Targets service **NAME**. Its database is looked up in the services `data_dir` if a config is loaded, otherwise in the **parent directory of `--db`** (i.e. `<parent-of-db>/NAME.db`). `snapshot` exits `1` if it does not exist; `restore` creates it. |
| omitted | yes | Falls back to `services.default_service`. |
| omitted | no | Operates on the single `--db` database (not service mode). |

In short: an explicit `--service` works even without a services config (using
`--db`'s directory as the data directory), while omitting it only enters
multi-service mode when a services config is present.

## Schema-version checks

The commands in this table check the database's schema version before they
act, and the two kinds of command are held to different rules:

| Kind | Commands | On a schema below head | On a schema above head |
|---|---|---|---|
| Destructive | `gc`, `restore`, a `query` that is a mutation (`CREATE`, `UPDATE`, `DELETE`, `INVALIDATE`) | **Refuses**, exit `1`, names `engrava migrate` | **Refuses**, exit `1` |
| Read | `info`, `verify`, `export`, `snapshot`, `recall` (with `--db` or the default path), a `query` that parses as `FIND`/`COUNT`/`SELECT` | Warns on stderr and runs anyway | **Refuses**, exit `1` |

Under `--config`, `recall` never applies a migration, so it refuses on a schema
below head as well as above it. It also refuses a database on which an extension
listed under [`manifests`](configuration.md#manifests) has migrations still to
apply, exit `1`, with one ASCII line on stderr and nothing on stdout. The refusal
path writes no other line itself; what every command writes (a warning from loading
the configuration, `--verbose` output) still comes first. The line starts `Database <path> has pending extension migrations (<name>, <name>);
'recall' does not apply them.`, naming the database and the pending migration
files (sorted), and goes on to say how to apply them.

`engrava --config engrava.yaml recall QUERY --json` refuses with the same plain
line, not a JSON object. Any character in the path or a name outside printable
ASCII is written as a Python escape (`\n`, `\xe9`, `\u2028`), so the refusal is
always one line. The core and extension checks read one snapshot inside one read
transaction, which is rolled back before the search; the search then uses the same
connection, so it can see a commit made after the checks. `recall` writes nothing
on the refusal path. Apply the
migrations with `ensure_schema()` on a store opened with the same manifests
(`SqliteEngravaCore.from_config()` does it), or run a configured write command:
`remember`, `link` or a mutating `query` apply them as they open the store. A
manifest whose migration files fail the runner's own checks (a missing file, an
edited applied file, a summary that disagrees with the history) is not a pending
refusal: it is the unexpected-error failure described under
[Store resolution](#store-resolution-remember--recall--link), exit `1`. A
successful configured `recall` may still stage access counts when dreaming tracks
access.

`remember` and `link` do not migrate the core schema of a database that already
exists. Below head they refuse, exit `1`, naming `engrava migrate`; above head they refuse
the way the commands above do. A path that does not exist yet is created at
head, and so is an empty file (no bytes, no schema).

A destructive command never deletes rows through an engine that does not
understand the schema it is deleting from: that gap is how a deleted thought
could come back on an unmigrated database (see
[Deletion on a database that has not been migrated](known-limitations.md#deletion-on-a-database-that-has-not-been-migrated)).
Apart from `recall` under `--config` (which refuses a core schema that is not at
head, and pending extension migrations), a read command is allowed to attempt
anyway, because refusing an ordinary read over a pending migration would be a worse failure than the one this replaces,
but it is never silent about the gap. `query` classifies by the **parsed**
command, not by the fact that you typed `query`: a registered extension
command can write, and a mutation does write, so each is refused like a
destructive one whenever the schema is behind.

`migrate` is not in either row: running the pending migrations (or refusing
to, when the database is a populated pre-history schema `ensure_schema()`
cannot safely bootstrap, or is stamped above this build's head version) is
its entire job.

A refusal is a plain message on stderr, exit `1`, and nothing on stdout:
also under `--json` and `--format json`. It is not an `engrava.cli.error.v1`
object.

```bash
$ engrava --db old.db gc
Database schema is at version 11; this engrava build's head version is 22. Run 'engrava migrate' before running 'gc' on it.
$ echo $?
1
```

## A damaged stored record

A thought or edge whose stored `metadata_json` or `provenance` cannot be decoded (see
[A damaged stored record](error-handling.md#a-damaged-stored-record)) stops the commands that read it. `recall`,
`query` (a read over an invalid UTF-8 payload, or a mutation whose domain call refuses a damaged record), `snapshot`,
`export` and `gc` exit `1` with the error kind `corrupt_record`. Except for a `query` read, the error names the record
(its kind, id and columns, never the stored text). A `query` read over an invalid UTF-8 payload never names the id: it
names the kind and columns only for a `FIND` or `COUNT` over one table failing in that table's own payload column, and
any other query leaves the source unknown (see "Raw readers" under
[A damaged stored record](error-handling.md#a-damaged-stored-record)). A `query` mutation also exits this way when the
revision read after a successful call meets a damaged record; the mutation has then already been applied, and no outcome row is printed. `recall` carries the kind in its
`--json` error object (`"error": "corrupt_record"`); the other commands print
`<command>: <database>: corrupt_record: <message>` on stderr. `snapshot` and `export` write no output file (an existing
one stays byte-identical), the `gc` pass that meets the record deletes nothing and journals nothing (with `--expired` and
`ttl.strategy: delete`, an expiry pass that already ran stays committed if the archived pass meets the record), and `info` reads no payload and still succeeds.
`restore` replaces a damaged row with the snapshot's, and `restore --clear` removes it. A provenance SQLite itself
cannot parse blocks a restore that would replace or clear that row: it exits `1` with `corrupt_record`, naming the row,
and writes nothing (the recovery is on the page above).

## Unreadable or corrupt databases

`info`, `verify`, `gc`, `migrate`, and `export` open the configured database
before doing anything else, and so do `snapshot` and `restore` when no
`--config` is also given. `query` first resolves its database as `remember` does
(reading `--config` when no `--db` is given; a `--config` that cannot be read
exits `1` without naming a database), then opens it. A file that exists but is
not a valid SQLite database (truncated, corrupted, or a plain text file), a path
that is a directory, or any other failure while opening it exits `1` with a
message naming the configured path (for `query`, the database it resolved),
never a stack trace and never a hang (a database worker that never answers is the one exception: see
[If the worker never answers](deployment.md#if-the-worker-never-answers)):

```bash
$ engrava --db corrupt.sqlite info
info: corrupt.sqlite: unexpected DatabaseError: file is not a database
$ echo $?
1
```

The named path is exactly the one the invocation was configured with (via
`--db`, `ENGRAVA_DB`, or the CLI's own default), never resolved to an absolute
path the caller did not supply. Rerun with `--verbose` to log the caught
exception's stack (frame filename, line, and function only, the same
deliberately-not-a-full-traceback shape the `remember` / `recall` / `link`
`unexpected_error` exit code uses, below) at `DEBUG` for a bug report.

`snapshot` and `restore` are the two exceptions: when `--config` is also
given to either, the CLI loads it in its own group callback, before either
command's body (and this boundary) ever runs. A `--config` value the
loader itself rejects (missing, unparseable YAML, or the wrong shape)
still exits `1` with a clean `Error: ...` message from that same callback.
A `--config` path that cannot even be opened or read (a directory, a
permission error, content that is not valid UTF-8) also exits `1` with a
one-line message from that callback, in the shape above but naming the
subcommand and the `--config` path, for example
`snapshot: engrava.yaml: unexpected IsADirectoryError: [Errno 21] Is a directory: 'engrava.yaml'`.

The `--service` branch of `snapshot` / `restore` resolves a different,
per-service path through service resolution (see above) instead: an
unclassified failure there is not yet named this way either.

### `info`

Shows a metrics snapshot (counts, etc.) for the current database. Takes no
command-specific options.

```bash
engrava --db engrava.db info
# Database: engrava.db
# Metrics schema version: 3 (database schema version: 22)
# Thoughts: 128 ({'OBSERVATION': 100, 'REFLECTION': 28})
# ...
```

The two version numbers are unrelated and are named separately on purpose:
`metrics schema version` is the shape of the `EngravaMetrics` object returned
by `await store.metrics()` (bumped when a field is added to that dataclass),
and `database schema version` is the database's own `PRAGMA user_version`:
the one [Schema-version checks](#schema-version-checks) above gates on.
`--format json info` carries the same two numbers as
`metrics_schema_version` and `database_schema_version`, and has no
`schema_version` key; see the [Upgrade Guide](upgrade.md#06---07) if you parse
that JSON.

Use this after an upgrade or a restore to confirm the database is readable and
the counts look right.

### `verify`

Verifies the [audit journal](audit-trail.md)'s hash chain. It walks every
recorded `journal_entry` in sequence order, recomputes each SHA-256 hash, and
checks the parent-hash linkage. Takes no command-specific options. The chain is
verified **regardless of whether journaling is currently enabled**, so a journal
recorded in an earlier session is still auditable.

```bash
engrava --db engrava.db verify
# Journal integrity OK — 128 entries verified.

engrava --db engrava.db --format json verify
# {"valid": true, "entries_checked": 128, ...}
```

The exit code is **`0`** when the chain verifies, **`1`** when it does not (the
text output names the first broken `sequence`, and the JSON output carries
`first_invalid_sequence` / `error_message`; a `sequence_number` that is not an
integer is reported before any row is read, with no sequence and
`entries_checked: 0`) or when the database is missing,
so it drops straight into a CI job, a pre-backup hook, or a monitoring check. An
empty or absent journal verifies as valid with `entries_checked: 0`; the text
output then adds one sentence on the end of its line: `Journal recording is
opt-in: set journal.enabled: true in engrava.yaml to record thought and edge
mutations and action state transitions made through that configuration.` (the
JSON output and the exit code do not change). Entries
written before 0.8.0 verify in the earlier hash format, which binds less (see
[Audit Trail](audit-trail.md#verifying-integrity)): the text output then says how
many there are, and the JSON output carries `legacy_entries`.

Read the [Security model](audit-trail.md#security-model--guarantees) first: this
is a keyless in-file chain, so it detects accidental corruption and naive edits,
not a chain-aware actor who rewrites the whole `.db`.

### `query`

Executes a [MindQL](mindql.md) query and prints the results in the chosen
`--format`.

```bash
engrava query "MQL"
```

The `MQL` string is a positional argument. It accepts `FIND`, `COUNT`, `SELECT`,
registered extension commands, and the four mutations `CREATE`, `UPDATE`, `DELETE`
and `INVALIDATE`:

```bash
engrava query "FIND thoughts WHERE lifecycle_status = 'ACTIVE'"
engrava query "COUNT thoughts WHERE priority = 'P1'"
engrava --format json query "SELECT thought_id, essence FROM thought LIMIT 5"
engrava query "FIND thoughts WHERE valid_now"          # only currently-valid facts
engrava query "UPDATE THOUGHT 't-100' SET priority = P1"   # prints the outcome row
```

The bi-temporal `valid_now`, `valid_at`, `valid_within`, and `valid_between`
predicates work here too: see [MindQL](mindql.md) for their full semantics.

**Which database.** `query` resolves its database exactly as the
[memory verbs](#store-resolution-remember--recall--link) do: a non-empty `--db`
(or `ENGRAVA_DB`) first, then the `database.path` of `--config`, then
`./engrava.db`. The existence check and the schema gate apply to that resolved
database. So `engrava --config engrava.yaml query "FIND thoughts"` with no
`--db` reads the database `engrava.yaml` names, not `./engrava.db`; a
`--config` that is missing or malformed is an error (exit `1`)
whenever it is the one being read.

**Mutations.** A mutation takes the destructive schema gate (a database below
head is refused, naming `engrava migrate`), then writes through the resolved
database and prints one outcome row (`command`, `entity`, `id`, `revision`) in
the chosen `--format` (except when the revision read after the write meets a
damaged record: see [A damaged stored record](#a-damaged-stored-record)). It is
committed when the command exits. Under `--config`
the statement runs through the store that file configures, built from the
configuration read while resolving and opened at the database that was gated:
the journal, hooks, hygiene policy and embedding provider apply, and opening the
store runs the pending migrations of the extensions the file lists, as `remember`
does. With `--db` (or `ENGRAVA_DB`) it runs through a bare store at that path.
The statements, their refusals and the outcome row are described under
[Mutations](mindql.md#mutations).

**Two named query errors.** When a mutation fails with `ThoughtNotFoundError` or
`InvalidRevisionTokenError`, `engrava query` reports it as `Query error: <message>` on stderr, in the
style of the other MindQL execution errors: for example `Query error: Thought not found: absent` for
`DELETE THOUGHT 'absent'`, or `Query error: Invalid revision token: ...` for an `EXPECT REVISION` token
that cannot be decoded or that was issued for another thought. Nothing is printed on stdout, under
`--format json` too, the mutation makes no change to the target record, and the exit code is `1`.

## Store resolution (`remember` / `recall` / `link`)

`remember`, `recall`, and `link` are the one-shot memory verbs: store or
search a thought, or create an edge, in a single invocation: no `python -c`
needed. They resolve the database they act on through the same two-tier
precedence, highest first, plus the CLI's own default:

1. A non-empty `--db` (or `ENGRAVA_DB`). This wins outright: with a non-empty
   `--db`, a `--config` file (even a missing or malformed one) is never
   read by these three commands at all. **`--db ""` does not count as given**:
   it is resolved the same way an *omitted* `--db` is (falling through to
   a non-empty `ENGRAVA_DB`, then to the configuration and default tiers below), because this tier tests
   the value by truthiness, not by whether the flag appeared on the command
   line at all. `--db .` or `--db ./engrava.db` are values; `--db ""` is not.
2. Otherwise, a `--config` file's own `database.path`: loaded the same way
   `SqliteEngravaCore.from_config()` loads it, so a configured `embeddings`,
   `search`, and `journal` section all apply. This is why these three
   commands exist separately from a bare connection: `recall` over a
   configured embedding provider runs the same hybrid search a direct
   library `recall()` call would, vector arm included. A non-empty `--config`
   you named is validated here unconditionally: a file that does not exist,
   or that fails to parse, is always an error (exit `2`) rather than being
   silently treated as though `--config` had never been given. **`--config
   ""` is, by the same truthiness rule as `--db` above, indistinguishable
   from omitting `--config` entirely**: it is never validated, and this
   tier never fires for it.
3. Otherwise, the CLI's own default (`./engrava.db`).

Exactly one tier fires per invocation; `--verbose` reports which one and the
resolved path. None of the three commands takes a `--service` option
(unlike [`snapshot`](#snapshot) / [`restore`](#restore)), so a service
selected via `services.default_service` is never reachable from any of the
three: that config section is consulted only by `snapshot` / `restore`
themselves.

**Creation.** `remember` and `link` create the resolved database (and its
parent directory) if it does not already exist, printing the path to stderr.
The core schema of a database that already exists is never migrated by them; see
[Schema-version checks](#schema-version-checks).

```bash
$ engrava --db new.db remember "first thought"
Created database: new.db
091aa106-fcc0-45a3-a19b-d335ad05ea45
```

`recall` never creates a database: a read against a database nobody wrote to
yet exits `3` naming the resolved path, rather than silently reporting zero
hits:

```bash
$ engrava --db missing.db recall "anything"
Database not found: missing.db
$ echo $?
3
```

**Exit codes**, consistent across all three:

| Code | Meaning |
|---|---|
| `0` | Success. |
| `1` | A database refused for its schema version, or, for `recall` under `--config`, for extension migrations still to apply (see [Schema-version checks](#schema-version-checks)), or an **unanticipated** failure: anything the command's own validation does not specifically check for (a corrupt database file, a directory given as `--db`, an unreadable or non-UTF-8 `--config`, ...). Every one of these three commands runs its whole body under a single error boundary: a check the command performs itself (below) keeps its own specific code and `error` kind, but *any other* exception is converted here instead of tracebacking. For an unanticipated failure the message names the resolved database's path, right after the command name, followed by the exception's own type and text (e.g. `recall: /data/store.db: unexpected DatabaseError: file is not a database`), actionable, and specific to *this* invocation's database rather than leaving an operator running against several stores to guess which one failed. It is never a stack trace; either half of the exception's own description falls back to a fixed placeholder if it cannot be read safely, and a genuine Ctrl-C or `sys.exit()` raised while that message is being built escapes immediately instead of becoming this exit code at all. The path is only named once the database has actually been resolved: a failure earlier than that, such as a non-UTF-8 `--config`, falls back to the path-free `recall: unexpected ...` form. Rerun with `--verbose` to log the caught exception's stack (to stderr, at `DEBUG`) for a real bug report, deliberately not a full traceback: it lists each frame's filename, line number, and function name, read from the exception's own traceback without calling the exception's formatter (or a cause's, a context's, or an exception group's) a second time. That trade gives up some diagnostic detail (no chained-exception text, no source lines, no local variables) for a Ctrl-C or `sys.exit()` landing while `--verbose` builds that output escaping immediately too. |
| `2` | A usage or validation error: an unknown edge type, `link` given the same id for `FROM` and `TO`, an empty `TEXT`, a malformed `--meta` / `--filter` token, a `--meta` the store would refuse (`invalid_metadata`), an out-of-range `--top-k` / `--weight`, or a non-empty `--config` that does not exist or fails to parse. The message names the offending value when available, and for an enum, every valid member. |
| `3` | The resolved database does not exist (`recall` only, `remember` / `link` create it instead). |
| `4` | `link` named a `FROM` or `TO` thought that does not exist. The message names it, when available. |

Exit `2` is also what a small, non-exhaustive set of failures Click itself
catches use: see **What is never JSON** below for why those are plain text
regardless of `--json`, and for the honest (not exhaustive) rule a consumer
should apply instead of expecting a closed list.

**`--json` errors.** Once a `--json` failure reaches the command's own code
(`--type` / `--priority` / `--top-k` / `--weight` already parsed and `--json`
already known), an ordinary exception becomes a JSON object, never a bare
traceback, whatever raised it: every specific `error` kind below
keeps its documented exit code, and anything neither this command nor its
libraries were specifically checked for still becomes one, under `"error":
"unexpected_error"`, exit `1` (see the exit-code table above). This does
**not** cover a failure Click's own argument parser rejects before that code
ever runs (a bad flag, an invalid choice, a missing value), which is plain
usage text at exit `2` whether or not `--json` was given, because `--json`
itself has not necessarily been parsed yet; see **What is never JSON** below
for the full, non-exhaustive list. It also does not cover a genuine Ctrl-C or
`sys.exit()` (even one that only surfaces while this CLI is building that
very failure's message, or, under `--verbose`, while it is building that
message's stack log), which propagates immediately, exactly as it would
from a command's own body, rather than becoming a JSON object at all. A
schema-version refusal is not covered either, and neither is the refusal
`recall` gives under `--config` for pending extension migrations: each is a
plain message on stderr (see [Schema-version checks](#schema-version-checks)).

```json
{"schema": "engrava.cli.error.v1", "error": "invalid_edge_type", "message": "Invalid edge type 'MADE_UP'; valid values: ASSOCIATED, DEPENDS_ON, DERIVED_FROM, MESSAGE_OF, BRIDGE, CONSOLIDATED_FROM, CONTESTED_BY, SUPERSEDES"}
```

`schema` is a plain version string (not a URL): there is no schema registry
to publish a URL against. `error` is a short machine-readable identifier
(`invalid_edge_type`, `invalid_endpoints`, `missing_thought`, `database_not_found`,
`malformed_meta`, `invalid_metadata`, `malformed_filter`, `empty_text`, `invalid_top_k`,
`invalid_weight`, `invalid_config`, `unexpected_error`); `message` usually
contains the offending value, or (for `unexpected_error`) the underlying
exception's type and text. It does not always: an `invalid_config` or
`missing_thought` whose underlying `ConfigError` / `ReferentialIntegrityError`
is a third-party subclass, or whose relevant field (the config error's
`message`, or the referential error's `column` / `referenced_id`) is present
but not the plain type this CLI requires before using it, instead gets a
fixed message. That detail is **omitted**, not attempted and failed to
read: this CLI validates a field's type (and, for `missing_thought`, that
it names one of the two real columns and matches the id this invocation was
actually given) before ever reading it for display, and shows nothing at
all rather than a value it did not validate.

**Reading `--json` errors from stderr.** The JSON object above is always the
*last line* written to stderr, and nothing this CLI controls writes anything
else to stderr afterwards: the write happens once, after every cleanup a
failing invocation still had open (closing a database, for instance) has
already run to completion, never before it. It is not always the *only*
line, though: `remember` / `link` echo a `Created database: ...` notice to
stderr the first time they create the resolved database, before anything can
fail, and `--verbose` writes its own resolution notice (and, on an
unanticipated failure, the caught exception's stack: filename, line number
and function name per frame, not a full Python traceback, and typically
multiple lines) to stderr as the invocation proceeds: all of that precedes
the JSON object on a failing run, never follows it. Neither notice is
guaranteed to be a single line: both echo caller-supplied text (a path, an
exception's own message)
raw, and a value containing a literal line feed reproduces it, spreading
that one notice over more than one line of output.

A consumer should therefore `json.loads()` only the **last non-blank
element** of stderr, not the whole stream. `stderr.split("\n")` and
`str.splitlines()` both recover the same final element reliably: the error
object's own `ensure_ascii=True` encoding (see
`_emit_and_exit` in `engrava.cli.memory_commands`) guarantees it never
contains a literal U+0085/U+2028/U+2029: the three Unicode line separators
`str.splitlines()` treats as breaks but a strict `"\n"` split does not, so
nothing inside the object itself can make the two recipes disagree about
where it ends; the test suite proves this directly by embedding a U+2028 in
a `--db` path and checking that both recipes decode the identical object.
What the two recipes do **not** agree on is the *earlier* lines: one of
those separators inside an echoed path or a stack line makes
`str.splitlines()` split that line into extra fragments, where a strict
`"\n"` split keeps it intact as one. That only matters to a consumer who
also parses the earlier lines (recovering an echoed `Created database:
...` path exactly, say), and for that, split strictly on `"\n"`. For
recovering only the final error object, either recipe is safe.

**What is never JSON, `--json` or not.** A failure Click itself rejects
*before* this command's own code (and therefore before `--json` has even
been parsed) always prints Click's own plain usage text to stderr and exits
`2`. This is **not a closed list**: it is everything Click's own argument
parser rejects on its way to calling this command's body, and that surface
belongs to Click, not to this CLI. Known examples include an invalid `--type`
/ `--priority` choice on `remember`, a `--top-k` or `--weight` that does not
parse as a number, a missing required argument (`TEXT`, `FROM`/`TO`, `link`'s
`--type`), an unknown option at the root or subcommand level, an unexpected
extra argument, an invalid root `--format`, and a missing value for any
option that takes one (`--db`, `--config`, `--meta`, `--filter`, `--top-k`,
`--weight`, `--type`, `--priority`). The rule for a consumer: **if `--json`'s
own JSON object was never confirmed to have been reached (i.e. you cannot
rule out a parse-phase rejection, a schema-version refusal or a pending-extension-migrations
refusal), do not assume stderr decodes**; attempt `json.loads()` and fall back to treating the raw text
as plain text on failure, rather than relying on an enumerated exception list (this one or
any other) to be complete.

One parse-phase footgun worth naming explicitly: an option that takes a
value (`--meta`, `--filter`, `--top-k`, `--weight`, `--type`, `--priority`)
**consumes the very next token as that value, even if it looks like another
flag**, so a missing value does not reliably produce an error at all:
Click's ordinary behaviour, not a bug, for these six. Use `--option=value`
(`=` syntax) when a value might otherwise be ambiguous with a following flag,
rather than relying on Click to catch the omission.

`--db` and `--config` are **not** on that list. A `--db` or `--config` value
starting with `-` is a rejected usage error (exit `2`, Click's own plain usage
text, `--json` or not, see **What is never JSON** above), so
`engrava --db --json remember "x"` fails rather than taking `--json` as a
database path. A caller who genuinely needs such a path can disambiguate it the
usual shell way, by prefixing it (`--db ./--json`).

### `remember`

Stores `TEXT` as a thought and prints its id. Built over `create_thought()`
with an explicitly constructed `ThoughtRecord`. Without `--type` and
`--priority` the thought is an `OBSERVATION` at `P2`, as the library's
`remember()` stores it.

| Option | Type | Default | Description |
|---|---|---|---|
| `TEXT` | positional | required | Content to store. `-` reads it from stdin instead. |
| `--type` | thought type | `OBSERVATION` | One of `TASK`, `OBSERVATION`, `BELIEF`, `REFLECTION`, `OUTPUT_DRAFT`, `NOTE`, in any letter case (`note` stores `NOTE`). |
| `--priority` | priority | `P2` | One of `P1`, `P2`, `P3`, `P4` (`P1` highest), in any letter case. |
| `--meta` | `KEY=VALUE` | none | Metadata entry (repeatable). Values are stored as strings. |
| `--dedup` | flag | off | On identical existing content in the same scope, record a confirmation and print the *existing* id instead of inserting a duplicate. |
| `--json` | flag | off | Emit a JSON object (schema `engrava.cli.remember.v1`) instead of a bare id. |

```bash
engrava --db my.db remember "User prefers concise answers"
engrava --db my.db remember "Escalate the outage" --type REFLECTION --priority P1
echo "piped content" | engrava --db my.db remember -
engrava --db my.db remember "tagged" --meta topic=weather --meta lang=en
engrava --db my.db remember "same content twice" --dedup   # run again: same id, no new row
```

`--json` output:

```json
{"schema": "engrava.cli.remember.v1", "thought_id": "091aa106-fcc0-45a3-a19b-d335ad05ea45", "deduplicated": false}
```

`deduplicated` is `true` only when `--dedup` was given **and** it matched an
existing thought: the printed `thought_id` is that existing thought's, not a
new row's.

A `--meta` the store would refuse is a usage error: kind `invalid_metadata`, exit
`2`, and nothing is written (no thought, and no database file if none existed).
That covers a `scope` outside `^[a-z0-9][a-z0-9_.:-]{0,63}$` (for example
`--meta scope=Team`) and metadata over the 64 KiB size cap. The message names
`scope` and shows the value as typed, cut short when it is long. See
[Memory scopes](concepts.md#memory-scopes).

### `recall`

Searches for thoughts relevant to `QUERY` and prints ranked results. Calls
the library `recall()` directly, so it behaves exactly like a direct library
call against the same database or config: unlike a bare connection, which
has no embedding provider and so no vector arm at all. This is not a
substitute for [`query`](#query): `query` runs structural MindQL reads (`FIND` /
`COUNT` / `SELECT`) with no ranking and no embedding provider; only a `query`
mutation under `--config` runs through the configured store and its provider.

| Option | Type | Default | Description |
|---|---|---|---|
| `QUERY` | positional | required | Natural-language text to search for. |
| `--top-k` | int | `10` | Maximum results to return. |
| `--filter` | `KEY=VALUE` | none | `KEY` is a metadata filter path (a dotted key such as `a.b` addresses a nested field); equality only; repeatable, different keys AND-combine, a repeated key keeps its last value. |
| `--json` | flag | off | Emit a JSON object (schema `engrava.cli.recall.v1`) instead of a formatted table. |

Under `--config`, `recall` opens the configured store but never applies a
migration, core or extension. It refuses a database that is not at the current
core schema, and one on which a listed extension has migrations still to apply
(`engrava --config engrava.yaml recall QUERY --json` included): see
[Schema-version checks](#schema-version-checks) for the refusal and how to
clear it.

```bash
engrava --db my.db recall "concise answers"
engrava --db my.db recall "tagged" --filter topic=weather --top-k 5
engrava --config engrava.yaml recall "concise answers" --json
```

Three checks run in this order. A `KEY` missing an `=` is `malformed_filter`,
exit `2`, checked before the database is even resolved. Next, a database
that does not exist exits `3` (see above), whatever the filter's path
validity. Only once the database is confirmed to exist does a `KEY` that is
not a valid metadata filter path (`FieldPredicate`'s own path grammar, not
a rule this command adds) become `malformed_filter`, exit `2` too: the
offending `KEY=VALUE` token is named in the message.

`--json` output:

```json
{"schema": "engrava.cli.recall.v1", "query": "concise answers", "top_k": 10, "backends_used": ["fts5", "priority"], "results": [{"thought_id": "091aa106-fcc0-45a3-a19b-d335ad05ea45", "score": 0.5142857142857143, "essence": "User prefers concise answers"}]}
```

#### Notes on stderr

A successful `recall` can print one of the following notes on stderr after its
results. stdout, the `--json` payload and the exit code
never change, and a failed `recall` prints neither note.

The vector arm was skipped because no embedding provider is configured (a plain
install, or a `--db` database):

> Note: recall did not use vector search because no embedding provider is configured. To search by meaning, see https://docs.engrava.ai/guides/embeddings/

To hide this note on a database at the current schema, put the database under
`database.path` and set `default_vector_weight: 0` under `search` in an
`engrava.yaml`, then run `engrava --config engrava.yaml recall ...` without
`--db` or `ENGRAVA_DB`.

The vector arm ran, with a vector from a provider, and found nothing, and the
store holds no embedding row at all, so there was nothing to compare against:

> Note: vector search returned no matches and the store has no embedding rows. Embeddings are stored automatically with a provider and embeddings.auto_embed: true, by backfill_embeddings() with a provider, or by store_embedding() with your own vectors: https://docs.engrava.ai/guides/embeddings/

The same two conditions are a one-time `UserWarning` per process when you call
`recall()` or `search_hybrid()` from Python (see [Search](search.md)); the CLI
prints the note instead of that warning.

`backends_used` names every search backend that was *available* for this
query: `"vector"` appears only when a configured embedding provider actually
reached the query (see [Store resolution](#store-resolution-remember--recall--link)
above); its absence with a `--config` you expect to configure one is the
degradation this command's whole design exists to avoid, not something to
silently tolerate. `"vector"` is also absent when the configured
`vector_weight` is `0.0` (the arm is skipped outright regardless of the
provider), but that is a deliberate opt-out, not the degradation this
paragraph warns about.

### `link`

Creates a typed edge from `FROM` to `TO` and prints its id. Builds an
`EdgeRecord` and calls the public `create_edge()`: there is no public
`link()` to call instead.

| Option | Type | Default | Description |
|---|---|---|---|
| `FROM` | positional | required | Source thought id. |
| `TO` | positional | required | Target thought id. |
| `--type` | edge type | required | One of `ASSOCIATED`, `DEPENDS_ON`, `DERIVED_FROM`, `MESSAGE_OF`, `BRIDGE`, `CONSOLIDATED_FROM`, `CONTESTED_BY`, `SUPERSEDES`, in any letter case (`supersedes` stores `SUPERSEDES`). |
| `--weight` | float | `1.0` | Relation strength, `0.0`-`1.0`. |
| `--json` | flag | off | Emit a JSON object (schema `engrava.cli.link.v1`) instead of a bare id. |

```bash
engrava --db my.db link 091aa106-fcc0-45a3-a19b-d335ad05ea45 f4620859-3dfa-4f13-8d2e-d35df62dbba4 --type ASSOCIATED --weight 0.8
```

An unknown `--type` exits `2` naming the value as you typed it and every valid member. The
same id for `FROM` and `TO` exits `2` with the error kind `invalid_endpoints`,
naming both: an edge cannot connect a thought to itself, and the check runs
before the database is resolved, so nothing is created. A
`FROM` or `TO` that does not resolve to an existing thought exits `4`,
naming which one when available:

```bash
$ engrava --db my.db link ghost-id some-real-id --type ASSOCIATED
link: from_thought_id 'ghost-id' does not reference an existing thought.
$ echo $?
4
```

A `SUPERSEDES` edge made with `link` is a plain edge, not checked the way `supersede_thought()` checks the lineage edge it writes (one successor per thought, the shared instant), so a hand-made one can break the one-successor rule.

`--json` output:

```json
{"schema": "engrava.cli.link.v1", "edge_id": "b190dc41-9c87-4a66-9291-d70974fd2342", "from_thought_id": "091aa106-fcc0-45a3-a19b-d335ad05ea45", "to_thought_id": "f4620859-3dfa-4f13-8d2e-d35df62dbba4", "edge_type": "ASSOCIATED", "weight": 0.8}
```

### `snapshot`

Exports thoughts, edges, embeddings, and actions to a JSONL snapshot (one
record per line): **not** the audit journal; see below.

A thought or edge whose stored payload cannot be decoded stops the snapshot at the first such record
(`corrupt_record`, no output file; see [A damaged stored record](#a-damaged-stored-record)): repair it first, or copy
the database file.

| Option | Type | Default | Description |
|---|---|---|---|
| `-o`, `--output` | path | derived (see below) | Output JSONL file path. |
| `--service` | name | see below | The service to snapshot (multi-service mode only). |

**Default output path** depends on the mode:

- **Single database:** `<db-stem>.snapshot.jsonl` next to the database: e.g.
  `--db engrava.db` -> `engrava.snapshot.jsonl` (the `.db` suffix is replaced).
- **Multi-service:** `<data_dir>/<service>.snapshot.jsonl`.

**`--service`** resolves in three ways (see [Service resolution](#service-resolution)):

- **Explicit `--service NAME`** targets that service even with no services config:
  the service database is looked up in the data directory, which is the
  services config's `data_dir` if one is loaded, otherwise the **parent directory
  of `--db`**. `snapshot` only reads: if that service database does not already
  exist it prints `Service 'NAME' not found` and exits `1` without creating
  anything (`restore` is the command that creates a missing service database).
- **Omitted, with a services config loaded** -> falls back to
  `services.default_service`.
- **Omitted, with no services config** -> snapshots the single `--db` database.

```bash
engrava --db engrava.db snapshot -o backup.jsonl
engrava --db engrava.db snapshot               # -> engrava.snapshot.jsonl
engrava --db /data/engrava.db snapshot --service tenant_a   # -> /data/tenant_a.snapshot.jsonl
engrava --config engrava.yaml snapshot --service tenant_a   # data_dir from config
```

> A snapshot exports every column of the `thought`, `edge`, `embedding`, and
> `action` records (including the bi-temporal `valid_from` / `valid_until`
> fields) but **not** the audit journal (`journal_entry`). See
> [Backup & Recovery](backup-and-recovery.md) for what this means and when to use
> a physical file backup instead.

> **Failure safety.** `snapshot` writes to a temporary file next to `-o` and
> publishes it there only once every row has been read and the export's own
> read transaction has closed. On an exception or a cancelled run, an
> existing file at `-o` stays byte-identical rather than being replaced by a
> truncated one, and the temporary file is removed. A hard kill (`SIGKILL`)
> cannot run that cleanup, so `-o` then holds either the previous file or
> the complete new one, never a partial one, and a temporary file can be
> left behind and is safe to delete by hand. `-o` may not name the
> database currently open for `--db`, or that database's `-wal` / `-shm`
> companion files; pointing it there is refused
> before anything is written. An `-o` that is a symlink is followed to its
> real target, which is written and replaced, so the symlink itself is left
> pointing at the (now-updated) file; an `-o` that is a hard link instead
> becomes a new, separate file, so any other hard link to the old one keeps
> its old content.

### `restore`

Restores a database from a JSONL snapshot produced by `snapshot`.

| Option | Type | Default | Description |
|---|---|---|---|
| `-i`, `--input` | path | **required** | JSONL snapshot file to restore. |
| `--clear` | flag | off | Empty the target's four core tables and its journal before restoring (not `_metadata`, `extension_schema_versions`, or extension-owned tables). |
| `--clear-identity` | flag | off | Also clear the target's stored embedding identity (model name, dimension, prefix metadata). Requires `--clear`. Recovers a target whose stored `embedding_dimension` is corrupt: `--clear` alone preserves an existing identity, corrupt or not. |
| `--skip-embeddings` | flag | off | Import without embedding records. |
| `--re-embed` | flag | off | Re-embed all thoughts via the target provider, ignoring source embeddings. Requires `--config` with top-level or per-service embeddings. |
| `--orphan-journal-entries` | flag | off | Allow a merge restore (no `--clear`) into a target whose `journal_entry` table is non-empty to replace a colliding row anyway. Without it, such a collision is refused. |
| `--service` | name | see below | The service to restore into. |

For any `restore --clear`, an existing sqlite-vec table is dropped in the same
transaction as the canonical rows. The next sqlite-vec-enabled open recreates
and backfills it. Because SQLite must load the virtual-table module before it can
remove that table safely, install `engrava[vec]` before clearing a database that
already contains a persisted sqlite-vec index.

A restore that commits raises the target's restore epoch (a counter in `_metadata`, also
recorded in the snapshot header) to one above both its own value and the
snapshot's. Every restored thought, edge or action comes back at or above the
snapshot's revision and, while the target's revisions stay below `2^63 - 1`, above the
revision the target held for that id when the restore began (on a merge and under `--clear` alike). One written at or below the
target's revision floor (the highest revision recorded when a `DELETE` removed a
row, `--clear` deletes included) starts above the floor.
Under the same bound, a later copy of the same id in the same snapshot goes above
the copy restored before it. Revisions follow these rules up to `9223372036854775807`, the signed 64-bit
maximum. See [Backup & Recovery](backup-and-recovery.md#logical-snapshot-and-restore).

`--service` resolves exactly as for [`snapshot`](#service-resolution): an explicit
`--service NAME` targets that service even without a services config (its database
resolves in the services `data_dir`, or the **parent directory of `--db`** when no
config is loaded); omitted with a services config falls back to
`services.default_service`; omitted with no services config restores into the
single `--db` database.

Thought and edge timestamps are written in the canonical UTC form engrava stores
(`2026-07-01T00:00:00+00:00`; a value without an offset is read as UTC), so a
snapshot taken by an earlier version, which may hold other ISO-8601 forms,
restores with its timestamps compared by instant. A value with no UTC form (not
ISO-8601, or an instant outside the years 1 to 9999 in UTC) is restored as it was.

`--skip-embeddings` and `--re-embed` are **mutually exclusive**: passing both
fails with:

```
Error: --re-embed and --skip-embeddings are mutually exclusive.
```

Use `--re-embed` when the target should use a different embedding model than the
snapshot. In single-database mode, the provider comes from the top-level
`embeddings` section of the file passed with `--config`. In service mode,
`services.configs.<name>.embeddings` takes precedence; when no override exists,
the same top-level `embeddings` section is the fallback. Restore discards source
embedding rows and generates a replacement vector with the resolved provider
for each restored thought. A target that already contains embeddings requires
`--clear`; without it, restore refuses to relabel vectors that are not part of
the snapshot. The sqlite-vec reset described above prevents stale index rows
from surviving the re-embed.

With the sqlite-vec backend, `extensions.vector.dimension` of the configuration is the width every re-embedded
vector must have, in single-database and service mode alike. A provider that declares another width is refused
before anything is cleared, exit `1`, naming both widths; one that learns its width on its first call is refused at
the first vector of another width, naming the thought, and the restore rolls back. With `--service --clear
--re-embed` the index is built from the replacement corpus inside the restore transaction. Each batch of thoughts is
embedded with one provider call. A restore also refuses a thought or edge payload the next `snapshot` would refuse
under the same Python integer digit limit (see [Backup & Recovery](backup-and-recovery.md#logical-snapshot-and-restore)).

If neither level declares a provider, restore fails before importing records and
names the missing configuration. An explicit `--service` without a config-backed
provider fails for the same reason. Use `--skip-embeddings` to import text
without vectors, or restore normally to retain the snapshot vectors.

**Closing the provider.** `restore --re-embed` closes the embedding provider it
resolved when the command ends, whether the restore succeeded, failed or was
interrupted, and waits for that close for at most 30 seconds (the store's default
`close_timeout_seconds`); with `--service` the store that owns the provider does
the same. A close that raises is logged and does not change the outcome of the
restore, except for a `KeyboardInterrupt` or `SystemExit`, which propagates. A
close that is still running at the bound is **cancelled** when the command ends,
because the command's event loop ends there. The cancellation can leave its HTTP
client open, and the exit of the process then releases the connection; a close that
ends with the cancellation, or with another ordinary failure, is logged, while a
`KeyboardInterrupt` or `SystemExit` it raises then propagates unlogged. A
provider whose `aclose()` does not respond to cancellation delays that exit. See
[Deployment: Graceful shutdown](deployment.md#graceful-shutdown) for how a store
in a long-lived process treats a close that outlasts its bound.

```bash
engrava --db fresh.db restore -i backup.jsonl
engrava --db fresh.db restore -i backup.jsonl --clear --skip-embeddings
engrava --db fresh.db --config engrava.yaml restore -i backup.jsonl --clear --re-embed
engrava --config engrava.yaml restore -i backup.jsonl --service main --clear --re-embed
```

When `services.default_service` names the configured target, `--service main`
may be omitted. A restore without `--clear` and without `--re-embed` first
checks that the target's *own* pre-existing `embedding` rows agree with its
*stored* embedding model, or with each other when it has none (a
`dreaming-centroid` row is compared on `dimension` only, never on
`model_name`): `--skip-embeddings` does not import the snapshot's vectors
as-is, so it cannot excuse a target that is already inconsistent going in.
`--re-embed` refuses a target that already holds `embedding` rows unless
`--clear` is given. A normal
restore (neither `--re-embed` nor `--skip-embeddings`) additionally checks the
`model_name` and `dimension` every `embedding` row in the snapshot declares
against that same reference before inserting it, with the same centroid
exemption: never against a configured
provider, which a plain restore never resolves, and never against the
snapshot's metadata header, which is not proof of anything the rows do not
already say for themselves. On a mismatch, restore fails before committing
anything, naming both identities; choose `--re-embed` (with `--clear`, or into
a target that holds no embeddings) to regenerate vectors with the configured
provider, or `--skip-embeddings` to import without vectors: an
already-inconsistent target itself is not fixed by either flag and needs its
own repair (or `--clear`) first.
A normal restore of a snapshot that has a non-centroid embedding row, into a
target that holds neither a stored model nor any non-centroid embeddings when
the inserts begin (including one just emptied with `--clear --clear-identity`),
writes the identity that first row declares as the target's lock:
the same `_metadata` write embedding directly into it would make, though
restore trusts the snapshot's declaration rather than computing and measuring a
vector itself.

**This check cannot see the document or query prefix the corpus was built
with** (see [Embeddings guide: Asymmetric prefixes for instruction-tuned
models](guides/embeddings.md#asymmetric-prefixes-for-instruction-tuned-models)):
a snapshot carries neither, only the vectors and a declared model name and
dimension for each. A target that already had a prefix
fingerprint locked before this restore keeps it unless the restore is run with
`--clear --clear-identity` or `--re-embed`, but a
target that locks fresh from the snapshot's own vectors
(see above) records no prefix at all, regardless of what the source corpus
actually used. If the source corpus was built with a non-empty document
prefix, confirm that out of band before pointing a prefix-aware provider at
a restored target: restore itself cannot tell you.

> Restore recreates thoughts, edges, embeddings, and actions, **not** the audit
> journal. A **fresh target** therefore starts with an empty journal, and
> **`--clear`** empties the journal along with the data it wipes. A restore
> **without `--clear`** merges into the target, and if that target's journal
> is non-empty, **it refuses any record that collides** with an existing row
> (primary key or `UNIQUE` constraint) and rolls the whole restore back,
> rather than letting the merge silently replace it. Pass
> **`--orphan-journal-entries`** to allow the merge anyway; such a merge can
> orphan journal entries even when no incoming ID collides with one the journal
> describes: a duplicate
> `(from_thought_id, to_thought_id, edge_type)` triple replaces an existing
> edge, and replacing a thought cascades to that thought's own edges,
> embeddings, and actions, and `verify` still reports the chain as **valid**
> even though it no longer matches the data. The gate never applies to an
> empty journal, which is the ordinary case since journaling is opt-in.
> See [Backup & Recovery](backup-and-recovery.md#logical-snapshot-and-restore)
> for the full breakdown.

### `gc`

Garbage-collects `ARCHIVED` thoughts together with every edge touching one on
either end (including edges whose other end is still live), their embeddings and
the actions sourced from them, then reconciles the vector index by removing every
`vec0` row no `embedding` row owns. With `--expired` it also runs the TTL expiry
cleanup first.

Each `ACTIVE` REFLECTION that was consolidated from a thought `gc` deletes is retired in the same
transaction unless it is pinned or at a protected priority (`--include-pinned` does not lift that
protection); see [Dreaming: Orphan sweep](dreaming.md#orphan-sweep). In the archived-collection pass, a
trigger that refuses a retirement makes `gc` exit `1` and roll that pass back, so it deletes nothing. In the
`--expired` TTL pass, a refusal keeps only that thought, which the pass reports as refused rather than cleaned
up, and the command carries on; a TTL pass that finished before a refusal in the archived pass stays
committed.

A thought a `BEFORE DELETE` trigger refuses to delete (`RAISE(IGNORE)`) stays whole: `gc` deletes its edges,
embeddings, actions and vector only when it deletes the thought, and an edge only when one of its two ends is
deleted, so an edge between two surviving thoughts stays. The archived pass prints three counts: the thoughts
collected, `Kept N archived thoughts because they are protected.` for pinned and protected-priority rows, and
`Kept N archived thoughts because a trigger refused the delete.` when a trigger kept one (printed only when
non-zero; `--dry-run` cannot know it). A refused thought delete is not an error and exits `0`. With `--expired`,
`Cleaned up N expired thoughts (strategy: ...)` counts the rows actually archived or deleted, and
`Kept N expired thoughts because a trigger refused the delete.` (or `the archive`) follows when a trigger
refused some; that also exits `0`.

> **`gc` keeps pinned and protected-priority rows by default.** An `ARCHIVED`
> thought that is `pinned`, or at a priority in the hygiene policy's
> protected-priority set, survives `gc` and is reported as kept rather than
> deleted: see [Forgetting: Protection](memory-hygiene.md#protection-what-never-gets-forgotten)
> for the default and how `--config`'s `hygiene_policy:` section overrides it.
> Pass `--include-pinned` to delete them
> too. `gc --expired`'s
> TTL pass has its own, narrower rule: it skips a `pinned` row regardless of
> `--include-pinned` (a TTL is the row's own explicit lifetime, not hygiene
> protection), but a protected-priority row with an expired TTL still expires:
> see [Data lifecycle: Time-to-live](data-lifecycle.md#time-to-live-ttl-and-expiry).
> When `--config` names an `engrava.yaml` with `journal.enabled: true`, both
> passes append their journal entries (`DELETE_THOUGHT` for what `gc` itself
> deletes; the TTL pass's own entries the way `cleanup_expired()` already
> records them) in the same transaction as the write; without `--config`, or
> with journaling disabled, nothing is journaled.

> **`gc` refuses on a database that is not on the current schema.** If
> `--db` (or the resolved service database) is below or above this build's
> head schema version, `gc` deletes nothing and exits `1` naming
> `engrava migrate`: see [Schema-version checks](#schema-version-checks)
> above. A non-zero exit from `gc` on such a database is this refusal, not a
> failure in what it collects: run `engrava migrate` first.

| Option | Type | Default | Description |
|---|---|---|---|
| `--dry-run` | flag | off | Show what would be deleted without changing anything. |
| `--expired` | flag | off | Also run expiry cleanup (archive or delete per `ttl.strategy`) before collecting. |
| `--include-pinned` | flag | off | Also delete pinned and protected-priority archived thoughts (otherwise they are kept). |

```bash
engrava --db engrava.db gc                 # delete ARCHIVED thoughts + their edges/embeddings/actions
engrava --db engrava.db gc --include-pinned  # also delete pinned / protected-priority rows
engrava --db engrava.db gc --expired       # run expiry cleanup first (per strategy)
engrava --db engrava.db gc --expired --dry-run
```

The behaviour of `gc --expired` depends on `ttl.strategy`: with `delete` it
removes expired rows and then collects pre-existing archived rows; with the
default `archive` it archives the expired rows and stops **only if it archived at
least one**: collecting the rows it just archived would defeat the soft-retire.
With no expired rows to archive it falls through to collecting pre-existing
`ARCHIVED` rows. See
[Data lifecycle: running cleanup](data-lifecycle.md#running-cleanup).

> **`gc` refuses to delete on a `vec0`-indexed store without the vector extra.**
> If the database carries an `embedding_vec` table and `sqlite-vec` cannot be
> loaded (most commonly because `engrava[vec]` is not installed, though an
> unsupported build, an OS error or a SQLite error fail the same way), a pass that
> is about to physically delete stops **before deleting anything** and exits `1`
> with:
>
> ```text
> Error: This database has a sqlite-vec index, and collecting thoughts without removing their vectors would strand them in it. Install 'engrava[vec]' and retry.
> ```
>
> Removing the rows without removing their vectors would strand those vectors in
> an index nothing can then reach them through. Only *deleting* passes are
> refused: `--dry-run` is never refused, and neither is a pass that finds no
> expired rows, no archived rows to collect, or (under the `delete` strategy) an expiry pass
> whose expired rows are all pinned, which it keeps without loading the module. The archived
> pass that follows an expiry pass is judged on its own: with an archived row it can collect, it still
> needs the module and is refused. Read the archive strategy carefully, though: `gc --expired` under the
> default `ttl.strategy: archive` stops after archiving **only when it actually
> archived something**. With no expired rows to archive it falls through to the
> archived-collection pass, which *is* refused when there are archived rows to
> collect. Install the extra (`pip install 'engrava[vec]'`) and retry.

### `migrate`

Runs pending schema migrations (ensures the core tables exist and are
up to date). Takes no command-specific options. Safe to run after an upgrade.

It prints `Schema upgraded: <path> (<from> -> <to>)` when this invocation applied a migration and
`Schema up to date: <path>` otherwise, a fresh database and one that another process upgraded first included. The
range names the steps this invocation committed. It prints text under `--format json` too.

```bash
engrava --db engrava.db migrate
```

### `export`

Exports thoughts to a portable JSON file (with edges and metadata). Unlike
`snapshot` (JSONL, whole-database, for backup/restore), `export` writes a single
indented JSON document and can be filtered by lifecycle status.

A thought or edge whose stored payload cannot be decoded stops it the same way (`corrupt_record`, no output file; see
[A damaged stored record](#a-damaged-stored-record)).

| Option | Type | Default | Description |
|---|---|---|---|
| `-o`, `--output` | path | `<db-stem>.export.json` (derived) | Output JSON file path. Written next to the database with the `.db` suffix replaced, e.g. `--db engrava.db` -> `engrava.export.json`. |
| `--status` | lifecycle status | all | Only export thoughts with this `lifecycle_status` (e.g. `ACTIVE`). |

```bash
engrava --db engrava.db export -o thoughts.json
engrava --db engrava.db export --status ACTIVE
```

> **Failure safety.** `export` reads the `thought` and `edge` tables from one
> consistent point in time. Without `--status`, that means a commit
> landing between the two scans can never leave an edge in the export whose
> thought is missing; with `--status`, an exported edge can still reference
> a thought the filter itself excluded, which is the filter's doing, not a
> gap in the transaction. Like `snapshot`, it writes to a temporary file
> next to `-o` and publishes it there only once every read has completed.
> On an exception or a cancelled run, an existing file at `-o` stays
> byte-identical and the temporary file is removed. A hard kill (`SIGKILL`)
> cannot run that cleanup, so `-o` then holds either the previous file or
> the complete new one, never a partial one, and a temporary file can be
> left behind and is safe to delete by hand. `-o` may not
> name the database currently open for `--db`, or that database's `-wal` /
> `-shm` companion files. A symlinked `-o` is followed and its real target
> replaced, leaving the link itself pointing at the new content; a
> hard-linked `-o` becomes a new, separate file instead.

## Journal verification

Use [`engrava verify`](#verify) to verify the [audit journal](audit-trail.md)'s
hash chain from the shell (exit `0` = intact, `1` = broken or missing database).
The equivalent Python API is `store.verify_journal()` (the store-level
convenience) or `store.journal.verify_integrity()` (via the writer directly):

```python
result = await store.verify_journal()
print(result.valid)
```

## See also

- [MindQL](mindql.md): the query language `engrava query` runs
- [Backup & Recovery](backup-and-recovery.md): snapshot/restore vs physical backup
- [Data Lifecycle](data-lifecycle.md): what `gc` and `gc --expired` do
- [Configuration](configuration.md): the `engrava.yaml` that `--config` loads
