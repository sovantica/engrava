# MindQL

MindQL is a small declarative query language for the engrava thought-graph.
It provides a human-readable syntax for retrieving and counting rows, plus a
read-only SQL passthrough, and four verbs that change one thought, edge or
action named by id (see [Mutations](#mutations)).

## Syntax

```
[EXPLAIN] FIND  <table> [WHERE <bool-expr>] [ORDER BY <sort> ...] [LIMIT <n>] [OFFSET <n>]
[EXPLAIN] COUNT <table> [WHERE <bool-expr>]
[EXPLAIN] SELECT <raw read-only SQL>
```

- The command verb (`FIND`, `COUNT`, `SELECT`) is case-insensitive.
- `FIND` and `COUNT` **require a table name** as the second token.
- A simple `WHERE` condition is `field operator value`. The quoting decides the
  type: a single-quoted value is kept **verbatim as a string**, so a zero-padded
  identifier like `source = '007'` matches the stored string `'007'`, whereas an
  unquoted `created_cycle = 7` is coerced to the integer `7` (or to a float, for
  `7.5`). An unquoted word that is not a number stays a string (`source = abc`),
  but a value containing spaces must be quoted. A single-quoted value may contain
  a literal quote by doubling it, SQL-style: `source = 'O''Brien'` matches the
  stored string `O'Brien`, in a condition or inside an `IN (...)` list.
- A boolean keyword (`AND`, `OR`) is recognised only as a whole word outside a
  quoted value, so an unquoted value that happens to end or start with one
  (`source = vendor`, `source = ORACLE`) is never mistaken for the operator.
- Operators: `=`, `!=`, `>`, `<`, `>=`, `<=`, and `IN (...)`.
- Conditions combine with `AND`, `OR`, and parentheses (see
  [Boolean expressions](#boolean-expressions-and-or-parentheses)).
- `FIND` additionally supports `ORDER BY` and `OFFSET`; any read query may be
  prefixed with `EXPLAIN` to see the compiled SQL without running it.

### Queryable tables

| Token(s) | Table |
|----------|-------|
| `thoughts`, `thought` | `thought` |
| `edges`, `edge` | `edge` |
| `embeddings`, `embedding` | `embedding` |
| `actions`, `action` | `action` |

## Commands

### FIND

Retrieve rows from a table.

```
FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 10
FIND thoughts WHERE lifecycle_status = 'ACTIVE' AND priority = 'P1'
FIND thoughts WHERE priority IN ('P1', 'P2') ORDER BY created_cycle DESC LIMIT 20
FIND thoughts ORDER BY created_cycle DESC LIMIT 10 OFFSET 20
FIND edges WHERE edge_type = 'ASSOCIATED' LIMIT 5
```

Filterable `thought` columns include `thought_type`, `lifecycle_status`,
`priority`, `essence`, `content`, `source`, `confidence`, `visibility`,
`confirmation_count`, `created_cycle`, `updated_cycle`, `created_at`,
`updated_at`, and `thought_id`. `created_at` and `updated_at` are compared as
text; values in the canonical UTC form (`2026-04-12T15:00:00+00:00`)
sort as text in time order, so a filter value should be written in that
form too.
A column outside the per-table allowlist raises `MindQLParseError`.

**No metadata predicate yet.** `FIND`'s `WHERE` has no way to reach into the
`metadata` JSON column: there is no `metadata` entry in the per-table
allowlist above, so `FIND thoughts WHERE metadata.scope = 'a'` raises
`MindQLParseError`. For an arbitrary metadata predicate, use
`list_thoughts(filters=...)` (see
[the filters table](api-reference.md#list_thoughts--count_thoughts-filters-keyword-only)),
or a read-only `SELECT` with `json_extract`:

```python
from engrava import MindQLCommand, MindQLQuery

query = MindQLQuery(
    command=MindQLCommand.SELECT,
    raw_sql="SELECT thought_id FROM thought WHERE json_extract(metadata_json, '$.scope') = ?",
    select_params=("a",),
)
```

A typed metadata predicate inside `FIND`'s own grammar is grammar work for a
later MindQL release, not this one.

**Default row cap.** A `FIND` with no `LIMIT` clause is capped at **100 rows**
when it runs, so an unqualified `FIND thoughts` can never trigger an unbounded
scan. The cap is applied at execution, not at parse time: `parse("FIND thoughts")`
leaves `query.limit` as `None`, and the executor substitutes the default only if
no explicit `LIMIT` is present. An explicit `LIMIT` always overrides the default;
`COUNT` queries are unaffected (they aggregate and never materialise the rows).

**Returns:** matching rows as dicts.

#### ORDER BY

`FIND` accepts an `ORDER BY` clause with one or more sort keys, each with an
optional direction (`ASC` default, or `DESC`, case-insensitive):

```
FIND thoughts ORDER BY created_cycle DESC
FIND thoughts WHERE priority = 'P1' ORDER BY priority ASC, created_cycle DESC LIMIT 10
```

Every sort field must be in the per-table column allowlist. Sort fields are
column **identifiers**, not values: they are validated against the allowlist
and never bound as parameters, so an unknown field raises `MindQLParseError`.
`ORDER BY` is emitted before `LIMIT`/`OFFSET`. It is rejected on `COUNT` (which
returns a scalar) and is not used with the raw `SELECT` passthrough.

**The id tiebreak.** Unless your `ORDER BY` names it already, every `FIND` ends
its order with the table's id column (`thought_id`, `edge_id`, `embedding_id` or
`action_id`) after any sort keys you wrote. It is descending, with one exception:
on `thought`, when your last sort key is `updated_cycle`, the id takes that key's
direction, so `ORDER BY updated_cycle ASC` ends with `thought_id ASC` and
`ORDER BY updated_cycle DESC` with `thought_id DESC`. Rows that tie on every key
you named therefore come back in a fixed order (given non-`NULL` ids: the schema
accepts several `NULL` ones, which tie on the id), and `LIMIT`/`OFFSET` pages
partition the selected rows while those rows and their order do not change
between calls. If your `ORDER BY`
already names the id column, nothing is appended and your direction stands:
`FIND thoughts ORDER BY thought_id ASC` runs in ascending id order. A `FIND` with
no `ORDER BY` at all returns its first rows by id descending.

`FIND thoughts ORDER BY updated_at DESC LIMIT 10` lists the ten most recently
updated thoughts, and `FIND thoughts ORDER BY created_at ASC LIMIT 10 OFFSET 10`
pages through the oldest ones.

#### OFFSET / pagination

`FIND` accepts an `OFFSET <n>` clause (`n >= 0`) for pagination, combined with
`LIMIT` and `ORDER BY`. Both `LIMIT` and `OFFSET` accept a non-negative
integer up to 2^63 - 1 (SQLite's largest integer); a value outside that range
raises `MindQLParseError`.

```
FIND thoughts ORDER BY created_cycle DESC LIMIT 20 OFFSET 40
```

SQLite requires a `LIMIT` for `OFFSET`, so an `OFFSET` with no explicit `LIMIT`
applies the [default row cap](#find) as the limit. `OFFSET` is rejected on
`COUNT` and the `SELECT` passthrough. The order of every `FIND` includes the table's
id column (see [the id tiebreak](#order-by)); pair `OFFSET` with an `ORDER BY` to
choose which rows come first.

### WHERE operators

#### IN

The `IN` operator matches a column against a set of values:

```
FIND thoughts WHERE thought_type IN ('BELIEF', 'OBSERVATION')
FIND thoughts WHERE created_cycle IN (1, 2, 3)
```

Each value follows the same quoting rule as a comparison value: single-quoted
stays a **verbatim string**, unquoted is coerced to `int`/`float`. An empty
`IN ()` is a parse error. Every value is bound as a `?` placeholder (never
interpolated), and the field must be in the per-table allowlist. The `IN` lists
of one query may hold **10,000** values in total; more raises `MindQLParseError`.
A connection whose SQLite limits are lower (a build, or a caller, can lower the
bound-variable limit) refuses a smaller query with the same error: `query is too
large for this database connection (too many SQL variables)`.

#### Boolean expressions: AND, OR, parentheses

Conditions (simple comparisons, `IN`, and valid-time predicates) combine with
`AND`, `OR`, and parenthesised grouping, using **SQLite-standard precedence:
`AND` binds tighter than `OR`**:

```
FIND thoughts WHERE priority = 'P1' OR lifecycle_status = 'ACTIVE'
FIND thoughts WHERE priority = 'P1' OR priority = 'P2' AND source = 'x'
FIND thoughts WHERE (priority = 'P1' OR priority = 'P2') AND lifecycle_status = 'ACTIVE'
```

Because `AND` binds tighter, the second example groups as
`priority = 'P1' OR (priority = 'P2' AND source = 'x')`. Use parentheses (as in
the third example) to group an `OR` before an `AND`. A `WHERE` that uses only
simple comparisons and/or valid-time predicates joined by `AND` (no `OR`, no
parentheses, no `IN`) is read as a flat list of conditions joined by `AND`; a
leading, trailing, or doubled `AND` raises `MindQLParseError`.

Parenthesised grouping may nest up to **256** levels deep; nesting deeper than
that raises `MindQLParseError`. A `WHERE` may also hold at most **256**
conditions (comparisons, `IN` conditions and valid-time predicates, counted over
the whole clause), and more raises `MindQLParseError`. The limits apply to
`FIND`, `COUNT` and `EXPLAIN` of them, and to a `MindQLQuery` built by hand. A
`FIND` or `COUNT` whose `WHERE` is within them either runs or raises
`MindQLParseError`, for the number of conditions, the number of `IN` values,
expression depth and bind count: a connection whose SQLite expression-depth or
variable limit is lower than the library's refuses the query with
`query is too large for this database connection (...)`. Other SQLite or driver
limits are outside that guarantee and raise as before, for example
`too many terms in ORDER BY clause` for thousands of repeated sort keys, or the
driver's `OverflowError` for an integer above 2^63 - 1 in an `IN` list.

### COUNT

Count rows matching the filters. `COUNT` does **not** accept `LIMIT`,
`ORDER BY`, or `OFFSET`.

```
COUNT thoughts WHERE lifecycle_status = 'ACTIVE'
COUNT thoughts WHERE thought_type = 'OBSERVATION'
COUNT edges
```

**Returns:** the count is exposed on `MindQLResult.count`.

### SELECT

`SELECT` is a **read-only SQL passthrough**: it runs the statement verbatim,
so it needs a full `FROM` clause and standard SQL syntax. The underlying
tables are `thought`, `edge`, `embedding`, and `action`.

```
SELECT thought_id, essence FROM thought WHERE lifecycle_status = 'ACTIVE'
SELECT thought_id, priority, essence FROM thought WHERE thought_type = 'BELIEF' LIMIT 20
```

Only statements that begin with `SELECT` are permitted; anything else is
rejected. The passthrough is also restricted to a **single** statement: once
a statement-ending `;` appears, only whitespace and comments may follow it:
anything else is a second statement and is rejected
(`MindQLParseError: Only a single SELECT statement is allowed`) so a second
statement can never be smuggled in. A `;` inside a comment, a string literal,
a quoted identifier, or a parameter token is not a separator.

**Bound parameters.** The passthrough can carry bound parameters, set
programmatically on the query object (never parsed from the MQL text). When
`MindQLQuery.select_params` is set, the statement runs with those values bound
to its `?` placeholders: the preferred way to pass untrusted values into a
passthrough:

```python
from engrava import MindQLQuery, MindQLCommand, MindQLExecutor

query = MindQLQuery(
    command=MindQLCommand.SELECT,
    raw_sql="SELECT thought_id FROM thought WHERE priority = ?",
    select_params=("P1",),
)
result = await MindQLExecutor(conn).execute(query)
```

When `select_params` is `None` (the default, and what `parse()` produces) the
statement runs with no bound parameters.

> **The executor re-validates a hand-built query.** A `MindQLQuery` is public API
> and can be constructed directly, as above, so validation is not left to
> `parse()`: every identifier and keyword that has to be interpolated is checked
> again where the query runs. The executor validates the target table against its
> allowlist (defaulting to `thought`), every column named in a `WHERE` comparison,
> an `IN` list or an `ORDER BY` key against that table's column allowlist, the sort
> direction against `ASC`/`DESC` and the boolean joiner against `AND`/`OR` (either
> case accepted), and `limit`/`offset` as non-negative, non-boolean integers.
> Anything outside those sets raises `MindQLParseError` before a statement is
> built. Each check also emits the module's *own* string (or, for the row bounds,
> a rebuilt plain `int`) rather than the object you passed, so a `str` or `int`
> subclass cannot pass the membership check and then render different text through
> `__format__`.

## EXPLAIN

Any read query may be prefixed with `EXPLAIN` to see the compiled SQL and its
bound parameters **without executing it**:

```
EXPLAIN FIND thoughts WHERE priority = 'P1' ORDER BY created_cycle DESC
EXPLAIN COUNT thoughts WHERE thought_type IN ('BELIEF', 'OBSERVATION')
EXPLAIN SELECT thought_id FROM thought WHERE lifecycle_status = 'ACTIVE'
```

`EXPLAIN` is a pure compile-and-return: it never touches the database, never
runs SQLite's `EXPLAIN QUERY PLAN`, and never executes the compiled or raw SQL.
The result carries the plan as a single row under the columns `["sql", "params"]`
with `command="EXPLAIN"`:

```python
result = await MindQLExecutor(conn).execute(
    parse("EXPLAIN FIND thoughts WHERE priority = 'P1'")
)
plan = result.rows[0]
print(plan["sql"])     # SELECT * FROM thought WHERE priority = ? ORDER BY thought_id DESC LIMIT 100
print(plan["params"])  # ['P1']
```

For `FIND`/`COUNT` the plan is the parameterised SQL that would run; for
`SELECT` it is the guarded raw SQL and its declared `select_params` (if any).
`EXPLAIN` still validates columns, so an `EXPLAIN` of a query that references a
disallowed column raises `MindQLParseError` at compile time. `EXPLAIN` is only
supported for `FIND`, `COUNT`, and `SELECT` (not extension commands).

## Valid-time predicates

`FIND` and `COUNT` against the `thoughts` and `edges` tables accept four opt-in
**valid-time** predicates in the `WHERE` clause, for querying *when a fact was
true in the world* (the second time axis: see
[The Bi-temporal Model](bitemporal.md) for the full semantics):

```
FIND thoughts WHERE valid_now
FIND edges WHERE valid_at '2026-01-01T00:00:00+00:00'
FIND thoughts WHERE priority = 'P1' AND valid_within '2026-01-01T00:00:00+00:00' '2026-02-01T00:00:00+00:00'
FIND thoughts WHERE valid_between '2026-01-01T00:00:00+00:00' '2026-12-31T00:00:00+00:00'
```

- `valid_now` takes no argument; `valid_at` takes one ISO-8601 timestamp;
  `valid_within` and `valid_between` take two.
- They combine with ordinary conditions via `AND`.
- `valid_now` / `valid_at` / `valid_within` are **NULL-tolerant** (a record with
  an open `valid_from`/`valid_until` bound stays in the result); `valid_between`
  requires real bounds on both ends and therefore excludes open-bound rows.
- A query that uses **no** temporal predicate is not filtered by valid time.

> **Valid time is predicate-only, not a filterable column.** Query valid time
> *only* through the four predicates above. `valid_from` and `valid_until` are not
> in the per-table column allowlist, so an ordinary comparison such as
> `WHERE valid_from = '2026-01-01T00:00:00+00:00'` is **rejected when the query
> runs** (`MindQLParseError: Column 'valid_from' not allowed for table 'thought'`):
> use `valid_at` / `valid_within` / `valid_between` instead.

The semantics, the open-interval (`NULL` = unbounded) rule, and `invalidate` are
documented in full on [The Bi-temporal Model](bitemporal.md).

## Mutations

`CREATE`, `UPDATE`, `DELETE` and `INVALIDATE` change one thought, edge or action
that the statement names by id. Each runs the store's own public method for it
(`create_thought`, `update_edge`, `delete_thought`, `invalidate_edge` and so on),
never SQL, so a statement behaves exactly as the Python call does.

```
CREATE     <entity> '<id>' SET <path> = <value> [, <path> = <value> ...]
UPDATE     <entity> '<id>' SET <path> = <value> [, <path> = <value> ...] [EXPECT REVISION '<token>']
DELETE     <entity> '<id>' [EXPECT REVISION '<token>']
INVALIDATE <entity> '<id>' AT '<iso-8601>' [EXPECT REVISION '<token>']
```

```
CREATE THOUGHT 't-100' SET thought_type = OBSERVATION, essence = 'Printer jam', content = 'It jammed twice', priority = P2, lifecycle_status = ACTIVE, source = 'ops', metadata.team = 'it'
UPDATE THOUGHT 't-100' SET priority = P1, metadata = JSON '{"team": "it", "ticket": 4021}' EXPECT REVISION 'rv1.token-from-a-read'
INVALIDATE THOUGHT 't-100' AT '2026-12-31T00:00:00+00:00'
DELETE EDGE 'e-7'
UPDATE ACTION 'a-3' SET status = EXECUTING
```

- **The ten pairs.** `CREATE`, `UPDATE`, `DELETE` and `INVALIDATE` for `THOUGHT`
  and `EDGE`, plus `CREATE` and `UPDATE` for `ACTION`. The entity word is
  singular or plural (`THOUGHT`, `THOUGHTS`). `DELETE ACTION` and
  `INVALIDATE ACTION` are parse errors: the store has no such call, and
  `embedding` is not an entity.
- **Keywords and the id.** Keywords and entity names are case-insensitive; field
  names are not. The id is a quoted, non-empty string. The clauses come in the
  order shown, nothing may follow the last one, and `EXPLAIN` is refused before
  a mutation.
- **Values.** A quoted value is a string, kept verbatim (a doubled quote is one
  quote). An unquoted integer or float is a number. A bare `TRUE`, `FALSE` or
  `NULL` (any case) is a boolean or `NULL`; quoted (`'TRUE'`) it is a string.
  Any other bare word is coerced as a `WHERE` value is (`int`, then `float`, else
  a string), which is why `priority = P2` and `thought_type = OBSERVATION` need
  no quotes. A bare word that reads as `nan` or `inf` is refused: quote it to
  assign the text.
- **Structured values.** `JSON '<text>'` is the value that text decodes to, with
  the usual quoting (a quote inside is doubled). Use it for `metadata` (an
  object), `provenance` (an object) and `consolidated_from` (an array), and use
  `NULL` where a field is nullable. The decoder is strict: it refuses text that
  is not JSON, `NaN` and `Infinity`, integers past the interpreter's digit limit
  and nesting deeper than 64 levels. The parser decides no types: the record
  model (on `CREATE`) or the update method (on `UPDATE`) decides whether a value
  fits, and a value the record model refuses on `CREATE` is a `MindQLParseError`
  that names the field.
- **`metadata.*` paths.** `metadata.a.b = 1` sets the nested key
  `{"a": {"b": 1}}`; a key that is not an identifier (a space, a dot) needs
  `metadata = JSON '{...}'`. Only `metadata` takes a dotted path, with at most 64
  segments after `metadata`. In one `SET`, no path repeats, `metadata` cannot be combined with a
  `metadata.*` path, and no path may be the prefix of another. **An `UPDATE`
  replaces the stored mapping whole**, as `update_thought(metadata=...)` does: it
  never merges into it, so keys the statement does not name are gone afterwards.
- **Fields.** A `CREATE` builds the record from the id and the assignments, so
  every field the statement leaves out takes the record's default; a name the
  record does not have, or the id itself, is a `MindQLParseError`. An
  `UPDATE` of a thought or an edge passes each assignment to `update_thought` or
  `update_edge` as a keyword, so a name the record lacks raises the `ValueError`
  those calls raise, and an engine-owned field (such as `access_count`) is
  refused as in Python. Three names never reach the call: the entity's own id
  field (`thought_id`, `edge_id`), `expected_revision` and `self` raise a
  `MindQLParseError`, because the statement names the id and `EXPECT REVISION`
  carries the revision. `UPDATE ACTION` takes only `status` and
  `verification_status`, and any other name is a `MindQLParseError`; `NULL` for
  either means what `None` means to `update_action`, "leave unchanged". `CREATE`
  passes neither `deduplicate` nor `expires_after_seconds`; set `expires_at` as a
  field instead.
- **`EXPECT REVISION`.** The token comes from `get_thought_versioned`,
  `get_edge_versioned` or `get_action_versioned`, or from the `revision` of an
  earlier outcome row. With it, a stale token raises `StaleDataError` and changes
  nothing; without it the statement applies unguarded. `CREATE` refuses the
  clause, because a new entity has no revision.
- **The outcome row.** A mutation returns a `MindQLResult` whose `command` is the
  verb and whose one row is `{"command", "entity", "id", "revision"}`. The entity
  itself is not returned, and `count` is `None`. `revision` is the entity's
  current token, read right after the call, and a concurrent writer may already
  have moved it. The read is best-effort: if the row is gone by then, the stored
  restore epoch is malformed or SQLite is contended, the mutation still
  succeeded and `revision` is `None`. A damaged record that read meets raises
  `CorruptRecordError`, after the mutation has been applied. For `DELETE` it is
  always `None`.
- **Nothing is added.** A statement is one domain call. It adds no transaction,
  savepoint or commit, so it has the same journal entries, hooks, embedding work,
  refusals and partial-failure cases as the Python call. Each call commits as it
  does for a Python caller; inside `suspend_auto_commit()` the write stays in the
  window, and a no-op `UPDATE ACTION` commits nothing. A `DELETE` of an id that
  names nothing raises `ThoughtNotFoundError` or `EdgeNotFoundError`, so running
  a delete again is a refusal, and so is a delete that a database trigger vetoes.
- **What is not offered.** No set mutation (`UPDATE ... WHERE`), no
  deduplication, no `expires_after_seconds`, and no raw SQL mutation: `SELECT`
  stays a single read-only statement.
- **Where mutations are refused.** `ReadOnlyEngrava.execute_mindql` raises
  `ReadOnlyViolationError` naming the command, before it looks at anything else
  in the call. The MCP server allows only `FIND`, so a mutation never reaches the
  store through it. The `MindQLExecutor` is read-only and refuses a mutation
  before any SQL runs; use the store's `execute_mindql`.
- **Reserved verbs.** `CREATE`, `UPDATE`, `DELETE` and `INVALIDATE` are
  recognised before extension commands, so an extension cannot capture one, and
  an `extensions` map that registers one is refused with a `MindQLParseError`.

A mutation plan can also be built by hand (see [Parsing](#parsing)); the store
checks every part of it again before the call, so a malformed plan raises
`MindQLParseError` and calls nothing.

## Extension Commands

Custom MindQL verbs are provided through an extension's
`ExtensionManifest.mindql_extensions` and reach the executor via the
`extensions=` argument (entry-point discovery wires this up automatically).
See [Extensions](extensions.md) for the registration flow.

**Extension handlers are read-only too.** A handler is invoked with a
`ReadOnlyAccessor`, not the store's live connection. Its only capability is
`execute()`, which runs a single `SELECT` statement through the same guard
described above and returns a restricted cursor: `fetchone`, `fetchall`,
`fetchmany`, async iteration, and `description`: no `execute()`-family
method on the cursor, and no `connection` to reach back through. A handler
that only reads through a single parameterised `SELECT` (the shape every
documented example uses) runs normally; one that tries to write through the
accessor raises `MindQLParseError` (for anything that is not a `SELECT`) or
`AttributeError` (for a write attempted through the cursor). This closes the
ordinary and attribute-level paths to a write: a handler is in-process Python
code, so deliberate introspection (closure cells, `gc`) can still reach the
underlying connection; the accessor is not a sandbox against that.

## Python API

### Parsing

`parse()` returns a `MindQLQuery` plan. Its fields are `command`, `table`,
`conditions`, `temporal_predicates` (the parsed valid-time predicates, empty when
none are used), `where` (the boolean-expression tree, or `None` on the pure-`AND`
path), `order_by`, `limit`, `offset`, `explain`, `raw_sql`, `select_params`,
`extension_name`, and `extension_args`. A mutation plan also uses `entity_id` (the id),
`assignments` (a tuple of `MindQLAssignment(path, value)`, where `path` is a tuple of
segments and `value` a `str`, `int`, `float`, `bool`, `None`, `list` or `dict`),
`valid_until` (an `INVALIDATE`'s instant) and `expected_revision`; its `table` is the
canonical entity (`thought`, `edge` or `action`). All four default to empty.

`where` is `None` whenever the `WHERE` uses only simple comparisons and/or
valid-time predicates joined by `AND`: in that case `conditions` +
`temporal_predicates` are populated and execution follows the pure-`AND` path.
It is a tree (`Comparison`, `InCondition`, `TemporalPredicate`, and
`BoolExpr` nodes, all in `engrava.mindql.parser`) only when the `WHERE` contains
`OR`, parentheses, or `IN`.

```python
from engrava import parse, MindQLParseError

try:
    query = parse("FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 5")
    print(query.command)     # MindQLCommand.FIND
    print(query.table)       # "thought"
    print(query.conditions)  # [Condition(field='thought_type', operator=..., value='OBSERVATION')]
    print(query.limit)       # 5
except MindQLParseError as exc:
    print(f"Parse error: {exc}")
```

### Execution

When you already have a `SqliteEngravaCore`, use its `execute_mindql()`
convenience method. It executes a **parsed** query on the store's own connection
and accepts the same optional extension-command mapping as the lower-level
executor:

```python
from engrava import parse

result = await store.execute_mindql(
    parse("FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 10")
)
for row in result.rows:
    print(row["essence"])
```

A read command goes to the executor; a mutation is dispatched to the store's
public method instead (see [Mutations](#mutations)), and `execute_mindql` returns
its outcome row.

`MindQLExecutor` runs against an open `aiosqlite.Connection`, and `execute()`
takes a **parsed** `MindQLQuery`: parse the string first. It is read-only and
raises `MindQLParseError` for a mutation command. `MindQLResult`
exposes `columns`, `rows`, `count`, and `command`.

```python
from engrava import MindQLExecutor, parse

executor = MindQLExecutor(conn)  # conn is an aiosqlite.Connection
result = await executor.execute(
    parse("FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 10")
)
for row in result.rows:
    print(row["essence"])

count_result = await executor.execute(
    parse("COUNT thoughts WHERE lifecycle_status = 'ACTIVE'")
)
print(f"Active thoughts: {count_result.count}")
```

### Error Handling

- `MindQLParseError`: raised for syntax errors, unknown tables, or columns
  outside a table's allowlist.
- Unknown command verbs raise `MindQLParseError` unless registered as an
  extension command.
- A mutation plan that is malformed (a pair outside the ten, an empty id, a
  repeated or overlapping path, a value that is not a `MindQLValue`, a read field
  set, a `CREATE` field the record does not have or its id field, an `UPDATE` that
  assigns the id field, `expected_revision` or `self`, an `UPDATE ACTION` field
  other than `status` and `verification_status`) raises `MindQLParseError` from
  `execute_mindql` before any domain call. After that the call's own errors
  propagate: `StaleDataError`, the not-found errors and `ValueError` for any other
  unknown field on `UPDATE THOUGHT` or `UPDATE EDGE`.
- A `WHERE` fragment must match the `field operator value` grammar **in full**.
  Trailing content after a condition (for example `WHERE priority = 'P1' OR 1=1`)
  is rejected with a `MindQLParseError` rather than silently parsing only the
  leading `priority = 'P1'` and discarding the rest, so a malformed condition
  can never quietly change the result set.

## CLI Usage

```bash
# Find observations
engrava --db my.db query "FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 5"

# Count active thoughts
engrava --db my.db query "COUNT thoughts WHERE lifecycle_status = 'ACTIVE'"

# Select specific fields (raw SQL passthrough)
engrava --db my.db query "SELECT thought_id, essence FROM thought LIMIT 5"

# Change one thought by id; prints the outcome row
engrava --db my.db query "UPDATE THOUGHT 't-100' SET priority = P1"

# Guard the change with the revision from an earlier outcome row
engrava --db my.db query "DELETE THOUGHT 't-100' EXPECT REVISION 'rv1.token-from-a-read'"
```

`engrava query` resolves its database as `remember` and `recall` do: a non-empty
`--db` or `ENGRAVA_DB`, then the `database.path` of `--config`, then `./engrava.db`.
A mutation needs a database at the current schema version (a behind schema is
refused, naming `engrava migrate`) and, under `--config`, runs through the store
that file configures, with its journal, hooks and the rest; opening it runs the
pending migrations of the extensions the file lists. See
[Command-line interface](cli.md#query).

Output formats: `--format table` (default), `--format json`, `--format csv`.
