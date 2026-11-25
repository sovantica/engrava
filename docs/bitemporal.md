# The Bi-temporal Model

Engrava can track **two independent time axes** for a fact: *when you stored it*
and *when it is true in the world*. This page explains the second axis
(**valid time**): what it is, how it differs from the clocks Engrava already has,
and the small set of opt-in tools that work with it.

> Valid time is **entirely optional**. If you only ever care about "what is true
> now", you can ignore everything on this page: the defaults already behave the
> way you want (see [When you don't need valid time](#when-you-dont-need-valid-time)).

## Two clocks (three, actually)

A thought carries more than one notion of "time", and they answer different
questions. Keep them apart:

| Field | Axis | Answers | Who sets it |
|---|---|---|---|
| `created_at` / `updated_at` | **transaction time** | "When did we *record* (or last change) this?" | Engrava, automatically |
| `valid_from` / `valid_until` | **valid time** | "During what real-world period is this fact *true*?" | **you** (optional) |
| `created_cycle` / `updated_cycle` | **logical clock** | "At which agent *tick* did this appear?" | you (your cycle counter) |

- **Transaction time** is bookkeeping: Engrava supplies it when you omit it,
  ordinarily reflecting the order in which your system learned things. Both
  fields are caller-settable, though: `created_at` cannot be changed once set (an
  update that tries raises `ValueError`), and an explicit `updated_at` is not
  checked against the previous value.
- **Valid time** is about the world, not your database. "The user lived in
  Berlin from January to June" is a statement about reality: it is true for a
  window that has nothing to do with when you happened to write it down. You set
  it; Engrava only stores and queries it.

### Don't confuse the cycle with valid time

The **cycle** (`created_cycle`) is *not* a calendar. It is a monotonically
increasing integer **you** advance once per agent turn (see
[Core Concepts: Cycle](concepts.md#cycle-the-agent-clock)). It drives recency
and dreaming math; it is deliberately wall-clock-independent.

Valid time, by contrast, is an **ISO-8601 calendar timestamp** describing the
real world. A fact can have a low `created_cycle` (you learned it early in the
agent's life) yet a `valid_from` far in the future, or vice versa. Never reach
for the cycle when you mean a date: they are different tools for different jobs.

## `valid_from` / `valid_until`: an interval, with open ends

Both `valid_from` and `valid_until` are **nullable ISO-8601 strings** on
`ThoughtRecord` and `EdgeRecord`. Together they describe the half-open interval
during which the fact is considered true:

- **`valid_from = None`**: *open lower bound*. The fact is treated as valid
  **from the beginning of time** (no lower bound). "We don't know (or don't care) when this
  started; it has always been true as far as we're concerned."
- **`valid_until = None`**: *open upper bound*. The fact is treated as
  **still valid, with no known end** (no upper bound). This is the common case for a fact
  that is currently true.
- Both `None` (the default for every newly created record): the fact is valid
  **for all time** and matches every "is it valid?" query.

> **NULL = open, not unknown-and-excluded.** This is the single most important
> rule on this page. A NULL bound means the interval extends to infinity on that
> side, so a row with open bounds *stays visible* to point-in-time queries: it
> is not filtered out. That is what makes adopting valid time incremental: facts
> you never annotate keep showing up in point-in-time queries.

> **Bounds may not be inverted.** When you set *both* `valid_from` and
> `valid_until`, the interval must run forwards: `valid_from` at or before
> `valid_until`, compared as instants (so offsets are reconciled first). An equal
> pair (a zero-length, instantaneous fact) is allowed; a strictly inverted pair
> is rejected on write: construction, the update path, and `invalidate` all
> refuse it. Because the invariant lives in the domain model, the store also
> validates on **read**: a row that became inverted out of band (for example written by an
> older build, or edited directly in the database file)
> raises a `ValidationError` when it is loaded, rather than returning a corrupt
> interval. Use an open (`None`) bound for "no known start/end", never an
> inverted one.

## The four query predicates

Valid time is queried through four **opt-in** `WHERE` predicates in
[MindQL](mindql.md). They are only valid against the `thoughts` and `edges`
tables (the two record types that carry valid-time columns). A query that uses
**no** temporal predicate is not filtered by valid time.

| Predicate | Arguments | Matches a row when... | NULL bounds |
|---|---|---|---|
| `valid_now` | none | the interval contains the current instant | tolerant (open bound = always in range) |
| `valid_at <ts>` | one timestamp | the interval contains `<ts>` | tolerant |
| `valid_within <start> <end>` | two timestamps | the interval **overlaps** the half-open window `[<start>, <end>)`: not the closed range the arguments might suggest | tolerant |
| `valid_between <start> <end>` | two timestamps | the interval is **fully contained** in `[<start>, <end>]` | **strict**: open-bound rows are excluded |

### Worked semantics

The first three predicates treat a NULL bound as unbounded in either direction, so open-ended facts stay in
the result. `valid_between` is the deliberate exception: "fully contained"
cannot be true of an interval that runs to infinity, so it requires **real
bounds on both ends** and drops any row with a NULL `valid_from` or
`valid_until`.

The upper bound is **exclusive** (`valid_until` is the first instant the fact is
*no longer* true). Concretely, for a fact valid `[2026-01-01, 2026-07-01)`:

| Query | Result | Why |
|---|---|---|
| `valid_at '2026-03-15...'` | match | `2026-03-15` is inside `[Jan 1, Jul 1)` |
| `valid_at '2026-07-01...'` | no match | upper bound is exclusive: `Jul 1` is already out |
| `valid_at '2025-12-01...'` | no match | before `valid_from` |
| `valid_within '2026-06-01...' '2026-12-01...'` | match | the intervals overlap (Jun-Jul) |
| `valid_within '2026-07-01...' '2026-12-01...'` | no match | the window's own lower bound sits exactly at the fact's exclusive upper bound: the overlap is half-open on **both** intervals, so a shared boundary instant is not itself an overlap |
| `valid_between '2025-01-01...' '2026-12-31...'` | match | `[Jan, Jul)` is fully inside the range |
| `valid_between '2026-02-01...' '2026-12-31...'` | no match | starts before the range's lower bound |

**A timestamp without an offset is read as UTC.** Every valid-time value you
store, and every timestamp you give a temporal predicate, is first converted to
one canonical UTC form (`2026-07-01T00:00:00+00:00`): an offset-aware value is
converted to UTC, and a value with no offset is taken to be UTC already. Stored
values and query timestamps are compared in that form, so `'2026-07-01T00:00:00'`,
`'2026-07-01 00:00:00'` and `'2026-07-01T00:00:00+00:00'` are the same instant and
the boundary rules above hold for each of them. For a time in another zone, give
its offset (`'2026-07-01T02:00:00+02:00'`); without one, it is read as that clock
time in UTC. Upgrading a database written by an earlier version converts its
stored values once; the [upgrade notes](upgrade.md#06---07) say which values it
leaves as they are.

And for a fact with an **open** upper bound, valid `[2026-01-01, infinity)`:

| Query | Result | Why |
|---|---|---|
| `valid_now` | match (if now >= Jan 2026) | open upper bound = still valid |
| `valid_at '2030-01-01...'` | match | open upper bound reaches any future instant |
| `valid_between '2026-01-01...' '2026-12-31...'` | **no match** | `valid_between` rejects the open `valid_until` |

### The same predicates on search and listing

`search_hybrid()`, `recall()`, `list_thoughts()` and `count_thoughts()` take a
`valid_time` keyword holding a `ValidTime`, so ranked retrieval and listing can ask
the same questions without MindQL. The three constructors carry the semantics of
the predicates above, open bounds and the exclusive upper bound included:

| `ValidTime` | MindQL predicate | Matches a row when... | NULL bounds |
|---|---|---|---|
| `ValidTime.at(<ts>)` | `valid_at <ts>` | the interval contains `<ts>` | tolerant |
| `ValidTime.within(<start>, <end>)` | `valid_within <start> <end>` | the interval **overlaps** the half-open window `[<start>, <end>)` | tolerant |
| `ValidTime.between(<start>, <end>)` | `valid_between <start> <end>` | the interval is **fully contained** in `[<start>, <end>]` | **strict**: open-bound rows are excluded |

```python
from engrava import ValidTime

march = ValidTime.at("2026-03-15T00:00:00+00:00")

# The facts that were true on 15 March 2026, best match first:
result = await store.search_hybrid("where does the user live", valid_time=march)

# The same question as a listing, and its count:
facts = await store.list_thoughts(valid_time=march)
total = await store.count_thoughts(valid_time=march)
```

On search the predicate is applied before ranking, so the top results are filled
from the facts that pass (see [Scoped retrieval](search.md#scoped-retrieval)); on
listing it is applied before `LIMIT` and `OFFSET`, so on an unchanged, decodable result a count
equals the rows over every page. Passing no `valid_time` changes nothing.

The timestamps follow the rule above: a value with no offset is UTC, and an
unparseable one raises `ValueError`. There is one difference from MindQL, which
accepts a reversed window and lets it match open-ended and wide facts:
`ValidTime.within` and `ValidTime.between` raise `ValueError` when `<start>` is
after `<end>`, because a reversed window in an API call is a caller error. Equal
bounds are accepted and keep the meaning above. There is no counterpart of
`valid_now`; pass `ValidTime.at(<the current instant>)`.

## `invalidate` vs `delete`

Engrava gives you two very different ways to retire a fact, and choosing the
right one is a modelling decision, not a performance one.

| | `invalidate_thought` / `invalidate_edge` | `delete_thought` |
|---|---|---|
| Meaning | "This **was** true, and is now superseded." | "This should never have existed." |
| Effect | Sets `valid_until`; the row stays on file | Removes the row entirely |
| History | **Preserved**: fully auditable, still retrievable | Gone from the store; with journaling on, the journal keeps the deleted thought's before-image |
| Past queries | A `valid_at` in the still-valid window **still finds it** | Finds nothing |
| LLM / search | **None**: deterministic, valid-time only | n/a |

`invalidate_thought(id, valid_until)` simply closes the valid-time interval at
the instant you pass. It is:

- **deterministic**: it performs no similarity search, no model inference, no
  automatic discovery of related facts;
- **idempotent**: calling it twice with the same `valid_until` converges to the
  same stored value;
- **non-cascading**: invalidating a thought leaves every connected edge
  untouched (invalidate the edges separately with `invalidate_edge` if you need
  to);
- **not a delete**: the row and its history remain. A point-in-time query for
  an instant *before* the new `valid_until` still returns it.

Reach for `invalidate` when reality changed (the user moved cities, a price was
updated, a status closed). Reach for `delete` only when a fact was an outright
mistake and you want it gone from the store, history and all (a journaled store
still keeps the deleted thought's before-image in the audit trail).

## Supersede a fact

`invalidate_thought` ends a fact; replacing it is a second call, and between the
two the fact is neither valid nor superseded. `supersede_thought(old_id,
new_record, at=...)` does both at one instant, in one transaction, and returns a
`SupersessionResult` holding the closed predecessor, the stored successor and
the lineage edge (worked example (d) below):

- **The instant.** `at` (now, when you leave it out) becomes the predecessor's
  `valid_until` and the successor's `valid_from`. Intervals are half open, so
  when both intervals are non-empty a query `valid_at` just before `at` finds the
  predecessor and one at `at` finds the successor: at each instant around the
  boundary exactly one of them is valid. `at` is read like every valid-time
  value above (an offset is converted to UTC, no offset means UTC). Empty
  intervals are allowed, and they are the exceptions: `at` may equal the
  predecessor's `valid_from`, which makes the predecessor's interval empty, so
  it is never valid and just before `at` neither thought is; and the successor
  may end at `at`, which makes its interval empty, so neither is valid at `at`.
  A predecessor that already has a later `valid_until` (a planned end, or one
  set by `invalidate_thought`) is superseded, and its `valid_until` moves back to
  `at`.
- **The edge.** A `SUPERSEDES` edge runs from the successor to the predecessor
  (weight `1.0`, `valid_from` the instant), so `get_edges(old_id, direction="IN")`
  finds what replaced a fact. It is an ordinary edge: `update_edge` and
  `delete_edge` can change or remove it, and the rule below that a thought has
  one successor holds only while you leave lineage edges alone. Search gives it
  no [graph boost](search.md#graph-aware-ranking), and a superseded thought
  stays searchable, as an invalidated one does; to read only current facts,
  query with `valid_now`.
- **One write.** The close, the new thought and the edge, with their journal
  entries, succeed or fail together: a failure in any of them leaves the
  predecessor open at its old revision, with no successor and no edge, at the
  top level and inside your own `suspend_auto_commit()` window (where your other
  writes are left alone). The successor goes through `prepare_thought_for_insert`
  like any new thought, and is always inserted as a new row. See
  [Error handling](error-handling.md#superseding-a-thought) for what a failure
  of its embedding or hooks leaves behind, and [Concurrency](concurrency.md#summary)
  for what the guarantee does not cover.
- **Refusals.** A thought has one successor through this verb, and the call is
  refused, with nothing written, as `SupersessionError` with a `reason`:

  | `reason` | The call was refused because |
  |---|---|
  | `self_supersession` | the successor has the predecessor's id |
  | `predecessor_superseded` | a `SUPERSEDES` edge already points at the predecessor, at any instant, so a chain cannot branch |
  | `predecessor_closed` | the predecessor's `valid_until` is set and at or before `at` |
  | `instant_before_start` | `at` is before the predecessor's `valid_from` |
  | `successor_valid_from_mismatch` | the successor carries a `valid_from` that is not `at` |
  | `successor_interval_inverted` | the successor's `valid_until` is before `at` |
  | `successor_exists` | a thought with the successor's id is already stored |

  A missing predecessor raises `ThoughtNotFoundError`, and a stale
  `expected_revision` token raises `StaleDataError`, as for `invalidate_thought`.

Supersession is not a MindQL command and not a delete: both thoughts and the
edge stay on file.

## Reflections inherit their members' extent

A `REFLECTION` is created by [dreaming](dreaming.md) from a cluster of member
thoughts. When dreaming builds one, it derives the reflection's valid-time
extent from its members rather than leaving it blank:

- `valid_from` becomes the **earliest** member `valid_from`: **unless any
  member has an open (NULL) lower bound**, in which case the reflection's
  `valid_from` is also open (NULL). An interval that summarises something
  open-ended is itself open-ended.
- `valid_until` becomes the **latest** member `valid_until`, but **only if
  every member has a closed upper bound**. If any member is still open, the
  reflection's `valid_until` is open (NULL) too.

In short: the reflection's interval is the union of its members' intervals, and
"open on either side" is contagious. A summary of facts that are still true is
itself still true.

## Worked examples

The four snippets below are complete, runnable scripts. Each opens an in-memory
database, so you can paste any one of them into a file and run it directly.

### (a) Set valid time on a new fact

Pass `valid_from` (and optionally `valid_until`) when you build the
`ThoughtRecord`. Here we record a fact known to be true from the start of 2026,
with no known end (`valid_until` left open):

```python
import asyncio
import uuid

from engrava import (
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
)


async def main() -> None:
    async with open_store(":memory:") as store:
        fact = ThoughtRecord(
            thought_id=str(uuid.uuid4()),
            thought_type=ThoughtType.BELIEF,
            essence="The user lives in Berlin",
            content="Stated during the 2026 onboarding call.",
            priority=Priority.P2,
            lifecycle_status=LifecycleStatus.ACTIVE,
            created_cycle=10,
            updated_cycle=10,
            source="onboarding",
            valid_from="2026-01-01T00:00:00+00:00",  # true from the start of 2026
            # valid_until omitted -> open upper bound -> still valid
        )
        stored = await store.create_thought(fact)

        fetched = await store.get_thought(stored.thought_id)
        assert fetched is not None
        assert fetched.valid_from == "2026-01-01T00:00:00+00:00"
        assert fetched.valid_until is None  # open upper bound
        print("valid_from:", fetched.valid_from, "valid_until:", fetched.valid_until)


asyncio.run(main())
```

### (b) Time-travel: query a past instant

`valid_at <timestamp>` returns the facts that were true at that instant. Here a
belief is true only for the first half of 2026; a query inside that window finds
it, one after it does not:

```python
import asyncio
import uuid

from engrava import (
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
    parse,
)


async def main() -> None:
    async with open_store(":memory:") as store:
        await store.create_thought(
            ThoughtRecord(
                thought_id=str(uuid.uuid4()),
                thought_type=ThoughtType.BELIEF,
                essence="The user lives in Berlin",
                content="True for the first half of 2026.",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=10,
                updated_cycle=10,
                source="onboarding",
                valid_from="2026-01-01T00:00:00+00:00",
                valid_until="2026-07-01T00:00:00+00:00",  # closed in mid-2026
            ),
        )

        march = await store.execute_mindql(
            parse("FIND thoughts WHERE valid_at '2026-03-15T00:00:00+00:00'"),
        )
        september = await store.execute_mindql(
            parse("FIND thoughts WHERE valid_at '2026-09-15T00:00:00+00:00'"),
        )

        assert len(march.rows) == 1  # inside the valid window
        assert len(september.rows) == 0  # after valid_until
        print("March match:", len(march.rows), "September match:", len(september.rows))


asyncio.run(main())
```

### (c) Invalidate a fact, then watch it drop out of `valid_now`

`invalidate_thought` closes the valid-time interval. After invalidation the fact
no longer matches `valid_now`, but it is **not deleted**: it remains on file and
a query for an instant before the cut-off still finds it:

```python
import asyncio
import uuid

from engrava import (
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
    parse,
)


async def main() -> None:
    async with open_store(":memory:") as store:
        fact = await store.create_thought(
            ThoughtRecord(
                thought_id=str(uuid.uuid4()),
                thought_type=ThoughtType.BELIEF,
                essence="The user lives in Berlin",
                content="Open-ended until superseded.",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=10,
                updated_cycle=10,
                source="onboarding",
                valid_from="2026-01-01T00:00:00+00:00",
            ),
        )

        before = await store.execute_mindql(parse("FIND thoughts WHERE valid_now"))
        assert len(before.rows) == 1  # currently valid

        # Reality changed: the fact stopped being true on 2026-06-01.
        await store.invalidate_thought(
            fact.thought_id,
            valid_until="2026-06-01T00:00:00+00:00",
        )

        after = await store.execute_mindql(parse("FIND thoughts WHERE valid_now"))
        assert len(after.rows) == 0  # no longer valid "now"

        # Not a delete: the row is still on file and auditable.
        still_there = await store.get_thought(fact.thought_id)
        assert still_there is not None
        assert still_there.valid_until == "2026-06-01T00:00:00+00:00"
        print("valid_now before:", len(before.rows), "after:", len(after.rows))


asyncio.run(main())
```

### (d) Replace a fact, then ask who was valid when

`supersede_thought` closes the old fact and opens the new one at the same
instant, so the half-open intervals meet without a gap. A query for the instant
just before `at` returns the old fact, and one at `at` returns the new one; the
`SUPERSEDES` edge records which replaced which:

```python
import asyncio
import uuid

from engrava import (
    EdgeType,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
    parse,
)


def belief(essence: str, **valid_time: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=str(uuid.uuid4()),
        thought_type=ThoughtType.BELIEF,
        essence=essence,
        content=essence,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=10,
        updated_cycle=10,
        source="onboarding",
        **valid_time,
    )


async def main() -> None:
    async with open_store(":memory:") as store:
        berlin = await store.create_thought(
            belief("The user lives in Berlin", valid_from="2026-01-01T00:00:00+00:00"),
        )

        # The user moved on 2026-06-01: one call closes Berlin and opens Lisbon.
        result = await store.supersede_thought(
            berlin.thought_id,
            belief("The user lives in Lisbon"),
            at="2026-06-01T00:00:00+00:00",
        )
        lisbon = result.successor

        assert result.predecessor.valid_until == "2026-06-01T00:00:00+00:00"
        assert lisbon.valid_from == "2026-06-01T00:00:00+00:00"

        last_moment = "2026-05-31T23:59:59.999999+00:00"
        before = await store.execute_mindql(parse(f"FIND thoughts WHERE valid_at '{last_moment}'"))
        at_move = await store.execute_mindql(
            parse("FIND thoughts WHERE valid_at '2026-06-01T00:00:00+00:00'"),
        )
        assert [row["thought_id"] for row in before.rows] == [berlin.thought_id]
        assert [row["thought_id"] for row in at_move.rows] == [lisbon.thought_id]

        # The edge says which replaced which; both thoughts stay on file.
        (edge,) = await store.get_edges(berlin.thought_id, direction="IN")
        assert edge.edge_type is EdgeType.SUPERSEDES
        assert (edge.from_thought_id, edge.to_thought_id) == (lisbon.thought_id, berlin.thought_id)
        print("before the move:", before.rows[0]["essence"], "| after:", at_move.rows[0]["essence"])


asyncio.run(main())
```

## When you don't need valid time

If your application only ever asks "what is true *now*", you do not need to do
anything. Every record is created with `valid_from = None` and
`valid_until = None`, which the point-in-time predicates below treat as
"valid for all time" (`valid_between` is the deliberate exception; see
[The four query predicates](#the-four-query-predicates)), so:

- you never have to set a timestamp,
- queries that use no temporal predicate are not filtered by valid time, and
- if you *do* later run a `valid_now` / `valid_at` query, your never-annotated
  facts still match (open bounds are unbounded).

Valid time is a tool for the cases where history matters: auditing what an agent
believed at some past moment, or modelling facts with a real-world lifespan.
When that is not your problem, ignore it; it imposes no cost and changes no
existing behaviour.

## Next

- [MindQL](mindql.md): the full query language the temporal predicates live in.
- [Upgrade Guide](upgrade.md): how an existing database gains the valid-time
  columns automatically.
- [Core Concepts](concepts.md): thoughts, edges, cycles, and the rest of the
  model.
- [Dreaming](dreaming.md): how reflections (which inherit valid-time extent) are
  made.
