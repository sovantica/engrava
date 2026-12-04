# Performance & scaling

How Engrava behaves as data grows, where the limits are, and the two levers that
matter most: the **vector backend** and **batched writes**. The numbers that
matter for *your* workload depend on corpus size, embedding dimension, query mix,
and hardware: measure on your own data rather than trusting a single headline
figure. This page explains *what* drives cost so you know what to measure.

For the dreaming *quality* benchmark (does consolidation help retrieval), see
[Benchmarks](benchmarks.md). For the hard platform constraints, see
[Known Limitations](known-limitations.md).

## Where the cost is

A query touches up to five signals; each scales differently:

| Signal | Cost driver | Scaling |
|---|---|---|
| **FTS5 / BM25** | SQLite's FTS5 inverted index | Depends on query shape, term frequency, and match count; no corpus-wide sub-linear bound is guaranteed. |
| **Vector** | The vector backend (see below) | Linear in #embeddings for both backends; **sqlite-vec scans a compact `vec0` table**, while the fallback loads eligible vectors into NumPy for a vectorised cosine computation. |
| **Recency** | A cheap per-candidate arithmetic decay | Negligible. |
| **Priority** | A per-candidate enum->multiplier lookup | Negligible. |
| **Graph** | 1-hop neighbour expansion over edges | Proportional to the fusion-pool size * average degree; **opt-in** (`graph_weight=0.0` skips this ranking signal; candidate-pool expansion over `CONSOLIDATED_FROM` edges is separate, controlled by `graph_expansion_enabled`, is on by default, and reads those edges only when a reflection ranks among the top candidates). |

When the vector arm is active, its scan **can dominate** large-store queries.
Both backends perform an exhaustive search over their respective eligible or
indexed candidate set (not necessarily every stored embedding), but they
apply eligibility at different points. The NumPy fallback excludes expired
and (by default) archived rows in SQL *before* computing cosine. The
`vec0` backend cannot filter inside its own nearest-neighbour query, so it
runs that query first over the full indexed set, over-fetching a bounded
multiple of `top_k` to compensate, then filters to live, eligible rows
afterward and trims back to `top_k`.

The `vec0` fetch is one widened pull, not two multiplied. It is the larger of
two numbers: the pool the query asked for (already widened by
`collapse_pool_factor` when `search_hybrid()` collapses) and the pool before
that widening times `vec0_overfetch_factor`, the second capped at an internal
500 rows. It is never below `top_k`, so a request for more than the cap
fetches `top_k` rows. When expired, archived or retired rows nearest the query
fill that window and fewer than `top_k` live rows remain, the `vec0` answer is
discarded and the exact NumPy scan answers instead: the result is what the
NumPy backend returns, at the cost of one scan of the eligible embeddings. A
window the index exhausted, or whose farthest row the `threshold` rejected, is
complete and is used as it is. A fetch above the 4096 rows sqlite-vec accepts
goes to the NumPy scan as well. See
[Known limitations](known-limitations.md#sqlite-vec-pre-v1-status).

## The brute-force ceiling (and how to pass it)

Without the `vec` extra, vector search is a **brute-force cosine scan done
with NumPy**: a `search_similar` call, or a `search_hybrid` call whose
vector arm is active, decodes the eligible embeddings and computes cosine
similarity over all of them in vectorised chunks of about 4 MiB of float64
(not a per-embedding Python loop). A `search_hybrid` call with no active vector arm (no
embedding provider and no explicit `query_vector`, or simply a `vector_weight`
of `0.0`, which skips the arm outright, regardless of what's configured)
skips this step entirely; with no FTS arm either, the call serves the
query-less window instead (see [search.md](search.md#graceful-degradation)).
This is simple and dependency-free. Latency grows with the eligible embedding population;
measure your own workload's latency and switch when it exceeds your budget.

The scan holds about one copy of the eligible embeddings per query, plus a bounded
working set, not several copies: it scores the rows in chunks. A
scoring pass over a large pool, 1,048,576 float32 components (about 4 MiB of
vectors) or more, runs in a worker thread, so it does not hold the event loop
while it computes; a smaller pool is scored inline. Each row is scored on its own,
so a score does not depend on the other rows or on the chunk size. Scores agree
with 0.7.2's to within 1e-12. Ids and order are the same as in 0.7.2 wherever
distinct scores are at least 1e-9 apart and the threshold is at least 1e-9 from
every score; a row within rounding of the threshold is kept or dropped by its new
score, and equal scores of different vectors are exempt. Rows with identical
vectors now score identically and break their tie by id, and rows that tied in
0.7.2 with different vectors can now differ in the last digit.

The fix is the **sqlite-vec** backend, which stores vectors in a dedicated,
compact `vec0` virtual table. In the pinned `sqlite-vec` 0.1.x line a `vec0`
query is still an **exhaustive k-nearest-neighbour scan** (not an approximate or
sub-linear index) but over a tightly packed, chunked columnar store. Relative
latency and memory use between the two backends depend on your data and
hardware and should be measured for your deployment. FTS5 scales independently
of the vector backend.

> There is no fixed corpus-size threshold for switching backends: see
> [Known Limitations: sqlite-vec](known-limitations.md#sqlite-vec-pre-v1-status).
> Measure your own p95 query latency and switch when it stops meeting your budget.

## Filtered search and the vector fast path

`search_hybrid()` / `recall()` with a `filters=`, `visibility=`, `thought_type=`,
`lifecycle_status=`, `priority=`, `valid_time=`, `thought_visibility=` or
`exclude_thought_visibility=` argument scope the ranked query (see
[Scoped retrieval](search.md#scoped-retrieval)). There is a performance
consequence worth knowing.

**Any active scoping argument disables the `sqlite-vec` fast path**, including a
column-only filter with no `filters=`/`visibility=` at all. With no scoping
argument, the vector arm runs on the compiled `vec0` table. With one, the
vector arm instead runs an **exhaustive NumPy cosine over the rows that match**,
because the combined predicate (metadata and/or column) is not something
`vec0` can apply before it picks its `k` nearest neighbours. The filtered cost
is:

- **~O(N_total)** for the scan that selects the eligible rows, **plus**
- **O(N_eligible * dims)** for the cosine over those eligible embeddings.

Note the first term: a selective filter shrinks the *cosine* work, but the
eligibility scan still visits the whole embedding-bearing population. Both the
filtered (NumPy) and unfiltered (`vec0`) paths are already **exhaustive** in the
pinned `sqlite-vec` 0.1.x line (see
[the brute-force ceiling](#the-brute-force-ceiling-and-how-to-pass-it)). Adding
a filter changes the execution path and adds SQL eligibility work; depending on
selectivity and constants, total latency can go either up or down relative to
the unfiltered query, while worst-case corpus scaling remains linear either way.

**When it matters.** A *selective* filter (one project, one session, one user)
keeps the eligible set small: the filtered path stays acceptable, and can be
faster than scanning the whole `vec0` table when the filter is highly selective
(the eligibility scan still runs regardless of selectivity). The slow corner is
a **broad filter on a large
store** at the same time: for example `visibility=` admitting *public-or-mine*
where "mine" is most of the store, on a base approaching the brute-force ceiling.
If that is your workload, prefer **one store per tenant** via `EngravaManager`
(see [scoping & multi-tenancy](guides/migrating-from-other-memory.md#filtering-scoping--multi-tenancy)):
each tenant's store is small, so the exhaustive scan stays small, and that is
real isolation, which a metadata filter is **not**.

## Switching to sqlite-vec (incl. migrating an existing database)

The migration is designed to be turnkey: your embeddings already live in the
`embedding` table, so switching backends only builds and backfills the `vec0`
vector table: you do **not** re-embed anything.

**1. Install the extra.**

```bash
pip install 'engrava[vec]'
```

**2. Set the backend in your config.**

```yaml
extensions:
  vector:
    backend: sqlite-vec      # default is "numpy"
    dimension: 384           # must match your embedding model
```

**3. Open the store with `from_config`.** On open, Engrava creates the `vec0`
virtual table and **backfills the existing embeddings of stored thoughts into it
automatically** (idempotent: safe to run repeatedly). From then on, new writes
keep the index in sync.

```python
from engrava import SqliteEngravaCore

# from_config wires the vector backend; the index is created and back-filled
# on open. A plain SqliteEngravaCore(conn) constructor stays on numpy.
async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    result = await store.search_similar(query_vector, top_k=5)
```

That's the whole migration: no manual re-index step, and no re-embedding,
because the vectors are reused from the existing `embedding` table.

**How a store knows its index is current.** The database counts every insert,
update and delete on the `embedding` table when it is attempted, before the change
is made, and the sqlite-vec backend keeps a
second count level with it. A write that mirrors its changes into the `vec0` table
sets the second count to the first, and only if the index was current when the write
began and the table took exactly the changes the write mirrored. The index is
current exactly when the table exists and the two counts are equal. A write made
without the sqlite-vec backend, such as a store on the NumPy backend re-embedding a
thought, or SQL run from outside engrava, moves only the first count and so makes
the index stale. The second count is never set above the first, and an attempted
change that something then vetoes is still counted, so the store reads as not
current until the next read-write open rebuilds the index.

User-defined triggers on engrava's internal tables (`embedding` included), and direct
writes to `_metadata` or `embedding_vec`, are not supported, and the counts make no
promise under them. Plain SQL writes to `embedding` without such triggers are covered.

- **A read-write open rebuilds a stale index.** When the counts differ (or the
  table is new), the open empties the `vec0` table, refills it from the live
  `embedding` rows a thousand at a time, and sets the second count to the first, all
  in one write transaction. A reader sees either the old index with differing counts
  or the full new one, and a failure part-way rolls everything back and leaves the
  next open to try again. An index that is current is not rebuilt.
- **A read-only open can use the index.** It binds an existing index (see
  [Serving a database read-only](deployment.md#serving-a-database-read-only)) and
  each search compares the counts in the same statement that reads the index. When
  they differ, that search runs the NumPy arm, which reads the `embedding` table
  and is right whatever the index holds.
- **A store class or a database without the counters** keeps the plain
  behaviour: the open adds the rows the index lacks and drops its orphans, nothing
  is counted, and a read-only open uses NumPy.

**Important caveats.**

- **Use `from_config`.** Only the `from_config` path configures the vector
  backend. If you build the store directly with `SqliteEngravaCore(conn)`, it
  stays on the numpy backend regardless of the YAML.
- **Graceful fallback, not a hard error.** If the `sqlite-vec` package is missing
  or the extension can't load, Engrava logs a warning and **falls back to numpy**
  rather than crashing: so a "switch" that silently kept numpy usually means the
  extension didn't load.
- **macOS system SQLite blocks extensions.** The most common load failure is
  macOS's bundled SQLite, which disables extension loading. Install Python via
  Homebrew or pyenv (a full-featured SQLite build). See
  [Known Limitations: macOS](known-limitations.md#macos-sqlite-extension-loading).
- **Dimension must match.** The index is created for a fixed dimension; it must
  equal your embedding model's output. Mixing dimensions corrupts results (see
  [Embedding Dimension Consistency](known-limitations.md#embedding-dimension-consistency)).

## SQLite tuning & hot-path indexes

Stores opened via `from_config` (and `EngravaManager`) come **pre-tuned**: you do
not configure any of this:

- **`synchronous=NORMAL`**: the documented-safe companion to WAL. It cuts an
  `fsync` from every commit (lower write latency) while staying durable across an
  application crash; only the most recent transactions are at risk on an OS crash
  or power loss. (See [Concurrency](concurrency.md#busy-timeout).)
- **`busy_timeout=5000`**: a second connection waits up to 5 s for a lock instead
  of failing immediately with `database is locked`.
- **Seven hot-path indexes** back the equality filters and sort columns that the
  common reads hit, so the reads below are index lookups:

  | Index | Column | Speeds up |
  |---|---|---|
  | `idx_edge_to_thought` | `edge(to_thought_id)` | `get_edges` (IN / BOTH) and the reflection-consolidation scan |
  | `idx_embedding_owner` | `embedding(owner_id)` | `get_embedding` lookups by thought |
  | `idx_thought_updated_cycle` | `thought(updated_cycle)` | a count over a cycle range, and the next cycle number |
  | `idx_thought_type` | `thought(thought_type)` | the type metrics, and the scan for a source within a type |
  | `idx_thought_cycle_id` | `thought(updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at)` | an `updated_cycle` order with its `thought_id` tiebreak, with or without a cycle range |
  | `idx_thought_type_cycle_id` | `thought(thought_type, updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at)` | the same, with a `thought_type` equality |
  | `idx_thought_type_id` | `thought(thought_type, thought_id DESC, lifecycle_status, expires_at)` | an id order with a `thought_type` equality, and a count over a type |

  `list_thoughts` ends every order with `thought_id` descending (see
  [Order and paging](api-reference.md#order-and-paging)), and the order of a MindQL
  `FIND` includes the id column (see [the id tiebreak](mindql.md#order-by)). A page
  is read in index order with no sort, so it costs the rows on the page whatever
  share of the thoughts the type is and however many thoughts share a cycle, for
  these combinations of order and filter and no others:

  - `list_thoughts` in its default `updated_cycle` order, with no filter, a
    `thought_type` equality, a `min_cycle` / `max_cycle` range, or a type equality
    and a range;
  - a MindQL `FIND` on `thought` in its default order or ordered by `thought_id`,
    ascending or descending, with no filter or a `thought_type = value` condition;
  - a MindQL `FIND` on `thought` ordered by `updated_cycle`, ascending or
    descending, with no filter, a type equality, a cycle range
    (`updated_cycle >= n`), or both. The id after a last `updated_cycle` key takes
    that key's direction, so the ascending order is a backward scan of the same
    index;
  - a MindQL `FIND` on any table in its default order or ordered by its id, with no
    filter: the primary key serves it.

  Any other combination of order and filter can read more rows and sort them, and
  the work grows with the rows read. For example: a cycle range in the default id
  order (`FIND thoughts WHERE updated_cycle >= 5`), `order_by='updated_at'` or
  `'created_at'`, an order on `priority` or any other column, a `thought_type`
  `IN` list, or a filter on a column with no index such as `lifecycle_status` or
  `priority`. That last filter is applied to the rows read in index order, which
  skips the ones that do not match, so a rare value can mean many rows read before
  a page is full. The rows an `OFFSET` skips are read too.

  The composite indexes end with `lifecycle_status` and `expires_at`, so the expiry
  predicate every listing applies and a status filter are tested on the index entry:
  a row they reject costs no lookup in the table. A filter on a column the indexes
  do not carry (`visibility`, `priority`, a provenance or metadata JSON filter, any
  other MindQL column) is not: each row the walk passes is read from the table to
  test it, in id order. When few rows match, that costs a few times what 0.7.2
  spent, because 0.7.2 read the narrow type index in row order and sorted the
  matches. With 100,000 thoughts of which ten have `visibility = 'private'`,
  `list_thoughts(thought_type='OBSERVATION', visibility='private', limit=20)` took
  0.05 s in 0.7.2 and 0.22 s now, and the same `FIND` 0.05 s and 0.21 s. A count
  over a type is read from the composite index alone and takes about a fifth of
  the time it took in 0.7.2; a count over a cycle range reads the narrow
  `idx_thought_updated_cycle`.

  These plans do not depend on `ANALYZE`. The engine never runs it, so a store has
  no statistics unless its owner gathered them, and the plan tests build every store
  both ways. The lookup of the REFLECTIONs that consolidated a source joins `edge` to
  `thought` with `CROSS JOIN`, which SQLite keeps in the written order, so it starts
  at the edge whatever the planner believes about the table.

  With a `thought_type` equality and statistics that say most thoughts have the
  filtered type, the rows of a sort on an unindexed column come through the type
  index, and that is slower than the table scan 0.7.2 chose for the same work,
  because each row is a lookup by row id instead of one step of a scan. Measured
  after `ANALYZE` with 100,000 thoughts of one type, a `FIND ... WHERE thought_type
  = 'OBSERVATION' ORDER BY priority LIMIT 20` took about ten times as long with
  small rows (0.018 to 0.021 s with the scan, 0.20 to 0.21 s now) and about
  five to six times as long with 500-byte rows (0.045 to 0.047 s with the scan,
  0.25 to 0.27 s now), where the table is larger than SQLite's page cache. A store
  that was never analysed, which is the usual one, reads the narrow `idx_thought_type`
  for that sort, as 0.7.2 did, and takes the same time as before (0.022 to 0.027 s
  and 0.051 to 0.058 s). A rare type is the reverse: its rows are found through the
  index in microseconds where the scan read the whole table.
  `get_edges(limit=...)` (weight, then `edge_id`) is not indexed.

  The indexes cost on writes. With 500-byte rows on a small server, inserting
  100,000 thoughts in batches of 1,000 took 8.4 to 8.5 s with the two narrow indexes
  of 0.7.2 and 13.7 to 13.9 s with the five now (about 1.6 times), and the file grew
  from 84 MB to 116 MB. Changing `updated_cycle` on 10,000 thoughts took 0.45 to
  0.48 s and now takes 1.4 s (about 3 times), because three of the five indexes
  hold it. Those are plain SQL statements. Through `create_thought()`,
  `update_thought()` and a status change (`update_thought(..., lifecycle_status=...)`),
  whose other work dominates, creating a thought took 4 to 15 percent longer, a
  status change up to 10 percent longer, and updating one showed no measurable
  change, with and without a cycle provider that advances the cycle.

The `0.4` schema also adds **valid-time indexes** so the
[bi-temporal](bitemporal.md) predicates are index-backed: `valid_from`, a
**partial** `valid_until` index (only non-`NULL` upper bounds are indexed; an open
upper bound is the common case and stays overhead-free), and a composite
`(valid_from, valid_until)` range index, on both the `thought` and `edge` tables.

Every index is created idempotently (`CREATE INDEX IF NOT EXISTS`) and an existing
database gains it automatically, with zero data loss and no manual step. The
valid-time indexes, `idx_edge_to_thought` and `idx_embedding_owner` came with the
additive `0.3 -> 0.4` schema migration (see the [Upgrade Guide](upgrade.md#03---04)).
The three composite `thought` indexes came with the `0.7.2 -> 0.8.0` step, which
builds them next to the two narrow ones and takes time and file size in proportion
to the number of thoughts (see [the 0.8.0 notes](upgrade.md#072---080)).

## Write throughput and bulk ingest

By default each mutating call commits its own transaction. For a bulk load that
is the wrong granularity: one commit per row dominates wall-clock. Wrap the
batch in `suspend_auto_commit()`, which defers to a **single commit on success
and rolls the whole batch back when an error escapes the block** (a failed
rollback, which quarantines the store, and a cancellation during the final
commit, which is indeterminate, are covered in
[Transaction context behavior](error-handling.md#transaction-context-behavior)):

```python
async def bulk_load(store, items):
    async with store.suspend_auto_commit():
        for item in items:
            await store.create_thought(item, deduplicate=True)
    return await store.count_thoughts()
```

- **`deduplicate=True`** collapses identical `content` in one scope into one thought (bumping
  `confirmation_count`) instead of inserting duplicate rows: cheaper storage and
  fewer embeddings to compute. (Note the persistence default is
  `deduplicate=False`; opt in per call.)
- **Keep each transaction short.** A long-running transaction blocks aiosqlite's
  background thread (see
  [Known Limitations: aiosqlite](known-limitations.md#aiosqlite-proxy-architecture)),
  so for very large imports, batch in chunks (e.g. a few thousand rows per
  `suspend_auto_commit()` block) rather than one giant transaction.
- **Embedding cost dominates a bulk load** when a provider is configured with
  `auto_embed=True`: each new thought is embedded on write. Pre-compute vectors
  and store them with `store_embedding(...)`, use a batching local provider, or
  import in chunks so the encoder isn't the bottleneck. See the
  [Embeddings guide](guides/embeddings.md).

A runnable end-to-end bulk-import example lives in the
[migration guide](guides/migrating-from-other-memory.md#bulk-import).

## Dreaming cost at scale

[Dreaming](dreaming.md) runs **off the hot path**: you invoke
`run_consolidation()` on your own cadence, so it never adds latency to CRUD or
search. Its own cost scales with the number of candidate thoughts and the
clustering algorithm:

- Run it **periodically**, not every turn (every N cycles, a cron job, or
  manually).
- `candidates_limit` bounds the promotion query and each per-type
  agglomerative-clustering candidate query: keep it bounded on large stores.
  It is not a global cap on every thought a pass examines, and it does not
  bound the LPA path, which reads the existing dream-edge graph in full.
  The bound applies to each scope partition's query, so on a store that uses
  scopes a pass's work grows with the number of scopes (see
  [Dreaming: One scope at a time](dreaming.md#one-scope-at-a-time)).
- Clustering has two backends via `extensions.dreaming.clustering_backend`
  (`"numpy"` default, or `"python"`); `numpy` is faster for the similarity math
  on larger candidate sets.
- The LPA clustering algorithm is `O(edges * iterations)`; the agglomerative
  algorithm operates over active thoughts: see [Dreaming](dreaming.md) for the
  algorithm tradeoffs.

## Checklist: scaling Engrava

1. **Missing your vector-search latency budget?** Switch to `sqlite-vec`
   (above).
2. **Bulk loading?** Batch writes with `suspend_auto_commit()` and consider
   `deduplicate=True`.
3. **Embedding is the bottleneck?** Use a batching provider or pre-compute
   vectors.
4. **Multi-tenant?** One database file per tenant via `EngravaManager` keeps each
   store smaller and independently lockable (see the
   [scoping section](guides/migrating-from-other-memory.md#filtering-scoping--multi-tenancy)).
5. **Dreaming heavy?** Cap `candidates_limit`, run it on a schedule, pick the
   right `clustering_backend`.

## See also

- [Known Limitations](known-limitations.md): the brute-force ceiling, macOS, concurrency
- [Configuration](configuration.md): the `extensions.vector` and dreaming knobs
- [Benchmarks](benchmarks.md): the dreaming retrieval-quality benchmark
- [Embeddings](guides/embeddings.md): provider choice and batching
