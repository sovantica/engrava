# Hybrid Search

engrava's `search_hybrid()` combines up to **five** scoring signals
into a single ranked result list.

## Signal Model

| # | Signal | Weight key | Default | Source |
|---|--------|------------|---------|--------|
| 1 | **FTS5 keyword** | `default_fts_weight` | `0.30` | `search_fts`'s score (min-max normalized): BM25, except when the bare normalization adds the parts of a hyphenated or underscored word, see [Keyword query syntax](#keyword-query-syntax-fts) |
| 2 | **Vector similarity** | `default_vector_weight` | `0.55` | Cosine similarity from embedding search |
| 3 | **Recency** | `default_recency_weight` | `0.10` | Exponential decay along one recency axis: cognitive-cycle (`current_cycle`) or transaction-time (`recency_now`); see [Two recency axes](#two-recency-axes) |
| 4 | **Priority** | `default_priority_weight` | `0.05` | Boost multiplier per priority level (P1-P4) |
| 5 | **Graph** | `default_graph_weight` | `0.00` | 1-hop-weighted neighbour boost (opt-in) |

Default weights sum to `1.0`. When a signal is unavailable (e.g. neither
recency reference nor a cycle provider can resolve recency, or no embeddings
can resolve the vector arm),
its weight is **redistributed proportionally** across active signals.

**The vector arm keeps a candidate only when its cosine similarity is strictly
above the threshold.** `search_similar()` takes `threshold` (default `0.0`) and
`search_hybrid()` uses that default. At `0.0` a stored vector orthogonal to the
query (cosine exactly `0`) or pointing away from it is not a candidate, so it does
not pad the result of a small store with rows that share nothing with the
query. For any other threshold, a candidate scoring exactly the threshold is
dropped. The numpy arm and the sqlite-vec (`vec0`) arm
apply the same rule. To keep zero-cosine rows, pass a negative threshold to
`search_similar()`.

**The table's defaults apply on every construction path.**
`SqliteEngravaCore(conn, ...)` with no `search_config` argument resolves them
exactly like a store built with a default `SearchConfig()` or `from_config`
with no override (one source: `SearchConfig`'s own field defaults), so an
omitted `search:` section and `search: {}` resolve identically too. An
explicit per-call weight, or a `SearchConfig` you built with a different
value, still wins over the table.

## Graceful Degradation

A search that ran without its vector arm, or whose vector arm had nothing to
compare against, says so with a `UserWarning`, once per process for each of
the two notices. A write never warns, and neither does a search that has no
text to embed (a blank query with no `query_vector`) or no vector weight
(`vector_weight=0`). A blank query that comes with a `query_vector` still runs the
vector arm, so it can raise the second notice below.

- **No embedding provider** (`query_vector` is `None`, the vector weight is
  above `0`, and the store has no provider): the vector arm is skipped and the
  warning says so. Two ways to silence it: set `search.default_vector_weight`
  to `0` (for calls that pass no `vector_weight`), or pass `vector_weight=0` to
  `search_hybrid()`. To search by meaning, configure a provider: see
  [Embeddings](guides/embeddings.md).
- **Nothing stored to compare** (the vector arm ran with a usable vector, from
  the provider or from you, and returned nothing, and the store holds no
  embedding row at all): the warning says that embeddings are stored
  automatically with a provider and `embeddings.auto_embed: true`, by
  `backfill_embeddings()` with a provider, or by `store_embedding()` with
  vectors you supply. A store that holds some vectors never gets this warning
  for a miss; neither does a degenerate (all-zero or non-finite) query vector,
  which has its own counter.

The warning points at the first line of your code outside the `engrava`
package. Python's warning filters still decide whether it is shown, and a
forked worker process gets its own once-per-process notices (the default
filter can hide a child's warning at a call site the parent already reported).
`engrava recall` does not show these warnings: it prints one note line on
stderr instead (see [CLI](cli.md#recall)).

- FTS5 unavailable or empty query -> FTS skipped.
- `query_vector` is `None` and no embedding provider -> vector skipped.
- `fts_weight` is `0.0` -> the FTS arm is skipped outright, the same as when
  FTS5 is unavailable: `search_fts` is never called, and `"fts5"` never
  appears in `backends_used`.
- `vector_weight` is `0.0` -> the vector arm is skipped outright. This skips
  more than the score: the query text is never embedded (no provider call,
  no query-prefix check), an explicit `query_vector` is neither read nor
  checked (a degenerate value is not counted and a dimension mismatch does
  not raise), `search_similar` is never called, and `"vector"` never appears
  in `backends_used`.
- No explicit `current_cycle`, no configured cycle provider, and no
  `recency_now` -> recency skipped.
- `priority_weight` is `0.0` -> priority skipped.
- `graph_weight` is `0.0` -> the graph ranking signal is skipped and costs
  nothing. (Reflection-source candidate expansion is a separate step; see
  [below](#reflection-source-candidate-expansion).)
- All signals disabled, or neither the FTS nor the vector arm is left active
  (both `fts_weight` and `vector_weight` at `0.0`, or one of them at `0.0`
  and the other arm unavailable too) -> a dedicated query-less window of
  `top_k` rows (not a `list_thoughts` call). The query text plays no part in
  this window, so it does not match the query. With no active recency axis,
  the window is pre-ordered `updated_cycle DESC` so the truncation keeps the
  freshest rows, and every row's recency term is a flat `0.0`; with an active
  axis, the window is ordered and scored along that axis (next bullet). A reference supplied at `recency_weight=0.0`
  (`current_cycle` or `recency_now`) is **accepted but inert** here too:
  the weight gates recency on this query-less path the same way it does
  everywhere else, so the row's recency term stays a flat `0.0` rather than a
  decayed one. When recency *is* active here, its decay is multiplied by the same
  redistributed recency weight the FTS/vector-active path applies to its own
  recency signal, before priority is added, so a query-less row scores what
  an FTS/vector-active candidate with no arm contribution and no graph boost
  would score. That redistributed weight equals `1.0` (the raw decay,
  unchanged) only when recency is the only active signal; with priority or
  graph also active it is smaller, and with priority active the ranking
  order can change too. If another signal is active on this same path
  (`priority_weight` defaults on), zeroing `recency_weight` can change which
  row ranks first, not just shrink the scores, because the now-flat recency
  term stops competing with it. The compiled `filters=` / `visibility=`
  predicate is applied in-query and archived thoughts stay excluded unless
  `include_archived` is set, so this path enforces the same eligibility as
  the FTS and vector arms. The rows a call excludes are removed in that query,
  before the window is cut, so they cannot take a slot from an eligible row
  below them: a REFLECTION that is not `ACTIVE` is never a candidate (not even
  with `include_archived`), and `include_reflections=False` removes every
  REFLECTION, `ACTIVE` ones included. The window keeps its size and its order;
  this is eligibility before the window, not a promise of `top_k` results once
  collapse and the reflection cap have run.
- That same query-less window serves whenever **both** the FTS and vector arms
  are out, even if recency survives: recency stays active only with a reference
  **and** a recency weight above `0.0`. The window is then ordered and scored
  along the active recency axis: `COALESCE(updated_at, created_at) DESC` with
  transaction-time decay when the transaction axis is active, `updated_cycle DESC`
  with cognitive-cycle decay otherwise (the two axes are mutually exclusive).
- **A fallback result is still a result:** `collapse_key` /
  `collapse_max_per_unit` and `reflection_topk_cap` apply to this query-less
  window exactly as they do to an ordinary FTS/vector-active search: a
  fragmented unit is still collapsed to its best-ranked row(s), and
  REFLECTIONs are still capped at `top_k * reflection_topk_cap` (never below
  one slot while the cap is above zero, as the `reflection_topk_cap` section
  below says), with the
  same off-list-candidate backfill. When `collapse_key` is set (or the
  reflection cap is below `1.0`, which the default `0.3` is), the fallback
  also widens its own row window by `search.collapse_pool_factor` beyond
  `top_k`, the same bounded headroom collapse and the cap already get from
  the FTS/vector arms' `fts_top_k` / `vector_top_k` pools (each is a
  **minimum** per-arm pool, raised to `top_k` when smaller, before that
  widening), so backfill has distinct candidates to draw from. See the
  "De-fragmentation / collapse" and `reflection_topk_cap` sections below.

The vector arm distinguishes two bad-query-vector cases, but only when the
vector arm actually runs, which needs a positive `vector_weight`: at `0.0`
an explicit `query_vector` is neither read nor checked, so neither case below
applies, whatever shape it has.

- A **degenerate** `query_vector` (all-zero or non-finite, or empty on a store
  that declares no embedding dimension) -> the vector
  arm returns nothing and the read-only `vector_arm_degradation_count` counter is
  incremented (a bad query embedding, not an empty corpus). It does **not** raise.
- A **wrong-dimension** `query_vector` (its length differs from the store's
  embedding dimension) is a caller-contract violation and **raises**
  `VectorDimensionMismatchError`: it is not silently degraded. See
  [Observability signals](observability.md#observability-signals) and
  [Known Limitations](known-limitations.md#query-vector-dimension-mismatch).

Both health counters are read-only, monotonically increasing properties on one
store instance and reset when a new store is constructed:

```python
print(store.fts_match_failure_count)
print(store.vector_arm_degradation_count)
```

`fts_match_failure_count` increments whenever the primary normalized FTS5 `MATCH`
expression fails, before the one safe fallback retry. The retry runs when the bare
normalization leaves a term (`"?"?` leaves none, so that search returns no results
and runs no second statement). A non-zero count means a primary statement failed,
not that the FTS arm was lost: the retry can serve the query; if it fails too, the
FTS arm returns no results. `vector_arm_degradation_count` increments
only for degenerate vectors. A dimension mismatch is not counted because it is
raised as a typed contract error.

> **v0.6.0 compatibility note.** A wrong-dimension query vector is rejected with
> `VectorDimensionMismatchError` instead of being confused with an empty
> neighbourhood or leaking a backend-specific shape error. Callers that accept
> externally supplied vectors should catch this error (or `EngravaError`) and
> correct the embedding/model configuration; retrying the same vector cannot
> produce a valid result.

## Archived thoughts are excluded by default

Every ranked read (`search_hybrid()`, `recall()`, `search_fts()`, and
`search_similar()`) drops **archived** thoughts (`lifecycle_status = ARCHIVED`)
from its default candidate set, the same eligibility class as expired rows and
retired reflections. This is the retrieval side of
[Forgetting](memory-hygiene.md) (an **opt-in, off-by-default** hygiene loop), but
the exclusion applies to any archived row, whether or not that loop is enabled: an
archived (forgotten) thought stops surfacing without being deleted.

The exclusion is **reversible**:

- `store.restore_thought(thought_id)` flips the row back to `ACTIVE`, so it is
  eligible again; and
- passing `include_archived=True` to any of the four methods re-admits archived
  rows for that one call, without restoring them.

> Marking a thought `ARCHIVED` (including via the TTL `archive` strategy)
> removes it from default retrieval. It is still counted by
> `count_thoughts()` / `list_thoughts()` (those are not ranked retrieval),
> provided it is not also expired: both methods default to excluding expired
> rows regardless of lifecycle status, so an archived-and-expired row needs
> `include_expired=True` too. To exclude an archived row deliberately, filter
> on `lifecycle_status` yourself. The retired-reflection
> freshness floor is independent: a retired `REFLECTION` stays excluded even under
> `include_archived=True`. See [Data lifecycle](data-lifecycle.md#lifecycle-states)
> and [Known Limitations](known-limitations.md#archived-thoughts-and-default-retrieval).

## Two recency axes

Recency ranks along **two separately-typed axes**, and a query picks **exactly
one**. Passing neither explicit reference uses a configured cycle provider when
present; without one, recency remains off:

| Axis | Reference | Ages a row by | Half-life unit | For |
|---|---|---|---|---|
| **Cognitive-cycle** | `current_cycle` | `updated_cycle` vs the cycle | cycles (`recency_half_life`) | agents that own and advance a logical cycle |
| **Transaction-time** | `recency_now` | `updated_at` (-> `created_at`) vs the instant | seconds (`recency_now_half_life`) | "recently stored": wall-time recency on any store |

Both use the same exponential half-life decay; only the clock differs. The
transaction-time axis makes "recently written" rankable even on a store where
every row shares one cognitive cycle (the common case for externally-written
memories): the signal cycle-recency cannot express there.

`recency_now` is a caller-supplied ISO-8601 instant. The recency term and expiry
use it and **not the host clock**; the graph signal and candidate expansion
skip an edge whose `valid_until` is at or before the host clock's instant (they
do not check `valid_from`; see below). A naive value is interpreted as UTC
(the host timezone is never consulted); a malformed `recency_now` (or a
non-positive `recency_now_half_life` given with it) raises `InvalidRecencyArgumentError`. A row
whose `updated_at`/`created_at` is missing or malformed is treated as maximally
old (the minimum recency score). An explicit `recency_now` **takes precedence
over a passive `cycle_provider`** (the provider is not consulted when
`recency_now` is supplied with no explicit `current_cycle`); supplying **both
explicit** references (`current_cycle` *and* `recency_now`) raises
`RecencyModeConflictError`.

The same instant decides expiry. When a call is given `recency_now`, every
`expires_at` comparison in it (the FTS arm, the vector arm, the query-less
window and graph expansion) uses `recency_now`, whatever the recency weight: a
thought counts as expired when its `expires_at` is at or before that instant.
A replay at a past `recency_now` returns a thought that has expired since and
hides one that had already expired by then. Without `recency_now`, the
comparisons use one host-clock instant read when the call begins. `search_fts`
and `search_similar`, called directly, keep the host clock, and so does edge
validity (`valid_until`), which is the valid-time axis.

```python
# Transaction-time recency: rank by how recently each memory was written,
# relative to a caller-supplied "now" (a 24-hour freshness half-life).
from datetime import UTC, datetime

results = await store.search_hybrid(
    "incident timeline",
    recency_now=datetime.now(UTC).isoformat(),  # the caller owns "now"
    recency_weight=0.4,
    recency_now_half_life=86400,  # seconds (1 day); default 604800 (7 days)
)
```

The units never mix: a wall-clock age is never subtracted from a cognitive
cycle. To use transaction-time recency on a store that has a cycle provider
configured, **pass `recency_now` while omitting an explicit `current_cycle`**:
the provider is passive and is not consulted, so the query ranks by transaction
time. (Omitting `recency_now` instead selects the provider's cognitive-cycle
recency.) You only hit `RecencyModeConflictError` if you explicitly pass *both*
`current_cycle` and `recency_now`.

## Keyword query syntax (FTS)

The keyword signal (and the `search_fts()` method that exposes it directly)
runs your text against an SQLite FTS5 index. engrava
normalises the query before handing it to FTS5, with two modes that switch
automatically on what you type:

**Bare queries are matched with `OR`.** A plain natural-language query like
`what was my sister doing` is treated as a bag of words joined with `OR`, so a
document matches when it shares **any** word. BM25 generally weighs a rarer word more
than a common one (within each of the two groups described below, which also says how a
hyphenated word's added parts count), so common function words
(`what`, `was`, `my`) carry little weight where they are frequent in the store, and need no stopword list. The index
does no stemming (`run` does not match `running`) and splits words on spaces and
most punctuation, so part of an unspaced Chinese or Japanese run is not found.

```python
# Bare query -> OR-matched: finds docs sharing any content word, best-ranked first
hits = await store.search_fts("what was my sister doing", top_k=10)
```

**A hyphenated or underscored word also matches its parts.** In a bare query, a word
written with `-` or `_` is searched as written and by the parts between the
separators too: `metrics-router` finds a thought that holds `metrics-router` and one
that holds `metrics router`, and `snake_case` also finds `snake case`. When the
normalization adds parts, a thought found only through the added parts comes after every
thought that the query's own words match, and an added part counts at half among the
thoughts the query's own words match: such a thought scores its BM25 over those words
plus half its BM25 over the added parts (a thought that holds no part keeps its BM25 over
the own words), so its score can differ from a raw BM25 value. When both kinds are
returned, a thought found only through the parts has a score at most half of theirs; it
is scaled down when needed, so it may not be a raw BM25 value. In a query of several
words, a thought that holds the parts and another query word matches the query's own
words, so it can still rank above the thought that holds the exact token. Each group is
ordered by its score, then by `thought_id`: the half-weight score among the exact
matches, the raw BM25 among the thoughts found only through the parts. The two groups do
not mix, so a thought that matches only an uninformative word of
the query (`the` in `the metrics-router`) still ranks above one found only through the
parts. In `search_hybrid()` this is the keyword arm's order; the final order also weighs
the other signals. The rule runs one way only: a query for the separate words
(`metrics router`) does not find the joined token `metrics-router`. Expert syntax keeps
exact matching: quote the word (`"metrics-router"`) to match only that exact token.

**Expert syntax runs as FTS5 syntax.** If your query uses FTS5 operators, engrava
normalizes it token by token and runs the result as an FTS5 expression (if that
expression fails, the one safe retry below runs instead). Write these forms:

- **quoted phrases**: `"machine learning"` matches the exact phrase;
- **uppercase booleans**: `AND`, `OR`, `NOT` (must be uppercase) compose terms,
  e.g. `python NOT snake`;
- **prefix**: a `*` attached to the end of a term or phrase does prefix matching,
  e.g. `neur*` or `"machine learn"*`;
- **column filters**: `essence:` and `content:` restrict a term to that column,
  e.g. `content:berlin`.

**Punctuation never raises.** Unsafe characters split a token into separate terms
rather than breaking the query: a contraction like `sister's` becomes `sister OR
s`, so it still matches a stored `sister's dog`. Pasting a URL or a timestamp is
safe too: only the real `essence:` / `content:` column filters are honoured, so
`http://example.com` and `12:30` are treated as ordinary search terms (they do
**not** become spurious `http:` / `12:` column filters). When the primary statement
raises `OperationalError` (in practice, a genuinely malformed FTS5 query), engrava logs a warning,
increments the read-only `fts_match_failure_count` counter, and **retries once**
through the bare normalization (unsafe characters dropped, wildcards collapsed to
legal prefixes, any exposed `AND`/`OR`/`NOT` phrase-quoted so FTS5 cannot read it
as an operator), which is always a valid MATCH. The retry runs when the bare
normalization leaves a term (`"?"?` leaves none and returns no results without a
second statement); the FTS arm then returns that query's matches (an empty set when
the sanitized query matches nothing, or when the retry fails too). When the retry adds the parts of a hyphenated
word, it ranks like a bare query. See
[Observability signals](observability.md#observability-signals).

## Graph-Aware Ranking

The graph signal uses **1-hop-weighted neighbour boost**.  If a
candidate thought's graph neighbours also match the query, the
candidate receives a boost proportional to the neighbour's semantic
score and the connecting edge weight.

### Algorithm

```
candidate_scores = { C: max(fts_score[C], vector_score[C]) for C in fusion pool }  # pool members only
For each candidate C in the fusion pool:
  neighbours = get_edges(C, direction="BOTH", limit=max_neighbors)
               ordered by edge.weight DESC (deterministic)
  For each (edge, neighbour):
    neighbour_base = candidate_scores.get(neighbour, 0.0)  # 0 if neighbour is off-pool
    boost[C] += edge.weight * neighbour_base * graph_edge_decay
final_score[C] += graph_weight * boost[C]
```

A neighbour outside the fusion pool contributes `0`, not its own fts/vector
score: only pool members' base scores propagate (see
[Graph-aware search](dreaming.md#graph-aware-search)).

Key properties:

- **Only semantic scores propagate**: priority, recency, and graph
  scores are excluded from `neighbour_base` to prevent hub-cascade
  effects.
- **No new candidates**: graph signal re-ranks existing results, it
  does not add thoughts to the result set.
- **Deterministic**: neighbours are sorted by `edge.weight DESC`
  before the `max_neighbors` cap is applied.
- **A filter applies to the neighbour before the cap**: in a search with
  `filters=` (or `visibility=`, `thought_type=`, `lifecycle_status=`,
  `priority=`), a neighbour the filter excludes is left out of the neighbour
  fetch itself, before the `max_neighbors` cap, so it cannot take a slot from a
  neighbour that passes. Without it, an edge to a thought in another scope could
  push an in-scope neighbour out of a candidate's list and change an in-scope
  result (see [Scoped retrieval](#scoped-retrieval)).
- **Only live links between two thoughts count**: a self-edge (a thought linked
  to itself) and an edge whose `valid_until` is at or before now give no boost.
  Both are left out before the `max_neighbors` cap, so an excluded edge never
  takes a neighbour slot from a valid one. `create_edge()` and `update_edge()`
  refuse a self-edge; one already stored stays readable and is ignored here. An
  edge valid until a future instant, or with no end, boosts.
- **A `SUPERSEDES` edge gives no boost**: it records that one thought replaced
  another, not that the two are associated, and a boost across it would lift the
  replaced thought whenever its successor matches. It is left out before the
  `max_neighbors` cap too, so a thought with many lineage edges still gets its
  associated neighbours. A superseded thought stays searchable (search does not
  filter on valid time); to read only current facts, query with `valid_now` (see
  [Supersede a fact](bitemporal.md#supersede-a-fact)).

### Configuration

```yaml
search:
  default_graph_weight: 0.0          # opt-in (0.0 = disabled)
  graph_edge_decay: 0.5              # decay factor for 1-hop distance
  max_neighbors_per_candidate: 5     # safety cap
```

Per-query override:

```python
result = await store.search_hybrid(
    "python async",
    graph_weight=0.1,
    graph_edge_decay=0.3,
)
```

### Performance

When `graph_weight=0.0` (default), the graph ranking signal is off: its
1-hop neighbour query is not executed and it adds no ranking cost. This does
not switch off [reflection-source candidate
expansion](#reflection-source-candidate-expansion), which is controlled
separately by `graph_expansion_enabled` (default `true`) and reads
`CONSOLIDATED_FROM` edges whenever a `REFLECTION` ranks among the top
candidates. When the ranking signal is active, the implementation batches the
candidate pool into fixed-size ID chunks (one query per chunk, needed to stay
under SQLite's bound-parameter ceiling once the pool is large) and each
chunk's query itself is bounded at the SQL layer to at most
`max_neighbors_per_candidate` rows per candidate: via a ranking window over
that candidate's edges, not a limit applied in Python after fetching
everything, so the total rows returned across all chunks is
`O(top_k * max_neighbors_per_candidate)`, not the size of the full adjacency.

### Observability

When the graph signal contributes to at least one candidate,
`"graph"` appears in `HybridSearchResult.backends_used`.

## Reflection-source candidate expansion

Graph expansion is separate from the weighted graph ranking signal above. It
is a bounded candidate-generation step over dreaming lineage, not a sixth
fusion signal:

1. After the available fusion signals have scored the current pool, engrava
   selects up to `graph_expansion_top_n` top-ranked `REFLECTION` candidates.
2. It follows each reflection's outgoing `CONSOLIDATED_FROM` edges, ordered by
   edge weight, and admits only source thoughts of type `OBSERVATION`.
3. Each admitted source receives
   `parent_score * graph_expansion_propagation_factor * edge.weight`; when the
   source is already present, the higher of its existing and propagated score
   wins.

Unlike graph-aware ranking, expansion **can add new candidates** and is not
controlled by `graph_weight`. It is enabled by default even though the weighted
graph signal defaults to `0.0`. Expansion re-applies expiry, archive, metadata,
and visibility eligibility, so it cannot bring back a source excluded by the
active query (unless `include_archived=True` explicitly re-admits archived
rows). Non-observation targets are ignored. Expansion runs before the final
reflection filter, so eligible source observations may still be admitted when
`include_reflections=False`; only the reflection rows are removed.

Expansion follows only lineage edges that still hold, as the graph ranking
signal does: a `CONSOLIDATED_FROM` edge whose `valid_until` is at or before the
instant of the search is neither followed nor counted toward the source ceiling
below.

The store-level controls are:

```yaml
search:
  graph_expansion_enabled: true
  graph_expansion_top_n: 5
  graph_expansion_propagation_factor: 0.7
  graph_expansion_max_sources_per_reflection: 20
  graph_expansion_reflection_source_ceiling: 50
```

The per-reflection source cap keeps traversal bounded. A reflection with more
than `graph_expansion_reflection_source_ceiling` lineage sources is skipped
entirely, preventing a very large cluster from flooding the candidate pool. In a
filtered search only the sources that pass the filter count toward that ceiling,
so a source in another scope cannot make an in-scope reflection ineligible.
These settings belong to `SearchConfig`; `search_hybrid()` has no per-query
expansion override. When expansion adds or improves at least one candidate,
`"graph_expansion"` appears in `HybridSearchResult.backends_used`.

## Per-Query Overrides

All weights can be overridden per call via keyword arguments:

```python
result = await store.search_hybrid(
    "quantum computing",
    query_vector=embedding,
    fts_weight=0.4,
    vector_weight=0.4,
    recency_weight=0.1,
    priority_weight=0.05,
    graph_weight=0.05,
    current_cycle=42,
)
```

## Scoped retrieval

`search_hybrid()` and `recall()` accept optional, keyword-only filter
arguments that scope the ranked query: `filters` and `visibility` test the
row's `metadata`; `thought_type`, `lifecycle_status` and `priority` test the
thought's own enum columns; `valid_time` tests its valid-time interval, and
`thought_visibility` and `exclude_thought_visibility` test its `visibility`
column. Every one defaults to `None` (no filtering, the candidate set is
unchanged).

```python
from engrava import FieldOp, FieldPredicate, MetadataFilter, VisibilityQueryFilter

# Equality / membership over your metadata keys (an AND of predicates):
result = await store.search_hybrid(
    "deployment runbook",
    top_k=10,
    filters=MetadataFilter(
        [
            FieldPredicate("$.project", FieldOp.EQ, "atlas"),
            FieldPredicate("$.env", FieldOp.IN, ["staging", "prod"]),
        ]
    ),
)

# "Public, or mine" - admit public rows plus rows this user owns:
result = await store.recall(
    "deployment runbook",
    top_k=10,
    visibility=VisibilityQueryFilter(allowed={"public"}, owner="u1"),
)
```

**Where the filter is applied.** The predicate runs **inside each search arm,
before that arm's limit**, so a narrow filter still returns up to `top_k`
matching rows and is never starved by out-of-filter candidates consuming the
ranking budget. This is the key advantage over over-fetching and post-filtering
(which can starve `top_k`) or a raw `json_extract` pre-filter (which loses the
hybrid ranking).

**Column filters.** `thought_type`, `lifecycle_status` and `priority` are
exact-equality filters on the thought's own columns, with the same semantics
`list_thoughts(thought_type=...)` already has:

```python
# Only REFLECTION thoughts, ranked the same way as any other query:
result = await store.search_hybrid(
    "quarterly themes",
    top_k=10,
    thought_type="REFLECTION",
)
```

They are applied **pre-ranking, at the same sites `filters` reaches** (both
arms, the query-less fallback, and the `CONSOLIDATED_FROM` expansion stage),
so an excluded row is never selected, never occupies an arm's window, and is
never pulled in by expansion. They combine with `filters` by `AND`, but the
column predicate sits **outside** the metadata predicate's `json_valid`
guard: a column-only filter still matches a row whose `metadata` is malformed
JSON (where a `filters` predicate on that same row would not).

`lifecycle_status="ARCHIVED"` needs the archived escape hatch: without
`include_archived=True` it raises `ValueError` at argument time, before any
query. Every arm already excludes `ARCHIVED` rows by default (see
[Archived thoughts are excluded by default](#archived-thoughts-are-excluded-by-default)
below), so searching *for* them has to say so explicitly rather than
silently returning nothing.

**Valid-time filter.** `valid_time` takes a `ValidTime`, built with
`ValidTime.at(t)`, `ValidTime.within(start, end)` or
`ValidTime.between(start, end)`. Each means what the MindQL predicate of the same
name means (see [the four query predicates](bitemporal.md#the-four-query-predicates)),
tested against the thought's own `valid_from` and `valid_until`:

```python
from engrava import ValidTime

# What was true on 15 March 2026, ranked like any other query:
result = await store.search_hybrid(
    "where does the user live",
    top_k=10,
    valid_time=ValidTime.at("2026-03-15T00:00:00+00:00"),
)

# Facts whose interval overlaps the first quarter, through recall:
result = await store.recall(
    "where does the user live",
    top_k=10,
    valid_time=ValidTime.within("2026-01-01", "2026-04-01"),
)
```

- `at(t)` matches a thought whose interval contains `t`. `within(start, end)`
  matches one whose interval overlaps the half-open window `[start, end)`.
  `between(start, end)` matches one that lies inside the closed range
  `[start, end]`, so it needs both bounds set.
- An open (`None`) bound counts as unbounded for `at` and `within`, so a thought you
  never gave a valid time still matches; a thought with an open bound never
  matches `between`.
- Timestamps are read as MindQL reads them: a value without an offset is UTC, an
  offset value is converted, and two spellings of one instant select the same
  thoughts. A value that is not ISO-8601 raises `ValueError`.
- One difference from MindQL: `within` and `between` raise `ValueError` when `start`
  is after `end`, where MindQL accepts a reversed window. Equal bounds are accepted
  and keep MindQL's meaning.
- `list_thoughts(valid_time=...)` and `count_thoughts(valid_time=...)` take the same
  value, applied before `LIMIT` and `OFFSET`.

**Visibility column filters.** `thought_visibility` keeps only thoughts whose own
`visibility` column equals the value, and `exclude_thought_visibility` drops them.
They take a `ThoughtVisibility` or its string (`"private"`, `"selective"`,
`"public"`) and have the semantics `list_thoughts(visibility=...)` and
`list_thoughts(exclude_visibility=...)` already have. Any other string raises
`ValueError` at argument time, before any query.

```python
from engrava import ThoughtVisibility

# Only thoughts whose visibility column is "public":
result = await store.search_hybrid(
    "release plan",
    top_k=10,
    thought_visibility="public",
)

# Everything except private thoughts, through recall:
result = await store.recall(
    "release plan",
    top_k=10,
    exclude_thought_visibility=ThoughtVisibility.PRIVATE,
)
```

These are not the `visibility` argument above. That one reads the keys
`$.visibility` and `$.owner` of the thought's `metadata`; the new ones read the
`visibility` column. The two can disagree on one thought, and they can be combined:

| Argument | Reads | Takes |
|---|---|---|
| `visibility` | the `metadata` keys `$.visibility` and `$.owner` | a `VisibilityQueryFilter` |
| `thought_visibility` | the thought's `visibility` column | a `ThoughtVisibility` or its string |
| `exclude_thought_visibility` | the thought's `visibility` column | a `ThoughtVisibility` or its string |

`valid_time`, `thought_visibility` and `exclude_thought_visibility` are applied
**pre-ranking, at the same sites `filters` reaches**, and combine with every other
filter by `AND`. A thought they exclude never takes a slot in an arm's window, in the
query-less window or in a candidate's neighbour list, and the expansion judges each
source against them before its per-reflection source cap and counts only the
sources that pass toward `graph_expansion_reflection_source_ceiling`. So the top
`top_k` is filled from the thoughts that pass. On a store with a `vec0` backend the
vector arm takes the exhaustive scan, as it does for `filters`. Like `filters`, they
are query refinements and not access control.

**Semantics:**

- `filters` is a `MetadataFilter`: an `AND` of `FieldPredicate(path, op, value)`
  over JSON paths (`$`, `$.key`, `$.key[0]`). Operators are `EQ` and `IN`.
- `EQ None` matches both a missing path and an explicit JSON `null`. An empty
  `IN` matches nothing. An empty `MetadataFilter` is a match-all no-op.
- Values compare under **SQLite value equality**: booleans are stored as
  integers, so `EQ True` matches a stored `1` (and `EQ False` matches `0`).
- `visibility` is a `VisibilityQueryFilter(allowed, owner)` reading
  `$.visibility` and `$.owner`. It composes with `filters` by `AND`; its `OR`
  is bounded and parenthesised, so an `owner` match can never escape the
  metadata `AND`.
- Filter objects validate **at construction** (bad path, unsupported operator,
  out-of-range integer, non-finite float, an all-empty `VisibilityQueryFilter`)
  and raise `InvalidFilterError` / `InvalidFilterPathError`, never mid-query.

> **A filter is a query refinement, not an isolation boundary.** It narrows what
> a ranked query *considers*; it performs no authentication, authorization,
> ownership validation, or write enforcement. The `visibility` filter reads only
> the metadata your application wrote, and a caller can omit it or supply any
> `owner`. **Do not use it to keep one tenant's data away from another**: for
> tenant isolation give each tenant its own store via `EngravaManager`
> (see [migrating-from-other-memory.md](guides/migrating-from-other-memory.md#filtering-scoping--multi-tenancy)).

**An excluded row shapes nothing.** A row a filter excludes is never selected or
returned, does not displace a result, takes no slot in any bounded window and adds no
score term through its own membership (a neighbour edge, a member count). That holds at
every site that is bounded or counts members: each search arm and the query-less
window apply the filter before their limit; the graph signal's neighbour fetch applies
it before the `max_neighbors` cap; and the reflection-source expansion applies it
before the per-reflection source cap and counts only the sources that pass it toward
`graph_expansion_reflection_source_ceiling`.

**`search_similar(filters=)`.** The vector search takes the same `MetadataFilter` as a
keyword-only `filters` argument (also on `ReadOnlyEngrava` and `EngravaReadProtocol`).
It is applied before cosine and `top_k`, so the nearest rows that pass it are found
however many closer rows do not. A filter takes the exhaustive scan, as a filtered
`search_hybrid()` does, even on a store with a `vec0` backend.

**Determinism.** Results are ordered by combined score descending. When the keyword
or the vector arm runs, ties are broken by canonical `thought_id` ascending: a
stable total order independent of the underlying scan order, with or without a
filter. With neither arm, the order of equal scores is not specified.

> **Note on BM25 scores.** The keyword arm's BM25 ranking uses store-global
> corpus statistics. A filter changes which rows are *eligible*, but does not
> recompute term frequencies over the filtered subset; relative scores are
> still computed against the whole corpus. This is the intended behaviour for a
> query refinement within one memory. In a bare query with a hyphenated or underscored word, the
> scores of the part-only thoughts can be scaled, relative to the rows returned, so a filter that
> removes the only exact match can turn the surviving part-only scores from scaled to raw.
>
> **The limit of "an excluded row shapes nothing".** Because the statistics are
> store-wide, a document the filter excludes can still change an included
> document's BM25 score, and through that score which included documents make the
> keyword arm's window and the returned page, and in what order. It cannot appear
> in the result or occupy a slot itself. Adding only out-of-scope documents can
> therefore reorder an in-scope result; a per-scope index would be needed to remove
> that, and the store does not keep one. For results that must not depend on another
> scope's text, give that scope its own store file.

### De-fragmentation / collapse

`search_hybrid()` and `recall()` also accept an optional, keyword-only
`collapse_key` that **de-duplicates fragments of the same logical unit** in the
result. When many rows in your store describe the *same* thing (for example
several chunks of one conversation turn, or several versions of one document),
a plain ranked query can fill the top-`k` window with near-duplicates of one
unit and push other, distinct units out. `collapse_key` keeps only the single
best-ranked row per unit and lets deeper *distinct* units take the freed slots.

```python
# One best row per (caller-defined) unit; deeper distinct units backfill in.
result = await store.recall(
    "what did we decide about the rollout?",
    top_k=10,
    collapse_key="$.turn_id",            # a single metadata path
)

# Composite unit key - rows share a unit only if ALL components are equal:
result = await store.search_hybrid(
    "rollout decision",
    top_k=10,
    collapse_key=["$.session_id", "$.turn_index"],
)
```

**What it does.** Among the already-ranked candidates, the highest-ranked row of
each unit is kept; lower-ranked rows of that *same* unit are removed, and the
slots they vacate are backfilled by the next distinct units. So the prompt sees
one best row per unit plus more distinct units, instead of a pile of fragments
of one unit. `collapse_key=None` (the default) leaves the result exactly
unchanged.

**Semantics:**

- `collapse_key` is a single JSON path (`"$.turn_id"`) or an ordered sequence of
  paths forming a **composite key** (`["$.session_id", "$.turn_index"]`). Paths
  use the same grammar as `filters` (`$`, `$.key`, `$.key[0]`) and are validated
  **at call time**: a malformed path raises `InvalidFilterPathError`, never
  mid-query.
- A row whose key is **missing**, holds malformed metadata, or (for a composite
  key) is missing **any** component is treated as its **own** unit: it is never
  collapsed with another row. Distinct key-less rows all survive.
- The kept row per unit is the highest-ranked one under the same deterministic
  order used everywhere on this path (combined score descending, then canonical
  `thought_id` ascending), so the keeper and final order are stable across runs.
- To give backfill a deeper pool to draw from, each search arm's candidate
  budget is widened by a small, bounded factor **only while** `collapse_key` is
  set (configurable as `search.collapse_pool_factor`, default `4`); the
  `collapse_key=None` path is never widened. Because the keyword arm's scores
  are min-max normalized over the candidate set, this wider pool can rescale the
  normalized fusion scores and shift the relative order among units, so setting
  `collapse_key` is not score-neutral even though the collapse step itself never
  mutates a score. Only `collapse_key=None` is byte-identical to a plain query.

**Keeping more than one row per unit (`collapse_max_per_unit`).** By default
collapse keeps a *single* best row per unit. When a unit is genuinely a long,
multi-part thing (say one long turn split into several chunks whose useful
detail is spread across more than the top chunk), dropping every chunk but the
best one can discard the part you actually need. The optional, keyword-only
`collapse_max_per_unit` sets how many of a unit's highest-ranked rows may reach
the result, so a long unit can keep its deeper rows while the remaining slots
still backfill deeper *distinct* units:

```python
# Keep up to 2 rows of each unit; distinct deeper units still backfill.
result = await store.search_hybrid(
    "rollout decision",
    top_k=20,
    collapse_key="$.turn_id",
    collapse_max_per_unit=2,
)
```

- `None` (the default) keeps exactly one best row per unit: identical to
  passing only `collapse_key`. An integer `>= 1` keeps up to that many of a
  unit's highest-ranked rows; `1` is the single-best-row default.
- It only takes effect together with `collapse_key` (there is no unit to
  retain by otherwise), and is validated at call time: a value below `1` raises
  `InvalidFilterError`.
- It only relaxes the per-unit retention count. It never adds a row a search arm
  did not produce, never mutates a score, and never merges or drops a *distinct*
  unit as a side effect; the usual `top_k` truncation still applies, so distinct
  units beyond `top_k` are dropped exactly as they are without it. Key-less rows
  are unaffected: each is already its own unit.

> **Collapse is a presentation convenience, not a filter and not an isolation
> boundary.** It does not change which rows are *eligible* (use `filters` /
> `visibility` for that). The collapse step itself mutates no score: it only
> decides which of the already-eligible rows is shown per unit, dropping
> lower-ranked members of the same unit. (Setting `collapse_key` does widen the
> internal candidate pool, which can affect normalized fusion scores and order,
> as noted above.) It is only as meaningful as the unit metadata your
> application writes: if two genuinely different rows carry the same key they
> will be treated as one unit, and rows without the key are never merged.
> Eligibility (`filters` / `visibility`) always applies first, then collapse.

### Whole-turn assembly (a caller-side recipe)

Collapse and `collapse_max_per_unit` decide *which rows* reach your prompt. If you
also want the reader to see a unit's **contiguous** text (a whole conversation
turn in order, not only the chunks that happened to rank), assemble it yourself
from the results, using only the public API. engrava stores no intrinsic
chunk-sequence, so this works exactly to the extent your ingest wrote **(a)** a
stable unit key and **(b)** an orderable ordinal (e.g. a `chunk_index`) on each
chunk.

```python
from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter

# 1. Retrieve as usual - collapse dedupes fragments; distinct units backfill.
result = await store.search_hybrid(
    "what did the assistant explain about retries?",
    top_k=20,
    collapse_key=["$.session_id", "$.turn_index"],
    collapse_max_per_unit=2,
)

# 2. For a result you want in full, read its unit-key value from its own metadata,
#    gather the unit's chunks with a metadata-filtered search, then order them by
#    your ordinal and concatenate.
async def assemble_unit(query: str, thought_id: str) -> str:
    seed = await store.get_thought(thought_id)
    assert seed is not None
    unit = await store.recall(
        query,                       # any query - the filter selects the unit
        top_k=100,                   # generous, to cover the unit's chunk count
        filters=MetadataFilter([
            FieldPredicate("$.session_id", FieldOp.EQ, seed.metadata["session_id"]),
            FieldPredicate("$.turn_index", FieldOp.EQ, seed.metadata["turn_index"]),
        ]),
    )
    chunks = [await store.get_thought(tid) for tid, _score in unit.results]
    ordered = sorted((c for c in chunks if c), key=lambda t: t.metadata["chunk_index"])
    return "\n".join(t.content for t in ordered)
```

- **No new API, no result-shape change.** This uses only `get_thought` and the
  metadata `filters=` you already have on `search_hybrid()`/`recall()`: the same
  surface you call to read a result's text. `search_hybrid()`'s result stays
  `(thought_id, score)` tuples.
- **The metadata predicate used here lives on the ranked search surface**
  (`search_hybrid`/`recall` `filters=`). `list_thoughts(filters=...)` accepts
  the same predicate but pages through every matching chunk, with no query
  match required. Neither public `search_similar` nor `search_fts`
  accepts a metadata filter at all.
  This example keeps using `search_hybrid`/`recall` for consistency with the
  rest of this page. The ranking itself is irrelevant here, because you
  re-order by your own ordinal.
- **Precondition (yours to guarantee).** Contiguous order is only as good as the
  metadata you wrote: without a stable, orderable ordinal on each chunk, siblings
  can be *fetched* but not meaningfully *ordered*: engrava has no chunk-sequence
  concept of its own. Write the ordinal at ingest alongside the unit key.
- **Where it runs.** Entirely on the results engrava already returned: prompt and
  context assembly is your application's concern, not the store's.

## Configuration Reference

See [configuration.md](configuration.md) for the full YAML reference
of `SearchConfig` fields.

## Querying reflections

After `DreamingExtension.run_consolidation()` runs its clustering phase,
`ThoughtType.REFLECTION` meta-thoughts exist in the store.  Three knobs
control how hybrid search handles them.

### `include_reflections` (default `True`)

When `False`, REFLECTION thoughts are **excluded** from `search_hybrid()`
results.  Useful when you want raw observations / insights without
higher-order aggregates:

```python
result = await store.search_hybrid(
    "machine learning",
    query_vector=embedding,
    include_reflections=False,
)
```

### `reflection_boost` (default `SearchConfig.reflection_boost = 1.0`)

When REFLECTIONs are included, their final score is multiplied by this
factor.  The default `1.0` leaves REFLECTIONs competing on equal footing;
raise it above `1.0` for a modest upranking so high-level abstractions
surface for broad queries without dominating narrow ones.

```python
# Stronger boost - reflections rank near the top for broad queries
result = await store.search_hybrid(
    "patterns in memory",
    query_vector=embedding,
    reflection_boost=1.5,
)

# Disable boost - reflections compete on equal footing
result = await store.search_hybrid(
    "specific fact",
    query_vector=embedding,
    reflection_boost=1.0,
)
```

Configure the default in YAML:

```yaml
search:
  reflection_boost: 1.0   # applies when reflection_boost not overridden per-call
```

### `reflection_topk_cap` (default `0.3`)

Caps how much of the final top-K window `REFLECTION` thoughts may occupy. After
all signals are applied, if reflections hold more than `top_k *
reflection_topk_cap` slots, the lowest-scoring excess reflections are evicted
and the freed slots are backfilled with the highest-scoring off-list
non-reflection candidates. Among reflections with equal scores the
worst-placed is evicted first, so the best-placed of a tie survive. Set it to
`1.0` to disable the cap.

A cap above `0.0` always leaves at least one slot, so the best-matching
reflection is kept at a small `top_k` (at `top_k` 1, 2 and 3 the default cap of
`0.3` allows `max(1, int(top_k * 0.3))` = 1 slot). A cap of exactly `0.0` leaves
none.

When the cap actually evicts, the result carries a programmatic signal and the
event is logged at `INFO`:

```python
result = await store.search_hybrid("patterns in memory", query_vector=embedding, top_k=10)
if result.reflections_evicted:
    # e.g. cap=0.3 * top_k=10 → 3 reflection slots; extra reflections were evicted
    print(f"{result.reflections_evicted} reflection(s) evicted by reflection_topk_cap")
```

`HybridSearchResult.reflections_evicted` is `0` on every query where the cap did
not evict (its default), so existing consumers are unaffected; a positive value
means the cap reshaped the top-K window.

### `search_reflections_only()`

Convenience helper that returns **only** REFLECTION thoughts, scored by
cosine similarity to the query vector (plus optional recency blend).
Designed for queries like "what themes exist in my memory?":

```python
result = await store.search_reflections_only(
    "recurring ideas about learning",
    query_vector=embedding,
    top_k=5,
    current_cycle=42,   # optional recency blend
)
for thought_id, score in result.results:
    ref = await store.get_thought(thought_id)
    print(ref.content)  # JSON with member_ids + keywords
```

Key difference from `search_hybrid(include_reflections=True)`:
`search_reflections_only()` fetches **all eligible** REFLECTIONs directly from
the store (no pagination gap) and scores them purely by cosine similarity
to the query.  It does not compete against regular thoughts for result slots.
Only active, unexpired REFLECTIONs are eligible. Expiry is compared against one
UTC instant captured for the call, and a row with `expires_at <= now` is
excluded. Equal scores are ordered by `thought_id` for deterministic results.

`search_reflections_only()` takes no weight: with a provider configured and no
`query_vector`, it embeds a non-blank query text, whatever `auto_embed` says.
