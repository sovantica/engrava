# Dreaming: Memory Consolidation

Engrava's **dreaming** extension provides periodic memory consolidation:
it evaluates eligible candidate thoughts, scores them against configurable
signals, and (when the corresponding gates, thresholds, and caps permit)
may promote qualifying ones by setting their priority to **P1**.

Dreaming runs **outside** the normal CRUD path: the consumer decides
when to invoke `run_consolidation()` (after N cycles, in a cron job,
or manually).

## How memory consolidation works (the dreaming loop)

Think of a single memory's journey through an agent's lifetime. The first two
steps (ingest and confirmation) happen on the **normal write path** as you use
the store. The consolidation part is **manual**: when you call
`run_consolidation()`, that one call runs promotion, edge creation, reflection
clustering/creation and an orphan sweep, in order.

```
  ingest        you create an OBSERVATION ("user prefers email")   (write path)
    |
    v
  confirm       the same fact is re-encountered over time, so its  (write path)
    |           confirmation_count records it (e.g. via deduplicate=True)
    |
    v  run_consolidation(current_cycle=N)   -- manual --
    |
  +-+-------------------------------------------------------------+
  | 1. promote   thoughts that pass the gates and clear           |
  |              promote_threshold are raised to priority P1      |
  | 2. link      a promoted thought *may* gain ASSOCIATED         |
  |              edges to similar neighbours (when enabled)       |
  | 3. reflect   related thoughts *may* be clustered into         |
  |              REFLECTION meta-thoughts (when enabled)          |
  | 4. sweep     stale REFLECTIONs whose sources left the         |
  |              active set are retired                           |
  +-+-------------------------------------------------------------+
    |
    v
  improved      later searches rank the P1 memory higher (priority
  retrieval     signal), follow any new edges (graph signal), and can
                surface a REFLECTION instead of many raw thoughts
```

Walking the journey:

1. **Ingest.** You store memories as thoughts (typically `OBSERVATION`s) on the
   normal write path. Dreaming does nothing yet.
2. **Confirm.** As the same knowledge recurs, a confirmation is recorded in `confirmation_count`:
   automatically when you write with `deduplicate=True` (identical content in one scope
   collapses and records a confirmation), or via `confirm_thought()`. This is *evidence the
   memory matters*, and it feeds dreaming's confirmation signal. (Distinct from
   `confidence`, the static belief-strength you set: see
   [Core Concepts](concepts.md#reliability-confidence-vs-confirmation_count).)
3. **Promote.** When you run consolidation, each candidate must first pass the
   [gates](#gates) (e.g. old enough, enough confirmations) and then score above
   `promote_threshold` across the weighted [signals](#signals). Survivors are
   promoted to **P1**. (Both bars matter: a thought that passes the gates but
   scores low is *not* promoted: see
   [Troubleshooting](troubleshooting.md#dreaming-promotes-nothing-consolidation-is-inert).)
4. **Link.** A promoted thought *may* gain `ASSOCIATED` [edges](#edge-creation)
   to similar neighbours: when edge creation is enabled, the thought has a stored
   embedding, and qualifying neighbours (above `min_similarity`) are found. New
   edges persist the structure in the graph, idempotently (re-runs don't
   duplicate edges).
5. **Reflect.** Related thoughts *may* be clustered and summarised into
   [`REFLECTION`](#reflections-meta-consolidation) meta-thoughts (a centroid
   embedding plus `CONSOLIDATED_FROM` edges back to the members) when reflections
   are enabled and eligible clusters pass the clustering/quality gates. This turns
   a pile of observations into fewer, higher-level memories. (A REFLECTION whose
   source cluster later leaves the active set (or is hard-deleted) is
   automatically retired, unless it is pinned or protected, so a stale summary
   can't resurface; so is an unprotected one that summarised a thought that is
   hard-deleted, even while its other members stay live; see the [orphan sweep](#orphan-sweep).)
6. **How it shows up in retrieval.** All of this changes future
   [hybrid search](search.md) *mechanically*: the P1 memory ranks higher via the
   priority signal, any new edges feed the opt-in graph signal, and reflections
   let one high-level memory stand in for many raw ones. These are deterministic
   ranking effects: Engrava makes **no claim that dreaming improves retrieval
   accuracy** on any benchmark (see [Known Limitations](known-limitations.md)).

The rest of this page is the knob-by-knob reference for each phase.

## One scope at a time

A consolidation run works one **scope partition** at a time (see
[Memory scopes](concepts.md#memory-scopes)). A thought's scope is the string at
`metadata["scope"]`; the default scope (no `scope` key, or `null`) is one partition and
every scope name is another. The run takes the default scope first, then the scope
names in name order. A store that uses only the default scope is one partition. Its
neighbour search for dream edges is the unfiltered one, served by a configured
`vec0` index; once a second scope exists, every partition's
search carries the scope filter, which scans every vector exactly. On a `vec0` store
the unfiltered search is answered by the same exact scan when expired, archived or
retired rows fill its window.

Every stage reads only its partition's thoughts, so a thought of one scope takes no
slot in, and adds no statistic to, another scope's pass:

| Stage | What belongs to the partition |
|---|---|
| Candidates | Up to `candidates_limit` ACTIVE thoughts of the partition: a large scope cannot push another scope's candidates out of the window |
| Promotion | The redistributed signal weights (a signal that is flat in one scope can be active in another), `DreamingContext.total_thoughts`, the `max_p1_fraction` budget (the partition's own size and its own P1 count) and the `max_promoted_per_run` cap |
| Dream edges | The neighbour search is restricted to the promoted thought's scope before `top_k`, so the only similar thought of a scope is found behind any number of closer thoughts of another |
| Clusters | The agglomerative and cold-start paths cluster the partition's candidates; the LPA path reads only the edges whose two endpoints are both in the partition, before its edge limit, so an edge across scopes bridges nothing |
| Reflections | The TF-IDF corpus and the cross-cluster phrase counts come from the partition only; each REFLECTION carries the partition's scope (see [Reflections](#reflections-meta-consolidation)) |
| Early-stop guard | The count `clustering_min_new_candidates` compares is remembered per partition, so one scope's growth neither triggers nor suppresses another's clustering |

The [orphan sweep](#orphan-sweep) runs once per consolidation call for the whole
store, and reads each REFLECTION's own scope.

**Budgets and windows are per scope, and so is the work.** A run lists the candidates
of each partition, counts each partition's P1 thoughts and clusters each partition, and
each partition spends its own promotion budgets. A run's total work, and the total
number of promotions it can make, therefore grow with the number of scopes in use:
with `max_promoted_per_run: 20` and three scopes, a run can promote up to 60 thoughts.
A partition with no ACTIVE candidate does nothing.

**Scopes outside the grammar are skipped.** A stored `scope` that is not within the
grammar (a number, a boolean, an object, an off-grammar string; a write before 0.8.0, a
restore or hand-written SQL can leave one) forms a partition that has no valid scope for a
REFLECTION to carry, and so does an empty string stored as `metadata_json`, which reads as
empty metadata
but has no scope. A run does not promote, link or cluster those thoughts; it logs one `INFO`
line per run naming how many such partitions it skipped. Consolidation resumes once their
scope is valid (see [Upgrading](upgrade.md#version-notes) for how to list them).

**A damaged document is not a scope: it stops the run.** A `metadata` document that cannot
become metadata (text that is not JSON, JSON that is not an object, a list as a value, text
after a NUL character, an integer past Python's digit limit, bytes that are not valid text) is
a damaged record, see [Error handling](error-handling.md#a-damaged-stored-record). A run raises
`CorruptRecordError` naming the thought (never the stored text); repair or delete it first.
The run meets it in one of two places. Discovery decodes in Python every document SQL does not
certify (text SQLite calls invalid, a `scope` outside the grammar, any document stored as a
BLOB) and raises there, before any partition is read. A document stored as text that SQLite
reads, whose `scope` is absent, `null` or a name inside the grammar, is certified by SQL and
listed under the partition that scope names, which is where a read meets it: the read of that
partition's candidates raises. A partition that ran before the one that meets the record keeps
its effects. The orphan sweep decodes the scope of each REFLECTION and of each member the same
way, and raises for a damaged one before it writes anything. The centroid rebind that follows
an `update_thought()` that re-embeds a member makes the same check, but it rides on a write that
has already succeeded, so it writes no centroid and logs one `WARNING` naming the record instead
of raising. These guarantees cover damage present when the unit's first read runs. In a consolidation run,
damage that appears afterwards is still raised, naming the record; the dream-edge and reflection
stages roll back in their window, while promotions and sweep retirements already made stay, each a
complete effect with its journal entry. In the rebind, damage that appears afterwards ends the
rebind with one `WARNING` per `update_thought()` call instead of raising; the centroids it already
replaced stay, and a centroid is not journaled.

**The result.** `ConsolidationResult.partitions` holds one `PartitionOutcome` per
partition that ran (the type is in `engrava.domain.dreaming`), with the partition's
`scope` (`None` for the default scope), `candidates_evaluated`, `promoted_ids`,
`promotion_capped`, its own `p1_fraction_after`, `active_signal_weights` and
`flat_signals`. The result's own fields are summed or merged from them, as the
[table below](#consolidationresult-fields) says. The summary log keeps its one line with
the run totals and, only when more than one partition ran, adds one line per partition.

**Custom stores.** The partitioned run reads the store only through
`DreamingStoreProtocol`: `scope_partitions()` lists the partitions, the metadata
`filters` of `list_thoughts()` and `count_thoughts()`, the `endpoint_filters` of
`list_edges()`, `search_similar(filters=)` and `thought_exists_by_source(filters=)`
carry each partition's filter. A store that implements the protocol without SQL runs
the same way.

## Quick start

```python
from engrava.config import DreamingConfig, DreamingGates
from engrava.extensions.dreaming import DreamingExtension

config = DreamingConfig(
    enabled=True,
    promote_threshold=0.55,
    gates=DreamingGates(
        allow_zero_confirmation=True,
        min_age_cycles=1,
    ),
)
ext = DreamingExtension(config=config)

# After ingesting thoughts into `store`:
result = await ext.run_consolidation(store, current_cycle=1)
print(f"Promoted {result.promoted_count} thoughts")
```

### Attaching a hand-built extension to a store

Calling `run_consolidation()` on the extension directly (above) never needs
the store to know about it. If you instead want `store.consolidate()` to run
your hand-built extension (the same call site used by an `from_config`-built
store), wire it on with `attach_dreaming_extension()`:

```python
store.attach_dreaming_extension(ext)
result = await store.consolidate(current_cycle=2)
```

This is the supported way to wire an extension onto a manually built store; it
does not itself construct or configure a `DreamingExtension`. Calling it again
replaces whatever was attached before: there is no separate error for a
second call, and no way to detach through this method. `attach_dreaming_extension()`
checks the argument against the `runtime_checkable` `DreamingConsolidatorProtocol`
(which looks for a `run_consolidation` member) and raises `TypeError` if that
check fails. It does not check the method's signature or that it is a
coroutine function, so a same-named but wrong-shaped `run_consolidation`
(sync instead of async, or a different signature) passes this check and
fails only once `consolidate()` actually calls it.

### From YAML config

If you enable dreaming in `engrava.yaml`
(`extensions.dreaming.enabled: true`) and build the store with
`SqliteEngravaCore.from_config(...)`, you do **not** need to construct a
`DreamingExtension` by hand: call `consolidate()` on the store directly:

```python
from engrava import SqliteEngravaCore

async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    result = await store.consolidate(current_cycle=1)
    print(f"Promoted {result.promoted_count} thoughts")
```

`store.consolidate(current_cycle=...)` first flushes any pending
access events (so the [`frequency`](#access-tracking-the-frequency-substrate)
signal sees the latest access counts this cycle), then runs the configured
extension. It raises `RuntimeError` if dreaming is not enabled/wired on the
store (built manually, or `dreaming.enabled` is `false`): there is no
extension to run.

`schedule_every_n_cycles` does not start a background scheduler. Applications
with a cycle loop can call `DreamingExtension.run_if_due(store, current_cycle)`;
it runs only on positive cycle multiples while Dreaming is enabled and returns
`None` otherwise. `is_due(current_cycle)` exposes the same decision without a
write. Explicit `store.consolidate()` and `run_consolidation()` calls remain
unconditional.

### Replacing the implementation

The store does not name `DreamingExtension`. With dreaming enabled it resolves
`extensions.dreaming.implementation`, a dotted path whose default is
`engrava.extensions.dreaming.DreamingExtension`, the way it resolves
`hooks.class`: it imports the module, calls the class or factory with the
`DreamingConfig`, and requires an object with an async
`run_consolidation(store, current_cycle)` method. Point the key at your own class
or factory to replace dreaming for stores built from configuration:

```yaml
extensions:
  dreaming:
    enabled: true
    implementation: my_package.dreaming.MyConsolidator
```

A path that cannot be imported, a name the module lacks, a name that is not
callable, a call that raises, or a result without `run_consolidation` fails store
creation with a `ConfigError` naming the path, before the schema is written. To
turn dreaming off, set `enabled: false`: the implementation is then not imported
at all, so the key can stay in the file.

## Gates

A thought is scored against the promotion threshold regardless; it must pass
all active **gates** to be **promoted**. Gates are cheap boolean checks that
filter out clearly ineligible candidates before a passing score can result in
a promotion.

| Gate | Field | Default | Description |
|------|-------|---------|-------------|
| Minimum age | `min_age_cycles` | `1` | `current_cycle - created_cycle` must be >= this value.  Prevents promoting thoughts that were just created in the same cycle. |
| Confirmation count | `min_confirmations` | `2` | `confirmation_count` must be >= this value.  **Bypassed** when `allow_zero_confirmation` is `True` (the default). |
| Max promoted | `max_promoted_per_run` | `20` | Cap on the number of promotions per consolidation run, in each [scope partition](#one-scope-at-a-time). |

### `allow_zero_confirmation`

When `True` (default), the confirmation gate is skipped entirely.
This is essential for **single-write batch-ingest** scenarios where
thoughts are stored once and never confirmed: without this flag,
no thought would ever pass the confirmation gate and dreaming would
be effectively dead.

Set to `False` only when your application explicitly tracks
confirmations and you want to require at least `min_confirmations`
experience-based validations before a thought is eligible for
promotion.

## Eligibility filters and corpus caps

After the age/confirmation gates, promotion and REFLECTION members also pass
metadata-aware eligibility filters. They read caller-provided metadata and are
not identity or authorization controls.

| Field | Default | Effect |
|---|---|---|
| `eligible_perspectives` | `null` | Optional allow-list for `metadata.perspective`: `percept`, `utterance`, `thought`. |
| `self_filter_mode` | `any` | `self_only` / `external_only` use strict boolean `metadata.source.is_self`. |
| `min_source_confidence` | `low` | Minimum `metadata.source.confidence` in `low < medium < high` order. |
| `excluded_content_types` | `["code"]` | Reject matching declared `metadata.content_type` values. |
| `eligible_content_types` | `null` | Optional allow-list for declared content types. |

Missing perspective, `is_self`, or content-type annotations remain eligible for
backward compatibility. Once a non-empty `metadata` mapping exists, missing or
malformed source confidence is treated as `low`, so a higher configured
threshold rejects it. A record with absent or empty metadata bypasses every
metadata-driven filter, including the confidence threshold.

The remaining caps operate at different stages:

- `candidates_limit` (default `200`) bounds the ACTIVE promotion query and each
  type query used by agglomerative clustering, in each
  [scope partition](#one-scope-at-a-time);
- `max_promoted_per_run` (default `20`) limits writes in one promotion phase, in
  each scope partition;
- `max_p1_fraction` (default `0.05`) caps P1 promotions per scope partition at that fraction
  of its size (at least one) less its existing P1 count, and never demotes a P1;
- `min_cluster_size` / `max_cluster_size` (defaults `3` / `200`) reject clusters
  that are too small or too broad, but not symmetrically: `max_cluster_size`
  is applied once, to the **raw** cluster, before eligibility filtering; only
  `min_cluster_size` is re-checked afterward, against the eligible member
  count. A raw cluster over `max_cluster_size` is rejected even if filtering
  would have brought it back under the cap;
- `clustering_min_new_candidates` (default `50`) skips repeat clustering when
  the eligible ACTIVE population of a scope partition has not grown enough. It
  does not skip signal scoring, promotion, or edge creation.

## Signals

Signals compute a score in `[0.0, 1.0]` for each candidate thought.
The candidate's promotion score is a weighted sum over the signals
**active for this run**; an inactive signal's weight is set to zero (see
below), and that score is compared against
`promote_threshold`.

| Signal | Weight | Description |
|--------|--------|-------------|
| `recency` | 0.25 | Exponential decay based on `updated_cycle` age. |
| `staleness` | 0.20 | Activity span (`updated_cycle - created_cycle`). |
| `confirmation` | 0.20 | Ratio of `confirmation_count` to max (5). |
| `confidence` | 0.15 | Thought's `confidence` field (default 0.5). |
| `frequency` | 0.20 | Ratio of `access_count` to max (10). |
| `action_outcome` | 0.15 | Thought's `action_outcome_score`: the mean outcome value over its terminal linked actions (`None` -> contributes `0.0`). |

Which signals are active is decided once per run, over the whole candidate
pool:

- `recency` and `staleness` are always active: a consolidation run always has
  a cycle.
- `confirmation` is active when some candidate has `confirmation_count > 0`.
- `confidence` is active when some candidate has a `confidence` value.
- `action_outcome` is active when some candidate has an `action_outcome_score`.
- `frequency` is active when `access_tracking_enabled` is `true` and some
  candidate has `access_count > 0` (see
  [Access tracking](#access-tracking-the-frequency-substrate) below).
- A custom signal registered via `custom_signals` under a new name is always
  active. One that reuses a default name follows that name's rule.

An inactive signal's weight is set to `0.0`, and each active signal's weight
is divided by the sum of the active weights. If no signal is active, or that
sum is zero, every weight is `0.0` and nothing is promoted. The default
weights sum to more than 1.0: they are relative priorities, not a probability
distribution.

Each configured weight must be a finite number `>= 0`; a negative weight
raises `ConfigError` naming the signal and the value, because the division above is only a
set of shares for non-negative weights. A weight of `0` is accepted.

Custom signals can be provided via `DreamingSignalProtocol`. `custom_signals` only
supplies the *callable* for a name: the name itself must also carry a weight in
`config.signals`, or it is never resolved:

```python
from engrava import ThoughtRecord, DreamingContext
from engrava.config import DreamingConfig
from engrava.extensions.dreaming import DreamingExtension


class MySignal:
    def __call__(self, thought: ThoughtRecord, ctx: DreamingContext) -> float:
        return 0.42


config = DreamingConfig(enabled=True)
config.signals["my_signal"] = 0.30  # required: registers the name and its weight
ext = DreamingExtension(
    config=config,
    custom_signals={"my_signal": MySignal()},
)
```

### Access tracking (the `frequency` substrate)

The `frequency` signal scores a thought by its `access_count`. For that to be
meaningful, reads have to be counted: otherwise `access_count` stays at 0 and
`frequency` contributes nothing.

When you build the store via `from_config` with dreaming enabled, retrieval
paths record access automatically, controlled by
`extensions.dreaming.access_tracking_enabled` (default **`true`**). To keep the
read path fast, access events are buffered and flushed at the cycle boundary
rather than written on every read; `store.consolidate()` flushes the buffer
before scoring so the current cycle sees up-to-date counts. Access tracking is
deliberately **not** journaled: the counts are regenerable telemetry, not part
of the tamper-evident chain (see [Audit Trail](audit-trail.md)).

The buffer also flushes itself. Once it holds three quarters of its cap (7,500 of
10,000 distinct thoughts), the store schedules one background flush, outside the
read that filled it: the read does not wait and writes nothing. At most one such
flush is pending at a time. It never joins a transaction you opened yourself on a
manually constructed store (it ends without flushing, and tries again no sooner
than a second later), and a failure in it is logged once at WARNING and never
reaches a reader; counts are best-effort telemetry. If a burst still fills the
buffer between two flushes, the oldest pending counts are evicted. The first
eviction since open logs one WARNING; further evictions in the next 60 seconds are
counted, and the first one after that logs one WARNING with the number evicted
since the previous warning and the total since open. A flush, `record_access()`
and a dry-run hygiene preview keep the later of the stored and the new
`last_accessed_at`, so the time never moves backwards.

Set `access_tracking_enabled: false` to stop counting new accesses. With it
`false`, the `frequency` signal is always dropped and its weight redistributed
over the remaining active signals: even on a store where candidates already
carry a non-zero `access_count` from before tracking was turned off, since
`access_tracking_enabled` gates the signal on its own, independent of any
stored value.

## Priority signal in search

After dreaming promotes thoughts to **P1**, the hybrid search
`search_hybrid()` can use `priority` as a 4th scoring signal alongside
FTS5, vector similarity, and recency.

The priority signal maps each thought's `Priority` enum to a boost
multiplier:

| Priority | Default boost |
|----------|---------------|
| P1 | 1.0 |
| P2 | 0.6 |
| P3 | 0.3 |
| P4 | 0.0 |

The default priority weight is `0.05` (5% of the total score).
Configure it via `SearchConfig`:

```yaml
search:
  default_priority_weight: 0.05
  priority_boost_p1: 1.0
  priority_boost_p2: 0.6
  priority_boost_p3: 0.3
  priority_boost_p4: 0.0
```

To disable the priority signal entirely, set `default_priority_weight: 0.0`.

## Edge creation

When dreaming promotes a thought to **P1**, it can also create
**ASSOCIATED** edges connecting the promoted thought to its nearest
neighbours by embedding similarity.  This persists the dream's
structural knowledge in the graph so it survives application restarts.

Edges are created with `source=KnowledgeSource.DREAMING` for attribution.
The neighbours of a promoted thought are the nearest thoughts **of its own scope**:
the search carries the scope filter before `top_k`, so a dream edge never joins two
scopes (see [One scope at a time](#one-scope-at-a-time)).

### Configuration

```yaml
extensions:
  dreaming:
    edges:
      enabled: true          # create edges on promotion (default: true)
      top_k: 1               # max neighbours per promoted thought
      min_similarity: 0.7    # cosine threshold for edge creation
      edge_weight_factor: 0.5  # edge.weight = factor × similarity
```

### Idempotence

Re-running `run_consolidation()` on the same data does **not** create
duplicate edges.  Before creating an edge, the extension checks whether
the promoted thought already has any edge connecting it to the
candidate neighbour (regardless of type).

### Superseded thoughts

A `SUPERSEDES` edge written by `supersede_thought()` is an edge like any other to
the check above, so a superseded pair never gets a dreamed `ASSOCIATED` edge
between its two thoughts. Superseding a REFLECTION moves none of its
`CONSOLIDATED_FROM` memberships to its successor: they stay with the replaced
REFLECTION, and a successor REFLECTION that has none is judged by the
[orphan sweep](#orphan-sweep) like any other REFLECTION without memberships (it
is retired only if its `source_type` is `DREAMING` and it is not protected).

### Edge weight formula

```
edge.weight = edge_weight_factor * cosine_similarity
```

With the default `edge_weight_factor=0.5` and `min_similarity=0.7`,
practical edge weights range from `0.35` to `0.50`.

## Graph-aware search

After dream-created edges exist in the graph, `search_hybrid()` can
use them as a 5th scoring signal (**graph signal**).  The signal uses
**1-hop-weighted neighbour boost**: if a candidate thought's graph
neighbours also match the query, the candidate receives a boost
proportional to the neighbour's score and the connecting edge weight.

### Algorithm

```
candidate_scores = { C: max(fts[C], vector[C]) for C in fusion pool }  # pool members only
For each candidate C in the fusion pool:
  neighbours = get_edges(C, direction="BOTH", limit=max_neighbors)
  For each (edge, neighbour):
    neighbour_base = candidate_scores.get(neighbour, 0.0)  # 0 if neighbour is off-pool
    boost[C] += edge.weight * neighbour_base * graph_edge_decay
final_score[C] += graph_weight * boost[C]
```

A neighbour outside the fusion pool contributes `0`, not its own fts/vector
score: only pool members' base scores propagate. In a search with a metadata
`filters=`, a neighbour the filter excludes takes no neighbour slot either (see
[Scoped retrieval](search.md#scoped-retrieval)).

### Configuration

```yaml
search:
  default_graph_weight: 0.0     # opt-in (0.0 = disabled)
  graph_edge_decay: 0.5         # decay factor for 1-hop distance
  max_neighbors_per_candidate: 5  # safety cap
```

Per-query override:

```python
result = await store.search_hybrid(
    "python async",
    graph_weight=0.1,
    graph_edge_decay=0.3,
)
```

The graph signal is **opt-in** (`default_graph_weight=0.0`).
When the weight is `0.0`, the graph ranking signal is off and costs nothing.
Candidate-pool expansion over `CONSOLIDATED_FROM` edges is controlled
separately by `graph_expansion_enabled` (default `true`) and reads those edges only
when a reflection ranks among the top candidates.

## Complete YAML surface

This example names every YAML-configurable `DreamingConfig`, `DreamingGates`,
and `EdgeCreationConfig` field with its default. It is a reference, not a
recommended production profile:

```yaml
extensions:
  dreaming:
    enabled: false
    schedule_every_n_cycles: 100   # used by is_due() / run_if_due()
    promote_threshold: 0.7
    candidates_limit: 200
    signals:
      recency: 0.25
      staleness: 0.20
      confirmation: 0.20
      confidence: 0.15
      frequency: 0.20
      action_outcome: 0.15

    clustering_backend: numpy      # numpy or python
    top_keyphrases_count: 3
    top_member_excerpts_count: 5
    member_excerpt_max_chars: 150
    max_p1_fraction: 0.05
    promote_targets: OBS_ONLY      # OBS_ONLY, REFL_ONLY, or ALL
    reflection_default_priority: P2

    eligible_perspectives: null    # optional list: percept, utterance, thought
    self_filter_mode: any          # any, self_only, external_only
    min_source_confidence: low     # low, medium, high
    excluded_content_types: [code]
    eligible_content_types: null

    boilerplate_threshold: 0.30
    boilerplate_min_corpus_size: 5
    boilerplate_min_keyphrases_per_refl: 1
    access_tracking_enabled: true
    implementation: engrava.extensions.dreaming.DreamingExtension

    gates:
      min_confirmations: 2
      min_age_cycles: 1
      max_promoted_per_run: 20
      allow_zero_confirmation: true

      min_cluster_size: 3
      cluster_similarity_threshold: 0.7
      cluster_algorithm: lpa       # lpa or agglomerative
      enable_reflections: true
      cold_start_clustering: false
      cluster_allowed_types: [OBSERVATION]
      clustering_min_new_candidates: 50
      max_cluster_size: 200        # null disables the upper bound

      cluster_quality_gating_enabled: true
      cluster_quality_persona_threshold: 0.75
      cluster_quality_cohesion_threshold: 0.40
      cluster_quality_external_homogeneity_threshold: 0.95
      cluster_quality_ne_consistency_threshold: 0.60
      cluster_quality_require_meaningful_keyphrases: true

    edges:
      enabled: true
      top_k: 1
      min_similarity: 0.7
      edge_weight_factor: 0.5
```

`min_confirmations` applies only when `allow_zero_confirmation` is false.

A partial `signals` mapping merges onto the six defaults. Unknown signal names
require a matching `custom_signals` implementation when constructing
`DreamingExtension`; the YAML-only `from_config()` path has no custom-signal
registry and rejects unknown names when it constructs the extension.

As described in [Configuration](configuration.md#loading-configuration), unknown
keys in the Dreaming, gates, and edge mappings raise `ConfigError`. See
[Configuration](configuration.md#dreaming) for field-by-field types and
validation ranges.

## Reflections (meta-consolidation)

`run_consolidation()` runs a **third phase** after promotion and edge
creation: it clusters semantically related thoughts and creates
**`ThoughtType.REFLECTION`** meta-thoughts that aggregate each cluster.

### What is a REFLECTION?

A REFLECTION is a first-class `ThoughtRecord` that represents a
higher-order abstraction over a cluster of related thoughts:

| Field | Value |
|-------|-------|
| `thought_type` | `REFLECTION` |
| `embedding` | Centroid of member embeddings: the mean of the members scaled to unit length, normalised to unit length unless it is zero |
| `content` | Structural JSON schema v2 (fields below) |
| `priority` | `reflection_default_priority` (`P2` by default) |
| `source` | `"dreaming:<cluster_hash>"` (hex-16) |
| `source_type` | `KnowledgeSource.DREAMING` |
| `metadata` | `{"scope": "<name>"}` for a reflection over a named scope; empty for the default scope |
| Edges | `CONSOLIDATED_FROM` -> every cluster member |

The v2 content payload preserves the legacy `member_ids`, `keywords`, and
`cluster_hash` fields and adds:

| Content field | Meaning |
|---|---|
| `type` / `version` | `"reflection"` / `2` schema discriminator |
| `member_count` | Number of eligible source members |
| `cluster_algorithm` | Algorithm used for the cluster |
| `created_at` | ISO-8601 payload build time |
| `top_keyphrases` | Bounded TF-IDF phrase/score objects after cross-cluster boilerplate filtering |
| `member_excerpts` | Bounded excerpts from priority/recency-ordered members |
| `temporal_span` | Member creation-time bounds and span |
| `named_entities` | Sorted unique structurally extracted entities |

`keywords` and `top_keyphrases` drop a built-in list of English function words and tokens shorter than three
characters, with no list for other languages and no stemming.

**No LLM is involved**. Content, essence, centroid, metadata enrichments, and
valid-time extent are derived structurally from member records and vectors; the
payload's `created_at` records the current UTC build time. LLM-generated prose
summaries belong in downstream extensions, not in the core graph layer.

> **Navigating the lineage.** The `CONSOLIDATED_FROM` edges are queryable
> through dedicated store helpers: `consolidated_member_ids(reflection_id)`,
> `consolidated_source_statuses(reflection_id)`, and the reverse
> `reflections_consolidated_from(source_id)`. Use them to walk from a REFLECTION
> to its sources and back (e.g. for provenance views or orphan detection)
> instead of querying the edge table directly. See
> [REFLECTION lineage](api-reference.md#reflection-lineage) in the API reference.

### How clustering works

Clustering runs inside one [scope partition](#one-scope-at-a-time) at a time: a thought
of another scope cannot join two otherwise separate components of this one (three
vectors at 0, 40 and 80 degrees would chain into one cluster through the middle one if
it could). Two algorithms are available via `DreamingGates.cluster_algorithm`:

**`"lpa"` (default): Label Propagation Algorithm**
- Operates over the ASSOCIATED dream-edge graph built in phase 2: the edges whose two
  endpoints are in the partition, read before the 5,000-edge limit of that read, so
  another scope's edges cannot crowd the partition's out of it.
- That read returns at most 5,000 edges per partition, newest first. When it returns exactly
  5,000, older edges of the partition may have been left out of clustering, and one `WARNING`
  per partition and run (logger `engrava.extensions.dreaming`) names the partition and the
  limit. The clusters, and so the reflections, are the same with or without the warning.
- Starts from the thought ids in sorted order, shuffles them with a seeded PRNG
  (`seed=42` by default) and breaks label ties by the smallest label, so for the
  edges it was given the clusters depend only on the thought ids and the seed, not
  on the order the edges were read in. The clusters come back ordered by their
  smallest member. Below the 5,000-edge limit the edges given are the whole graph,
  so the same store contents and seed give the same clusters. Above it, which
  edges are read can still depend on edge ids when a creation-cycle tie straddles
  the limit, and the order of `list_edges` is not changed.
- O(V log V + E * iterations) for V thoughts and E edges, no external dependencies.
- Works when the graph is dense enough to form communities.

**`"agglomerative"`: cosine-similarity single-linkage**
- Operates over bounded ACTIVE candidates whose thought types are listed in
  `cluster_allowed_types` (default: `OBSERVATION`), independent of graph edges.
- Intended for sparse-graph / first-run scenarios where LPA finds no clusters.
- Nodes whose cosine similarity >= `cluster_similarity_threshold` are merged
  via Union-Find.
- Use when you want clustering before dreams have built up a graph.

`clustering_backend` selects the similarity implementation for the
agglomerative path. `numpy` (default) uses vectorised float32 matrix operations
and chunks large candidate sets to bound peak matrix memory. `python` uses the
legacy pure-Python O(n^2) loop and is intended only as a debugging escape hatch.
It does not change the LPA implementation.

**Cold-start fallback (`cold_start_clustering`, default `false`)**

The `"lpa"` path reads communities only from the ASSOCIATED dream-edge
graph, and those edges appear only after promotions create them. On a
fresh or sparse graph the edge set is empty, so LPA finds nothing and no
REFLECTIONs are produced no matter how many eligible OBSERVATIONs exist.

Set `cold_start_clustering: true` to opt into a fallback: when the LPA
path finds the edge graph empty, it falls back **within the same cycle**
to the cosine-similarity agglomerative clustering described above, run
over the eligible ACTIVE candidate pool. This lets dreaming form
clusters (and REFLECTIONs) before any dream edges exist.

- **Default is `false`**: the shipped `"lpa"` behaviour is unchanged, and
  the fallback never alters cluster output when edges are present.
- The fallback reuses the exact agglomerative path, so its clusters flow
  through the same `min_cluster_size` / `max_cluster_size` size gates and
  the content-quality gates: nothing bypasses them.
- The candidate pool is bounded by `candidates_limit`, so a large active
  set does not make the fallback unbounded.

### Idempotence

Before creating a REFLECTION, the extension derives a 16-hex content-hash
from the sorted, **eligibility-filtered** member IDs, the same subset the
metadata-aware eligibility filter above narrows the raw cluster down to, not
the raw cluster itself, and checks whether any REFLECTION of the same scope with
`source = "dreaming:<hash>"` already exists via
`SELECT ... WHERE thought_type = ? AND source = ? AND <scope filter> LIMIT 1`. **This is not an
O(1) index lookup**: the schema indexes `thought(thought_type)` but not
`thought(source)`, so `EXPLAIN QUERY PLAN` shows the query using
`idx_thought_type` and then scanning every matching row for the `source`
filter: O(number of REFLECTIONs) per cluster per run, not O(1). If found, the
cluster is skipped. Because
the hash is over the filtered subset, the same raw cluster scanned under a
different eligibility configuration can legitimately hash differently and
yield a new REFLECTION.

Re-running `run_consolidation()` on unchanged data creates zero
duplicate REFLECTIONs.

**Scope.** In the default scope the hash covers the member IDs alone, so an
existing REFLECTION over the same members is not created again. In any other scope the
hash covers the scope name too, and the lookup tests only REFLECTIONs of that
scope. So a REFLECTION in another scope with the same source (one a caller moved
there, or a legacy default-scope REFLECTION over the same members) does not
stand in for this scope's own. An archived REFLECTION of the same scope still
does.

### Members of an active reflection

A thought that already has an inbound `CONSOLIDATED_FROM` edge from an
`ACTIVE` REFLECTION of its own scope (the REFLECTION's `metadata.scope` equals
the thought's, a missing `scope` key meaning the default scope) is not
consolidated again, provided the cluster still has enough new members to stand
on. A REFLECTION summarises its members as they were, so the thoughts that join
a growing cluster later are consolidated among themselves and do not mint a
second REFLECTION over largely the same members. How many eligible members the
exclusion leaves decides what happens:

- **At least `min_cluster_size` left.** The cluster continues with those
  members alone, before the size check and the hash. When A, B and C are
  consolidated and D, E and F are then added near them (with the default
  `min_cluster_size` of `3`), the next pass creates one REFLECTION over D, E
  and F.
- **At least one, but fewer than `min_cluster_size`, left.** The excluded
  members are kept and the whole cluster continues, so the
  new REFLECTION overlaps the earlier one. A lone newcomer is summarised with
  the neighbours it clusters with; excluding them would leave it unable to
  form a cluster on its own, and it would stay out of every REFLECTION for
  good. The cluster must still have `min_cluster_size` eligible members before
  the exclusion, and the metadata filter and the other rules apply.
- **None left.** Every eligible member is already in an active REFLECTION, so
  there is nothing new to summarise and the cluster is skipped.

A REFLECTION created by dreaming carries its partition's scope (no `scope` key for
the default scope), so it counts for members of that scope. A legacy REFLECTION
created over members of a named scope carries no `scope` key, and counts for
members of the default scope only.

When the REFLECTION is retired or archived, the exclusion ends, but the
idempotence hash above still finds the retired
REFLECTION: an unchanged member set is not consolidated again, and a changed
one is. The rule holds whatever `cluster_allowed_types` is, and it never
changes a member's lifecycle status. It costs one edge read per eligible cluster
member and one thought read per distinct REFLECTION, per pass.

### Recovery from a failed embedding

REFLECTION creation embeds the synthesis text itself (when the store has
auto-embed configured) before the extension stores its own centroid vector.
If that embedding attempt fails (a transient provider timeout, a rate
limit), the extension attempts to delete the reflection thought it had
already inserted, rather than rolling the transaction back; no centroid and
no `CONSOLIDATED_FROM` edges are created for that cluster, because those
steps only run after the reflection thought is created successfully. If the
deletion attempt itself fails, or finds nothing to remove, the reflection
thought remains with its content-hash recorded, and the next consolidation
pass skips the cluster instead of retrying it. When the deletion succeeds,
no thought carrying the cluster's hash remains, so the next pass processes
the cluster as new; with journaling enabled, the journal still holds both
the insert and the deletion.

A failed write of the centroid vector is handled the same way, except that a `CorruptRecordError`
propagates. A REFLECTION
without the centroid its ranking and staleness checks expect is not kept: the
extension deletes the reflection thought (it never rolls back the enclosing
transaction, which would also undo earlier clusters and the caller's own
writes), creates no `CONSOLIDATED_FROM` edges, does not count the cluster in
`reflections_created`, and moves on to the next cluster, so the next pass tries
the cluster again. If that deletion fails, a warning says the reflection may be
left incomplete.

### Orphan sweep

The fourth consolidation phase retires a REFLECTION whose source cluster has
left the active set, so a stale synthesis can't keep resurfacing in search.
Two cases retire a REFLECTION, both checked against the same protection rule
first:

- **No source is live.** A source is live only while it is `ACTIVE` **and** in
  the REFLECTION's own scope. A REFLECTION is retired when every thought it was
  consolidated from is `ARCHIVED` / `DONE` (or otherwise non-`ACTIVE`), or
  has moved to another scope: the synthesis summarises nothing that is
  still in its scope. This also retires a legacy REFLECTION of the default
  scope whose members all sit in other scopes. A mixed legacy REFLECTION that
  still has one live default-scope member stays. Retirement archives, and
  `restore_thought()` reverses it.
- **Every source was hard-deleted.** Deleting a thought cascades its
  `CONSOLIDATED_FROM` edge away with it, so a REFLECTION whose sources were all
  hard-deleted (rather than archived) is left with zero resolvable edges. This
  is retired exactly like the all-non-`ACTIVE` case, but **only** for a
  REFLECTION whose `source_type` is `DREAMING`: one with no edges and another
  `source_type` is left alone; that guard keeps a malformed or legacy zero-edge REFLECTION
  from being wrongly swept.

**A hard delete retires the REFLECTIONs the thought fed.** When a thought is hard-deleted
(`delete_thought()`, the TTL `delete` strategy, Memory Hygiene's GC stage or `engrava gc`),
every unprotected `ACTIVE` REFLECTION with a `CONSOLIDATED_FROM` edge to it is retired in the same
atomic step as the delete, in any scope and whoever created it, even while the cluster's
other members are still live: a summary must not keep ranking for text that was deleted.
The retirement bumps the REFLECTION's `revision` (within the signed 64-bit range) and, with the journal on, appends an
`UPDATE_THOUGHT` entry. A pinned REFLECTION, or one at a priority in `protected_priorities`,
stays `ACTIVE` and keeps the deleted member's text; pin a summary only when you want that.
The next consolidation run can form a new REFLECTION from the members that remain.
Retirement is not erasure: search never returns the retired REFLECTION, with or without
`include_archived=True`, but its row still holds the text and stays readable through
`get_thought()`, `list_thoughts()` and MindQL. To remove the text, delete the retired
REFLECTION too (`engrava gc` collects it). A trigger that refuses the retirement refuses
the delete as well, so a delete that is vetoed, or fails, retires nothing.

A REFLECTION's centroid follows the same rule. When `update_thought()` re-embeds a
member (a change to its essence or content), the centroid is recomputed from the
vectors of the members in the REFLECTION's scope, when any has one; a member that has moved to another scope
is left out of it, and when no member is left in scope the centroid stays as it
was.

**Protection applies here too.** A pinned REFLECTION, or one at a priority in
`protected_priorities` (default `P1`), is never retired by this sweep: see
[Protection](memory-hygiene.md#protection-what-never-gets-forgotten). A
REFLECTION's priority defaults to `reflection_default_priority` (`P2`), so
default dreaming is unaffected; pin a synthesis, or raise its priority into the
protected set, to keep it past this sweep regardless of its source cluster.

**A swept REFLECTION is not Memory Hygiene GC-eligible.** Retiring a
REFLECTION here is a direct `ACTIVE -> ARCHIVED` flip, not a Memory Hygiene
archival: it does not stamp `archived_at_cycle` / `archived_at`, and Memory
Hygiene's GC stage only ever reaps a row *it* archived (selected on
`archived_at_cycle IS NOT NULL`). A swept REFLECTION therefore stops surfacing
in search immediately, and is physically removed by any of: an explicit
`engrava gc`, which keeps it if it is protected unless `--include-pinned` is
given; an explicit delete, whatever its protection; or TTL cleanup under the
`delete` strategy, if it carries an expired TTL and is not pinned (protection
is a hygiene policy, not a TTL exemption): see
[Data lifecycle: Running cleanup](data-lifecycle.md#running-cleanup).

### Configuration

```yaml
extensions:
  dreaming:
    gates:
      min_cluster_size: 3             # min members for a reflection to be created
      cluster_similarity_threshold: 0.7  # cosine threshold (agglomerative only)
      cluster_algorithm: lpa          # "lpa" or "agglomerative"
      enable_reflections: true        # set to false to skip phase 3 entirely
      cold_start_clustering: false    # opt-in: LPA falls back to agglomerative
                                      #   clustering when the edge graph is empty
      cluster_allowed_types: [OBSERVATION]
      clustering_min_new_candidates: 50
      max_cluster_size: 200
```

### Cluster-quality gates

After clustering, metadata eligibility is applied again to the resolved
members. The cluster must still contain at least `min_cluster_size` eligible
members. `max_cluster_size` is **not** re-checked here: it was already
enforced once, against the raw (pre-filtering) cluster in `_build_clusters`,
so an eligible-member count under the cap does not rescue a raw cluster that
exceeded it, and no upper bound applies to the eligible subset itself.

With `cluster_quality_gating_enabled: true` (default), a cluster is rejected on
the first failed content-quality check:

- duplicate member content;
- persona-only share at or above `cluster_quality_persona_threshold` (`0.75`);
- contradictions flagged by the lightweight English token-pair heuristic;
- mean pairwise cosine below `cluster_quality_cohesion_threshold` (`0.40`), or
  a cluster whose embeddings cannot be measured (see below);
- external-source fraction below
  `cluster_quality_external_homogeneity_threshold` (`0.95`);
- named-entity overlap below `cluster_quality_ne_consistency_threshold`
  (`0.60`); or
- no meaningful post-boilerplate keyphrase when
  `cluster_quality_require_meaningful_keyphrases` is true.

The cohesion gate divides each member vector by its largest absolute component
before it computes the cosine, so finite vectors of any magnitude (`1e200` or
`1e-200`) give their true cosine. A cluster is rejected as unmeasurable, and
counted with the cohesion rejections, when any member embedding has a
non-finite component (`nan` or `inf`), is a zero vector, or when the members
have more than one width. This holds for a lone available embedding too, and a
`DEBUG` record names the reason. `cluster_cohesion_score()` returns `nan` for
such a cluster, and `is_low_cohesion()` reports it as loose whatever the
threshold.

Disabling the master switch bypasses these content-quality checks, but not
cluster size, metadata eligibility, embedding availability, or idempotence. It
does not bypass the check that the embeddings can be measured either: a cluster
with a non-finite component, a zero vector or two widths is skipped before its
centroid is built (a `DEBUG` record names the reason), because a centroid of
such vectors would raise or be silently truncated.
The cross-cluster boilerplate filter is controlled separately by
`boilerplate_threshold`, `boilerplate_min_corpus_size`, and
`boilerplate_min_keyphrases_per_refl`.

### `ConsolidationResult` fields

The counts are sums over the [scope partitions](#one-scope-at-a-time) that ran; a
store that uses only the default scope is one partition and the result is its own.

| Field | Meaning |
|---|---|
| `candidates_evaluated` | Number of ACTIVE candidates in the bounded promotion pools, summed over the partitions |
| `promoted_count` / `promoted_ids` | Promotions written and their thought IDs; the IDs run in partition order (the default scope first, then the scope names in name order) |
| `skipped_gate_count` | Candidates rejected by age/confirmation gates |
| `scores` | Computed score for every candidate in the pool, so `len(scores) == candidates_evaluated` when no two candidates share an id. Every candidate is scored before its gate, metadata and threshold checks run, and scoring continues past the `max_promoted_per_run` cap: once the cap is reached the loop stops promoting, not scoring |
| `edges_created` | New dream-created ASSOCIATED edges |
| `reflections_created` | New REFLECTION thoughts |
| `promotion_capped` | Whether the P1 fraction of any partition prevented a promotion |
| `p1_fraction_after` | P1 share after the run's promotions, over the unexpired thoughts counted when the run began (REFLECTIONs the run creates are not counted) |
| `orphans_retired` | Unprotected ACTIVE REFLECTIONs archived by the [orphan sweep](#orphan-sweep) |
| `active_signal_weights` | Effective weights after flat-signal redistribution: the partition's own when exactly one partition ran, empty when several ran (each outcome in `partitions` has its own) |
| `flat_signals` | Configured signals dropped as inactive for this run (see [Signals](#signals)): the partition's own when exactly one partition ran, empty when several ran |
| `partitions` | One `PartitionOutcome` per partition that ran, in run order: `scope` (`None` for the default scope), `candidates_evaluated`, `promoted_ids`, `promotion_capped`, its own `p1_fraction_after` (the partition's P1 share after its promotions, over its unexpired thoughts counted before them), `active_signal_weights` and `flat_signals`. Empty for a run that found no candidate |

### Querying reflections

See [search.md](search.md): "Querying reflections" section.
