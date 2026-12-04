# Architecture

engrava is **the memory database for AI agents**: a Python library for
storing, linking, searching, and evolving ideas.  It is SQLite-first
and designed to be embedded by larger cognitive systems.

> [Upgrade Guide](upgrade.md) is the authoritative source for schema versions,
> compatibility, and operator sequencing. The upgrade sections here summarize
> architectural impact only.

## Layer Model

Imports flow **downward only**:

```
+----------------------------------------------------+
|  CLI / Consumer apps, scripts, MCP server, ...     |
+----------------------------------------------------+
|  Extensions / Embeddings / MindQL                  |
|  (dreaming, hooks, providers, query language)      |
+----------------------------------------------------+
|  Infrastructure                                    |
|  SqliteEngravaCore, schema, migrations             |
+----------------------------------------------------+
|  Domain                                            |
|  models, enums, protocols, exceptions              |
+----------------------------------------------------+
```

- **Domain** (`src/engrava/domain/`): stdlib, Pydantic and `typing_extensions` only.
  Frozen models, `@runtime_checkable` Protocols, zero infra imports.
- **Infrastructure** (`src/engrava/infrastructure/`): SQLite
  implementation of domain protocols.
- **Extensions** (`src/engrava/extensions/`): optional capabilities
  (dreaming, hooks) that depend on domain + infrastructure.
- **MindQL** (`src/engrava/mindql/`): a query language. It reads through
  the executor, which stays read-only, and writes through the core's own
  domain methods: `execute_mindql` dispatches `CREATE`, `UPDATE`, `DELETE`
  and `INVALIDATE` to them and never builds SQL for a write.
- **Embeddings** (`src/engrava/embeddings/`): pluggable embedding
  providers.
- **CLI** (`src/engrava/cli/`): Click-based command-line interface.

The [Model Context Protocol](https://modelcontextprotocol.io) server ships as a
separate package, [`engrava-mcp`](https://github.com/sovantica/engrava-mcp). Like
the CLI it is a **top-layer API *consumer***, not part of engrava core: it wraps
the public async API over stdio so MCP clients (Claude Desktop, Cursor, ...) can
use a store, and it depends on `engrava` rather than living inside it.

## Core Components

### SqliteEngravaCore

The primary store implementation.  Provides:

- Thought CRUD (create, read, update, list, search)
- Edge CRUD (create, read, update, delete, traverse)
- Embedding storage and vector similarity search
- Full-text search (FTS5)
- Hybrid search (5-signal fusion, see below)
- **Derived records**: an optional producer capability can emit bounded child
  thoughts for a source thought; core owns child identity, persistence,
  and optional `DERIVED_FROM` provenance edges. Existing stores can be
  backfilled explicitly with `derive_existing()`.
- **Memory Hygiene**: an opt-in forgetting pass, built-in scoring makes no LLM
  calls, that reversibly archives cold records and can separately
  garbage-collect hygiene archives after both configured restore windows.
  Configured custom hooks are not covered by that "no LLM" property.
- **Bi-temporal valid time**: optional `valid_from` / `valid_until` bounds on
  thoughts *and* edges (a second time axis: *when a fact is true*, distinct from
  when it was recorded), queried via the four valid-time MindQL predicates or the
  thought `valid_time=` filter on search and listing, with
  `invalidate_thought` / `invalidate_edge` to close an interval without deleting.
  See [The Bi-temporal Model](../docs/bitemporal.md).
- Schema management and migrations

### Hybrid Search (5-Signal Fusion)

`search_hybrid()` fuses five ranking signals:

```
final_score = w1*FTS + w2*Vector + w3*Recency + w4*Priority + w5*Graph
```

| Signal | Default Weight | Description |
|--------|---------------|-------------|
| FTS5 | 0.30 | BM25 keyword match |
| Vector | 0.55 | Cosine similarity |
| Recency | 0.10 | Exponential time decay |
| Priority | 0.05 | P1-P4 boost |
| Graph | 0.00 (opt-in) | 1-hop neighbour boost |

Disabled signals have their weight redistributed proportionally.
See [search.md](../docs/search.md) for details.

### Dreaming Extension

Periodic memory consolidation. A run evaluates eligible candidates and,
conditional on the corresponding gates, thresholds, caps, embeddings, and
feature settings, may perform any of:

1. **Scores** active thoughts via configurable signals.
2. **Promotes** qualifying thoughts to P1 priority.
3. **Creates edges** (`ASSOCIATED`, `source=DREAMING`) between
   promoted thoughts and their nearest neighbours.
4. **Clusters + reflects**: groups semantically related thoughts
   and creates `ThoughtType.REFLECTION` meta-thoughts with centroid
   embeddings and `CONSOLIDATED_FROM` edges.

Dreaming is a **graph mutator and abstraction builder**: each
consolidation run can grow the thought graph with dream-discovered
connections *and* create higher-order REFLECTION thoughts that
aggregate clusters.  Both feed into hybrid search, closing the
loop from dreaming to structure to retrieval.

See [dreaming.md](../docs/dreaming.md) for details.

### Extension System

The extension surface is capability-based:

- `EngravaHooksProtocol` transforms stored/retrieved thoughts and supplies the
  active Memory Hygiene `decay_function`. `score_function` and
  `mindql_extension_registry()` remain reserved and are not called by core.
- `DerivedRecordProducerProtocol` is a separate optional capability for
  one-to-many derivation. The producer receives no store handle; persistence
  remains core-owned and bounded by `DeriveGates`.
- `ExtensionManifest` packages a hooks class, MindQL commands, and ordered SQL
  migrations. Manifests are loaded explicitly or through opt-in entry-point
  discovery; core does not consult `mindql_extension_registry()`.
- Embedding providers implement their own protocol and remain independent of
  lifecycle hooks and manifests.

Application-level logic such as planning and reasoning belongs in consumers,
not in engrava core. See [Extensions](extensions.md) and
[Extension hooks](extension-hooks.md).

## Data Flow

```
   Ingest                    Dreaming                   Search
   -----                    --------                   ------
   create_thought() --+     run_consolidation()        search_hybrid()
   store_embedding()  |      |                          |
                      v      v                          v
              +-------------------+            +-----------------+
              |    SQLite DB      |            |  5-signal fusion|
              |  thoughts table   |<-----------|  FTS + Vec +    |
              |  edge table       |            |  Rec + Pri +    |
              |  embedding table  |            |  Graph          |
              +-------------------+            +-----------------+
                      ^
                      |
              Dream: ASSOCIATED edges on promotion
              Dream: REFLECTION thoughts from clusters
```

With automatic derivation enabled, a committed source can produce ordinary
child thoughts after its own durable write; failures never make the source
disappear. Memory Hygiene runs as a separate maintenance path: it archives by
updating lifecycle state and records its reason in the journal, while optional
GC removes only rows carrying hygiene's own archive markers.
