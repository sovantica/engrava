# Engrava

> The memory database for AI agents.
>
> A queryable memory graph with bi-temporal valid-time predicates: in an in-process Python library over one SQLite file, with no generative-model call in the core write path.

[![CI](https://github.com/sovantica/engrava/actions/workflows/ci.yml/badge.svg)](https://github.com/sovantica/engrava/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/engrava.svg)](https://pypi.org/project/engrava/)
[![Python](https://img.shields.io/pypi/pyversions/engrava.svg)](https://pypi.org/project/engrava/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Engrava** is a standalone, in-process database for AI agent memory. Built on
SQLite, it provides thought CRUD, edge-based knowledge graphs, embedding-based
similarity search, full-text search (FTS5/BM25), and a declarative extension
system: all in a single package with zero external service dependencies.

Benchmark results are published, and the runs are reproducible from a separate repository. Every
published run is Group A: `memory_pipeline_llms: []`, no language model anywhere in the memory
layer's built-in path. That is a property of the architecture's default signals and hooks rather
than a measurement, unless a custom Dreaming signal or Memory Hygiene hook is configured to call
one.

- **[Benchmark results](https://engrava.ai/benchmarks/)**: the live table, every published row with the comparability segment it belongs to.
- **[engrava-benchmark](https://github.com/sovantica/engrava-benchmark)**: the runner. Clone it and reproduce a result against the package from PyPI. MIT.
- **[Discussions](https://github.com/sovantica/engrava/discussions)**: questions; reproduction questions belong in the Q&A category.

## Use Cases

- AI agent persistent memory
- Personal knowledge base
- Conversation storage with semantic search
- Research notes with associative linking
- Any application that needs a thought-graph with embeddings

## Quick Start

### Installation

```bash
pip install engrava
```

Optional extras:

```bash
pip install 'engrava[vec]'                # sqlite-vec vector search backend
pip install 'engrava[embeddings-local]'   # sentence-transformers embeddings (local model)
pip install 'engrava[embeddings-openai]'  # OpenAI-compatible embeddings API
pip install 'engrava[embeddings-ollama]'  # Ollama local embeddings server
pip install 'engrava[embeddings-hf]'      # HuggingFace Inference API embeddings
```

Dreaming/consolidation and the knowledge graph need **no extra**: they are part
of the base install.

> **`embeddings-local` carries a large first-run download.** It pulls
> `sentence-transformers` and `torch`, plus a further, separate model
> download (~88 MB for `all-MiniLM-L6-v2`, cached under
> `~/.cache/huggingface/hub`) on first use. On Linux, the PyPI build of
> `torch` also pulls the NVIDIA CUDA libraries as dependencies: several
> gigabytes, most of it usable only with an NVIDIA GPU. Without one,
> install the CPU-only build first (see
> [Configuration: No NVIDIA GPU](https://github.com/sovantica/engrava/blob/main/docs/configuration.md#no-nvidia-gpu-install-the-cpu-only-build)
> for the exact command and numbers). `engrava-mcp[local]` is the exact
> same download, reached through the server package instead of this one. If
> you do not need semantic search in-process, `pip install engrava` alone
> (no extra, no download, no model) already gives you keyword search, the
> graph, and MindQL: see
> [Configuration: Quick-start profiles](https://github.com/sovantica/engrava/blob/main/docs/configuration.md#quick-start-profiles)
> for that and the Ollama-backed alternative that keeps the model out of
> this process entirely.

### Basic Usage

Store a memory and search for it in two calls: no IDs to generate, no record
to assemble:

```python
import asyncio

from engrava import open_store


async def main() -> None:
    # open_store opens the database, applies the schema, and closes the
    # connection when the block ends. Use ":memory:" for experimentation, or a
    # file path to persist.
    async with open_store(":memory:") as store:
        await store.remember("Python is great for AI agents")
        await store.remember("SQLite needs no server")

        result = await store.recall("what language is good for agents?")
        # One call turns the ids into records, in the same order.
        thoughts = await store.get_thoughts([thought_id for thought_id, _ in result.results])
        for (_, score), thought in zip(result.results, thoughts, strict=True):
            if thought is not None:
                print(f"{thought.essence}  (score: {score:.3f})")


asyncio.run(main())
```

`remember()` stores the text as a thought (generating its ID for you) and
returns the stored `ThoughtRecord`; `recall()` runs the same hybrid search as
`search_hybrid()` and returns the ranked results. This `store` has no
`SearchConfig` of its own, and it still ranks with the same default weights,
FTS `0.30`, vector `0.55`, recency `0.10`, priority `0.05`, graph `0.00`
(opt-in), as a store built with one; see [Hybrid
Search](https://github.com/sovantica/engrava/blob/main/docs/search.md#signal-model).
For full control (setting
priority, thought type, metadata, or the cognitive cycle on a write) build a
`ThoughtRecord` yourself and call `create_thought()`.

From here, link thoughts with [typed edges](#edge-based-knowledge-graph),
query them with [MindQL](#mindql-query-language), or run the full
ingest, dream and search tour in the [Quick Start guide](https://github.com/sovantica/engrava/blob/main/docs/quickstart.md).

`open_store("memory.db")` creates the file if it does not exist and brings an
existing database to the current schema. To read a database without ever
writing to it (no migration, no journal-mode switch, no new file), use
`open_read_only("memory.db")`, which yields a view whose writes raise
`ReadOnlyViolationError`; see the
[API reference](https://github.com/sovantica/engrava/blob/main/docs/api-reference.md#open-a-store-from-a-path).

### Configuration-Driven Setup

```python
from engrava import SqliteEngravaCore

# from_config opens and OWNS the connection - use it as an async context manager.
async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    # The schema is already applied by from_config.
    thought = await store.get_thought("some-id")
```

To use the same configuration with `open_store`, pass it as `config`:
`open_store("memory.db", config=load_config("engrava.yaml"))`. The database
path is the first argument; the configuration's own `database.path` is ignored.

See [docs/configuration.md](https://github.com/sovantica/engrava/blob/main/docs/configuration.md) for the full YAML schema.

## Upgrading

Automatic schema migration runs on the first `ensure_schema()` call, which `from_config()` makes for you. See the
[upgrade guide](https://github.com/sovantica/engrava/blob/main/docs/upgrade.md) for compatibility notes, backup guidance, and
troubleshooting steps.

## Features

### Thought CRUD

Create, read, update, and archive thoughts with full lifecycle management.
All models are frozen Pydantic objects: mutations happen via `evolve()`.

### Edge-Based Knowledge Graph

Link thoughts with typed, weighted edges. Edge types include `ASSOCIATED`,
`DEPENDS_ON`, `DERIVED_FROM`, `CONSOLIDATED_FROM` (created by dreaming), and
`CONTESTED_BY`.

### Embedding Search

Store embeddings alongside thoughts and search them with the built-in NumPy
cosine backend or the optional `sqlite-vec` backend (`pip install
'engrava[vec]'`). Pluggable embedding providers:

| Provider | Extra | Backend |
|----------|-------|---------|
| `SentenceTransformerProvider` | `embeddings-local` | Local model via sentence-transformers |
| `OpenAICompatibleProvider` | `embeddings-openai` | Any OpenAI-compatible API |
| `OllamaProvider` | `embeddings-ollama` | Local Ollama server |
| `HuggingFaceProvider` | `embeddings-hf` | HuggingFace Inference API |
| `CallbackProvider` | *(built-in)* | Custom callable |

### Full-Text Search (FTS5)

SQLite FTS5 virtual table with BM25 ranking (when a bare query's hyphenated or underscored word
adds parts, the added parts count at half among the exact matches, and the thoughts found only
through them come after the exact matches). Hybrid
search combines vector similarity, text relevance, recency, priority, and graph
connectivity. Signals that cannot run for a query are skipped and the remaining
weights are redistributed.

### MindQL Query Language

Declarative query language for the thought-graph:

```
FIND thoughts WHERE thought_type = 'OBSERVATION' AND priority = 'P1' LIMIT 10
COUNT thoughts WHERE lifecycle_status = 'ACTIVE'
SELECT thought_id, essence FROM thought WHERE thought_type = 'BELIEF'
```

Extensible with custom commands through `MindQLExecutor` or an
`ExtensionManifest`; the lifecycle hook registry is reserved and is not
consulted by the core executor.

### Extension System

Plug into the thought lifecycle via `EngravaHooksProtocol`. Subclass
`DefaultEngravaHooks` when you only need selected active methods:

```python
from engrava import DefaultEngravaHooks, ThoughtRecord

class MyHooks(DefaultEngravaHooks):
    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        # Observe or enrich the object returned after persistence.
        return thought

    async def decay_function(
        self, thought: ThoughtRecord, elapsed_cycles: int
    ) -> float:
        # Supply a decay multiplier to an enabled Memory Hygiene pass.
        return 1.0
```

Core currently invokes `on_store`, `on_retrieve`, and `decay_function`.
`on_store` runs after the source thought's row is inserted; changing its
return value does not rewrite the persisted row. `score_function` and
`mindql_extension_registry()` remain reserved protocol methods and are not
called by core.

### Dreaming / Memory Consolidation

Built-in `DreamingExtension` for periodic memory consolidation: scores
thoughts via its default signals (no LLM calls), promotes high-value
entries, and creates **REFLECTION thoughts** by clustering semantically
related thoughts and computing each cluster's centroid embedding through a
deterministic structural function, not an LLM. A custom signal you register with
`DreamingExtension` runs whatever code it contains. Available since 0.3.0.

See [`docs/benchmarks.md`](https://github.com/sovantica/engrava/blob/main/docs/benchmarks.md) for reproducible
evidence (synthetic benchmark suite runnable in ~5 minutes).

### Forgetting / Memory Hygiene

**Experimental.** Forgetting has not yet passed a benchmark showing it does not
reduce recall, so enable it on data you can restore.

An **opt-in** loop whose built-in scoring makes no LLM calls, that **archives** cold,
low-signal thoughts (the default action, reversible via `restore_thought`)
and, as a *separately* opted-in step, garbage-collects them (not reversible)
once both restore windows have elapsed under their non-zero defaults: a
cycle count and a wall-clock duration, either of which can be configured to
`0` to disable that window. OFF by default; once enabled, archived thoughts
drop out of default retrieval and can be restored (`restore_thought` /
`include_archived`).

See [`docs/memory-hygiene.md`](https://github.com/sovantica/engrava/blob/main/docs/memory-hygiene.md) for the
loop, protection, restore windows, and the honest deletion posture.

### Tamper-Evident Thought/Edge Journal

Opt-in hash-chain **journal** that records thought and edge mutations (plus
action `status`/`verification_status` transitions) as SHA-256-linked, before/after
entries: a tamper-evident thought/edge journal, **not** a whole-database audit
(embeddings and action *creation* are not covered). Off by default, one config flag to
enable. Query history with `store.journal.get_entries(...)` and validate the
chain with `store.verify_journal()`, which audits whatever chain is on disk
independent of the current `journal.enabled` state: the `store.journal` writer
handle does not exist while journaling is off, but the chain earlier sessions
wrote is still in `journal_entry` and still needs verifying.

See [`docs/audit-trail.md`](https://github.com/sovantica/engrava/blob/main/docs/audit-trail.md) for enabling, querying,
verification, and the security model (what "tamper-evident" does and does not
guarantee).

### Multi-Service Isolation

Run multiple independent databases under one `EngravaManager`:

```python
from pathlib import Path

from engrava import EngravaManager

async with EngravaManager(data_dir=Path("./data")) as mgr:
    agent_a = await mgr.get_store("agent-a")
    agent_b = await mgr.get_store("agent-b")
    # Completely isolated databases
```

### MCP Server

Want Engrava as a memory server for your agent? The MCP server ships as its own
package, **`engrava-mcp`**: a native stdio server (no HTTP shim) with read
tools, optional write tools, attachable `engrava://` resources, and guided
prompts, for any MCP client (Claude Desktop, Claude Code, Cursor, Windsurf,
VS Code):

```bash
uvx engrava-mcp        # or: pip install engrava-mcp
```

`engrava-mcp` pulls `engrava` in transitively, so installing it also gives you
the `import engrava` library. See the
[`engrava-mcp` package](https://github.com/sovantica/engrava-mcp) for install,
client configuration, the full tool/resource/prompt reference, and read-only
mode.

**`uvx` vs. a persistent install.** `uvx engrava-mcp` (equivalently `uv tool
run engrava-mcp`) installs into "an ephemeral virtual environment in the uv
cache directory" per uv's own `--help` text: fine for the lexical/network
profiles above, which add nothing heavier than `httpx`. Once you are on the
`local` profile (`engrava-mcp[local]`, the same `sentence-transformers` +
`torch` download as `engrava[embeddings-local]`), `uv tool install
'engrava-mcp[local]'` is the better fit: it installs once into a persistent
environment (the same `uvx engrava-mcp` invocation then reuses that
installed environment instead of resolving a fresh ephemeral one), and a
later `uv tool upgrade engrava-mcp` re-pays only the changed packages, not
the whole dependency tree.

## CLI

```bash
engrava --db mydata.db info          # Database stats
engrava --db mydata.db query "FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 5"
engrava --db mydata.db snapshot -o backup.jsonl
engrava --db mydata.db restore -i backup.jsonl
engrava --db mydata.db gc            # Collect ARCHIVED thoughts + their edges/embeddings/actions
engrava --db mydata.db migrate       # Ensure schema is up-to-date
engrava --db mydata.db export -o portable.json
```

`gc` physically deletes `ARCHIVED` thoughts together with every edge touching one
on either end (including edges whose other end is still live), their embeddings
and the actions sourced from them, then reconciles the vector index by removing
every `vec0` row no `embedding` row owns; on a `vec0`-indexed store where
`sqlite-vec` cannot be loaded (most commonly because `engrava[vec]` is not
installed), a pass that is about to delete stops **before deleting anything** and
exits `1` rather than stranding those vectors in an index nothing can then reach
them through.

`engrava info`'s `--format json` output carries every field of the metrics
snapshot exposed by `await store.metrics()`, with the snapshot's own schema
version renamed `metrics_schema_version`, plus two fields the snapshot itself
does not carry, `db_path` and `database_schema_version`: see [Upgrade
Guide](docs/upgrade.md#06---07). The default text output is a shorter summary
of that same data, not the full snapshot.

See the [CLI reference](https://github.com/sovantica/engrava/blob/main/docs/cli.md) for every command and option.

## Architecture

- **SQLite** with WAL mode for concurrent reads
- **Frozen Pydantic models**: immutable domain objects
- **Async-first**: all I/O via `aiosqlite`
- **Hook-based extension**: zero monkey-patching
- **Template method pattern**: subclass `SqliteEngravaCore` for extended schemas
- **Zero external services**: everything runs locally in-process

## Documentation

- [Documentation Index](https://github.com/sovantica/engrava/blob/main/docs/index.md): choose a path by task: learn, build, operate, extend, or migrate
- [Core Concepts](https://github.com/sovantica/engrava/blob/main/docs/concepts.md): the mental model (thought, edge, reflection, cycle, ...), start here
- [The Bi-temporal Model](https://github.com/sovantica/engrava/blob/main/docs/bitemporal.md): the optional valid-time axis: query a fact as of any instant, `invalidate` without deleting
- [Positioning](https://github.com/sovantica/engrava/blob/main/docs/positioning.md): when Engrava is (and isn't) the right tool, and how it compares
- [Quick Start](https://github.com/sovantica/engrava/blob/main/docs/quickstart.md): 5-minute setup guide
- [Tutorial](https://github.com/sovantica/engrava/blob/main/docs/tutorial.md): build a small notes memory end to end
- [Recipes](https://github.com/sovantica/engrava/blob/main/docs/recipes/index.md): copy-paste snippets for common tasks (store a turn, retrieve context, TTL, dedup, ...)
- [Building a memory-backed agent](https://github.com/sovantica/engrava/blob/main/docs/guides/agent-memory.md): the end-to-end agent turn loop (ingest, retrieve, generate, consolidate)
- [Migrating from another memory system](https://github.com/sovantica/engrava/blob/main/docs/guides/migrating-from-other-memory.md): concept mapping, porting calls, bulk import, and scoping/multi-tenancy
- [Embeddings](https://github.com/sovantica/engrava/blob/main/docs/guides/embeddings.md): wiring a real embedding provider (local / OpenAI / Ollama / HuggingFace / custom)
- [MCP server (`engrava-mcp`)](https://github.com/sovantica/engrava-mcp): expose a store to MCP clients (Claude Desktop, Claude Code, Cursor, Windsurf, VS Code) via the standalone server package: install, run, client config, tools/resources/prompts
- [Configuration](https://github.com/sovantica/engrava/blob/main/docs/configuration.md): YAML config format and options
- [Upgrade Guide](https://github.com/sovantica/engrava/blob/main/docs/upgrade.md): compatibility matrix, backups, and troubleshooting
- [Extensions](https://github.com/sovantica/engrava/blob/main/docs/extensions.md): Writing custom extensions and hooks
- [Observability](https://github.com/sovantica/engrava/blob/main/docs/observability.md): Metrics snapshot API
- [Audit Trail](https://github.com/sovantica/engrava/blob/main/docs/audit-trail.md): Tamper-evident hash-chain journal (enabling, querying, verifying, security model)
- [Evidence and Conflicts](https://github.com/sovantica/engrava/blob/main/docs/evidence-and-conflicts.md): model claims, provenance, contested facts, and caller-owned clarification
- [Security](https://github.com/sovantica/engrava/blob/main/docs/security.md): trust boundaries, data egress, tenant isolation, encryption posture, and journal limits
- [Error Handling and Recovery](https://github.com/sovantica/engrava/blob/main/docs/error-handling.md): decide when to retry, repair input, or replace a store
- [Benchmarks](https://github.com/sovantica/engrava/blob/main/docs/benchmarks.md): release gates, versioned observed values, and LongMemEval
- [API Reference](https://github.com/sovantica/engrava/blob/main/docs/api-reference.md): Full protocol and class reference
- [CLI Reference](https://github.com/sovantica/engrava/blob/main/docs/cli.md): every `engrava` command and option
- [Glossary](https://github.com/sovantica/engrava/blob/main/docs/glossary.md): quick definitions of every Engrava term
- [MindQL](https://github.com/sovantica/engrava/blob/main/docs/mindql.md): Query language syntax and examples
- [Troubleshooting](https://github.com/sovantica/engrava/blob/main/docs/troubleshooting.md): symptom, cause and fix for common errors
- [FAQ](https://github.com/sovantica/engrava/blob/main/docs/faq.md): quick answers (LLM/keys, embeddings-optional, scale, concurrency, backups, ...)
- [Performance & Scaling](https://github.com/sovantica/engrava/blob/main/docs/performance.md): the vector-backend switch, bulk-ingest, and dreaming cost at scale
- [Data Lifecycle & Retention](https://github.com/sovantica/engrava/blob/main/docs/data-lifecycle.md): lifecycle states, TTL, archive-vs-delete, GDPR erasure, disk reclamation
- [Deployment](https://github.com/sovantica/engrava/blob/main/docs/deployment.md): process model, database files on disk, containers, graceful shutdown
- [Concurrency](https://github.com/sovantica/engrava/blob/main/docs/concurrency.md): the WAL single-writer model, busy timeout, and per-service isolation
- [Backup & Recovery](https://github.com/sovantica/engrava/blob/main/docs/backup-and-recovery.md): WAL-safe backups, snapshot vs file copy, restore verification
- [Known Limitations](https://github.com/sovantica/engrava/blob/main/docs/known-limitations.md): Platform notes and constraints

## Development

```bash
make install   # deps + dev extras + local git hooks -- from the primary checkout
make gate      # fast: hooks-active + lint + format check + type check + goldens drift, ~70s
make check     # lint + format check + type check + the full test suite with coverage (unchanged; no hooks-active, no goldens drift)
```

`make install` also wires a `commit-msg` hook that lints the message of the
commit a squash merge creates: including on a local branch that never opens
a pull request, where nothing else does. It refuses to install from a linked
worktree (`core.hooksPath` is shared across all of them). See
[CONTRIBUTING.md](https://github.com/sovantica/engrava/blob/main/CONTRIBUTING.md#git-hooks)
for what it covers and what it does not.

## License

MIT: see [LICENSE](https://github.com/sovantica/engrava/blob/main/LICENSE) for details.
