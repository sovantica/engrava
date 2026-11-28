# Engrava

> The memory database for AI agents.
>
> A queryable memory graph with bi-temporal valid-time predicates - in an in-process Python library over one SQLite file, with no generative-model call in the core write path.

[![CI](https://github.com/sovantica/engrava/actions/workflows/ci.yml/badge.svg)](https://github.com/sovantica/engrava/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/engrava.svg)](https://pypi.org/project/engrava/)
[![Python](https://img.shields.io/pypi/pyversions/engrava.svg)](https://pypi.org/project/engrava/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Give your agent a memory that lasts across sessions: what the user prefers, what was decided, which
facts changed. Engrava keeps it in a SQLite database inside your process, and one `recall()` call
ranks the memories that match.

**Benchmarked in public.** On LongMemEval-S, Engrava 0.7.0 answered 414 of 500 questions correctly
(82.8%), with `gpt-4o-2024-08-06` as reader and judge, the `longmemeval-official` harness and the
official scorer. No generative model ran inside the memory pipeline: its only model in that run
was the embedder. Every published row carries its own audit trail (hypotheses, judge labels and a
checksummed artifact). The run's full label is under [Benchmarks](#benchmarks).

- **[Benchmark results](https://engrava.ai/benchmarks/)**: the live table, every published row with the comparability segment it belongs to.
- **[engrava-benchmark](https://github.com/sovantica/engrava-benchmark)**: the runner. Clone it and reproduce a result against the package from PyPI. MIT.
- **[Documentation](https://docs.engrava.ai/)**: guides, concepts and operations.

## Why Engrava

- **Memory you own.** The whole store is one SQLite database. Open it with any SQLite tool, query
  it with SQL, and back it up WAL-safe
  ([Backup & Recovery](https://github.com/sovantica/engrava/blob/main/docs/backup-and-recovery.md)).
  No service to run, no account, MIT-licensed.
- **Retrieval, not just a vector index.** One call fuses full-text (BM25), vector similarity,
  recency, priority and, opt-in, the graph into one ranked result.
- **A graph, not a flat list.** Thoughts are linked by typed, weighted edges, and a declarative
  query language, MindQL, reads them.
- **Consolidation built in.** Enable Dreaming and call `consolidate()` from your agent loop: it
  clusters related thoughts into reflections and promotes what matters, with no LLM call in its
  built-in path.
- **Facts with a timeline.** Optional valid time: ask what was true at any instant, and invalidate
  a fact without deleting it.
- **Embeddings when you want them.** Keyword search, the graph and MindQL work with no model at
  all. Add a local model, any OpenAI-compatible API, Ollama or HuggingFace for semantic search.
- **Your data stays put.** Engrava runs in your process, and with the default configuration
  storing and recalling memories needs no network access. Network access comes only with what you
  add, such as a remote embedding provider, a model download, your own hooks or a server around the
  library ([Security](https://github.com/sovantica/engrava/blob/main/docs/security.md)).

## Quick Start

### Installation

```bash
pip install engrava
```

The base install is enough for the example below: keyword search, the knowledge graph, MindQL and
Dreaming need no extra.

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

`remember()` stores the text as a thought and returns the stored `ThoughtRecord`; `recall()` runs
the hybrid search and returns the ranked results. From here, link thoughts with
[typed edges](#edge-based-knowledge-graph), query them with [MindQL](#mindql-query-language), or run
the full ingest, dream and search tour in the
[Quick Start guide](https://github.com/sovantica/engrava/blob/main/docs/quickstart.md).

### Optional extras

```bash
pip install 'engrava[vec]'                # sqlite-vec vector search backend
pip install 'engrava[embeddings-local]'   # sentence-transformers embeddings (local model)
pip install 'engrava[embeddings-openai]'  # OpenAI-compatible embeddings API
pip install 'engrava[embeddings-ollama]'  # Ollama local embeddings server
pip install 'engrava[embeddings-hf]'      # HuggingFace Inference API embeddings
```

> **`embeddings-local` is a large download:** installing it pulls `sentence-transformers` and
> `torch`, and the model itself downloads on first use. On Linux x86-64 the PyPI `torch` wheel also
> pulls the NVIDIA CUDA libraries, several gigabytes. No NVIDIA GPU? Install the CPU-only build first
> ([Configuration: No NVIDIA GPU](https://github.com/sovantica/engrava/blob/main/docs/configuration.md#no-nvidia-gpu-install-the-cpu-only-build)),
> or keep the model out of this process with Ollama
> ([Configuration: Quick-start profiles](https://github.com/sovantica/engrava/blob/main/docs/configuration.md#quick-start-profiles)).

### Configuration-Driven Setup

```python
from engrava import SqliteEngravaCore

# from_config opens and OWNS the connection - use it as an async context manager.
async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    # The schema is already applied by from_config.
    thought = await store.get_thought("some-id")
```

See [docs/configuration.md](https://github.com/sovantica/engrava/blob/main/docs/configuration.md) for the full YAML schema.

## Memory for your agent over MCP

Want Engrava as a memory server for your agent? The MCP server ships as its own
package, **`engrava-mcp`**: a native stdio server (no HTTP shim) with read
tools, optional write tools, attachable `engrava://` resources, and guided
prompts, for any MCP client (Claude Desktop, Claude Code, Cursor, Windsurf,
VS Code):

```bash
uvx engrava-mcp        # or: pip install engrava-mcp
```

`pip install engrava-mcp` also installs `engrava` into the same environment, so
you get the `import engrava` library too. Each `engrava-mcp` minor line requires
the same `engrava` minor line: `engrava-mcp` 0.8.x installs `engrava` 0.8.x. See the
[`engrava-mcp` package](https://github.com/sovantica/engrava-mcp) for install,
client configuration, the full tool/resource/prompt reference, and read-only
mode.

## Features

### Edge-Based Knowledge Graph

Link thoughts with typed, weighted edges. Edge types include `ASSOCIATED`,
`DEPENDS_ON`, `DERIVED_FROM`, `CONSOLIDATED_FROM` (created by dreaming), and
`CONTESTED_BY`.

### Hybrid Search

SQLite FTS5 full-text search with BM25-based ranking, embedding search with the built-in NumPy
cosine backend or the optional `sqlite-vec` backend (`pip install 'engrava[vec]'`), recency,
priority and graph connectivity, combined in one ranked call. A signal that is unavailable for a
query (for example, no embeddings) is skipped and its weight is redistributed across the others. See
[Hybrid Search](https://github.com/sovantica/engrava/blob/main/docs/search.md).

Pluggable embedding providers:

| Provider | Extra | Backend |
|----------|-------|---------|
| `SentenceTransformerProvider` | `embeddings-local` | Local model via sentence-transformers |
| `OpenAICompatibleProvider` | `embeddings-openai` | Any OpenAI-compatible API |
| `OllamaProvider` | `embeddings-ollama` | Local Ollama server |
| `HuggingFaceProvider` | `embeddings-hf` | HuggingFace Inference API |
| `CallbackProvider` | *(built-in)* | Custom callable |

### MindQL Query Language

Declarative query language for the thought-graph:

```
FIND thoughts WHERE thought_type = 'OBSERVATION' AND priority = 'P1' LIMIT 10
COUNT thoughts WHERE lifecycle_status = 'ACTIVE'
SELECT thought_id, essence FROM thought WHERE thought_type = 'BELIEF'
```

### Dreaming / Memory Consolidation

Built-in `DreamingExtension` for periodic memory consolidation: scores
thoughts via its default signals (no LLM calls), promotes high-value
entries, and creates **REFLECTION thoughts** by clustering semantically
related thoughts and computing each cluster's centroid embedding through a
deterministic structural function, not an LLM. A custom signal you register with
`DreamingExtension` runs whatever code it contains. Available since 0.3.0.

### Forgetting / Memory Hygiene

**Experimental.** Forgetting has not yet passed a benchmark showing it does not
reduce recall, so enable it on data you can restore.

An **opt-in** loop whose built-in scoring makes no LLM calls: it **archives** cold, low-signal
thoughts (before collection, `restore_thought` returns an archived thought to `ACTIVE`) and, as a
separately opted-in step, garbage-collects them for good once their restore windows have elapsed.
Off by default. See
[`docs/memory-hygiene.md`](https://github.com/sovantica/engrava/blob/main/docs/memory-hygiene.md).

### Valid Time (Bi-temporal)

Besides when a fact was stored, a thought can carry when it is true in the world. Query a fact as
of any instant and `invalidate` it without deleting it. Entirely optional. See
[The Bi-temporal Model](https://github.com/sovantica/engrava/blob/main/docs/bitemporal.md).

### Tamper-Evident Thought/Edge Journal

Opt-in SHA-256 hash-chain journal of thought and edge changes, one config flag to enable. Query it
with `store.journal.get_entries(...)` and validate the chain with `store.verify_journal()`. It
covers thought and edge mutations, not the whole database: see
[`docs/audit-trail.md`](https://github.com/sovantica/engrava/blob/main/docs/audit-trail.md) for
the security model.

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

Core invokes `on_store`, `on_retrieve` and `decay_function`; `on_store` runs after the row is
inserted, and its return value does not rewrite the stored row. See
[Extensions](https://github.com/sovantica/engrava/blob/main/docs/extensions.md).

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

See the [CLI reference](https://github.com/sovantica/engrava/blob/main/docs/cli.md) for every command and option.

## Benchmarks

The 0.7.0 run in full: 414 of 500 correct, 82.8% micro accuracy, on LongMemEval v1
(`longmemeval_s_cleaned`, SHA-256 `d6f21ea9...`), all 500 questions; harness `longmemeval-official`
at engrava-benchmark commit 92854e0; the official LongMemEval scorer at upstream commit 9e0b455;
`gpt-4o-2024-08-06` through the OpenAI API as reader and judge; `text-embedding-3-small` as the
embedder. See
[the row](https://github.com/sovantica/engrava-benchmark/blob/main/results/longmemeval-s/longmemeval-official/engrava/lme-s_engrava_0.7.0_2026-10-03.json)
and [its artifact](https://github.com/sovantica/engrava-benchmark/tree/main/results/longmemeval-s/longmemeval-official/engrava/lme-s_engrava_0.7.0_2026-10-03).
Scores compare only within one segment of the [results table](https://engrava.ai/benchmarks/).

Every published run is Group A (`memory_pipeline_llms: []`): no generative model in the memory
layer's built-in path. That is a property of the default signals and hooks rather than a
measurement; a custom Dreaming signal or Memory Hygiene hook can call one. The package also ships
a synthetic benchmark suite that runs in about five minutes: see
[`docs/benchmarks.md`](https://github.com/sovantica/engrava/blob/main/docs/benchmarks.md).
Questions about a reproduction belong in the Q&A category of
[Discussions](https://github.com/sovantica/engrava/discussions).

## Architecture

- **SQLite** with WAL mode for concurrent reads
- **Frozen Pydantic models**: immutable domain objects, changed via `evolve()`
- **Async-first**: all I/O via `aiosqlite`
- **Hook-based extension**: zero monkey-patching
- **Template method pattern**: subclass `SqliteEngravaCore` for extended schemas
- **No external service required**: the core runs in-process and starts no network listener

## Documentation

Guides, concepts and operations: **[docs.engrava.ai](https://docs.engrava.ai/)**. The full API
reference and the rest of the documentation are in this repository: start at the
[Documentation Index](https://github.com/sovantica/engrava/blob/main/docs/index.md). Good places to
begin:

- [Core Concepts](https://github.com/sovantica/engrava/blob/main/docs/concepts.md): the mental model (thought, edge, reflection, cycle, ...)
- [Quick Start](https://github.com/sovantica/engrava/blob/main/docs/quickstart.md): 5-minute setup guide
- [Building a memory-backed agent](https://github.com/sovantica/engrava/blob/main/docs/guides/agent-memory.md): the end-to-end agent turn loop (ingest, retrieve, generate, consolidate)
- [Migrating from another memory system](https://github.com/sovantica/engrava/blob/main/docs/guides/migrating-from-other-memory.md): concept mapping, porting calls, bulk import
- [Positioning](https://github.com/sovantica/engrava/blob/main/docs/positioning.md): when Engrava is (and isn't) the right tool, and how it compares
- [API Reference](https://github.com/sovantica/engrava/blob/main/docs/api-reference.md): full protocol and class reference
- [Upgrade Guide](https://github.com/sovantica/engrava/blob/main/docs/upgrade.md): compatibility matrix, backups, and troubleshooting
- [Known Limitations](https://github.com/sovantica/engrava/blob/main/docs/known-limitations.md): platform notes and constraints

## Development

```bash
make install   # deps + dev extras + local git hooks -- from the primary checkout
make gate      # fast: hooks-active + lint + format check + type check + goldens drift, ~70s
make check     # lint + format check + type check + the full test suite with coverage (unchanged; no hooks-active, no goldens drift)
```

See [CONTRIBUTING.md](https://github.com/sovantica/engrava/blob/main/CONTRIBUTING.md) for the git
hooks, the workflow and what the gates cover.

## License

MIT: see [LICENSE](https://github.com/sovantica/engrava/blob/main/LICENSE) for details.
