# Quick Start

Get up and running with engrava in 5 minutes.

## Which profile do you want?

Before your first `pip install`, decide whether a machine-learning model
should ever load into your process — the base install itself never pulls
one in.

| If you want... | Install | Cost |
|---|---|---|
| Keyword search only, nothing else to think about | `pip install engrava` | none — semantic search is inert, not degraded |
| Semantic search, model stays out of your process | `pip install 'engrava[embeddings-ollama]'` + a running [Ollama](https://ollama.com) | one extra service to run; no local download |
| Semantic search, offline after first use (only with 2 env vars set) | `pip install 'engrava[embeddings-local]'` | a large one-time download (`sentence-transformers` + `torch`, ~3000+ MB on Linux x86_64, Python 3.11, most of it NVIDIA CUDA libraries; [no GPU?](configuration.md#no-nvidia-gpu-install-the-cpu-only-build)) plus a first-use model download |

Each option ships as a ready-to-copy `engrava.yaml` — see
[Configuration → Quick-start profiles](configuration.md#quick-start-profiles)
for the exact files, what each trades off, and where every number above came
from.

## Installation

Engrava requires Python `>=3.11`; the maintained CI matrix covers Python 3.11,
3.12, 3.13, and 3.14. Its SQLite build must include FTS5 (standard in normal Python
distributions). See [Known Limitations](known-limitations.md#fts5-availability)
for a quick capability check and optional-backend platform notes.

```bash
pip install engrava
```

For vector search and the bundled walkthrough you also need a local
embedding encoder — install the `embeddings-local` extra (the `local`
profile above):

```bash
pip install 'engrava[embeddings-local]'
```

The extra pulls `sentence-transformers` and `torch`, a large one-time
download (~3000+ MB on Linux x86_64 with Python 3.11, most of it NVIDIA
CUDA libraries; see
[Configuration → Quick-start profiles](configuration.md#quick-start-profiles)
for the exact, platform-scoped numbers, and
[Configuration: No NVIDIA GPU](configuration.md#no-nvidia-gpu-install-the-cpu-only-build)
for the CPU-only install), plus a further encoder model
download on first use. The encoder is **not** a language model: it
turns text into a fixed-size vector. There are no API keys, and — once
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set — no network traffic
after the first download (see
[Configuration → `local`](configuration.md#local--sentence-transformers-offline-after-warm-up)
for why those two variables are needed). Engrava's built-in path
does not call any LLM; a custom Dreaming signal or Memory Hygiene hook you
register runs whatever code it contains, including a call to one.

## Run the bundled walkthrough

The repository ships a single-file walkthrough that exercises the
end-to-end ingest → dream → query flow on a small demo dataset:

```bash
python examples/quickstart.py        # 5-minute end-to-end tour
```

`quickstart.py` boots an in-memory store, ingests a handful of
percepts (things the agent learned about the user) plus two
utterances (replies the agent already produced), runs one dreaming
consolidation cycle, and queries via hybrid search. The expected
top result for the shipped query is `My favorite color is teal.`.

### What is dreaming?

Dreaming is engrava's offline consolidation step. Between
interactions the engine reviews the thoughts that have proven
durable — confirmed and revisited over time — and groups related
memories into **REFLECTION** nodes: deterministic, structural
summaries that record which observations were grouped and the
keywords distilled from them. It uses no language model and
touches no network. Dreaming is deliberately conservative: a
brand-new store of one-off facts has nothing to consolidate yet;
REFLECTIONs emerge as memories accumulate and repeat over an
agent's lifetime.

### Self-anchored identity

Every thought carries structured metadata that pins its origin. The
package exposes three small helpers in `engrava.metadata`:

| Helper       | Use for                                              |
|--------------|------------------------------------------------------|
| `percept()`  | Input arriving from outside (user message, document) |
| `utterance()`| The agent's own output sent to the world             |
| `thought()`  | The agent's internal cognition (reflection, plan)    |

```python
from engrava import percept, utterance, thought

percept(source_id="user-42", label="user")
# -> {'perspective': 'percept', 'source': {'is_self': False, 'confidence': 'high', 'id': 'user-42', 'label': 'user'}, 'lang': 'en', 'content_type': 'natural_language'}

utterance()
# -> {'perspective': 'utterance', 'source': {'is_self': True, 'confidence': 'high'}, 'lang': 'en', 'content_type': 'natural_language'}
```

The helpers are pure functions: same arguments always return an equal
dictionary, and the returned value carries no shared state. Callers
who want a different shape are free to pass a literal dictionary
instead — the helpers exist to remove a class of typo-driven shape
mismatches at the call site.

### Seeing dreaming work

Dreaming's effect shows up on a store with accumulated, repeated
memories — not on a handful of one-off facts. To see it on a
representative workload, run the bundled synthetic benchmark:

```bash
python -m engrava.benchmarks.synthetic
```

It builds a multi-conversation corpus, runs consolidation, and
reports the REFLECTION coverage dreaming produces. See
[`benchmarks.md`](benchmarks.md) for how to read the numbers.

## Create a Store

```python
import asyncio
import sys
import aiosqlite
from engrava import SqliteEngravaCore


async def _close_quietly(conn: aiosqlite.Connection) -> None:
    """Close *conn*, reporting rather than raising if the close itself fails.

    ``aiosqlite.Connection.__aexit__`` is an unconditional ``await
    close()``, so a bare ``async with aiosqlite.connect(...)`` would let a
    close failure here replace whatever the block above actually raised.
    Used only from the exception path below -- the ordinary success-path
    close still propagates a genuine failure normally.
    """
    try:
        await conn.close()
    except Exception as exc:  # noqa: BLE001 - deliberately broad: never replace the real error
        print(f"warning: failed to close the database connection: {exc}", file=sys.stderr)


async def main() -> None:
    # SqliteEngravaCore wraps an open aiosqlite connection.
    # Use ":memory:" for experimentation, or a file path to persist.
    conn = await aiosqlite.connect(":memory:")
    try:
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        await store.ensure_schema()
        print("Store ready!")
    except BaseException:
        await _close_quietly(conn)
        raise
    else:
        await conn.close()

asyncio.run(main())
```

> The rest of this page assumes you are inside the `try` block above, so
> `store` and `conn` are in scope. For a configuration-driven alternative,
> use `await SqliteEngravaCore.from_config("engrava.yaml")` (it opens and owns
> the connection for you). A bare `async with aiosqlite.connect(...)` looks
> like a shortcut for the same thing, but its `__aexit__` unconditionally
> calls `close()` — if the block raised, a close failure there replaces the
> real error. See ["Graceful shutdown"](deployment.md#graceful-shutdown) for
> why the explicit `try`/`except`/`else` shape above is what production code
> should use instead.

## Store and search a memory — the short way

`remember()` and `recall()` are the two-call path for getting started: store a
piece of text, then search for it. No IDs to generate, no record to assemble.

```python
await store.remember("User prefers concise answers")
await store.remember("User works in Berlin")

result = await store.recall("what does the user prefer?")
for thought_id, score in result.results:
    record = await store.get_thought(thought_id)
    if record is not None:
        print(f"{record.essence}  (score: {score:.3f})")
```

`remember()` stores the text as a thought (generating its ID for you) and
returns the stored `ThoughtRecord`. `recall()` runs the same hybrid search as
`search_hybrid()` and returns the ranked results.

> **A note on time.** `recall()` can rank recency against either an explicit
> cognitive cycle (`current_cycle=n`), an explicit caller-owned wall-clock
> instant (`recency_now="..."`), or a `cycle_provider` configured on the store.
> A *cycle* is a logical clock **you** own (see
> [Cycle](concepts.md#cycle-the-agent-clock)): increment it once per turn and pass
> it on reads, or configure a provider to supply it when the argument is omitted.
> Passing `recency_now` without an explicit `current_cycle` selects
> transaction-time recency and does not consult a passive cycle provider;
> passing both explicit references is an error. With none of these three
> sources, recency is off and search ranks on the remaining available signals —
> nothing is faked. `remember()` stamps both cycle fields at `0`; when you need
> to set the cycle on a *write*, build a `ThoughtRecord` with `created_cycle=n`
> and call `create_thought()` (shown below).

The rest of this page shows the full-control path: building a `ThoughtRecord`
yourself, linking thoughts with edges, and querying with MindQL. Reach for it
when you need to set fields `remember()` defaults for you (priority, thought
type, metadata, and the cycle clock on writes).

## Add Thoughts

```python
import uuid
from engrava import ThoughtRecord, ThoughtType, Priority, LifecycleStatus

observation = ThoughtRecord(
    thought_id=str(uuid.uuid4()),
    thought_type=ThoughtType.OBSERVATION,
    essence="Python is great for AI agents",
    content="Python's async ecosystem and rich ML libraries make it ideal.",
    priority=Priority.P2,
    lifecycle_status=LifecycleStatus.ACTIVE,
    created_cycle=0,
    updated_cycle=0,
    source="human",
)
stored = await store.create_thought(observation)
print(f"Created thought: {stored.thought_id}")
```

> **About `created_cycle` / `updated_cycle`.** A *cycle* is a consumer-owned
> logical clock — Engrava never advances it for you. `0` is fine for this
> quickstart, but in a real long-running agent you should keep a counter and
> increment it once per turn, using it for these fields (and for `current_cycle`
> in search / consolidation). Otherwise recency can't tell old memories from new
> and dreaming's age gate never opens. See
> [Cycle (the agent clock)](concepts.md#cycle-the-agent-clock).

## Link Thoughts with Edges

```python
from engrava import EdgeRecord, EdgeType

belief = ThoughtRecord(
    thought_id=str(uuid.uuid4()),
    thought_type=ThoughtType.BELIEF,
    essence="SQLite provides zero-config persistence",
    content="WAL mode enables concurrent reads with single-writer safety.",
    priority=Priority.P2,
    lifecycle_status=LifecycleStatus.ACTIVE,
    created_cycle=0,
    updated_cycle=0,
    source="human",
)
await store.create_thought(belief)

edge = await store.create_edge(
    EdgeRecord(
        edge_id=str(uuid.uuid4()),
        from_thought_id=observation.thought_id,
        to_thought_id=belief.thought_id,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.8,
        created_cycle=0,
    )
)
print(f"Linked thoughts via edge: {edge.edge_id}")
```

## Search

### Full-Text Search

```python
# search_fts returns (thought_id, bm25_score) tuples — fetch the record for fields.
for thought_id, score in await store.search_fts("Python AI", top_k=5):
    record = await store.get_thought(thought_id)
    if record is not None:
        print(f"  [{record.priority.value}] {record.essence}  (score={score:.3f})")
```

### Embedding Similarity Search

Use a real embedding provider so similarity is meaningful (this needs the
`embeddings-local` extra; see the [Embeddings guide](guides/embeddings.md) for
all provider options):

```python
from engrava import SentenceTransformerProvider

provider = SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")

# Store an embedding for an existing thought
vector = await provider.embed(observation.content)
await store.store_embedding(
    observation.thought_id, vector, model_name=provider.model_name
)

# Search by similarity — returns (thought_id, score) tuples
for thought_id, score in await store.search_similar(vector, top_k=5):
    record = await store.get_thought(thought_id)
    if record is not None:
        print(f"  {record.essence}  (score: {score:.3f})")
```

> Tip: configure the provider on the store with `auto_embed=True` (or via
> `engrava.yaml`) and Engrava embeds thoughts on write — and embeds your query
> for you in `search_hybrid`, with a positive `vector_weight` (the default) and a
> non-blank query.
> See the [Embeddings guide](guides/embeddings.md).

## Query with MindQL

```python
from engrava import MindQLExecutor, parse

# MindQLExecutor runs against an aiosqlite connection; parse the string first.
executor = MindQLExecutor(conn)

# Find observations
result = await executor.execute(
    parse("FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 10")
)
print(f"Found {len(result.rows)} thoughts")

# Count active thoughts
result = await executor.execute(
    parse("COUNT thoughts WHERE lifecycle_status = 'ACTIVE'")
)
print(f"Active thoughts: {result.count}")
```

## Use the CLI

```bash
# Database info
engrava --db my_thoughts.db info

# Run a MindQL query
engrava --db my_thoughts.db query "FIND thoughts WHERE thought_type = 'OBSERVATION' LIMIT 5"

# Back up your data
engrava --db my_thoughts.db snapshot -o backup.jsonl

# Restore from backup
engrava --db my_thoughts.db restore -i backup.jsonl
```

### Store and search a memory, from a shell

`remember` and `recall` are the CLI's own two-call path — the shell
equivalent of `store.remember()` / `store.recall()` above, for a script,
agent harness, or CI job that has no Python of its own in the loop. `remember`
creates `my_thoughts.db` if it does not exist yet (and says so on stderr);
`recall` never does — it exits `3` naming the path instead of silently
reporting zero hits against a database nobody created.

```bash
$ engrava --db my_thoughts.db remember "User prefers concise answers"
Created database: my_thoughts.db
091aa106-fcc0-45a3-a19b-d335ad05ea45

$ engrava --db my_thoughts.db remember "User works in Berlin" --type OBSERVATION --priority P2
f4620859-3dfa-4f13-8d2e-d35df62dbba4

$ engrava --db my_thoughts.db recall "concise answers"
thought_id                            score               essence
------------------------------------  ------------------  ----------------------------
091aa106-fcc0-45a3-a19b-d335ad05ea45  0.4714285714285715  User prefers concise answers
```

A broader query such as `"what does the user prefer?"` also matches the
second, unrelated thought through the shared word "user" — hybrid search
ranks by relevance, it does not require every query word to appear.

`link` builds the edge the same way `create_edge()` does above, without the
Python:

```bash
$ engrava --db my_thoughts.db link 091aa106-fcc0-45a3-a19b-d335ad05ea45 f4620859-3dfa-4f13-8d2e-d35df62dbba4 --type ASSOCIATED --weight 0.8
b190dc41-9c87-4a66-9291-d70974fd2342
```

All three honour `--config` — a database resolved from `engrava.yaml`'s
`database.path` is opened through `from_config()`, so a configured embedding
provider, hybrid-search weights, and journal settings apply exactly as they
would to a direct library call. See [CLI reference](cli.md#remember) for the
full option list, exit codes, and `--json` schemas.

## Next Steps

Build something next, then reach for the references:

- [Tutorial](tutorial.md) — build a small notes memory end to end (start here)
- [Recipes](recipes/index.md) — copy-paste snippets: store a turn, retrieve context, TTL, dedup, session scoping
- [Building a memory-backed agent](guides/agent-memory.md) — the full agent turn loop
- [Core Concepts](concepts.md) — the mental model (thought, edge, reflection, cycle)
- [Configuration](configuration.md) — YAML-based setup for production use
- [API Reference](api-reference.md) — full class and method reference
- [MindQL](mindql.md) — complete query language reference
- [MCP server (`engrava-mcp`)](https://github.com/sovantica/engrava-mcp) — connect an MCP client (Claude Desktop, Cursor, …) to a store via the standalone server package
- [Troubleshooting](troubleshooting.md) — when something doesn't work as expected
- [FAQ](faq.md) — quick answers to common questions
