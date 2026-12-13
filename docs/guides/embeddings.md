# Embeddings

Engrava's semantic (meaning-based) search is powered by **embeddings**: vector
representations of your thoughts. This guide shows how to wire a real embedding
provider so retrieval actually understands meaning, and how the query side
works.

> **Embeddings are optional.** With no provider configured, search still works
> using the bundled lexical FTS5/BM25 index (provided `fts_weight` is itself
> positive, the default): the vector signal is skipped
> (`HybridSearchResult.backends_used` will not contain `"vector"`) unless you
> pass your own `query_vector` to `search_hybrid` **and `vector_weight` is
> positive**, for thoughts whose vectors you stored with `store_embedding`; at
> `0.0` the explicit vector is neither read nor checked. A provider plus
> `auto_embed=True` (new thoughts are embedded on write) gives semantic
> retrieval without supplying vectors yourself; otherwise store vectors
> yourself with `store_embedding`.
>
> A plain install says so: with no provider, a text search through
> `search_hybrid()` / `recall()` (vector weight above `0`, the default is
> `0.55`) raises one `UserWarning` per process saying the vector arm was
> skipped, and `engrava recall` prints a note line on stderr. Silence it by
> setting `search.default_vector_weight` to `0` (or passing `vector_weight=0`
> to `search_hybrid()`), or configure a provider below. With a provider
> configured but nothing embedded yet (`auto_embed` off and no
> `store_embedding()` or `backfill_embeddings()` yet), a search that finds
> nothing raises a second one-time warning, because the store has no embedding
> rows to compare against. See [Hybrid search](../search.md#graceful-degradation).

## Two things a provider gives you

1. **Ingest-time embedding**: with `auto_embed=True`, Engrava tries to embed a
   thought when it is created and again when its essence or content changes, so it
   becomes findable
   by meaning. When the `essence` is just the leading prefix of `content` (a common
   convention, e.g. `essence = content[:200]`), only `content` is embedded: the
   redundant prefix is dropped so it can't dominate the vector. A genuinely distinct
   `essence` is still embedded alongside `content`. **`restore --re-embed` does not
   apply this dedup**: it always embeds `essence + "\n" + content`, unconditionally.
   For a corpus using the `essence = content[:200]` convention, a re-embedded restore
   is therefore not guaranteed to be vector-identical to the corpus it replaces.
2. **Query-time embedding**: at search time the query must also be a vector.
   `search_hybrid` takes the query *text* and, when a provider is configured,
   **the vector weight is positive** and the text is not blank, embeds it
   **for you** (unless you
   pass an explicit `query_vector`: also only read with a positive vector
   weight). At a `0.0` vector weight the arm is skipped outright and the text
   is never embedded. `search_similar` takes a *vector* directly, so you embed
   the query yourself first. See [The query side](#the-query-side) for both.

The corpus and the query must use **the same model / dimension**: once a store
has embeddings for one model, writing with a different model raises
`EmbeddingModelMismatchError`. For instruction-tuned models the corpus also pins
the `document_prefix` it was built with (see
[Asymmetric prefixes](#asymmetric-prefixes-for-instruction-tuned-models)).

## Wiring a provider

Pass the provider to `open_store`, and turn auto-embed on in the configuration
(the manual `SqliteEngravaCore(conn, embedding_provider=provider, auto_embed=True)`
constructor takes the same two settings):

```python
from engrava import (
    EmbeddingConfig,
    EngravaConfig,
    SentenceTransformerProvider,
    open_store,
)

provider = SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")
# auto_embed lives in the configuration.
config = EngravaConfig(embeddings=EmbeddingConfig(auto_embed=True))
async with open_store("engrava.db", config=config, embedding_provider=provider) as store:
    ...  # thoughts are embedded on write
```

Or declare it in `engrava.yaml` and let `from_config` build it (see the
[`embeddings` section](../configuration.md)):

```yaml
embeddings:
  provider: sentence-transformer
  model: all-MiniLM-L6-v2
  auto_embed: true
```

```python
from engrava import SqliteEngravaCore

async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
    ...   # provider wired from config, auto_embed honoured
```

### When auto-embed fails (the honest boundary)

`create_thought` runs auto-embed **after** inserting the thought row, but
whether that row is durable yet depends on whether this call owns the
outermost transaction. On its own (the common case, no enclosing
`suspend_auto_commit()` window), the insert has already committed, so if the
embedding provider fails (network blip, rate limit, a crashing local model), the
thought is already persisted: it just has no embedding, which means it is
**invisible to vector search** until re-embedded (see [Finding and closing the
gap](#finding-and-closing-the-gap)). Nested inside the caller's
own `suspend_auto_commit()` window, nothing is durable yet: the outermost
window's exit decides: caught and exited cleanly, the row commits; uncaught,
it rolls back with the rest of that window. This is surfaced two ways:

- An `Exception` that escapes the guarded embed call (`provider.embed()` /
  `embed_batch()`, or their role-aware equivalents) is never silent for the
  thought a caller directly created or updated: a `WARNING` naming the
  thought id and the provider error's type is always logged, then the
  provider's own exception propagates (the default behaviour). That guarantee is
  scoped to that one call, not to provider failures in general: a provider
  whose `model_name` property raises (read right after a successful embed,
  to store alongside the vector) skips the logging and typing entirely,
  regardless of `require_embedding` or exception type. A provider that
  raises `asyncio.CancelledError` (or any other `BaseException` that is not
  an `Exception`) from inside the guarded embed call also skips it: it
  propagates directly, with no `WARNING` and without ever becoming
  `EmbeddingGenerationError`. A derived child's own embed failure does not
  reach the originating call at all: under the default derivation
  `on_error="log"` gate, it is logged and derivation continues (a
  `CorruptRecordError`, or a failure that quarantines the connection, still
  propagates).
- Set `require_embedding: true` (YAML), `EmbeddingConfig(require_embedding=True)`
  or `require_embedding=True` (manual constructor)
  to turn that failure into a typed `EmbeddingGenerationError`: the explicit
  fail-fast for operators who would rather the write raise loudly than leave an
  unembedded thought behind. The flag decides the exception *type*, not the
  durability outcome above by itself, but that type *can* affect durability
  when the failure happens nested inside a caller's own
  `suspend_auto_commit()` window, if the caller's own exception handling
  distinguishes the two types: an `except EmbeddingGenerationError` clause
  around the call catches the strict-mode error and lets that window exit
  cleanly (so it commits), while the same clause does not catch the untyped
  provider exception raised by default, which escapes the window and rolls
  it back. A caller that instead catches both types, or neither, sees the
  same outcome regardless of this flag.

A vector the provider returns is checked too. If its length is not the dimension the
store declares (the `sqlite-vec` index's, otherwise the provider's `dimension`), the store
refuses it with `VectorDimensionMismatchError` before writing anything. For `create_thought`,
`update_thought` and `bulk_store` the refusal takes the same two routes as a provider failure: the
`WARNING` and the error itself, or `EmbeddingGenerationError` with the width error as its
cause under `require_embedding`. A create leaves no embedding; an update keeps the embedding the
thought had, which may now be stale.

```python
from engrava import EmbeddingConfig, EmbeddingGenerationError, EngravaConfig, open_store

async def strict_ingest(provider: object, text: str) -> None:
    config = EngravaConfig(
        embeddings=EmbeddingConfig(
            auto_embed=True,
            require_embedding=True,  # embed failure -> EmbeddingGenerationError
        ),
    )
    async with open_store(
        "engrava.db",
        config=config,
        embedding_provider=provider,  # type: ignore[arg-type]
    ) as store:
        try:
            await store.remember(text)
        except EmbeddingGenerationError as exc:
            # The thought exists but is unembedded; decide how to recover.
            print(f"embed failed for {exc.thought_id}")
```

### Finding and closing the gap

`await store.metrics()` reports how much of memory is embedded. Its `embeddings`
section counts the thoughts that should own a vector (`eligible`), those that do
(`embedded`) and those that do not (`missing`), and names the model and vector
width the store recorded (`model_name`, `dimension`). The section is `None` for a
store with no provider and no embedding row. A REFLECTION with `source_type`
`DREAMING` or an outgoing `CONSOLIDATED_FROM` edge is in neither count; every other
thought is, a thought created with `auto_embed=False` included. A thought is
embedded when it owns at least one embedding row for itself, however many.

A rising `missing` can mean that auto-embed has been failing, or that thoughts
were created with `auto_embed=False` or restored with `--skip-embeddings`. It can
also be briefly non-zero while a new thought waits for its first vector.
Close the gap with `backfill_embeddings()`, which embeds exactly those thoughts, oldest first, in
batches, and reports what happened to each:

```python
result = await store.backfill_embeddings(batch_size=64, limit=1000)
print(len(result.embedded), result.failed, result.remaining)
```

The run is idempotent: a thought that has a vector is never embedded again, so a
second run does not repeat what the first embedded. It builds each text and
sends it the way auto-embed does, and each vector goes through `store_embedding`, so the model identity
lock and the width check apply. A failed provider call fails the thoughts of that
batch and the run continues; a vector the store refuses fails that thought only,
and the run continues too. A `CorruptRecordError` the provider or the store
raises by reading a damaged record, a quarantined connection the store call meets and an
error outside those two calls stop the run;
a model name stored in the database that is not the provider's raises
`EmbeddingModelMismatchError` before the first provider call, with nothing written;
`result.failed` maps each failed ID to the name of the error's class, and
`result.remaining` is the `missing` figure after the run. The store needs an
embedding provider, or `backfill_embeddings()` raises `ConfigError`. See the [API
reference](../api-reference.md#embedding-operations) for the details.

### Batch ingest embeds in one call

`bulk_store` persists many thoughts in a single transaction that is
all-or-nothing when it owns that transaction outright (nested inside a
caller's own `suspend_auto_commit()`, a caught failure can still commit the
batch's already-inserted rows; see the [API reference](../api-reference.md))
and, when `auto_embed` is on, embeds the records whose returned id was not already stored before the batch
(or returned earlier in it) in **one** batch provider call, once the insert loop has completed (using the
role-aware `embed_document_batch` when the provider implements `RoleAwareEmbeddingProvider`, else
`embed_batch`); with none to embed, or after an error in the loop, there is no call. Whether that call saves
round trips depends on the provider:
`OllamaProvider` sends the whole batch in one request and retries it when it
fails transiently, `OpenAICompatibleProvider` packs the texts in input order into requests,
counting a text's UTF-8 bytes as tokens, which can be more requests than the API itself needs
(see [its batch limits](#openaicompatibleprovider-openai-or-any-openai-compatible-api))
and retries a request that fails transiently, and
`SentenceTransformerProvider` encodes it in a single model call, but
`HuggingFaceProvider` and `CallbackProvider` implement the batch as a loop that
still calls the underlying API or callback once per text, in order. Cancelling
the awaiting task stops either loop after the request or callback already in
flight; nothing is sent after it. A custom provider
can implement a genuine batch. `get_or_create` and
`upsert_by_hash` are content-hash convenience writes over the same
deduplication: see [the write-API guide](agent-memory.md) and the
[API reference](../api-reference.md).

```python
from engrava import (
    EmbeddingConfig,
    EngravaConfig,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
)

async def batch_ingest(provider: object, texts: list[str]) -> None:
    config = EngravaConfig(embeddings=EmbeddingConfig(auto_embed=True))
    async with open_store(
        "engrava.db",
        config=config,
        embedding_provider=provider,  # type: ignore[arg-type]
    ) as store:
        thoughts = [
            ThoughtRecord(
                thought_id=f"t-{i}",
                thought_type=ThoughtType.OBSERVATION,
                essence=t[:200],
                content=t,
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source="batch",
            )
            for i, t in enumerate(texts)
        ]
        # One transaction, one commit, and one batch embedding call for the rows it embeds.
        await store.bulk_store(thoughts)
```

## Providers

Every provider implements the same async interface (`await provider.embed(text)`
returns a `list[float]`), so they're interchangeable. Pick by where you want the
model to run.

**Who closes a provider.** A store closes the provider it built from `embeddings:`
configuration, and only that one. A provider you construct and pass in is yours to
close: the three remote providers (`OpenAICompatibleProvider`, `OllamaProvider`
and `HuggingFaceProvider`) have an idempotent `await provider.aclose()` that releases
the client they built. The first two close their HTTP client; `HuggingFaceProvider`
has no connection of its own to close. The provider can be used again afterwards: it
builds a new client when it next needs one. See
[Deployment: Graceful shutdown](../deployment.md#graceful-shutdown).

**Timeouts.** The `timeout` argument of `OpenAICompatibleProvider` and `OllamaProvider`
is an `httpx` timeout that applies to each phase of a request on its own (connect,
read, write and pool), and the read timeout restarts with every chunk received.
It is not a deadline for a whole call, so a response that keeps trickling in is not
cut off by it. `HuggingFaceProvider` passes `timeout` to `InferenceClient`. The defaults
are `60.0` seconds for `OpenAICompatibleProvider`, `120.0` for
`OllamaProvider` and `120.0` for `HuggingFaceProvider`; `None` waits without a bound.
These are Python arguments, not `engrava.yaml` keys, like `max_attempts`.

### `SentenceTransformerProvider`: local model (no API, no network)

Runs a sentence-transformers model on your machine. Requires the
`embeddings-local` extra (pulls `sentence-transformers` + `torch`).

```bash
pip install "engrava[embeddings-local]"
```

Without an NVIDIA GPU, install the CPU build of `torch` first; see
[Configuration: No NVIDIA GPU](../configuration.md#no-nvidia-gpu-install-the-cpu-only-build)
for the exact command.

```python
from engrava import SentenceTransformerProvider

provider = SentenceTransformerProvider(
    model_name="all-MiniLM-L6-v2",   # default: all-MiniLM-L12-v2
    device="cpu",                    # or "cuda"
    batch_size=32,
)
```

No API key, and no network after the first model download once
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set (see
[Configuration: `local`](../configuration.md#local-sentence-transformers-offline-after-warm-up)
for why those two variables are needed). Best default for self-hosting.

On load, this provider raises the model's `max_seq_length` to the architecture's
true maximum when the shipped checkpoint reports a conservatively-low value: the
bundled `all-MiniLM-L12-v2`, for instance, ships `128` while its backbone supports
`512`. Without this, the tail of any longer thought would be silently truncated
before encoding. The value is read from the model, not hard-coded, so a model that
already reports its real maximum is left unchanged.

### `OpenAICompatibleProvider`: OpenAI or any OpenAI-compatible API

Calls an OpenAI-style `/embeddings` endpoint. Requires the `embeddings-openai`
extra (pulls `httpx`).

```bash
pip install "engrava[embeddings-openai]"
```

```python
import os
from engrava import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(
    model_name="text-embedding-3-small",   # this is the default
    base_url="https://api.openai.com/v1",  # default; point at any compatible API
    api_key=os.environ["OPENAI_API_KEY"],  # or omit - falls back to $OPENAI_API_KEY
)
```

`api_key` defaults to the `OPENAI_API_KEY` environment variable when omitted.
Set `base_url` to target a compatible gateway (Azure OpenAI, a local proxy, etc.).

**Automatic retry on transient failures.** This provider retries a request with
linear backoff (`base_retry_delay_s * attempt`, not exponential, despite how
this is sometimes described) when the endpoint reports a transient failure: a read
timeout or network blip, or a transient HTTP status (`408`, `409`, `425`, `429`,
`500`, `502`, `503`, `504`), so a short outage is absorbed instead of failing your
ingest. Non-transient statuses (`400`, `401`, `403`, `404`) surface immediately
with no retry, and a transient failure that persists across every attempt is still
raised (the call never loops forever). Two keyword-only knobs tune it:
`max_attempts` (default `3`) and `base_retry_delay_s` (default `1.0`); the defaults
leave the success path at a single request, so existing callers see no change.
`OllamaProvider` retries in exactly the same way and takes the same two knobs;
`HuggingFaceProvider` does not retry. A transport failure that persists across every
attempt is raised as a `RuntimeError` chained to the `httpx` exception.

```python
provider = OpenAICompatibleProvider(
    model_name="text-embedding-3-small",
    max_attempts=5,           # up to 5 tries on transient failures
    base_retry_delay_s=0.5,   # linear backoff starting at 0.5s (attempt 2 waits 1.0s, ...)
)
```

**Batch limits.** The API accepts at most 2,048 inputs and 300,000 tokens in one
request, so a longer `embed_batch` (a `bulk_store` of long texts, or
`backfill_embeddings()`) is split into consecutive requests that each stay inside
both limits, and the vectors come back in input order. Each request is retried on
its own, and an empty batch sends nothing. Two keyword-only knobs set the limits:
`max_inputs_per_request` (default `2048`) and `max_tokens_per_request` (default
`300000`); each must be at least `1`. To stay under the token limit without a
tokenizer, a text counts as its UTF-8 byte length. A byte-level tokenizer never
produces more tokens than a text has bytes, so a request built that way cannot go
over, but it is cut earlier than needed: about four times as often for ordinary
English text. That costs a few more requests, not more tokens. A single text over the token limit is
sent in a request of its own and the API's own error surfaces.

### `OllamaProvider`: local Ollama server

Calls a running [Ollama](https://ollama.com) instance. Requires the
`embeddings-ollama` extra (pulls `httpx`); no API key.

```bash
pip install "engrava[embeddings-ollama]"
```

```python
from engrava import OllamaProvider

provider = OllamaProvider(
    model_name="nomic-embed-text",          # default
    base_url="http://localhost:11434",      # default Ollama address
)
```

**Automatic retry and timeout.** `OllamaProvider` retries a request that fails
transiently exactly as `OpenAICompatibleProvider` does: the same transport errors,
the same HTTP statuses, the same linear backoff, with `max_attempts` (default `3`)
and `base_retry_delay_s` (default `1.0`). A server that is down therefore fails
after the two delays, about 3 seconds, instead of at once, and a transport
failure that persists across every attempt is a `RuntimeError` chained to the
`httpx` exception rather than the `httpx` exception itself. The `timeout` argument
(default `120.0` seconds) is an `httpx` phase timeout, as described under
[Providers](#providers).

### `HuggingFaceProvider`: HuggingFace Inference API

Calls the HuggingFace Inference API. Requires the `embeddings-hf` extra (pulls
`huggingface_hub`).

```bash
pip install "engrava[embeddings-hf]"
```

```python
import os
from engrava import HuggingFaceProvider

provider = HuggingFaceProvider(
    model_name="sentence-transformers/all-MiniLM-L12-v2",  # default
    api_key=os.environ["HF_TOKEN"],   # or omit - falls back to $HF_TOKEN
)
```

`api_key` defaults to the `HF_TOKEN` environment variable when omitted.

`timeout` is passed to `InferenceClient` and defaults to 120 seconds (`timeout=`; `None`
for no bound). If the inference request times out, `HuggingFaceProvider` propagates the
exception raised by `huggingface_hub`. This provider does not retry. For a
model named by id, `huggingface_hub` may look the model up first; Engrava does not
pass `timeout` to that lookup. Pass an endpoint URL as `model_name` to skip the lookup. See
[Known limitations](../known-limitations.md#huggingface-timeout-and-the-model-lookup).

### `CallbackProvider`: bring your own embedding function

Wrap any function `str -> list[float]`. Built-in (no extra). Use it for a custom
model, a cached lookup, or testing.

```python
from engrava import CallbackProvider

provider = CallbackProvider(
    callback=my_embed_fn,   # str -> list[float]
    dimension=384,          # the length your callback returns
    model_name="my-model",
)
```

> Do **not** ship a placeholder like `lambda text: [0.1] * 384`: a constant
> vector makes every thought identical, so similarity is meaningless. Use a real
> model (the providers above) or a genuine embedding function.

## The query side

The two search methods handle the query vector differently: `search_hybrid`
takes the query **text**, `search_similar` takes a query **vector**.

**`search_hybrid(query_text, query_vector=None, ...)`**: pass the query text.
When an embedding provider is configured **and `vector_weight` is positive,
the default**, Engrava embeds non-blank text for you if you don't supply a
`query_vector`; pass one explicitly only to override. A `vector_weight` of
`0.0` skips the vector arm outright: neither the provider nor an explicit
`query_vector` is consulted.

```python
# Provider configured → the query text is embedded for you:
result = await store.search_hybrid("trips to Japan", top_k=5, current_cycle=cycle)

# Or override with a vector you already have:
query_vec = await provider.embed("trips to Japan")
result = await store.search_hybrid("trips to Japan", query_vector=query_vec, top_k=5)
```

If **no** provider is configured **and** you pass no `query_vector` (or
`vector_weight` is `0.0` regardless of either), `search_hybrid` skips the
vector signal and falls back to the lexical (FTS5/BM25) signal, still useful,
just keyword-based rather than semantic: **provided `fts_weight` is itself
positive, the default.** With neither arm left (both weights `0.0`, or one
`0.0` and the other unavailable too), the call falls back to the query-less
window instead (see [search.md](../search.md#graceful-degradation)), which
does not match the query.

**`search_similar(query_vector, ...)`**: takes a ready vector as its first,
required argument. It does not accept query text, so there is nothing for it to
auto-embed: you must embed the query yourself first.

```python
query_vec = await provider.embed("trips to Japan")   # required - no auto-embed here
result = await store.search_similar(query_vec, top_k=5)
```

## Asymmetric prefixes for instruction-tuned models

Some embedding models are **instruction-tuned**: they were trained with a
mandatory role instruction on every input: typically `"query: "` on a search
query and `"passage: "` (or `"search_document: "`) on a stored document. Running
such a model without those instructions leaves noticeable retrieval quality on
the table. This family includes E5, BGE, GTE, and Ollama's `nomic-embed-text`.

`SentenceTransformerProvider`, `OllamaProvider`, and `HuggingFaceProvider` accept
an optional, keyword-only `query_prefix` / `document_prefix` for exactly this.
The document prefix is applied on every document-embed path (ingest auto-embed
and configured `restore --re-embed`, in direct or service mode); the query
prefix on every query-embed path (`search_hybrid`, `recall`, and reflection
search).

```python
provider = SentenceTransformerProvider(
    model_name="intfloat/e5-base-v2",
    query_prefix="query: ",
    document_prefix="passage: ",
)
```

Or in `engrava.yaml`:

```yaml
embeddings:
  provider: sentence-transformer
  model: intfloat/e5-base-v2
  query_prefix: "query: "
  document_prefix: "passage: "
  auto_embed: true
```

A few rules make this safe to adopt incrementally:

- **Opt-in and default-off.** Both prefixes default to empty. An empty prefix is a
  literal passthrough (the text is embedded exactly as given, with no separator
  or whitespace added), so a store with no prefixes configured (and every symmetric
  model, including OpenAI) embeds exactly the text it is given. Nothing to
  migrate.
- **The symmetric OpenAI provider ignores prefixes entirely.** `OpenAICompatibleProvider`
  has no prefix parameters; a `query_prefix` / `document_prefix` in config is simply
  not passed to it.
- **Changing `document_prefix` requires a deliberate re-embed.** The document prefix
  is part of the corpus identity: change it and every stored vector would change.
  Turning it on, changing it, or turning it off on a store that already holds vectors raises
  `EmbeddingModelMismatchError`: Engrava never silently re-embeds. Re-embed on
  purpose by restoring a snapshot with `--re-embed` and `--config` (which applies
  the top-level provider in direct mode, or a per-service override before the
  top-level fallback), or start a fresh store. Use a fresh target or `--clear`
  when the target already contains embeddings. If the database has a persisted
  sqlite-vec index, restore drops it transactionally and the next configured
  open rebuilds it from `embedding`; keep the `engrava[vec]` extra installed for
  that reset.
- **Changing `query_prefix` alone does *not* re-embed anything**: it does not touch
  stored vectors. But the corpus records the query prefix it was built to pair with,
  so querying with a *divergent* query prefix raises `EmbeddingQueryPrefixMismatchError`
  loudly at search time rather than silently degrading ranking, but only when the
  query is actually embedded (a positive `vector_weight`, a non-blank query and no
  explicit `query_vector`); at `vector_weight=0.0` the query is never embedded, so this
  check never runs. The fix is to restore
  the matching query prefix (or deliberately re-embed with a new document prefix).
- **Prefixes count toward the context window.** A configured prefix is prepended
  before encoding, so a long document whose text *plus* prefix exceeds the model's
  `max_seq_length` truncates exactly as an unprefixed over-length input would: there
  is no special reservation for the prefix.

## Choosing a model and dimension

- **Keep one model per store.** The query and corpus vectors must come from the
  same model; switching models on an existing store requires a deliberate
  migration. The CLI can re-embed while restoring a snapshot with a configured
  top-level or per-service provider; see [CLI restore](../cli.md#restore).
- **Dimension follows the model.** Local/HF providers infer it from the model;
  `CallbackProvider` requires you to declare `dimension` to match what your
  callback returns. For the `sqlite-vec` vector backend, set
  `extensions.vector.dimension` in config to match.
- **The `sqlite-vec` dimension must equal the provider's.** The `vec0` index is built with
  `extensions.vector.dimension` (default 384). If the provider declares another `dimension`,
  opening the store (`from_config`, `open_store` or `EngravaManager`) raises `ConfigError`
  naming both values, before anything is written. The `numpy` backend ignores that setting,
  so it is not checked. Whatever the backend, a vector of another length is refused when it
  is written, with `VectorDimensionMismatchError`. A provider that learns its dimension from
  its first embedding (the built-in Ollama, OpenAI-compatible and Hugging Face providers when
  built without `dimension`, as they are from YAML) declares none at open, so it is checked at
  the first write, not at open.

## Config-driven equivalents

Each provider has a `provider:` name for `engrava.yaml`, resolved by
`resolve_embedding_provider(config.embeddings)`:

| `provider:` value | Class | Extra |
|---|---|---|
| `sentence-transformer` | `SentenceTransformerProvider` | `embeddings-local` |
| `openai-compatible` | `OpenAICompatibleProvider` | `embeddings-openai` |
| `ollama` | `OllamaProvider` | `embeddings-ollama` |
| `huggingface` | `HuggingFaceProvider` | `embeddings-hf` |

`CallbackProvider` takes a Python callable, so it's wired in code (via the
`embedding_provider=` constructor argument), not YAML.

## Next

- [Configuration](../configuration.md): the `embeddings` YAML section.
- [Hybrid Search](../search.md): how the vector signal fuses with the others.
- [Building a memory-backed agent](agent-memory.md): embeddings in the agent loop.
