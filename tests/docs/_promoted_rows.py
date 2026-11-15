"""The registry of documentation blocks that are exercised in their own subprocess.

Each row is a ``PromotedBlock`` (see ``tests/docs/_promoted_blocks.py`` for the rule a
row follows and for the runner). A block leaves ``COMPILE_ONLY`` in
``test_docs_examples_coverage.py`` only by getting a row here, and a row is never
registered for a block that is also compile-only or behaviour-asserted.

A row's ``prelude`` runs in the same namespace as the block, before it. Where a block
prints a result its comment promises, the prelude captures what the block prints (see
``_CAPTURE_PRINT``) so the checks can assert it. The helpers below import what they use
inside their own bodies, so they never bind a name the block is expected to import
itself.
"""

from __future__ import annotations

from tests.docs._promoted_blocks import PromotedBlock, Shape

#: A configuration file that points a store at ``engrava.db`` in the working directory.
_YAML = "database:\n  path: engrava.db\n"

#: Helpers for building a thought and for checking that a store's connection is closed.
_HELPERS = """
def make_thought(thought_id, content, **fields):
    from engrava import LifecycleStatus, Priority, ThoughtRecord, ThoughtType

    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=fields.pop("thought_type", ThoughtType.OBSERVATION),
        essence=content[:200],
        content=content,
        priority=fields.pop("priority", Priority.P2),
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="docs",
        **fields,
    )


async def assert_closed(store):
    try:
        await store.get_thought("closed-check")
    except ValueError:
        return
    raise AssertionError("the store's connection is still open")
"""

#: Records what the block prints, as the tuple of arguments of each call, in ``printed``.
_CAPTURE_PRINT = """
printed = []


def print(*args, **kwargs):
    printed.append(args)
"""

#: A deterministic embedding function, ``str -> list[float]`` of the given dimension (64 by
#: default), standing in for the ``my_embed_fn`` callback the pages leave to the reader.
_EMBED_FN = """
def embed_fn(text, dimension=64):
    import hashlib
    import math

    values = []
    counter = 0
    while len(values) < dimension:
        digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
        values.extend((byte / 255.0) * 2 - 1 for byte in digest)
        counter += 1
    values = values[:dimension]
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]
"""

#: Before the first ``async with`` over a ``{target}`` ends cleanly, runs the row's own
#: ``exercise`` coroutine function on the object that block opened, while its connections
#: are still open, and records that it ran in ``exercised``. A row uses this where the
#: block opens the store and then does nothing with it: the assertions then hold for the
#: wiring the documentation itself wrote, not for a second store the row opens with the
#: same arguments. The row defines ``exercise`` (a coroutine function of one argument) in
#: its prelude, and its checks assert ``exercised`` so a block that never opens the
#: object fails.
_EXERCISE_BEFORE_CLOSE = """
import sys

exercised = []
_original_aexit = {target}.__aexit__


async def _aexit_that_exercises(self, *exc_info):
    if exercised or exc_info[0] is not None:
        return await _original_aexit(self, *exc_info)
    exercised.append(self)
    try:
        await exercise(self)
    except BaseException:
        await _original_aexit(self, *sys.exc_info())
        raise
    return await _original_aexit(self, *exc_info)


{target}.__aexit__ = _aexit_that_exercises
"""


#: Right after the first ``async with`` over a ``SqliteEngravaCore`` has opened it, and before
#: anything in the block's body runs, calls the row's own ``inspect_on_open`` coroutine
#: function on that store and records it in ``opened``. A row uses this for what the open
#: itself is documented to do (create and back-fill an index, say), so that it is observed
#: on the block's own store at the moment of the open, not after the block, or the row, has
#: done anything that could produce it. The row defines ``inspect_on_open`` in its prelude.
_INSPECT_AFTER_OPEN = """
from engrava import SqliteEngravaCore

opened = []
_original_aenter = SqliteEngravaCore.__aenter__


async def _aenter_that_inspects(self):
    entered = await _original_aenter(self)
    if not opened:
        opened.append(self)
        await inspect_on_open(self)
    return entered


SqliteEngravaCore.__aenter__ = _aenter_that_inspects
"""


#: Records, right after ``SqliteEngravaCore.__aexit__`` returns and before anything the block
#: does next, whether that exit closed the store's connection: ``closed_at_exit`` holds one
#: ``True`` or ``False`` per exit. A block that closes the store again afterwards cannot hide an
#: exit that left the connection open.
_RECORD_CLOSED_AT_EXIT = """
closed_at_exit = []
_original_aexit = SqliteEngravaCore.__aexit__


async def _aexit_then_record(self, *exc_info):
    result = await _original_aexit(self, *exc_info)
    try:
        await self.get_thought("closed-check")
    except ValueError:
        closed_at_exit.append(True)
    else:
        closed_at_exit.append(False)
    return result


SqliteEngravaCore.__aexit__ = _aexit_then_record
"""


#: Records, in ``events``, each ``SqliteEngravaCore.close`` and each
#: ``aiosqlite.Connection.close`` a block makes, in order, so a row can check that a manual
#: store is closed before its connection.
_RECORD_CLOSE_ORDER = """
import aiosqlite

from engrava import SqliteEngravaCore

events = []
_store_close = SqliteEngravaCore.close
_connection_close = aiosqlite.Connection.close


async def _recording_store_close(self):
    events.append("store.close")
    return await _store_close(self)


async def _recording_connection_close(self):
    events.append("connection.close")
    return await _connection_close(self)


SqliteEngravaCore.close = _recording_store_close
aiosqlite.Connection.close = _recording_connection_close
"""


def _exercise_before_close(target: str) -> str:
    """Return the prelude that runs ``exercise`` on the first ``target`` a block closes."""
    return f"from engrava import {target}\n" + _EXERCISE_BEFORE_CLOSE.replace("{target}", target)


#: Replaces the local model: ``SentenceTransformerProvider`` reports a 384-dimension
#: embedding and ``embed`` returns a deterministic vector instead of encoding with a model,
#: and each call is recorded, with the provider it was made on, in ``embedded_by``. The
#: replacement is on the class, so whichever provider the store ends up with is the one
#: recorded, and the row can tell the block's own provider from any other.
_STUB_SENTENCE_TRANSFORMER = """
from engrava import SentenceTransformerProvider

embedded_by = []


async def _stub_embed(self, text):
    embedded_by.append((self, text))
    return embed_fn(text, 384)


SentenceTransformerProvider.embed = _stub_embed
SentenceTransformerProvider.dimension = property(lambda self: 384)
"""

#: Builds a journaled database with two writes, then alters one journal entry on disk.
_TAMPERED_JOURNAL = """
import sqlite3

from engrava import SqliteEngravaCore

async with await SqliteEngravaCore.from_config("engrava.yaml") as seed:
    await seed.create_thought(make_thought("j1", "First write."))
    await seed.create_thought(make_thought("j2", "Second write."))
database = sqlite3.connect("engrava.db")
database.execute("UPDATE journal_entry SET target_id = 'tampered' WHERE sequence_number = 1")
database.commit()
database.close()
"""

#: A provider that records its ``embed_batch`` calls, and a SQL trace on the store the block opens
#: that the row inspects, after the block, for the transaction the block's ``bulk_store`` made.
_COUNTING_PROVIDER_AND_TRACE = """
import re


class CountingProvider:
    dimension = 64
    model_name = "demo"

    def __init__(self):
        self.batches = []

    async def embed(self, text):
        return embed_fn(text)

    async def embed_batch(self, texts):
        self.batches.append(list(texts))
        return [embed_fn(text) for text in texts]


statements = []


async def inspect_on_open(store):
    await store._db.set_trace_callback(statements.append)


def positions(sql, *prefixes):
    return [i for i, text in enumerate(sql) if text.startswith(prefixes)]


async def exercise(store):
    await store._db.set_trace_callback(None)
    sql = [re.sub(r"\\s+", " ", statement).strip().upper() for statement in statements]
    begins = positions(sql, "BEGIN")
    commits = positions(sql, "COMMIT", "END")
    rollbacks = [i for i in positions(sql, "ROLLBACK") if " TO " not in sql[i]]
    writes = positions(sql, "INSERT INTO THOUGHT (", "INSERT INTO EMBEDDING (")
    assert writes, ("the block's bulk_store wrote nothing the trace saw", statements)
    assert len(begins) == 1 and len(commits) == 1 and not rollbacks, (
        "bulk_store was documented as one transaction and one commit",
        {"begins": begins, "commits": commits, "rollbacks": rollbacks},
    )
    assert begins[0] < writes[0] and writes[-1] < commits[0], (
        "the one transaction did not enclose every thought and embedding write",
        {"begin": begins[0], "writes": (writes[0], writes[-1]), "commit": commits[0]},
    )
"""

#: Seeds two embeddings into a database that has no vector index (the existing database the
#: page migrates), then defines what to observe on the store the block opens: that its backend is
#: the sqlite-vec one and that the index already holds every seeded vector.
_SEEDED_WITHOUT_INDEX = """
import sqlite3

from engrava import open_store

query_vector = embed_fn("dark mode", 384)
# The default configuration has no vector index: this is the existing database to migrate.
async with open_store("engrava.db") as seeding:
    for thought_id, text in (("near", "dark mode"), ("far", "an unrelated sentence")):
        await seeding.create_thought(make_thought(thought_id, text))
        await seeding.store_embedding(thought_id, embed_fn(text, 384), model_name="demo")
seeded = sqlite3.connect("engrava.db")
tables = seeded.execute("SELECT name FROM sqlite_master WHERE name = 'embedding_vec'").fetchall()
assert tables == [], "the seeded database must start without a vector index"
seeded.close()


async def rowids(store, table):
    cursor = await store._db.execute(f"SELECT rowid FROM {table}")
    return sorted(row[0] for row in await cursor.fetchall())


async def inspect_on_open(store):
    from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend

    backend = store._vector_backend
    assert isinstance(backend, SqliteVecSearchBackend), (
        "the store the block opened has no sqlite-vec backend",
        backend,
    )
    assert backend.dimension == 384, backend.dimension
    stored = await rowids(store, "embedding")
    indexed = await rowids(store, "embedding_vec")
    assert len(stored) == 2, stored
    assert indexed == stored, (
        "the open did not back-fill every existing embedding into the index",
        indexed,
        stored,
    )
"""

_ROWS_README_AND_STORES: tuple[PromotedBlock, ...] = (
    PromotedBlock(
        path="README.md",
        anchor='from_config("engrava.yaml") as store:',
        digest="8e9a87d099f5e62d",
        shape=Shape.EXERCISED,
        covers=(
            "opens the configured store, reads an unknown id as None (the schema was applied "
            "by from_config), and finds the connection closed on exit"
        ),
        prelude=_HELPERS,
        checks="""
import sqlite3

assert thought is None
await assert_closed(store)
assert sqlite3.connect("engrava.db").execute("SELECT count(*) FROM thought").fetchone() == (0,)
""",
        files={"engrava.yaml": _YAML},
    ),
    PromotedBlock(
        path="README.md",
        anchor="class MyHooks(DefaultEngravaHooks):",
        digest="ae03efef23bbff92",
        shape=Shape.EXERCISED,
        covers=(
            "invokes on_store through the store after a write and decay_function through an "
            "enabled hygiene pass, and checks MyHooks satisfies the hooks protocol"
        ),
        prelude=_HELPERS,
        checks="""
import datetime

import aiosqlite

from engrava import (
    EngravaHooksProtocol,
    HygienePolicyConfig,
    Priority,
    SqliteEngravaCore,
)

calls = []


class Spy(MyHooks):
    async def on_store(self, thought):
        calls.append(("on_store", thought.thought_id))
        return await super().on_store(thought)

    async def decay_function(self, thought, elapsed_cycles):
        multiplier = await super().decay_function(thought, elapsed_cycles)
        calls.append(("decay_function", thought.thought_id, elapsed_cycles, multiplier))
        return multiplier


assert isinstance(MyHooks(), EngravaHooksProtocol)
conn = await aiosqlite.connect(":memory:")
conn.row_factory = aiosqlite.Row
store = SqliteEngravaCore(
    conn,
    hooks=Spy(),
    hygiene_policy=HygienePolicyConfig(enabled=True),
    access_tracking_enabled=True,
)
await store.ensure_schema()
created = await store.create_thought(
    make_thought("h1", "A thought the hooks observe.", priority=Priority.P3)
)
assert calls == [("on_store", "h1")], calls
# Memory Hygiene consults decay_function only once the pool has a usage signal.
await store.get_thought("h1")
await store.get_thought("h1")
await store.run_hygiene(
    current_cycle=1000, now=datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)
)
assert ("decay_function", "h1", 1000, 1.0) in calls, calls
await conn.close()
""",
    ),
    PromotedBlock(
        path="README.md",
        anchor="EngravaManager(data_dir=Path(",
        digest="0e2f0b4a6aa88790",
        shape=Shape.EXERCISED,
        covers=(
            "writes to the block's own first store before its manager closes and shows the "
            "block's own second store cannot see it, then that leaving the manager closed "
            "both connections and left one file each"
        ),
        prelude=_HELPERS
        + """
async def exercise(manager):
    await agent_a.create_thought(make_thought("only-in-a", "Written to agent-a."))
    assert await agent_a.count_thoughts() == 1
    assert await agent_b.count_thoughts() == 0
    assert await agent_b.get_thought("only-in-a") is None
"""
        + _exercise_before_close("EngravaManager"),
        checks="""
from pathlib import Path

assert len(exercised) == 1
await assert_closed(agent_a)
await assert_closed(agent_b)
assert sorted(p.name for p in Path("data").iterdir()) == ["agent-a.db", "agent-b.db"]
""",
    ),
    PromotedBlock(
        path="docs/api-reference.md",
        anchor="schema already applied by from_config",
        digest="a422ecea460e93c8",
        shape=Shape.EXERCISED,
        covers=(
            "builds a store over a caller-owned connection, closes the store and then that "
            "connection, and builds a config-driven store; the caller-owned connection and the "
            "owned one are both closed on exit, and from_config applied the schema"
        ),
        prelude=_HELPERS + _RECORD_CLOSE_ORDER,
        checks="""
import sqlite3

assert events[:2] == ["store.close", "connection.close"], events
try:
    await conn.execute("SELECT 1")
except ValueError:
    pass
else:
    raise AssertionError("the caller-owned connection is still open after the block")
await assert_closed(store)
assert sqlite3.connect("engrava.db").execute("SELECT count(*) FROM thought").fetchone() == (0,)
""",
        files={"engrava.yaml": _YAML},
    ),
    PromotedBlock(
        path="docs/api-reference.md",
        anchor='open_read_only("memory.db")',
        digest="9b5b544c6d8a157f",
        shape=Shape.EXERCISED,
        covers=(
            "writes through open_store, reads the same file through open_read_only and gets "
            "the stored thought back; the view refuses a write"
        ),
        prelude=_HELPERS,
        checks="""
from engrava import ReadOnlyEngrava, ReadOnlyViolationError, open_read_only

# The block's own view: the refusal is a guard that raises before any connection is used,
# so it holds on the view the block opened even after its async with has ended.
assert isinstance(view, ReadOnlyEngrava)
await assert_closed(store)
try:
    await view.remember("Not allowed.")
except ReadOnlyViolationError:
    pass
else:
    raise AssertionError("the block's read-only view accepted a write")
assert len(result.results) == 1
async with open_read_only("memory.db") as view:
    found = await view.get_thought(result.results[0][0])
    assert found.content == "The harbour opens at six."
    try:
        await view.remember("Not allowed.")
    except ReadOnlyViolationError:
        pass
    else:
        raise AssertionError("the read-only view accepted a write")
""",
    ),
    PromotedBlock(
        path="docs/api-reference.md",
        anchor="await mgr.list_services()",
        digest="2d74f049dc86fe2e",
        shape=Shape.EXERCISED,
        covers=(
            "lists the new service, finds its database still on disk after the first manager "
            "closed, and finds it gone after delete_service"
        ),
        prelude=_HELPERS
        + _CAPTURE_PRINT
        + """
from pathlib import Path

from engrava import EngravaManager

remained = []
_delete_service = EngravaManager.delete_service


async def recording_delete_service(self, service_name):
    remained.append(Path("data", f"{service_name}.db").is_file())
    return await _delete_service(self, service_name)


EngravaManager.delete_service = recording_delete_service
""",
        checks="""
assert printed == [(["my-service"],)], printed
assert remained == [True], remained
assert not Path("data", "my-service.db").exists()
await assert_closed(store)
""",
    ),
)

_ROWS_ERRORS_HOOKS_JOURNAL_CONFIG: tuple[PromotedBlock, ...] = (
    PromotedBlock(
        path="docs/error-handling.md",
        anchor="async def replace_and_reconcile",
        digest="147a86a05b904264",
        shape=Shape.EXERCISED,
        covers=(
            "calls replace_and_reconcile on a healthy store (same store back, existing source "
            "reconciled, missing source not), and on a store that raises "
            "ConnectionQuarantinedError (old store closed, replacement opened from config, "
            "durable state read, source reconciled on the replacement)"
        ),
        prelude=_HELPERS,
        checks="""
from engrava import ConnectionQuarantinedError, SqliteEngravaCore

derived = []
_derive_existing = SqliteEngravaCore.derive_existing


async def recording_derive_existing(self, thought_id):
    derived.append(thought_id)
    return await _derive_existing(self, thought_id)


SqliteEngravaCore.derive_existing = recording_derive_existing

store = await SqliteEngravaCore.from_config("engrava.yaml")
await store.create_thought(make_thought("q1", "A source thought."))
assert await replace_and_reconcile(store, "engrava.yaml", "q1") is store
assert derived == ["q1"], derived
assert await replace_and_reconcile(store, "engrava.yaml", "no-such-id") is store
assert derived == ["q1"], derived
await store.close()


class QuarantinedStore:
    closed = False

    async def get_thought(self, thought_id):
        raise ConnectionQuarantinedError("an unwind could not settle")

    async def close(self):
        self.closed = True


quarantined = QuarantinedStore()
replacement = await replace_and_reconcile(quarantined, "engrava.yaml", "q1")
assert quarantined.closed
assert isinstance(replacement, SqliteEngravaCore)
assert (await replacement.get_thought("q1")).content == "A source thought."
assert derived == ["q1", "q1"], derived
await replacement.close()
""",
        files={"engrava.yaml": _YAML},
    ),
    PromotedBlock(
        path="docs/extension-hooks.md",
        anchor='hooks_class="engrava.extensions.structural_split.StructuralSplitProducer",',
        digest="46e9d5de9b191e49",
        shape=Shape.EXERCISED,
        covers=(
            "stores a three-paragraph thought through the store the block opened, before it "
            "closes, and asserts three derived children, each linked to the source by a "
            "DERIVED_FROM edge"
        ),
        prelude=_HELPERS
        + """
from engrava import EdgeType

paragraphs = ["Paragraph one.", "Paragraph two.", "Paragraph three."]


async def exercise(store):
    await store.create_thought(make_thought("src", "\\n\\n".join(paragraphs)))
    assert await store.count_thoughts() == 4
    edges = await store.list_edges(edge_type=EdgeType.DERIVED_FROM)
    assert len(edges) == 3, edges
    assert {edge.to_thought_id for edge in edges} == {"src"}, edges
    children = [await store.get_thought(edge.from_thought_id) for edge in edges]
    assert sorted(child.content for child in children) == sorted(paragraphs)
"""
        + _exercise_before_close("SqliteEngravaCore"),
        checks="""
assert len(exercised) == 1
await assert_closed(store)
""",
    ),
    PromotedBlock(
        path="docs/extension-hooks.md",
        anchor="class SentenceSplitter(DefaultEngravaHooks):",
        digest="d776ca5593870495",
        shape=Shape.EXERCISED,
        covers=(
            "plugs SentenceSplitter into a store with derive gates on, stores a three-sentence "
            "thought and asserts one OBSERVATION/P3 child per sentence with a DERIVED_FROM edge, "
            "and that the class satisfies the producer protocol"
        ),
        prelude=_HELPERS,
        checks="""
import aiosqlite

from engrava import (
    DerivedRecordProducerProtocol,
    DeriveGates,
    EdgeType,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)

assert isinstance(SentenceSplitter(), DerivedRecordProducerProtocol)
conn = await aiosqlite.connect(":memory:")
conn.row_factory = aiosqlite.Row
store = SqliteEngravaCore(
    conn, hooks=SentenceSplitter(), derive_gates=DeriveGates(enabled=True)
)
await store.ensure_schema()
await store.create_thought(make_thought("src", "One. Two. Three."))
edges = await store.list_edges(edge_type=EdgeType.DERIVED_FROM)
assert len(edges) == 3, edges
assert {edge.to_thought_id for edge in edges} == {"src"}
children = [await store.get_thought(edge.from_thought_id) for edge in edges]
assert sorted(child.content for child in children) == ["One", "Three", "Two"]
assert {child.thought_type for child in children} == {ThoughtType.OBSERVATION}
assert {child.priority for child in children} == {Priority.P3}
await conn.close()
""",
    ),
    PromotedBlock(
        path="docs/audit-trail.md",
        anchor="journaling is active",
        digest="cd937c5a25cf8a01",
        shape=Shape.EXERCISED,
        covers=(
            "the block's own assert shows the store it opens from the YAML journals; the row "
            "then shows, on a store reopened from that YAML, that a write lands one valid "
            "journal entry, and that a store configured without the journal has none"
        ),
        prelude=_HELPERS,
        checks="""
from engrava import SqliteEngravaCore

await assert_closed(store)
async with await SqliteEngravaCore.from_config("engrava.yaml") as journaled:
    await journaled.create_thought(make_thought("j1", "A journaled write."))
    assert len(await journaled.journal.get_entries()) == 1
    assert (await journaled.verify_journal()).valid
async with await SqliteEngravaCore.from_config("plain.yaml") as plain:
    assert plain.journal is None
""",
        files={
            "engrava.yaml": 'database:\n  path: "./engrava.db"\n\njournal:\n  enabled: true\n',
            "plain.yaml": 'database:\n  path: "./plain.db"\n',
        },
    ),
    PromotedBlock(
        path="docs/audit-trail.md",
        anchor='open_store("engrava.db", config=config)',
        digest="af29acfb2c6c8248",
        shape=Shape.EXERCISED,
        covers=(
            "the block's own assert shows the store it opens with its configuration object "
            "journals; the row then reopens with that object to show a write lands one valid "
            "journal entry, and that a store opened without the configuration has no journal"
        ),
        prelude=_HELPERS,
        checks="""
from engrava import open_store

async with open_store("engrava.db", config=config) as journaled:
    await journaled.create_thought(make_thought("j1", "A journaled write."))
    assert len(await journaled.journal.get_entries()) == 1
    assert (await journaled.verify_journal()).valid
async with open_store("plain.db") as plain:
    assert plain.journal is None
""",
    ),
    PromotedBlock(
        path="docs/audit-trail.md",
        anchor="JournalIntegrityError as exc",
        digest="6df912af8ddca21a",
        shape=Shape.EXERCISED,
        covers=(
            "opens with verify_on_open over a journal tampered on disk and asserts the except "
            "branch ran and reported the first broken sequence"
        ),
        prelude=_HELPERS + _CAPTURE_PRINT + _TAMPERED_JOURNAL,
        checks="""
assert len(printed) == 1, printed
assert printed[0][0].startswith("broken at sequence 1: "), printed
""",
        files={
            "engrava.yaml": (
                "database:\n  path: engrava.db\njournal:\n  enabled: true\n  verify_on_open: true\n"
            ),
        },
    ),
    PromotedBlock(
        path="docs/audit-trail.md",
        anchor="ensure_ascii=True",
        digest="218d31beb1b211b3",
        shape=Shape.EXERCISED,
        covers=(
            "the block's own asserts show the written-out preimage, its SHA-256 and the library's "
            "compute_entry_hash agree; the row then shows that a changed column, text moved across "
            "two fields, and an empty target_id or parent_hash each change the hash, and that the "
            "older hash gives one value to the two spellings of a moved boundary"
        ),
        checks="""
fields = dict(
    sequence_number=1,
    entry_id="0b1f5e0a-7c4d-4a53-9a30-2f6f4f7d8c11",
    mutation_type="INSERT_THOUGHT",
    target_id="t1|part",
    delta_text='{"after":{"essence":"a"},"before":null}',
    parent_hash=None,
    created_at="2026-01-01T00:00:00+00:00",
)
assert JournalWriter.compute_entry_hash(**fields) == digest
for column, value in (
    ("entry_id", "forged"),
    ("created_at", "1999-01-01T00:00:00+00:00"),
    ("delta_text", '{"after": {"essence": "a"}, "before": null}'),
    ("target_id", ""),
    ("parent_hash", ""),
):
    assert JournalWriter.compute_entry_hash(**dict(fields, **{column: value})) != digest, column
moved = dict(fields, mutation_type="INSERT_THOUGHT|t1", target_id="part")
assert JournalWriter.compute_entry_hash(**moved) != digest
delta = {"before": None, "after": {"essence": "a"}}
assert JournalWriter.compute_hash(
    1, "INSERT_THOUGHT", "t1|part", delta, None
) == JournalWriter.compute_hash(1, "INSERT_THOUGHT|t1", "part", delta, None)
""",
    ),
    PromotedBlock(
        path="docs/concurrency.md",
        anchor="PRAGMA busy_timeout",
        digest="dead7f65889441f8",
        shape=Shape.EXERCISED,
        covers=(
            "checks the connection reports the raised busy timeout, that the store built over "
            "it writes and reads, and that closing the connection closes the store"
        ),
        prelude=_HELPERS,
        checks="""
cursor = await conn.execute("PRAGMA busy_timeout")
assert (await cursor.fetchone())[0] == 15000
await store.create_thought(make_thought("b1", "Written over the tuned connection."))
assert (await store.get_thought("b1")).content == "Written over the tuned connection."
await conn.close()
await assert_closed(store)
""",
    ),
    PromotedBlock(
        path="docs/concurrency.md",
        anchor='get_store("tenant_a")',
        digest="5a8b86d5c37f7f43",
        shape=Shape.EXERCISED,
        covers=(
            "writes to the block's own first tenant before its manager closes and shows the "
            "block's own second tenant cannot see it; one database file each, both closed "
            "when the manager exits"
        ),
        prelude=_HELPERS
        + """
async def exercise(manager):
    await store_a.create_thought(make_thought("only-a", "Written to tenant_a."))
    assert await store_a.count_thoughts() == 1
    assert await store_b.count_thoughts() == 0
    assert await store_b.get_thought("only-a") is None
"""
        + _exercise_before_close("EngravaManager"),
        checks="""
from pathlib import Path

assert len(exercised) == 1
assert sorted(p.name for p in Path("data").glob("*.db")) == ["tenant_a.db", "tenant_b.db"]
assert store_a is not store_b
await assert_closed(store_a)
await assert_closed(store_b)
""",
        files={"engrava.yaml": _YAML + "services:\n  data_dir: ./data\n"},
    ),
    PromotedBlock(
        path="docs/configuration.md",
        anchor='get_thought("abc")',
        digest="211299ea40318130",
        shape=Shape.EXERCISED,
        covers=(
            "loads the configuration, opens the store it describes, reads an unknown id as "
            "None, and finds the connection closed on exit"
        ),
        prelude=_HELPERS,
        checks="""
assert thought is None
assert str(config.database_path) == "engrava.db"
await assert_closed(store)
""",
        files={"engrava.yaml": _YAML},
    ),
    PromotedBlock(
        path="docs/configuration.md",
        anchor="resolve_embedding_provider(config.embeddings)",
        digest="c8518ba002b5cbaf",
        shape=Shape.EXERCISED,
        covers=(
            "resolves the configured Ollama provider from config.embeddings without any "
            "request and checks its class and model name"
        ),
        checks="""
from engrava import OllamaProvider

assert isinstance(provider, OllamaProvider)
assert provider.model_name == "nomic-embed-text"
""",
        files={
            "engrava.yaml": (
                _YAML
                + "embeddings:\n  provider: ollama\n  model: nomic-embed-text\n"
                + "  base_url: http://ollama.invalid\n"
            ),
        },
    ),
    PromotedBlock(
        path="docs/configuration.md",
        anchor='get_store("main")',
        digest="985510e5307c6be5",
        shape=Shape.EXERCISED,
        covers=(
            "opens the main service from the services configuration, which creates its "
            "database file and closes it when the manager exits"
        ),
        prelude=_HELPERS,
        checks="""
from pathlib import Path

assert Path("data", "main.db").is_file()
await assert_closed(store)
""",
        files={"engrava.yaml": _YAML + "services:\n  data_dir: ./data\n"},
    ),
)

_ROWS_LIFECYCLE_HOOKS_EMBEDDINGS: tuple[PromotedBlock, ...] = (
    PromotedBlock(
        path="docs/deployment.md",
        anchor="Hold this store for the lifetime",
        digest="1f5f5322af3593f7",
        shape=Shape.EXERCISED,
        covers=(
            "calls main() with a run_app that writes through the store it is handed, and "
            "checks the write persisted and the store is closed once main returns"
        ),
        prelude=_HELPERS
        + """
received = []


async def run_app(store):
    received.append(store)
    await store.create_thought(make_thought("app-1", "Written while the app runs."))
    assert await store.count_thoughts() == 1
""",
        checks="""
import sqlite3

await main()
assert len(received) == 1
await assert_closed(received[0])
assert sqlite3.connect("engrava.db").execute("SELECT count(*) FROM thought").fetchone() == (1,)
""",
        files={"engrava.yaml": _YAML},
    ),
    PromotedBlock(
        path="docs/deployment.md",
        anchor="connection closed here",
        digest="be5d47a92be5b39e",
        shape=Shape.EXERCISED,
        covers=(
            "leaving the async with closes the owned connection, and the explicit "
            "store.close() that follows it is accepted a second time"
        ),
        prelude="from engrava import SqliteEngravaCore\n" + _HELPERS + _RECORD_CLOSED_AT_EXIT,
        checks="""
assert closed_at_exit == [True]
await store.close()
""",
        files={"engrava.yaml": _YAML},
    ),
    PromotedBlock(
        path="docs/deployment.md",
        anchor="async def close_store_then_connection",
        digest="331f0e67027eee41",
        shape=Shape.EXERCISED,
        covers=(
            "runs run_with_manual_connection on its success path and, with the try body made to "
            "fail, on its except path: the store is closed and then the connection, once each; "
            "when the store's close raises ConnectionQuarantinedError or is cancelled the "
            "connection is not closed, on both paths; when it raises any other Exception the "
            "connection is closed and the error still propagates (the body's own error from "
            "the except path, with the close error reported); a failing connection close is "
            "reported, not raised, on the except path; after a cancellation the store's close "
            "is called once more, and the connection is closed or left by the same rule, the "
            "cancellation propagating in every case, even when closing the connection fails"
        ),
        prelude=_CAPTURE_PRINT
        + _RECORD_CLOSE_ORDER
        + """
import aiosqlite

opened = []
_connect = aiosqlite.connect


def recording_connect(*args, **kwargs):
    connection = _connect(*args, **kwargs)
    opened.append(connection)
    return connection


aiosqlite.connect = recording_connect
""",
        checks="""
import asyncio
from pathlib import Path

from engrava import ConnectionQuarantinedError, CorruptRecordError, SqliteEngravaCore

recorded_store_close = SqliteEngravaCore.close
recorded_connection_close = aiosqlite.Connection.close
recorded_ensure_schema = SqliteEngravaCore.ensure_schema


async def is_closed(connection):
    try:
        await connection.execute("SELECT 1")
    except ValueError:
        return True
    return False


async def run_and_catch():
    del events[:]
    del printed[:]
    try:
        await run_with_manual_connection()
    except BaseException as error:
        return error
    return None


async def release(connection):
    # What the block must leave alone is closed here, once, by the row.
    await _connection_close(connection)


damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
quarantined = ConnectionQuarantinedError("the physical close is still running")


async def work_fails(self):
    raise RuntimeError("the work failed")


def close_that(*outcomes):
    queue = list(outcomes)

    async def patched(self):
        outcome = queue.pop(0)
        if outcome is None:
            return await recorded_store_close(self)
        raise outcome

    return patched


async def quarantined_close(self):
    raise quarantined


async def cancelled_close(self):
    raise asyncio.CancelledError()


async def damaged_close(self):
    raise damaged


async def failing_connection_close(self):
    raise OSError("close failed")


# Success path: the store is closed, then the connection, once each.
assert await run_and_catch() is None
assert events == ["store.close", "connection.close"], events
assert len(opened) == 1 and await is_closed(opened[-1])
assert Path("engrava.db").is_file()

# Failure path: the same order, and the body's own error is the one that propagates.
SqliteEngravaCore.ensure_schema = work_fails
error = await run_and_catch()
assert isinstance(error, RuntimeError) and str(error) == "the work failed", error
assert events == ["store.close", "connection.close"], events
assert await is_closed(opened[-1])
assert printed == [], printed

# The store's close raises ConnectionQuarantinedError: on the failure path the body's error
# still propagates, with the close error reported; on the success path the typed error
# propagates. Neither closes the connection, which is left to quarantine's own close.
SqliteEngravaCore.close = quarantined_close
error = await run_and_catch()
assert isinstance(error, RuntimeError) and str(error) == "the work failed", error
assert events == [] and not await is_closed(opened[-1])
assert len(printed) == 1 and "failed to close the store or its connection" in printed[0][0]
assert "the physical close is still running" in printed[0][0], printed
await release(opened[-1])
SqliteEngravaCore.ensure_schema = recorded_ensure_schema
error = await run_and_catch()
assert isinstance(error, ConnectionQuarantinedError), error
assert events == [] and not await is_closed(opened[-1])
await release(opened[-1])

# A cancellation of the store's close that repeats on the retry propagates, and the connection
# is left open: nothing says a close of it is not still running.
SqliteEngravaCore.close = cancelled_close
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == [] and not await is_closed(opened[-1])
await release(opened[-1])
SqliteEngravaCore.ensure_schema = work_fails
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == [] and not await is_closed(opened[-1])
await release(opened[-1])

# A cancellation of the store's close, then a retry: the connection is closed or left by the
# rule above, and the cancellation is what propagates, on both paths.
SqliteEngravaCore.close = close_that(asyncio.CancelledError(), None)
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == ["store.close", "connection.close"], events
assert await is_closed(opened[-1])
SqliteEngravaCore.ensure_schema = recorded_ensure_schema
SqliteEngravaCore.close = close_that(asyncio.CancelledError(), None)
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == ["store.close", "connection.close"], events
assert await is_closed(opened[-1])
SqliteEngravaCore.close = close_that(asyncio.CancelledError(), quarantined)
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == [] and not await is_closed(opened[-1])
await release(opened[-1])
SqliteEngravaCore.close = close_that(asyncio.CancelledError(), damaged)
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == ["connection.close"], events
assert await is_closed(opened[-1])
SqliteEngravaCore.close = close_that(asyncio.CancelledError(), None)
aiosqlite.Connection.close = failing_connection_close
error = await run_and_catch()
assert isinstance(error, asyncio.CancelledError), error
assert events == ["store.close"], events
aiosqlite.Connection.close = recorded_connection_close
await release(opened[-1])

# Any other Exception from the store's close comes after its wait has finished: the connection
# is closed, then the error propagates (the success path) or is reported (the failure path,
# where the body's own error is the one to see).
SqliteEngravaCore.ensure_schema = work_fails
SqliteEngravaCore.close = damaged_close
error = await run_and_catch()
assert isinstance(error, RuntimeError) and str(error) == "the work failed", error
assert events == ["connection.close"], events
assert await is_closed(opened[-1])
assert len(printed) == 1 and str(damaged) in printed[0][0], printed
SqliteEngravaCore.ensure_schema = recorded_ensure_schema
error = await run_and_catch()
assert error is damaged, error
assert events == ["connection.close"], events
assert await is_closed(opened[-1])
assert printed == [], printed

# A failing connection close on the failure path is reported and never replaces the body's error.
SqliteEngravaCore.close = recorded_store_close
SqliteEngravaCore.ensure_schema = work_fails
aiosqlite.Connection.close = failing_connection_close
error = await run_and_catch()
assert isinstance(error, RuntimeError) and str(error) == "the work failed", error
assert events == ["store.close"], events
assert len(printed) == 1 and "failed to close the store or its connection" in printed[0][0]
aiosqlite.Connection.close = recorded_connection_close
await release(opened[-1])
assert len(opened) == 14, len(opened)
""",
    ),
    PromotedBlock(
        path="docs/extensions.md",
        anchor="on_store / on_retrieve now run during CRUD",
        digest="2855861194b4f776",
        shape=Shape.EXERCISED,
        covers=(
            "runs CRUD inside the block's own store, right after its ensure_schema while its "
            "connection is open, asserts on_store and on_retrieve fire and decay_function "
            "does not (the store has no hygiene policy, so run_hygiene refuses), and asserts "
            "the block closes the store and then its connection"
        ),
        prelude=_HELPERS
        + _RECORD_CLOSE_ORDER
        + """
from engrava import DefaultEngravaHooks, SqliteEngravaCore

calls = []


class MyHooks(DefaultEngravaHooks):
    async def on_store(self, thought):
        calls.append(("on_store", thought.thought_id))
        return thought

    async def on_retrieve(self, thought):
        calls.append(("on_retrieve", thought.thought_id))
        return thought

    async def decay_function(self, thought, elapsed_cycles):
        calls.append(("decay_function", thought.thought_id))
        return 1.0


# The block closes its connection right after its schema is applied, so the CRUD that
# fires the hooks runs here: right after the block's store has applied its schema.
_ensure_schema = SqliteEngravaCore.ensure_schema


async def ensure_schema_then_exercise(self):
    await _ensure_schema(self)
    await self.create_thought(make_thought("hook-1", "A thought that fires the hooks."))
    await self.get_thought("hook-1")
    await self.list_thoughts()
    try:
        await self.run_hygiene(current_cycle=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("run_hygiene ran on a store with no hygiene policy")


SqliteEngravaCore.ensure_schema = ensure_schema_then_exercise
""",
        checks="""
from pathlib import Path

assert calls == [
    ("on_store", "hook-1"),
    ("on_retrieve", "hook-1"),
    ("on_retrieve", "hook-1"),
], calls
assert Path("my.db").is_file()
assert events == ["store.close", "connection.close"], events
try:
    await conn.execute("SELECT 1")
except ValueError:
    pass
else:
    raise AssertionError("the block's connection is still open after the block")
""",
    ),
    PromotedBlock(
        path="docs/extensions.md",
        anchor="mindql_extensions=[],",
        digest="9eda729e9879086f",
        shape=Shape.CONSTRUCTION_ONLY,
        covers="constructs the ExtensionManifest with every documented argument (no store opened)",
        prelude="""
from engrava import DefaultEngravaHooks


class MyHooks(DefaultEngravaHooks):
    pass
""",
        checks="""
assert manifest.name == "my-engrava-plugin"
assert manifest.hooks_class is MyHooks
assert len(manifest.schema_migrations) == 2
""",
        files={
            "migrations/001_initial.sql": "CREATE TABLE plugin_a (id INTEGER PRIMARY KEY);\n",
            "migrations/002_add_tags.sql": "CREATE TABLE plugin_b (id INTEGER PRIMARY KEY);\n",
        },
    ),
    PromotedBlock(
        path="docs/extensions.md",
        anchor="package_root override (test fixtures)",
        digest="51b966f8b743518f",
        shape=Shape.CONSTRUCTION_ONLY,
        covers=(
            "constructs the ExtensionManifest in each of the three documented forms, the "
            "last with package_root next to the running script"
        ),
        prelude="""
from engrava import DefaultEngravaHooks


class MyHooks(DefaultEngravaHooks):
    pass
""",
        checks="""
from pathlib import Path

assert manifest.package_root == Path(__file__).parent
assert manifest.hooks_class is MyHooks
""",
        files={"migrations/001_initial.sql": "CREATE TABLE plugin_a (id INTEGER PRIMARY KEY);\n"},
    ),
    PromotedBlock(
        path="docs/extensions.md",
        anchor="class ExtendedStore(SqliteEngravaCore)",
        digest="411120fa249b5417",
        shape=Shape.EXERCISED,
        covers=(
            "builds an ExtendedStore, writes and reads a thought, and asserts the block's "
            "_row_to_thought override ran on the read and returned the base mapping's record"
        ),
        prelude=_HELPERS,
        checks="""
import aiosqlite

from engrava import ThoughtRecord

mapped = []
_row_to_thought = ExtendedStore._row_to_thought


def recording_row_to_thought(self, row):
    thought = _row_to_thought(self, row)
    mapped.append(thought.thought_id)
    return thought


ExtendedStore._row_to_thought = recording_row_to_thought
conn = await aiosqlite.connect(":memory:")
conn.row_factory = aiosqlite.Row
store = ExtendedStore(conn)
await store.ensure_schema()
await store.create_thought(make_thought("x1", "Read through the override."))
thought = await store.get_thought("x1")
assert isinstance(thought, ThoughtRecord)
assert thought.content == "Read through the override."
assert mapped == ["x1"], mapped
await conn.close()
""",
    ),
    PromotedBlock(
        path="docs/guides/agent-memory.md",
        anchor='open_store("agent-memory.db"',
        digest="6ea706533896a715",
        shape=Shape.EXERCISED,
        covers=(
            "writes a thought through the store the block opened, before it closes, and "
            "asserts the block's callback embedded it on write under the block's provider "
            "name and dimension; the block's connection is closed when it ends; the file "
            "keeps the thought and its embedding across opens"
        ),
        prelude=_HELPERS
        + _EMBED_FN
        + """
callback_texts = []


def my_embed_fn(text):
    callback_texts.append(text)
    return embed_fn(text)


async def exercise(store):
    await store.create_thought(make_thought("m1", "Embedded on write."))
    assert any("Embedded on write." in text for text in callback_texts), (
        "the block's callback was never asked to embed the write",
        callback_texts,
    )
    record = await store.get_embedding("m1")
    assert record is not None, "the store the block opened did not embed on write"
    assert (record.model_name, record.dimension) == ("demo", 64)
"""
        + _exercise_before_close("SqliteEngravaCore"),
        checks="""
from pathlib import Path

from engrava import open_store

assert len(exercised) == 1
await assert_closed(store)
assert provider.dimension == 64
assert provider.model_name == "demo"
assert Path("agent-memory.db").is_file()
async with open_store("agent-memory.db") as reopened:
    assert (await reopened.get_thought("m1")).content == "Embedded on write."
    assert await reopened.get_embedding("m1") is not None
""",
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor='SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")\n# auto_embed lives',
        digest="24a879feed147e76",
        shape=Shape.EXERCISED,
        covers=(
            "writes a thought through the store the block opened, before it closes, and "
            "asserts the block's own provider embedded it and a 384-dimension embedding is "
            "stored under its model name; the model itself is replaced by a stub (class "
            "level, so the block's provider is the one called), so nothing is loaded"
        ),
        prelude=_HELPERS
        + _EMBED_FN
        + _STUB_SENTENCE_TRANSFORMER
        + """
async def exercise(store):
    await store.create_thought(make_thought("t1", "Embedded on write."))
    assert embedded_by == [(provider, "Embedded on write.")], (
        "the block's provider was not the one asked to embed the write",
        embedded_by,
    )
    record = await store.get_embedding("t1")
    assert record is not None, "the store the block opened did not embed on write"
    assert (record.model_name, record.dimension) == ("all-MiniLM-L6-v2", 384)
"""
        + _exercise_before_close("SqliteEngravaCore"),
        checks="""
assert len(exercised) == 1
await assert_closed(store)
""",
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="provider wired from config, auto_embed honoured",
        digest="03f048ec76af66de",
        shape=Shape.EXERCISED,
        covers=(
            "writes a thought through the store the block opened from the configuration, "
            "before it closes, and asserts a provider built from the configuration embedded "
            "it and the embedding is stored under the configured model; the configuration's "
            "embeddings section is the one the page's YAML block shows, and the model is "
            "replaced by a stub, so nothing is loaded"
        ),
        prelude=_HELPERS
        + _EMBED_FN
        + _STUB_SENTENCE_TRANSFORMER
        + """
from engrava import SentenceTransformerProvider


async def exercise(store):
    await store.create_thought(make_thought("t1", "Embedded through the config."))
    assert len(embedded_by) == 1, ("the configured provider did not embed the write", embedded_by)
    who, text = embedded_by[0]
    assert isinstance(who, SentenceTransformerProvider)
    assert (who.model_name, text) == ("all-MiniLM-L6-v2", "Embedded through the config.")
    record = await store.get_embedding("t1")
    assert record is not None, "the store the block opened did not embed on write"
    assert (record.model_name, record.dimension) == ("all-MiniLM-L6-v2", 384)
"""
        + _exercise_before_close("SqliteEngravaCore"),
        checks="""
assert len(exercised) == 1
await assert_closed(store)
""",
        files={
            "engrava.yaml": (
                _YAML
                + "embeddings:\n  provider: sentence-transformer\n  model: all-MiniLM-L6-v2\n"
                + "  auto_embed: true\n"
            ),
        },
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="async def strict_ingest",
        digest="d3e3604ae948c24d",
        shape=Shape.EXERCISED,
        covers=(
            "calls strict_ingest with a working provider (silent, embedding stored) and a "
            "failing one (prints 'embed failed for <id>', the thought exists unembedded)"
        ),
        prelude=_HELPERS
        + _EMBED_FN
        + _CAPTURE_PRINT
        + """
class WorkingProvider:
    dimension = 64
    model_name = "demo"

    async def embed(self, text):
        return embed_fn(text)

    async def embed_batch(self, texts):
        return [embed_fn(text) for text in texts]


class FailingProvider(WorkingProvider):
    async def embed(self, text):
        raise RuntimeError("the embedding service is down")

    async def embed_batch(self, texts):
        raise RuntimeError("the embedding service is down")
""",
        checks="""
import sqlite3

await strict_ingest(WorkingProvider(), "A thought that embeds.")
assert printed == [], printed
await strict_ingest(FailingProvider(), "A thought that cannot embed.")
database = sqlite3.connect("engrava.db")
unembedded = database.execute(
    "SELECT thought_id, content FROM thought "
    "WHERE thought_id NOT IN (SELECT owner_id FROM embedding)"
).fetchall()
assert [content for _, content in unembedded] == ["A thought that cannot embed."], unembedded
assert printed == [(f"embed failed for {unembedded[0][0]}",)], printed
assert database.execute("SELECT count(*) FROM embedding").fetchone() == (1,)
database.close()
""",
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="async def batch_ingest",
        digest="a1e8826c0287a91e",
        shape=Shape.EXERCISED,
        covers=(
            "calls batch_ingest with three texts and asserts, on the store the block opened, "
            "that its bulk_store call ran as one transaction with one commit that enclosed "
            "every thought and embedding write (a SQL trace on that store's connection), "
            "that the provider saw one embed_batch call for the whole list, and that three "
            "rows and three embeddings arrived"
        ),
        prelude=_HELPERS
        + _EMBED_FN
        + _COUNTING_PROVIDER_AND_TRACE
        + _INSPECT_AFTER_OPEN
        + _exercise_before_close("SqliteEngravaCore"),
        checks="""
import sqlite3

provider = CountingProvider()
await batch_ingest(provider, ["alpha", "beta", "gamma"])
assert len(opened) == 1 and len(exercised) == 1
assert provider.batches == [["alpha", "beta", "gamma"]], provider.batches
database = sqlite3.connect("engrava.db")
assert database.execute("SELECT count(*) FROM thought").fetchone() == (3,)
assert database.execute("SELECT count(*) FROM embedding").fetchone() == (3,)
database.close()
""",
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="batch_size=32,",
        digest="f8cdac81df1dd0c6",
        shape=Shape.EXERCISED,
        covers=(
            "constructs the local provider with the documented arguments without loading a "
            "model, and checks its model name and the default model its comment names"
        ),
        checks="""
assert provider.model_name == "all-MiniLM-L6-v2"
assert SentenceTransformerProvider().model_name == "all-MiniLM-L12-v2"
""",
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="point at any compatible API",
        digest="2be91c77e559cdae",
        shape=Shape.CONSTRUCTION_ONLY,
        covers=(
            "constructs the provider with the documented arguments and a dummy key from the "
            "environment, and checks the two values the block's comments call the default; "
            "no request is made and none is claimed"
        ),
        checks="""
default = OpenAICompatibleProvider()
assert provider.model_name == default.model_name == "text-embedding-3-small"
assert provider._base_url == default._base_url == "https://api.openai.com/v1"
""",
        env={"OPENAI_API_KEY": "sk-docs-not-a-real-key"},
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="base_retry_delay_s=0.5,",
        digest="abe3da5132df757a",
        shape=Shape.CONSTRUCTION_ONLY,
        covers=(
            "constructs the provider with max_attempts and base_retry_delay_s, the documented "
            "retry keywords, and checks the values the block sets and the defaults the page "
            "states for them; no request is made and none is claimed"
        ),
        prelude="from engrava import OpenAICompatibleProvider\n",
        checks="""
assert provider.model_name == "text-embedding-3-small"
assert (provider._max_attempts, provider._base_retry_delay_s) == (5, 0.5)
default = OpenAICompatibleProvider()
assert (default._max_attempts, default._base_retry_delay_s) == (3, 1.0)
""",
        env={"OPENAI_API_KEY": "sk-docs-not-a-real-key"},
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="default Ollama address",
        digest="8ee36dd7563c287b",
        shape=Shape.CONSTRUCTION_ONLY,
        covers=(
            "constructs the Ollama provider with the documented arguments and checks the two "
            "values the block's comments call the default; no request is made and none is "
            "claimed"
        ),
        checks="""
from engrava import OllamaProvider

assert isinstance(provider, OllamaProvider)
default = OllamaProvider()
assert provider.model_name == default.model_name == "nomic-embed-text"
assert provider._base_url == default._base_url == "http://localhost:11434"
""",
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="HuggingFaceProvider(",
        digest="f6f675a16d01ebbf",
        shape=Shape.CONSTRUCTION_ONLY,
        covers=(
            "constructs the hosted provider with the documented arguments and a dummy token "
            "from the environment, and checks the model the block's comment calls the "
            "default; no request is made and none is claimed"
        ),
        checks="""
assert provider.model_name == HuggingFaceProvider().model_name
assert provider.model_name == "sentence-transformers/all-MiniLM-L12-v2"
""",
        env={"HF_TOKEN": "hf-docs-not-a-real-token"},
    ),
    PromotedBlock(
        path="docs/guides/embeddings.md",
        anchor="the length your callback returns",
        digest="1869e5c9804afb75",
        shape=Shape.CONSTRUCTION_ONLY,
        covers=(
            "constructs the callback provider with the documented dimension, over a callback "
            "that returns that many floats"
        ),
        prelude=_EMBED_FN + "\nmy_embed_fn = lambda text: embed_fn(text, 384)\n",
        checks="""
assert provider.dimension == 384
assert provider.model_name == "my-model"
assert len(await provider.embed("a text")) == 384
""",
    ),
    PromotedBlock(
        path="docs/guides/migrating-from-other-memory.md",
        anchor='get_store("u1")  # u1.db',
        digest="6e61303f9f8973f3",
        shape=Shape.EXERCISED,
        covers=(
            "searches one user's own database (u1.db) through the manager and gets back only "
            "the thought seeded there, while a second user's database holds a thought that "
            "matches the same query and is not returned"
        ),
        prelude=_HELPERS
        + """
from pathlib import Path

from engrava import EngravaManager

async with EngravaManager(data_dir=Path("data")) as seeding:
    seeded = await seeding.get_store("u1")
    await seeded.create_thought(make_thought("pref", "The user prefers dark mode."))
    other = await seeding.get_store("u2")
    await other.create_thought(make_thought("other-pref", "The user dislikes dark mode."))
""",
        checks="""
from pathlib import Path

assert Path("data", "u1.db").is_file()
assert Path("data", "u2.db").is_file()
assert [thought_id for thought_id, _ in result.results] == ["pref"], result
await assert_closed(store_u1)
""",
        files={"engrava.yaml": _YAML + "services:\n  data_dir: ./data\n"},
    ),
    PromotedBlock(
        path="docs/memory-hygiene.md",
        anchor='from_config("engrava.yaml") as store:\n        result = await store.run_hygiene',
        digest="f1816c69c9d221a1",
        shape=Shape.EXERCISED,
        covers=(
            "runs the block as a script over a store with an enabled hygiene policy and two "
            "seeded thoughts, records the pass the block ran (its arguments and result), "
            "asserts the pass scored both thoughts, so it was a real pass and not the empty "
            "result of a disabled policy, and that the block printed that pass's archived and "
            "GC counts"
        ),
        prelude=_HELPERS
        + _CAPTURE_PRINT
        + """
import asyncio

from engrava import SqliteEngravaCore

recorded = []
_run_hygiene = SqliteEngravaCore.run_hygiene


async def _seed():
    async with await SqliteEngravaCore.from_config("engrava.yaml") as seeding:
        for thought_id in ("hy-1", "hy-2"):
            await seeding.create_thought(make_thought(thought_id, f"Thought {thought_id}."))


asyncio.run(_seed())


async def recording_run_hygiene(self, **kwargs):
    result = await _run_hygiene(self, **kwargs)
    recorded.append((kwargs, result))
    return result


SqliteEngravaCore.run_hygiene = recording_run_hygiene
""",
        checks="""
import datetime

assert len(recorded) == 1, recorded
kwargs, result = recorded[0]
assert kwargs == {
    "current_cycle": 1000,
    "now": datetime.datetime(2026, 7, 23, tzinfo=datetime.UTC),
}, kwargs
assert result.candidates_evaluated == 2, ("the pass did not score the seeded thoughts", result)
assert printed == [(result.archived_count, result.gc_count)], (printed, result)
""",
        files={
            "engrava.yaml": (
                _YAML
                + "hygiene_policy:\n  enabled: true\n  eviction_threshold: 0.20\n"
                + "  auto_gc_enabled: false\n"
            ),
        },
        script=True,
    ),
    PromotedBlock(
        path="docs/performance.md",
        anchor="the vector backend",
        digest="3ef2674aad8e8f87",
        shape=Shape.EXERCISED,
        covers=(
            "seeds embeddings into a database that has no vector index, then, on the store "
            "the block opens with the documented sqlite-vec configuration, asserts right "
            "after the open that its backend is the sqlite-vec one and that the index holds "
            "every seeded vector; the search returns the nearest vector first, and a plain "
            "constructor over the same file stays on the numpy backend"
        ),
        requires={
            "sqlite_vec": (
                "the sqlite-vec package, the `vec` extra; the dev install the CI jobs use "
                "carries it, a bare install of engrava does not"
            )
        },
        prelude=_HELPERS + _EMBED_FN + _SEEDED_WITHOUT_INDEX + _INSPECT_AFTER_OPEN,
        checks="""
import aiosqlite

from engrava import SqliteEngravaCore

assert len(opened) == 1
assert [thought_id for thought_id, _ in result] == ["near", "far"], result
assert result[0][1] > 0.99, result
await assert_closed(store)
conn = await aiosqlite.connect("engrava.db")
conn.row_factory = aiosqlite.Row
plain = SqliteEngravaCore(conn)
assert plain._vector_backend is None, "a plain constructor must stay on the numpy backend"
plain_found = await plain.search_similar(query_vector, top_k=5)
assert [thought_id for thought_id, _ in plain_found][0] == "near", plain_found
await conn.close()
""",
        files={
            "engrava.yaml": _YAML
            + "extensions:\n  vector:\n    backend: sqlite-vec\n    dimension: 384\n"
        },
    ),
    PromotedBlock(
        path="docs/mindql.md",
        anchor="json_extract(metadata_json",
        digest="eb16174c459015c7",
        shape=Shape.EXERCISED,
        covers=(
            "executes the block's query against a store holding one thought per scope and "
            "asserts only the scope-a row comes back"
        ),
        prelude=_HELPERS,
        checks="""
import aiosqlite

from engrava import SqliteEngravaCore

conn = await aiosqlite.connect(":memory:")
conn.row_factory = aiosqlite.Row
store = SqliteEngravaCore(conn)
await store.ensure_schema()
await store.create_thought(make_thought("scoped-a", "In scope a.", metadata={"scope": "a"}))
await store.create_thought(make_thought("scoped-b", "In scope b.", metadata={"scope": "b"}))
result = await store.execute_mindql(query)
assert result.rows == [{"thought_id": "scoped-a"}], result
await conn.close()
""",
    ),
    PromotedBlock(
        path="docs/troubleshooting.md",
        anchor="row_factory = aiosqlite.Row  # required",
        digest="e268e7c16a2c5bca",
        shape=Shape.EXERCISED,
        covers=(
            "builds a store over the block's connection and reads a thought back, then shows "
            "the failure the page describes on a connection without the row factory"
        ),
        prelude=_HELPERS,
        checks="""
from engrava import SqliteEngravaCore

assert conn.row_factory is aiosqlite.Row
store = SqliteEngravaCore(conn)
await store.ensure_schema()
await store.create_thought(make_thought("rf-1", "Read back through the row factory."))
assert (await store.get_thought("rf-1")).content == "Read back through the row factory."
await conn.close()

plain = await aiosqlite.connect(":memory:")
plain_store = SqliteEngravaCore(plain)
await plain_store.ensure_schema()
await plain_store.create_thought(make_thought("rf-1", "The write succeeds."))
try:
    await plain_store.get_thought("rf-1")
except AttributeError as exc:
    assert "'tuple' object has no attribute 'keys'" in str(exc), exc
else:
    raise AssertionError("a read without the row factory did not fail")
await plain.close()
""",
    ),
)

PROMOTED_BLOCKS: tuple[PromotedBlock, ...] = (
    *_ROWS_README_AND_STORES,
    *_ROWS_ERRORS_HOOKS_JOURNAL_CONFIG,
    *_ROWS_LIFECYCLE_HOOKS_EMBEDDINGS,
)
