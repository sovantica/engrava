"""Seeds, recorders and runners shared by the MindQL mutation dispatch tests.

Not a test module. A store built here is journaled, has access tracking on and records every
hook call, so a test can compare what a MindQL mutation did with what the direct Python call
does on an identical store.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import DefaultEngravaHooks, SqliteEngravaCore, ThoughtRecord
from engrava.mindql.parser import MindQLCommand, MindQLQuery, parse
from tests._conditional_delete_support import action, edge
from tests._token_support import connect, thought

if TYPE_CHECKING:
    import aiosqlite

    from engrava.mindql.executor import MindQLResult

#: Columns the store stamps with the clock, so two runs of the same call differ in them.
CLOCK_COLUMNS = frozenset({"created_at", "updated_at", "last_accessed_at", "archived_at"})

#: The instant the invalidation tests close an interval at; it is in the canonical UTC form.
FUTURE = "2031-01-01T00:00:00+00:00"


class RecordingHooks(DefaultEngravaHooks):
    """Records each hook call as ``(hook name, thought id)``; the retrieval hook can raise."""

    def __init__(self, *, retrieval_raises: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self._retrieval_raises = retrieval_raises

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Record the call and pass the thought through."""
        self.calls.append(("on_store", thought.thought_id))
        return thought

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Record the call; raise when the test asked the retrieval hook to."""
        self.calls.append(("on_retrieve", thought.thought_id))
        if self._retrieval_raises:
            msg = "the retrieval hook must not run for a mutation"
            raise RuntimeError(msg)
        return thought


async def seeded_store(
    path: str = ":memory:", *, hooks: RecordingHooks | None = None, wal: bool = False
) -> tuple[aiosqlite.Connection, SqliteEngravaCore, RecordingHooks]:
    """Build a journaled store holding three thoughts, an edge and an action.

    Args:
        path: The database file, or ``":memory:"``.
        hooks: The hook recorder to wire; a fresh one by default.
        wal: Whether to open the connection in WAL mode.

    Returns:
        The connection, the store and the hook recorder. The recorder's list is cleared
        after seeding, so it holds only what the test then does.

    """
    recorder = hooks if hooks is not None else RecordingHooks()
    conn = await connect(path, wal=wal)
    store = SqliteEngravaCore(
        conn, hooks=recorder, journal_enabled=True, access_tracking_enabled=True
    )
    await store.ensure_schema()
    await store.create_thought(
        thought("t-1", metadata={"keep": 1, "nest": {"x": 1}}, updated_cycle=0)
    )
    await store.create_thought(thought("t-2"))
    await store.create_thought(thought("t-3"))
    await store.create_edge(edge("e-1", "t-1", "t-2"))
    await store.create_action(action("a-1", "t-1"))
    await store.flush_access_buffer()
    recorder.calls.clear()
    return conn, store, recorder


async def run(store: SqliteEngravaCore, text: str) -> MindQLResult:
    """Parse *text* and execute it on *store*."""
    return await store.execute_mindql(parse(text))


async def token_of(store: SqliteEngravaCore, entity: str, entity_id: str) -> str:
    """Return the current revision token of an entity, through the public versioned getter."""
    if entity == "thought":
        versioned_thought = await store.get_thought_versioned(entity_id)
        assert versioned_thought is not None
        return str(versioned_thought.token)
    if entity == "edge":
        versioned_edge = await store.get_edge_versioned(entity_id)
        assert versioned_edge is not None
        return str(versioned_edge.token)
    versioned_action = await store.get_action_versioned(entity_id)
    assert versioned_action is not None
    return str(versioned_action.token)


def hand_built(command: str, table: str, entity_id: str = "t-1", **fields: object) -> MindQLQuery:
    """Build a mutation plan without ``parse()``; ``fields`` override any plan field."""
    return MindQLQuery(command=MindQLCommand(command), table=table, entity_id=entity_id, **fields)  # type: ignore[arg-type]  # the test passes fields as an untyped keyword dict


async def table_rows(conn: aiosqlite.Connection, table: str) -> list[dict[str, object]]:
    """Every row of *table* without the clock columns, ordered by rowid."""
    cursor = await conn.execute(f"SELECT * FROM {table} ORDER BY rowid")  # noqa: S608 -- a test literal
    return [
        {key: value for key, value in dict(row).items() if key not in CLOCK_COLUMNS}
        for row in await cursor.fetchall()
    ]


async def journal_types(conn: aiosqlite.Connection) -> list[tuple[str, str]]:
    """The journal as ``(mutation type, target id)`` in order."""
    cursor = await conn.execute(
        "SELECT mutation_type, target_id FROM journal_entry ORDER BY sequence_number"
    )
    return [(str(row[0]), str(row[1])) for row in await cursor.fetchall()]


#: What ``CliHooks`` saw, for the CLI tests that wire it through a configuration file.
CLI_HOOK_CALLS: list[tuple[str, str]] = []


class CliHooks(DefaultEngravaHooks):
    """A hooks class a configuration file can name; it records each store in ``CLI_HOOK_CALLS``."""

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Record the call and pass the thought through."""
        CLI_HOOK_CALLS.append(("on_store", thought.thought_id))
        return thought
