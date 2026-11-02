"""The executor is read-only: it refuses a mutation before any SQL runs.

``MindQLExecutor.execute`` and the store's ``execute_mindql`` raise ``MindQLParseError`` for the
four mutation commands, for a parsed query and for a hand-built one, with ``explain`` set or not.
The proof that nothing ran is the trace callback of the underlying ``sqlite3`` connection, which
sees a statement whatever route sends it: ``execute``, ``executemany``, ``executescript``,
``execute_fetchall``, ``execute_insert`` and a cursor. A control test shows the trace sees each
of those routes, so an empty trace means that no route ran.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Self

import pytest
from click.testing import CliRunner

from engrava import SqliteEngravaCore
from engrava.cli.main import cli
from engrava.mindql.executor import MindQLExecutor
from engrava.mindql.parser import (
    MUTATION_COMMANDS,
    MindQLAssignment,
    MindQLCommand,
    MindQLParseError,
    MindQLQuery,
    parse,
)
from tests._conditional_delete_support import action, edge
from tests._token_support import connect, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite

_TABLES = ("thought", "edge", "action")

# One representative text per pair, and the plan a caller would build by hand for it.
_PAIR_TEXTS: dict[tuple[str, str], str] = {
    ("CREATE", "thought"): "CREATE thought 'n-1' SET essence = 'x'",
    ("UPDATE", "thought"): "UPDATE thought 't-1' SET essence = 'x' EXPECT REVISION 'r'",
    ("DELETE", "thought"): "DELETE thought 't-1'",
    ("INVALIDATE", "thought"): "INVALIDATE thought 't-1' AT '2026-01-01'",
    ("CREATE", "edge"): "CREATE edge 'n-1' SET weight = 1",
    ("UPDATE", "edge"): "UPDATE edge 'e-1' SET weight = 1",
    ("DELETE", "edge"): "DELETE edge 'e-1'",
    ("INVALIDATE", "edge"): "INVALIDATE edge 'e-1' AT '2026-01-01'",
    ("CREATE", "action"): "CREATE action 'n-1' SET status = 'DONE'",
    ("UPDATE", "action"): "UPDATE action 'a-1' SET status = 'DONE'",
}
_PAIRS = list(_PAIR_TEXTS)


def _hand_built(verb: str, entity: str, *, explain: bool) -> MindQLQuery:
    """Build the plan for a pair without ``parse()``."""
    return MindQLQuery(
        command=MindQLCommand(verb),
        table=entity,
        entity_id="t-1",
        assignments=(MindQLAssignment(path=("essence",), value="x"),)
        if verb in ("CREATE", "UPDATE")
        else (),
        valid_until="2026-01-01T00:00:00+00:00" if verb == "INVALIDATE" else None,
        expected_revision="r" if verb != "CREATE" else None,
        explain=explain,
    )


def _refusal(verb: str) -> str:
    return f"{verb} is a mutation; the store dispatches it through execute_mindql"


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    """An in-memory store with a thought, an edge and an action in it."""
    conn = await connect()
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))
    await store.create_edge(edge("e-1", "t-1", "t-2"))
    await store.create_action(action("a-1", "t-1"))
    yield conn
    await conn.close()


async def _dump(conn: aiosqlite.Connection) -> dict[str, list[tuple[object, ...]]]:
    """Every row of the three entity tables, to compare before and after."""
    state: dict[str, list[tuple[object, ...]]] = {}
    for table in _TABLES:
        rows = await conn.execute_fetchall(f"SELECT * FROM {table} ORDER BY rowid")  # noqa: S608
        state[table] = [tuple(row) for row in rows]
    return state


class _Trace:
    """Collects every statement the underlying ``sqlite3`` connection runs."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn
        self.statements: list[str] = []

    async def __aenter__(self) -> Self:
        await self._conn.set_trace_callback(self.statements.append)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._conn.set_trace_callback(None)


class TestTheTraceSeesEveryRoute:
    """The control: each route that can write fires the trace, so an empty one means none ran."""

    async def test_execute(self, db: aiosqlite.Connection) -> None:
        async with _Trace(db) as trace:
            await (await db.execute("SELECT 1")).close()
        assert trace.statements

    async def test_executemany(self, db: aiosqlite.Connection) -> None:
        await db.execute("CREATE TEMP TABLE probe (x INTEGER)")
        async with _Trace(db) as trace:
            await db.executemany("INSERT INTO temp.probe (x) VALUES (?)", [(1,), (2,)])
        assert trace.statements

    async def test_executescript(self, db: aiosqlite.Connection) -> None:
        async with _Trace(db) as trace:
            await db.executescript("SELECT 1; SELECT 2;")
        assert trace.statements

    async def test_execute_fetchall(self, db: aiosqlite.Connection) -> None:
        async with _Trace(db) as trace:
            await db.execute_fetchall("SELECT 1")
        assert trace.statements

    async def test_execute_insert(self, db: aiosqlite.Connection) -> None:
        await db.execute("CREATE TEMP TABLE probe (x INTEGER)")
        async with _Trace(db) as trace:
            await db.execute_insert("INSERT INTO temp.probe (x) VALUES (1)")
        assert trace.statements

    async def test_cursor(self, db: aiosqlite.Connection) -> None:
        async with _Trace(db) as trace, db.cursor() as cursor:
            await cursor.execute("SELECT 1")
        assert trace.statements

    async def test_trace_is_off_afterwards(self, db: aiosqlite.Connection) -> None:
        async with _Trace(db) as trace:
            pass
        await db.execute_fetchall("SELECT 1")
        assert trace.statements == []


class TestParsedMutations:
    """A mutation that ``parse()`` produced is refused by both entry points."""

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    async def test_executor_execute(self, db: aiosqlite.Connection, verb: str, entity: str) -> None:
        query = parse(_PAIR_TEXTS[(verb, entity)])
        before = await _dump(db)
        async with _Trace(db) as trace:
            with pytest.raises(MindQLParseError) as caught:
                await MindQLExecutor(db).execute(query)
        assert trace.statements == []
        assert await _dump(db) == before
        assert str(caught.value) == _refusal(verb)

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    async def test_store_execute_mindql(
        self, db: aiosqlite.Connection, verb: str, entity: str
    ) -> None:
        query = parse(_PAIR_TEXTS[(verb, entity)])
        before = await _dump(db)
        async with _Trace(db) as trace:
            with pytest.raises(MindQLParseError) as caught:
                await SqliteEngravaCore(db).execute_mindql(query)
        assert trace.statements == []
        assert await _dump(db) == before
        assert str(caught.value) == _refusal(verb)


class TestHandBuiltMutations:
    """A hand-built plan is refused too, with ``explain`` on or off."""

    @pytest.mark.parametrize("explain", [False, True])
    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    async def test_executor_execute(
        self, db: aiosqlite.Connection, verb: str, entity: str, *, explain: bool
    ) -> None:
        query = _hand_built(verb, entity, explain=explain)
        before = await _dump(db)
        async with _Trace(db) as trace:
            with pytest.raises(MindQLParseError) as caught:
                await MindQLExecutor(db).execute(query)
        assert trace.statements == []
        assert await _dump(db) == before
        assert str(caught.value) == _refusal(verb)

    @pytest.mark.parametrize("explain", [False, True])
    @pytest.mark.parametrize(("verb", "entity"), _PAIRS)
    async def test_store_execute_mindql(
        self, db: aiosqlite.Connection, verb: str, entity: str, *, explain: bool
    ) -> None:
        query = _hand_built(verb, entity, explain=explain)
        before = await _dump(db)
        async with _Trace(db) as trace:
            with pytest.raises(MindQLParseError) as caught:
                await SqliteEngravaCore(db).execute_mindql(query)
        assert trace.statements == []
        assert await _dump(db) == before
        assert str(caught.value) == _refusal(verb)

    @pytest.mark.parametrize("explain", [False, True])
    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    async def test_a_bare_command_with_no_other_field(
        self, db: aiosqlite.Connection, verb: str, *, explain: bool
    ) -> None:
        query = MindQLQuery(command=MindQLCommand(verb), explain=explain)
        async with _Trace(db) as trace:
            with pytest.raises(MindQLParseError, match="is a mutation"):
                await MindQLExecutor(db).execute(query)
        assert trace.statements == []

    @pytest.mark.parametrize("explain", [False, True])
    async def test_a_command_given_as_a_plain_string(
        self, db: aiosqlite.Connection, *, explain: bool
    ) -> None:
        # A plain string where the enum belongs: a hand-built plan can carry one.
        query = MindQLQuery(
            command="DELETE",  # type: ignore[arg-type]
            table="thought",
            entity_id="t-1",
            explain=explain,
        )
        before = await _dump(db)
        with pytest.raises(MindQLParseError, match="DELETE is a mutation"):
            await MindQLExecutor(db).execute(query)
        assert await _dump(db) == before

    async def test_an_unhashable_hand_built_command_is_still_unsupported(
        self, db: aiosqlite.Connection
    ) -> None:
        # An unhashable command: the membership test must compare, not hash.
        query = MindQLQuery(command=["CREATE"])  # type: ignore[arg-type]
        with pytest.raises(MindQLParseError, match="Unsupported command"):
            await MindQLExecutor(db).execute(query)


class TestReadsStillRun:
    """The refusal does not touch the reads."""

    async def test_find_count_select_and_explain_still_execute(
        self, db: aiosqlite.Connection
    ) -> None:
        executor = MindQLExecutor(db)
        assert (await executor.execute(parse("FIND thoughts"))).rows
        assert (await executor.execute(parse("COUNT thoughts"))).count == 2
        assert (await executor.execute(parse("SELECT thought_id FROM thought"))).rows
        explained = await executor.execute(parse("EXPLAIN FIND thoughts"))
        assert explained.command == "EXPLAIN"

    def test_the_mutation_commands_are_exactly_the_four(self) -> None:
        assert set(MUTATION_COMMANDS) == {
            MindQLCommand.CREATE,
            MindQLCommand.UPDATE,
            MindQLCommand.DELETE,
            MindQLCommand.INVALIDATE,
        }


class TestTheCommandLine:
    """``engrava query`` parses a mutation, the store refuses it, and nothing is written."""

    @staticmethod
    def _seed(path: Path) -> None:
        async def seed() -> None:
            conn = await connect(str(path))
            store = SqliteEngravaCore(conn)
            await store.ensure_schema()
            await store.create_thought(thought("t-1"))
            await conn.commit()
            await conn.close()

        asyncio.run(seed())

    @staticmethod
    def _rows(path: Path) -> list[tuple[object, ...]]:
        with sqlite3.connect(path) as conn:
            return conn.execute("SELECT * FROM thought ORDER BY rowid").fetchall()

    @pytest.mark.parametrize(
        ("verb", "text"),
        [
            ("CREATE", "CREATE thought 'n-1' SET essence = 'x'"),
            ("UPDATE", "UPDATE thought 't-1' SET essence = 'x'"),
            ("DELETE", "DELETE thought 't-1'"),
            ("INVALIDATE", "INVALIDATE thought 't-1' AT '2026-01-01'"),
        ],
    )
    def test_query_refuses_and_writes_nothing(self, tmp_path: Path, verb: str, text: str) -> None:
        path = tmp_path / "m.db"
        self._seed(path)
        before = self._rows(path)
        result = CliRunner().invoke(cli, ["--db", str(path), "query", text])
        assert self._rows(path) == before
        assert result.exit_code == 1
        assert f"Query error: {_refusal(verb)}" in result.output

    def test_a_malformed_mutation_is_a_parse_error(self, tmp_path: Path) -> None:
        path = tmp_path / "m.db"
        self._seed(path)
        result = CliRunner().invoke(cli, ["--db", str(path), "query", "DELETE action 'a'"])
        assert result.exit_code == 1
        assert "Parse error: DELETE ACTION is not supported" in result.output
