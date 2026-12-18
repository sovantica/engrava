"""A provenance SQLite itself cannot parse blocks the repairs that would fail inside SQLite.

Two expression indexes evaluate ``json_extract(provenance, ...)`` on a row's old value when
it is updated (an update that sets ``provenance``), deleted or replaced. A provenance the
JSON functions cannot parse therefore fails those statements inside SQLite, whatever the
caller does; only file-level damage can leave one. Each of those calls checks first and
raises ``CorruptRecordError(repair_blocked=True)`` naming the row, writing nothing.

"Cannot parse" is the engine's own test (the indexed expressions, evaluated on the stored
value), not ``json_valid``: JSON5 text and a JSONB blob are not valid JSON by that test and
fail the payload check, yet SQLite 3.45 and later evaluates them, so they are repaired
like any other damaged payload. On an older SQLite they would be blocked; the tests ask the
running SQLite instead of naming a version.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from typing import TYPE_CHECKING, ClassVar

import pytest
from click.testing import CliRunner

from engrava import CorruptRecordError, SqliteEngravaCore
from engrava.cli.main import cli
from engrava.infrastructure.sqlite.core.payload_indexes import (
    PAYLOAD_INDEX_EXPRESSIONS,
    first_unparseable_row,
    refuse_unparseable_provenance,
)
from tests._corrupt_record_support import (
    SENTINEL,
    build_disk_store,
    indexed_expressions_evaluate,
    malform_provenance,
    new_store,
    open_connection,
    thought,
)
from tests._corrupt_record_writes_support import world
from tests.docs._md_blocks import REPO_ROOT, extract_exact_fenced_blocks

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite

_BAD_SESSION = "BAD-SESSION-0001"


@pytest.fixture(autouse=True)
def _no_inherited_engrava_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without the caller's ``ENGRAVA_*`` variables.

    The CLI the tests invoke reads ``ENGRAVA_CONFIG``, ``ENGRAVA_DB`` and the rest of its
    environment, so a developer's or a CI runner's own settings would change the result.
    """
    for name in [name for name in os.environ if name.startswith("ENGRAVA_")]:
        monkeypatch.delenv(name)


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


def _snapshot(runner: CliRunner, db: Path, out: Path) -> None:
    result = runner.invoke(cli, ["--db", str(db), "snapshot", "-o", str(out)])
    assert result.exit_code == 0, result.output


async def _build_with_one_unparseable(
    path: Path,
    snapshot: Path,
    runner: CliRunner,
    *,
    journaling: bool,
    encoding: str = "UTF-8",
) -> None:
    """A file with a healthy and an unparseable thought; the snapshot predates the damage."""
    await build_disk_store(
        path,
        {"healthy": "GOOD-SESSION-0001", "bad": _BAD_SESSION},
        journaling=journaling,
        encoding=encoding,
    )
    await asyncio.to_thread(_snapshot, runner, path, snapshot)
    malform_provenance(path, _BAD_SESSION, encoding=encoding)
    assert not indexed_expressions_evaluate(path, "bad")
    assert indexed_expressions_evaluate(path, "healthy")


async def _open(path: Path, *, journaling: bool) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    conn = await open_connection(path)
    store = await new_store(conn, journaling=journaling)
    return conn, store


class TestStoreCalls:
    @pytest.fixture
    async def damaged(
        self, tmp_path: Path, journaling: bool
    ) -> AsyncIterator[tuple[Path, aiosqlite.Connection, SqliteEngravaCore]]:
        path = tmp_path / "bad.db"
        await _build_with_one_unparseable(
            path, tmp_path / "before.jsonl", CliRunner(), journaling=journaling
        )
        conn, store = await _open(path, journaling=journaling)
        yield path, conn, store
        await conn.close()

    async def test_a_read_names_it_as_any_damaged_payload(
        self, damaged: tuple[Path, aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        _, _, store = damaged

        with pytest.raises(CorruptRecordError) as caught:
            await store.get_thought("bad")

        error = caught.value
        assert (error.record_id, error.columns, error.repair_blocked) == (
            "bad",
            ("provenance",),
            False,
        )
        assert SENTINEL not in str(error)

    @pytest.mark.parametrize(
        "call",
        [
            lambda s: s.update_thought("bad", provenance=None),
            lambda s: s.update_thought("bad", metadata={}, provenance=None),
            lambda s: s.delete_thought("bad"),
        ],
        ids=["provenance-none", "both-columns", "delete"],
    )
    async def test_the_repairs_that_would_fail_inside_sqlite_are_blocked_and_write_nothing(
        self, damaged: tuple[Path, aiosqlite.Connection, SqliteEngravaCore], call: object
    ) -> None:
        _, conn, store = damaged
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await call(store)  # type: ignore[operator]

        error = caught.value
        assert error.repair_blocked is True
        assert (error.record_kind, error.record_id, error.columns) == (
            "thought",
            "bad",
            ("provenance",),
        )
        assert error.__cause__ is None
        assert error.__context__ is None
        assert await world(conn) == before
        assert not conn.in_transaction

    async def test_a_healthy_row_beside_it_is_repaired_and_deleted_as_usual(
        self, damaged: tuple[Path, aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        _, _, store = damaged

        updated = await store.update_thought("healthy", provenance=None)
        assert updated.provenance is None
        assert await store.delete_thought("healthy") is True

    async def test_an_update_that_does_not_set_the_provenance_is_refused_as_damage_not_blocked(
        self, damaged: tuple[Path, aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        _, _, store = damaged

        with pytest.raises(CorruptRecordError) as caught:
            await store.update_thought("bad", essence="changed")

        assert caught.value.repair_blocked is False


class TestRestore:
    async def _run(
        self, tmp_path: Path, journaling: bool, *args: str
    ) -> tuple[Path, object, bytes]:
        path = tmp_path / "bad.db"
        snapshot = tmp_path / "before.jsonl"
        runner = CliRunner()
        await _build_with_one_unparseable(path, snapshot, runner, journaling=journaling)
        before = path.read_bytes()
        result = await asyncio.to_thread(
            runner.invoke, cli, ["--db", str(path), "restore", "-i", str(snapshot), *args]
        )
        return path, result, before

    @pytest.mark.parametrize("extra", [[], ["--clear"]], ids=["replace", "clear"])
    async def test_it_is_blocked_and_nothing_is_written(
        self, tmp_path: Path, journaling: bool, extra: list[str]
    ) -> None:
        args = [*extra, "--orphan-journal-entries"] if journaling and not extra else extra

        path, result, before = await self._run(tmp_path, journaling, *args)

        assert result.exit_code == 1, result.output  # type: ignore[attr-defined]
        output = result.output  # type: ignore[attr-defined]
        assert "corrupt_record" in output
        assert "'bad'" in output
        assert "malformed JSON" not in output
        assert "OperationalError" not in output
        assert SENTINEL not in output
        assert path.read_bytes() == before

    async def test_a_restore_that_does_not_touch_it_goes_through(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.db"
        snapshot = tmp_path / "before.jsonl"
        runner = CliRunner()
        await _build_with_one_unparseable(path, snapshot, runner, journaling=False)
        other = tmp_path / "only-healthy.jsonl"
        only_healthy = [line for line in snapshot.read_text().splitlines() if '"bad"' not in line]
        other.write_text("\n".join(only_healthy) + "\n")

        result = await asyncio.to_thread(
            runner.invoke, cli, ["--db", str(path), "restore", "-i", str(other)]
        )

        assert result.exit_code == 0, result.output


@pytest.fixture
async def memory_conn() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await new_store(conn)
    yield conn
    await conn.close()


def _index_expressions(sql: str) -> list[str]:
    """The top-level column expressions of ``CREATE INDEX ... ON table(<expressions>)``."""
    text = " ".join(sql.split())
    start = text.index("(", text.upper().index(" ON ")) + 1
    depth = 1
    parts: list[str] = []
    current: list[str] = []
    for char in text[start:]:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                break
        if char == "," and depth == 1:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append("".join(current).strip())
    return parts


class TestFirstUnparseableRow:
    async def test_the_index_expressions_are_the_ones_the_schema_declares(
        self, memory_conn: aiosqlite.Connection
    ) -> None:
        """A new index over a payload column cannot be added without the check evaluating it."""
        declared: dict[str, set[str]] = {"thought": set(), "edge": set()}
        cursor = await memory_conn.execute(
            "SELECT tbl_name, sql FROM sqlite_master WHERE type = 'index' "
            "AND tbl_name IN ('thought', 'edge') AND sql IS NOT NULL"
        )
        for table, sql in await cursor.fetchall():
            if "provenance" in sql or "metadata_json" in sql:
                declared[table].update(_index_expressions(sql))

        assert declared == {table: set(found) for table, found in PAYLOAD_INDEX_EXPRESSIONS.items()}
        assert declared["thought"], "the pin must not pass because it found nothing"

    async def test_it_names_the_first_row_in_id_order_across_chunks(self, tmp_path: Path) -> None:
        path = tmp_path / "many.db"
        ids = {f"t-{n:04d}": f"S-{n:04d}" for n in range(1200)}
        await build_disk_store(path, ids)
        malform_provenance(path, "S-0900")
        malform_provenance(path, "S-0700")
        conn = await open_connection(path)
        try:
            assert await first_unparseable_row(conn, "thought") == "t-0700"
            assert await first_unparseable_row(conn, "thought", ["t-0900", "t-0001"]) == "t-0900"
            assert await first_unparseable_row(conn, "thought", ["t-0001", "t-1100"]) is None
            assert await first_unparseable_row(conn, "edge") is None
        finally:
            await conn.close()

    async def test_a_null_provenance_is_never_blocked(
        self, memory_conn: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(memory_conn)
        await store.create_thought(thought("plain"))

        assert await first_unparseable_row(memory_conn, "thought") is None

    async def test_an_error_other_than_malformed_json_propagates_unchanged(
        self, memory_conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(
            PAYLOAD_INDEX_EXPRESSIONS, "thought", ("json_extract(no_such_column, '$.a')",)
        )

        with pytest.raises(sqlite3.OperationalError, match="no such column"):
            await first_unparseable_row(memory_conn, "thought")

    def test_the_raw_fixture_helper_reports_what_the_engine_reports(self, tmp_path: Path) -> None:
        asyncio.run(build_disk_store(tmp_path / "f.db", {"t": "S-1"}))
        assert indexed_expressions_evaluate(tmp_path / "f.db", "t") is True
        malform_provenance(tmp_path / "f.db", "S-1")
        assert indexed_expressions_evaluate(tmp_path / "f.db", "t") is False


class TestAnythingElseSqliteEvaluates:
    """JSON5 text and a JSONB blob fail the payload check; SQLite 3.45 and later evaluates them."""

    _FIXTURES: ClassVar[dict[str, str]] = {
        "json5-text": (
            "UPDATE thought SET provenance = '{session_id: ''JSON5-SESSION'', actor_id: ''x''}' "
            "WHERE thought_id = 'odd'"
        ),
        "jsonb-blob": (
            'UPDATE thought SET provenance = jsonb(\'{"session_id":"JSONB-SESSION"}\') '
            "WHERE thought_id = 'odd'"
        ),
    }

    async def _build(self, tmp_path: Path, kind: str, *, journaling: bool) -> Path:
        path = tmp_path / "odd.db"
        await build_disk_store(
            path, {"odd": "PLACEHOLDER", "healthy": "GOOD"}, journaling=journaling
        )
        con = sqlite3.connect(path)
        try:
            con.execute(self._FIXTURES[kind])
            con.commit()
        except sqlite3.Error:
            pytest.skip("this SQLite cannot store the fixture at all")
        finally:
            con.close()
        return path

    @pytest.mark.parametrize("kind", ["json5-text", "jsonb-blob"])
    @pytest.mark.parametrize("operation", ["update", "delete"])
    async def test_a_store_call_is_blocked_exactly_when_the_indexed_expressions_raise(
        self, tmp_path: Path, journaling: bool, kind: str, operation: str
    ) -> None:
        path = await self._build(tmp_path, kind, journaling=journaling)
        evaluates = indexed_expressions_evaluate(path, "odd")
        conn, store = await _open(path, journaling=journaling)
        try:
            # Damaged for the store whether or not SQLite evaluates it.
            with pytest.raises(CorruptRecordError) as read_error:
                await store.get_thought("odd")
            assert read_error.value.repair_blocked is False
            before = await world(conn)

            call = (
                store.update_thought("odd", provenance=None)
                if operation == "update"
                else store.delete_thought("odd")
            )
            outcome = await _outcome(call)

            assert (outcome is None) == evaluates
            if outcome is not None:
                assert outcome.repair_blocked is True
            if not evaluates:
                assert await world(conn) == before
            elif operation == "update":
                assert (await store.get_thought("odd")) is not None
            else:
                assert (await store.get_thought("odd")) is None
        finally:
            await conn.close()

    @pytest.mark.parametrize("kind", ["json5-text", "jsonb-blob"])
    @pytest.mark.parametrize("flag", ["--orphan-journal-entries", "--clear"])
    async def test_restore_is_blocked_exactly_when_the_indexed_expressions_raise(
        self, tmp_path: Path, journaling: bool, kind: str, flag: str
    ) -> None:
        path = await self._build(tmp_path, kind, journaling=journaling)
        evaluates = indexed_expressions_evaluate(path, "odd")
        runner = CliRunner()
        source = tmp_path / "source.db"
        snapshot = tmp_path / "snap.jsonl"
        await build_disk_store(source, {"odd": "PLACEHOLDER", "healthy": "GOOD"})
        await asyncio.to_thread(_snapshot, runner, source, snapshot)
        before = path.read_bytes()

        result = await asyncio.to_thread(
            runner.invoke, cli, ["--db", str(path), "restore", "-i", str(snapshot), flag]
        )

        if evaluates:
            assert result.exit_code == 0, result.output
        else:
            assert result.exit_code == 1, result.output
            assert "corrupt_record" in result.output
            assert path.read_bytes() == before


async def _outcome(call: object) -> CorruptRecordError | None:
    """The error a call raised, or ``None`` if it returned."""
    try:
        await call  # type: ignore[misc]
    except CorruptRecordError as error:
        return error
    return None


def _documented_recovery() -> str:
    """The SQL block of ``docs/error-handling.md`` that recovers a blocked provenance."""
    blocks = extract_exact_fenced_blocks(REPO_ROOT / "docs" / "error-handling.md", "sql")
    [block] = [b for b in blocks if "DROP INDEX idx_thought_prov_session" in b.body]
    return block.body


def _index_definitions(path: Path) -> dict[str, str]:
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'index' AND name LIKE 'idx_thought_prov_%'"
        ).fetchall()
    finally:
        con.close()
    return {name: " ".join(sql.split()) for name, sql in rows}


class TestTheDocumentedRecovery:
    """The recovery of file-level damage, run exactly as the page writes it."""

    async def test_it_repairs_the_store_and_leaves_both_indexes_as_the_schema_defines_them(
        self, tmp_path: Path, journaling: bool
    ) -> None:
        path = tmp_path / "bad.db"
        snapshot = tmp_path / "before.jsonl"
        runner = CliRunner()
        await _build_with_one_unparseable(path, snapshot, runner, journaling=journaling)
        definitions_before = {
            name: sql.replace("IF NOT EXISTS ", "")
            for name, sql in _index_definitions(path).items()
        }
        assert set(definitions_before) == {"idx_thought_prov_session", "idx_thought_prov_actor"}

        con = sqlite3.connect(path, isolation_level=None)
        try:
            con.executescript(_documented_recovery())
        finally:
            con.close()

        assert _index_definitions(path) == definitions_before
        conn, store = await _open(path, journaling=journaling)
        try:
            repaired = await store.get_thought("bad")
            assert repaired is not None
            assert repaired.provenance is None
            assert (await store.get_thought("healthy")) is not None
            healthy = await store.get_thought("healthy")
            assert healthy is not None
            assert getattr(healthy.provenance, "session_id", None) == "GOOD-SESSION-0001"
            assert indexed_expressions_evaluate(path, "bad")
            # The repaired row now takes every write that was blocked.
            await store.update_thought("bad", provenance=None, essence="repaired")
            assert await store.delete_thought("bad") is True
        finally:
            await conn.close()

    async def test_a_restore_into_a_new_file_works_from_a_snapshot_taken_before_the_damage(
        self, tmp_path: Path, journaling: bool
    ) -> None:
        path = tmp_path / "bad.db"
        snapshot = tmp_path / "before.jsonl"
        runner = CliRunner()
        await _build_with_one_unparseable(path, snapshot, runner, journaling=journaling)
        fresh = tmp_path / "fresh.db"

        result = await asyncio.to_thread(
            runner.invoke, cli, ["--db", str(fresh), "restore", "-i", str(snapshot)]
        )

        assert result.exit_code == 0, result.output
        conn, store = await _open(fresh, journaling=False)
        try:
            for thought_id in ("bad", "healthy"):
                assert (await store.get_thought(thought_id)) is not None
        finally:
            await conn.close()


class TestWithoutTheIndexes:
    """No index evaluates a payload, so no statement can fail on one and nothing is blocked."""

    async def test_a_repair_goes_through_once_the_indexes_are_dropped(
        self, tmp_path: Path, journaling: bool
    ) -> None:
        path = tmp_path / "bad.db"
        runner = CliRunner()
        await _build_with_one_unparseable(
            path, tmp_path / "before.jsonl", runner, journaling=journaling
        )
        con = sqlite3.connect(path)
        con.execute("DROP INDEX idx_thought_prov_session")
        con.execute("DROP INDEX idx_thought_prov_actor")
        con.commit()
        con.close()
        conn, store = await _open(path, journaling=journaling)
        try:
            assert await first_unparseable_row(conn, "thought") is None

            repaired = await store.update_thought("bad", provenance=None)

            assert repaired.provenance is None
        finally:
            await conn.close()

    async def test_a_schema_without_the_provenance_column_has_nothing_to_check(
        self, tmp_path: Path
    ) -> None:
        conn = await open_connection(tmp_path / "old.db")
        try:
            await conn.execute(
                "CREATE TABLE thought (thought_id TEXT PRIMARY KEY, metadata_json TEXT)"
            )
            await conn.commit()

            assert await first_unparseable_row(conn, "thought") is None
        finally:
            await conn.close()


_ONE_EXPRESSION = {
    "session": ("json_extract(provenance, '$.session_id')",),
    "actor": ("json_extract(provenance, '$.actor_id')",),
}


async def _many_with_one_unparseable(path: Path) -> None:
    await build_disk_store(path, {f"t{n:04d}": f"S{n:04d}" for n in range(60)})
    malform_provenance(path, "S0017")


class TestTheCheckReadsTheTable:
    """The indexed expressions are evaluated on the stored value, never answered from an index.

    SQLite can answer a one-expression projection from the expression index itself (a covering
    scan), and the index still holds the value the damaged document had before the damage, so a
    check that let it would pass the very row it exists to find.
    """

    @pytest.mark.parametrize("which", sorted(_ONE_EXPRESSION))
    async def test_a_covering_index_cannot_answer_for_the_stored_value(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
    ) -> None:
        path = tmp_path / "many.db"
        await _many_with_one_unparseable(path)
        monkeypatch.setitem(PAYLOAD_INDEX_EXPRESSIONS, "thought", _ONE_EXPRESSION[which])
        conn = await open_connection(path)
        try:
            assert await first_unparseable_row(conn, "thought") == "t0017"
            assert await first_unparseable_row(conn, "thought", ["t0016", "t0017"]) == "t0017"
        finally:
            await conn.close()

    @pytest.mark.parametrize("which", ["both", *sorted(_ONE_EXPRESSION)])
    async def test_no_statement_of_the_check_uses_a_payload_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
    ) -> None:
        path = tmp_path / "many.db"
        await _many_with_one_unparseable(path)
        if which != "both":
            monkeypatch.setitem(PAYLOAD_INDEX_EXPRESSIONS, "thought", _ONE_EXPRESSION[which])
        conn = await open_connection(path)
        captured: list[tuple[str, object]] = []
        original = conn.execute

        async def spy(sql: str, parameters: object = None) -> object:
            captured.append((sql, parameters))
            return await original(sql, parameters)

        try:
            conn.execute = spy  # type: ignore[method-assign,assignment]
            await first_unparseable_row(conn, "thought")
            await first_unparseable_row(conn, "thought", ["t0017"])
            await first_unparseable_row(conn, "thought", [f"t{n:04d}" for n in range(600)])
            conn.execute = original  # type: ignore[method-assign]
            cursor = await original(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'thought' "
                "AND (sql LIKE '%provenance%' OR sql LIKE '%metadata_json%')"
            )
            payload_indexes = {row[0] for row in await cursor.fetchall()}
            evaluations = [
                (sql, p) for sql, p in captured if sql.startswith("SELECT COUNT(typeof(")
            ]
            assert len(evaluations) >= 4  # the full scan, the one id, the chunks, the narrowing
            assert payload_indexes == {"idx_thought_prov_session", "idx_thought_prov_actor"}
            for sql, parameters in evaluations:
                plan_cursor = await original(
                    "EXPLAIN QUERY PLAN " + sql,
                    parameters or [],
                )
                plan = [row[3] for row in await plan_cursor.fetchall()]
                assert any(
                    line == "SCAN thought" or "SEARCH thought USING INTEGER PRIMARY KEY" in line
                    for line in plan
                ), plan
                assert not [line for line in plan for name in payload_indexes if name in line], plan
        finally:
            conn.execute = original  # type: ignore[method-assign]
            await conn.close()


class _StubCursor:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows

    async def fetchone(self) -> tuple[object, ...] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple[object, ...]]:
        return self._rows


class _StubConnection:
    """A connection whose evaluation statements raise one chosen driver message."""

    def __init__(self, message: str) -> None:
        self._message = message

    async def execute(self, sql: str, parameters: object = None) -> _StubCursor:
        if sql.startswith("SELECT COUNT(typeof("):
            raise sqlite3.OperationalError(self._message)
        if sql.startswith("SELECT thought_id FROM thought ORDER BY"):
            return _StubCursor([("t-1",), ("t-2",)])
        return _StubCursor([(1,)])  # "an index reads a payload column"


class TestTheTwoMappedErrors:
    """SQLite has two messages for a value its JSON functions cannot evaluate; both block."""

    @pytest.mark.parametrize("message", ["malformed JSON", "JSON cannot hold BLOB values"])
    async def test_each_names_the_first_row_in_id_order(self, message: str) -> None:
        stub = _StubConnection(message)

        assert await first_unparseable_row(stub, "thought", ["t-2", "t-1"]) == "t-1"  # type: ignore[arg-type]
        assert await first_unparseable_row(stub, "thought") == "t-1"  # type: ignore[arg-type]

    @pytest.mark.parametrize("message", ["malformed JSON", "JSON cannot hold BLOB values"])
    async def test_each_blocks_a_repair_through_the_public_check(self, message: str) -> None:
        with pytest.raises(CorruptRecordError) as caught:
            await refuse_unparseable_provenance(_StubConnection(message), ["t-1"])  # type: ignore[arg-type]

        assert (caught.value.repair_blocked, caught.value.record_id) == (True, "t-1")
        assert caught.value.columns == ("provenance",)
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None

    @pytest.mark.parametrize(
        "message",
        [
            "no such column: provenance",
            "database is locked",
            "malformed JSON path",
            "malformed JSON.",
            "Malformed JSON",
            "JSON cannot hold BLOB values: 12",
            "the JSON cannot hold BLOB values",
            "",
        ],
    )
    async def test_any_other_message_propagates_unchanged(self, message: str) -> None:
        stub = _StubConnection(message)

        with pytest.raises(sqlite3.OperationalError) as caught:
            await first_unparseable_row(stub, "thought", ["t-1"])  # type: ignore[arg-type]

        assert str(caught.value) == message


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
class TestAUtf16Database:
    """The check runs the engine's expressions whatever the database encoding."""

    async def test_a_malformed_provenance_is_named_and_blocks_the_repairs(
        self, tmp_path: Path, journaling: bool, encoding: str
    ) -> None:
        path = tmp_path / "bad.db"
        await _build_with_one_unparseable(
            path, tmp_path / "before.jsonl", CliRunner(), journaling=journaling, encoding=encoding
        )
        conn, store = await _open(path, journaling=journaling)
        try:
            encoding_row = await (await conn.execute("PRAGMA encoding")).fetchone()
            assert encoding_row is not None
            assert str(encoding_row[0]).lower() == encoding.lower()
            assert await first_unparseable_row(conn, "thought") == "bad"
            with pytest.raises(CorruptRecordError) as read_error:
                await store.get_thought("bad")
            assert read_error.value.repair_blocked is False
            before = await world(conn)

            for call in (
                store.update_thought("bad", provenance=None),
                store.delete_thought("bad"),
            ):
                error = await _outcome(call)
                assert error is not None
                assert (error.repair_blocked, error.record_id) == (True, "bad")

            assert await world(conn) == before
            assert (await store.update_thought("healthy", provenance=None)).provenance is None
        finally:
            await conn.close()

    @pytest.mark.parametrize("flag", ["--orphan-journal-entries", "--clear"])
    async def test_a_restore_that_would_replace_or_clear_it_is_blocked(
        self, tmp_path: Path, journaling: bool, encoding: str, flag: str
    ) -> None:
        path = tmp_path / "bad.db"
        snapshot = tmp_path / "before.jsonl"
        runner = CliRunner()
        await _build_with_one_unparseable(
            path, snapshot, runner, journaling=journaling, encoding=encoding
        )
        before = path.read_bytes()

        result = await asyncio.to_thread(
            runner.invoke, cli, ["--db", str(path), "restore", "-i", str(snapshot), flag]
        )

        assert result.exit_code == 1, result.output
        assert "corrupt_record" in result.output
        assert "'bad'" in result.output
        assert path.read_bytes() == before

    @pytest.mark.parametrize("kind", ["json5-text", "jsonb-blob"])
    @pytest.mark.parametrize("operation", ["update", "delete"])
    async def test_json5_and_jsonb_are_repaired_when_sqlite_evaluates_them(
        self, tmp_path: Path, journaling: bool, encoding: str, kind: str, operation: str
    ) -> None:
        path = tmp_path / "odd.db"
        await build_disk_store(
            path,
            {"odd": "PLACEHOLDER", "healthy": "GOOD"},
            journaling=journaling,
            encoding=encoding,
        )
        con = sqlite3.connect(path)
        try:
            con.execute(TestAnythingElseSqliteEvaluates._FIXTURES[kind])
            con.commit()
        except sqlite3.Error:
            pytest.skip("this SQLite cannot store the fixture at all")
        finally:
            con.close()
        evaluates = indexed_expressions_evaluate(path, "odd")
        conn, store = await _open(path, journaling=journaling)
        try:
            with pytest.raises(CorruptRecordError) as read_error:
                await store.get_thought("odd")
            assert read_error.value.repair_blocked is False

            call = (
                store.update_thought("odd", provenance=None)
                if operation == "update"
                else store.delete_thought("odd")
            )
            error = await _outcome(call)

            assert (error is None) == evaluates
            if error is not None:
                assert error.repair_blocked is True
        finally:
            await conn.close()
