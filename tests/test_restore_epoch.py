"""A restore advances a persisted restore epoch, and the snapshot header carries it.

``restore_epoch`` is a ``_metadata`` key. Every ``engrava restore`` writes
``max(target epoch, snapshot header epoch) + 1`` in its own transaction, so it
never moves backwards, and a snapshot records the epoch of the database it was
taken from. Within one epoch, a thought, edge or action a restore writes goes
above the revision the target held for the same id when the restore began.

Cases that must fail on a build without the feature read the epoch and the
revisions with plain SQL instead of through the versioned reader, so they fail on
behaviour rather than on a missing import. The tests named ``control`` pass on
both builds. Restores run through the CLI entry point or through
``_import_records_to_db``, the way the other restore tests do.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
import click
import pytest
from click.testing import CliRunner, Result

from engrava import LifecycleStatus, Priority, SqliteEngravaCore, ThoughtRecord, ThoughtType
from engrava.cli.main import _import_records_to_db, cli
from engrava.cli.snapshot_records import (
    MalformedMetadataError,
    MetadataRecord,
    parse_snapshot_record,
)

if TYPE_CHECKING:
    from pathlib import Path

_EPOCH_KEY = "restore_epoch"
_SENTINEL = "sentinel-restore-epoch-write"
_Record = tuple[str, dict[str, Any]]


# ---------------------------------------------------------------------------
# Building databases and snapshots
# ---------------------------------------------------------------------------


def _bootstrap(db_path: Path) -> None:
    """Create an empty database at the head schema."""

    async def _go() -> None:
        conn = await aiosqlite.connect(str(db_path))
        try:
            await SqliteEngravaCore(conn).ensure_schema()
            await conn.commit()
        finally:
            await conn.close()

    asyncio.run(_go())


def _bootstrap_journalled(db_path: Path, thought_ids: list[str]) -> None:
    """Create a database whose thoughts were recorded through the journal."""

    async def _go() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(conn, journal_enabled=True)
            await store.ensure_schema()
            for i, thought_id in enumerate(thought_ids):
                await store.create_thought(
                    ThoughtRecord(
                        thought_id=thought_id,
                        essence=f"Essence for {thought_id}",
                        content=f"Content for {thought_id}",
                        thought_type=ThoughtType.OBSERVATION,
                        source="test",
                        lifecycle_status=LifecycleStatus.ACTIVE,
                        priority=Priority.P2,
                        created_cycle=i + 1,
                        updated_cycle=i + 1,
                    )
                )
            await conn.commit()
        finally:
            await conn.close()

    asyncio.run(_go())


def _sql(db_path: Path, sql: str, params: tuple[object, ...] = ()) -> list[tuple[Any, ...]]:
    """Run one statement on an independent connection and return its rows."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _set_epoch(db_path: Path, value: str) -> None:
    _sql(
        db_path, "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)", (_EPOCH_KEY, value)
    )


def _epoch(db_path: Path) -> str | None:
    """Read the stored epoch as the text the database holds, or ``None`` when absent."""
    rows = _sql(db_path, "SELECT value FROM _metadata WHERE key = ?", (_EPOCH_KEY,))
    return rows[0][0] if rows else None


def _put_thought(db_path: Path, thought_id: str, revision: int) -> None:
    _sql(
        db_path,
        "INSERT INTO thought (thought_id, thought_type, essence, content, priority, revision) "
        "VALUES (?, 'OBSERVATION', 'held essence', 'held content', 'P2', ?)",
        (thought_id, revision),
    )


def _put_edge(db_path: Path, edge_id: str, source: str, target: str, revision: int) -> None:
    _sql(
        db_path,
        "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, revision) "
        "VALUES (?, ?, ?, 'ASSOCIATED', ?)",
        (edge_id, source, target, revision),
    )


def _put_action(db_path: Path, action_id: str, source: str, revision: int) -> None:
    _sql(
        db_path,
        "INSERT INTO action (action_id, source_thought_id, action_type, intent, revision) "
        "VALUES (?, ?, 'probe', 'probe the target', ?)",
        (action_id, source, revision),
    )


def _put_graph(db_path: Path, revision: int) -> None:
    """Store thoughts ``A``, ``B``, the edge ``E`` between them and action ``X`` at *revision*."""
    _put_thought(db_path, "A", revision)
    _put_thought(db_path, "B", revision)
    _put_edge(db_path, "E", "A", "B", revision)
    _put_action(db_path, "X", "A", revision)


def _revisions(db_path: Path) -> dict[str, int]:
    """Read every stored thought, edge and action revision, keyed ``table:id``."""
    found: dict[str, int] = {}
    for table, key in (("thought", "thought_id"), ("edge", "edge_id"), ("action", "action_id")):
        for row_id, revision in _sql(db_path, f"SELECT {key}, revision FROM {table}"):  # noqa: S608
            found[f"{table}:{row_id}"] = revision
    return found


def _thought_ids(db_path: Path) -> set[str]:
    return {row[0] for row in _sql(db_path, "SELECT thought_id FROM thought")}


def _thought(thought_id: str, revision: int | None = None) -> _Record:
    data: dict[str, Any] = {
        "thought_id": thought_id,
        "thought_type": "OBSERVATION",
        "essence": f"Snapshot essence for {thought_id}",
        "content": f"Snapshot content for {thought_id}",
        "priority": "P2",
    }
    if revision is not None:
        data["revision"] = revision
    return "thought", data


def _edge(edge_id: str, source: str, target: str, revision: int | None = None) -> _Record:
    data: dict[str, Any] = {
        "edge_id": edge_id,
        "from_thought_id": source,
        "to_thought_id": target,
        "edge_type": "ASSOCIATED",
    }
    if revision is not None:
        data["revision"] = revision
    return "edge", data


def _action(action_id: str, source: str, revision: int | None = None) -> _Record:
    data: dict[str, Any] = {
        "action_id": action_id,
        "source_thought_id": source,
        "action_type": "probe",
        "intent": "probe the snapshot",
    }
    if revision is not None:
        data["revision"] = revision
    return "action", data


def _graph(revision: int | None) -> list[_Record]:
    """The graph ``_put_graph`` stores, in the order a snapshot writes the tables."""
    return [
        _thought("A", revision),
        _thought("B", revision),
        _edge("E", "A", "B", revision),
        _action("X", "A", revision),
    ]


def _header(**extra: object) -> dict[str, object]:
    return {"_type": "metadata", "schema_version": 21, **extra}


def _write_snapshot(
    path: Path,
    records: list[_Record],
    *,
    header: dict[str, object] | None = None,
    with_header: bool = True,
) -> Path:
    """Write a snapshot file; ``with_header=False`` writes no metadata line at all."""
    lines: list[str] = []
    if with_header:
        lines.append(json.dumps(header if header is not None else _header()))
    lines.extend(json.dumps({"_type": table, "data": data}) for table, data in records)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _header_of(snapshot: Path) -> dict[str, Any]:
    return json.loads(snapshot.read_text(encoding="utf-8").splitlines()[0])


def _restore(db_arg: Path, snapshot: Path, *flags: str) -> Result:
    return CliRunner().invoke(cli, ["--db", str(db_arg), "restore", "-i", str(snapshot), *flags])


def _take_snapshot(db_path: Path, out: Path) -> Result:
    return CliRunner().invoke(cli, ["--db", str(db_path), "snapshot", "-o", str(out)])


async def _open_restore_connection(db_path: Path) -> aiosqlite.Connection:
    """Open a connection the way the CLI does: WAL, foreign keys on, row factory set."""
    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _run_import(db_path: Path, snapshot: Path, **kwargs: Any) -> None:  # noqa: ANN401
    """Run ``_import_records_to_db`` on a fresh connection and close it afterwards."""

    async def _go() -> None:
        conn = await _open_restore_connection(db_path)
        try:
            await _import_records_to_db(conn, snapshot, **kwargs)
        finally:
            await conn.close()

    asyncio.run(_go())


class _StubProvider:
    """A deterministic embedding provider for the re-embed path."""

    model_name = "stub-embedding-model"
    dimension = 3

    async def embed(self, text: str) -> list[float]:
        return [float(len(text) % 7), 0.5, 0.25]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


# ---------------------------------------------------------------------------
# The snapshot header
# ---------------------------------------------------------------------------


class TestSnapshotHeaderCarriesTheEpoch:
    def test_a_fresh_store_snapshots_epoch_zero_and_one_after_a_restore(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "fresh.db"
        _bootstrap(db)
        first = tmp_path / "first.jsonl"
        assert _take_snapshot(db, first).exit_code == 0
        assert _header_of(first).get(_EPOCH_KEY) == 0

        restored = _restore(db, first)
        assert restored.exit_code == 0, restored.output

        second = tmp_path / "second.jsonl"
        assert _take_snapshot(db, second).exit_code == 0
        assert _header_of(second).get(_EPOCH_KEY) == 1

    def test_the_header_carries_the_stored_epoch(self, tmp_path: Path) -> None:
        db = tmp_path / "seven.db"
        _bootstrap(db)
        _set_epoch(db, "7")
        out = tmp_path / "seven.jsonl"
        assert _take_snapshot(db, out).exit_code == 0
        assert _header_of(out).get(_EPOCH_KEY) == 7

    def test_a_database_without_a_metadata_table_snapshots_epoch_zero(self, tmp_path: Path) -> None:
        db = tmp_path / "no-metadata.db"
        _bootstrap(db)
        _sql(db, "DROP TABLE _metadata")
        out = tmp_path / "no-metadata.jsonl"
        result = _take_snapshot(db, out)
        assert result.exit_code == 0, result.output
        assert _header_of(out).get(_EPOCH_KEY) == 0


# ---------------------------------------------------------------------------
# The bump
# ---------------------------------------------------------------------------


class TestEveryRestoreBumpsTheEpoch:
    @pytest.mark.parametrize(
        ("target", "header", "expected"),
        [
            pytest.param(None, 0, "1", id="fresh-target-header-0"),
            pytest.param("3", 1, "4", id="target-above-header"),
            pytest.param("1", 5, "6", id="header-above-target"),
            pytest.param("2", "absent", "3", id="header-without-the-key"),
            pytest.param("2", "no-header-line", "3", id="no-header-line"),
        ],
    )
    def test_the_new_epoch_is_one_above_the_larger_of_target_and_header(
        self, tmp_path: Path, target: str | None, header: int | str, expected: str
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        if target is not None:
            _set_epoch(db, target)
        if header == "no-header-line":
            snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("new")], with_header=False)
        elif header == "absent":
            snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("new")])
        else:
            snap = _write_snapshot(
                tmp_path / "s.jsonl", [_thought("new")], header=_header(restore_epoch=header)
            )

        result = _restore(db, snap)

        assert result.exit_code == 0, result.output
        assert _epoch(db) == expected
        assert _thought_ids(db) == {"new"}

    @pytest.mark.parametrize(
        "path",
        [
            "merge",
            "journalled-merge",
            "journal-override",
            "clear",
            "clear-identity",
            "re-embed",
            "skip-embeddings",
            "service",
        ],
    )
    def test_each_path_bumps_exactly_once(self, tmp_path: Path, path: str) -> None:
        journalled = path in ("journalled-merge", "journal-override")
        db = tmp_path / ("svc.db" if path == "service" else "t.db")
        if journalled:
            _bootstrap_journalled(db, ["j-0", "j-1"])
        else:
            _bootstrap(db)
        _set_epoch(db, "2")
        colliding = path == "journal-override"
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("j-0" if colliding else "fresh")])

        if path == "re-embed":
            _run_import(db, snap, re_embed=True, embedding_provider=_StubProvider())
        else:
            flags = {
                "journal-override": ["--orphan-journal-entries"],
                "clear": ["--clear"],
                "clear-identity": ["--clear", "--clear-identity"],
                "skip-embeddings": ["--skip-embeddings"],
                "service": ["--service", "svc"],
            }.get(path, [])
            db_arg = tmp_path / "ignored.db" if path == "service" else db
            result = _restore(db_arg, snap, *flags)
            assert result.exit_code == 0, result.output

        assert _epoch(db) == "3"

    def test_clear_identity_bumps_from_the_value_it_had_and_keeps_the_key(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _set_epoch(db, "5")
        _sql(db, "INSERT INTO _metadata (key, value) VALUES ('embedding_model_name', 'old-model')")
        _sql(db, "INSERT INTO _metadata (key, value) VALUES ('embedding_dimension', '3')")
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("new")])

        result = _restore(db, snap, "--clear", "--clear-identity")

        assert result.exit_code == 0, result.output
        assert (
            _sql(
                db,
                "SELECT key FROM _metadata WHERE key LIKE 'embedding_%' "
                "AND key != 'embedding_generation'",
            )
            == []
        )
        assert _epoch(db) == "6"

    @staticmethod
    def _previous_release_snapshot(tmp_path: Path) -> Path:
        """A header without the key, and rows without a revision, are what 0.7.2 wrote."""
        return _write_snapshot(
            tmp_path / "legacy.jsonl",
            [_thought("A"), _thought("B"), _edge("E", "A", "B"), _action("X", "A")],
            header=_header(embedding_model_name="old-model", embedding_dimension=3),
        )

    def test_a_snapshot_from_the_previous_release_bumps_the_epoch(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)

        result = _restore(db, self._previous_release_snapshot(tmp_path))

        assert _epoch(db) == "1"
        assert result.exit_code == 0, result.output

    def test_control_a_snapshot_from_the_previous_release_restores_its_rows(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)

        result = _restore(db, self._previous_release_snapshot(tmp_path))

        assert _revisions(db) == {
            "thought:A": 0,
            "thought:B": 0,
            "edge:E": 0,
            "action:X": 0,
        }
        assert result.exit_code == 0, result.output


class TestTheBumpIsAtomicWithTheRestore:
    @pytest.mark.parametrize("clear", [False, True])
    def test_a_failing_epoch_write_rolls_back_rows_deletions_and_epoch(
        self, tmp_path: Path, clear: bool
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "kept", 3)
        _set_epoch(db, "4")
        _sql(
            db,
            "CREATE TRIGGER reject_epoch_write BEFORE INSERT ON _metadata "
            f"WHEN NEW.key = '{_EPOCH_KEY}' "
            f"BEGIN SELECT RAISE(ABORT, '{_SENTINEL}'); END",
        )
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("added")])

        with pytest.raises(sqlite3.IntegrityError, match=_SENTINEL):
            _run_import(db, snap, clear=clear)

        assert _thought_ids(db) == {"kept"}
        assert _epoch(db) == "4"

    def test_control_a_malformed_record_after_valid_ones_changes_nothing(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "kept", 3)
        _set_epoch(db, "4")
        bad = _thought("bad")
        bad[1]["no_such_column"] = 1
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("good"), bad])

        result = _restore(db, snap, "--clear")

        assert result.exit_code != 0
        assert _thought_ids(db) == {"kept"}
        assert _epoch(db) == "4"

    def test_control_a_failed_restore_without_an_epoch_writes_none(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        bad = _thought("bad")
        bad[1]["no_such_column"] = 1
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("good"), bad])

        assert _restore(db, snap).exit_code != 0

        assert _thought_ids(db) == set()
        assert _epoch(db) is None


# ---------------------------------------------------------------------------
# Contention
# ---------------------------------------------------------------------------


def _restore_while_a_second_connection_takes_the_write_lock(
    db_path: Path, snapshot: Path, new_epoch: str
) -> None:
    """Run a restore that loses the write lock right after it began reading.

    The second connection takes ``BEGIN IMMEDIATE`` as soon as the first
    statement after the restore's ``BEGIN`` has finished -- the restore's first
    read -- so the restore's first write cannot be granted. The synchronization
    is a hook on the statement, not a sleep, and the only wait is the restore
    connection's 200 ms busy timeout. Once the restore has failed, the second
    connection writes *new_epoch* and commits.
    """

    async def _go() -> None:
        conn = await _open_restore_connection(db_path)
        await conn.execute("PRAGMA busy_timeout = 200")
        other = sqlite3.connect(db_path, isolation_level=None, timeout=0.2)
        real_execute = conn.execute
        seen_begin = False
        fired = False

        async def _execute(sql: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            nonlocal seen_begin, fired
            cursor = await real_execute(sql, *args, **kwargs)
            if seen_begin and not fired:
                fired = True
                other.execute("BEGIN IMMEDIATE")
            elif sql.strip().upper() == "BEGIN":
                seen_begin = True
            return cursor

        conn.execute = _execute  # type: ignore[method-assign]  # deliberate: hook on this connection
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                await _import_records_to_db(conn, snapshot)
            assert fired, "the second connection never took the write lock"
            other.execute(
                "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
                (_EPOCH_KEY, new_epoch),
            )
            other.execute("COMMIT")
        finally:
            conn.execute = real_execute  # type: ignore[method-assign]  # undo the deliberate hook
            other.close()
            await conn.close()

    asyncio.run(_go())


class TestContentionBetweenARestoreAndAnotherWriter:
    def _contended_database(self, tmp_path: Path) -> tuple[Path, Path]:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "held", 1)
        _set_epoch(db, "2")
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("added")])
        return db, snap

    def test_control_the_failed_attempt_leaves_only_the_other_writers_increment(
        self, tmp_path: Path
    ) -> None:
        db, snap = self._contended_database(tmp_path)

        _restore_while_a_second_connection_takes_the_write_lock(db, snap, "3")

        assert _thought_ids(db) == {"held"}
        assert _epoch(db) == "3"

    def test_the_retry_of_the_whole_restore_leaves_the_epoch_at_four(self, tmp_path: Path) -> None:
        db, snap = self._contended_database(tmp_path)
        _restore_while_a_second_connection_takes_the_write_lock(db, snap, "3")

        result = _restore(db, snap)

        assert result.exit_code == 0, result.output
        assert _thought_ids(db) == {"held", "added"}
        assert _epoch(db) == "4"


# ---------------------------------------------------------------------------
# Validation of the header value and of the stored value
# ---------------------------------------------------------------------------


class TestHeaderEpochValidation:
    @pytest.mark.parametrize("value", ["1", -1, 1.5, True, None], ids=repr)
    def test_a_malformed_header_epoch_is_refused_and_the_target_is_unchanged(
        self, tmp_path: Path, value: object
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "kept", 3)
        _set_epoch(db, "2")
        snap = _write_snapshot(
            tmp_path / "s.jsonl", [_thought("added")], header=_header(restore_epoch=value)
        )

        result = _restore(db, snap, "--clear")

        assert _thought_ids(db) == {"kept"}
        assert _epoch(db) == "2"
        assert result.exit_code != 0
        assert _EPOCH_KEY in result.output

    @pytest.mark.parametrize("value", ["1", -1, 1.5, True, None], ids=repr)
    def test_the_parser_raises_on_a_malformed_epoch(self, value: object) -> None:
        line = json.dumps(_header(restore_epoch=value))
        with pytest.raises(MalformedMetadataError) as caught:
            parse_snapshot_record(line, line_number=4)
        assert caught.value.line_number == 4
        assert _EPOCH_KEY in str(caught.value)

    @pytest.mark.parametrize("value", [0, 1, 40])
    def test_the_parser_carries_a_well_formed_epoch(self, value: int) -> None:
        record = parse_snapshot_record(json.dumps(_header(restore_epoch=value)), line_number=1)
        assert isinstance(record, MetadataRecord)
        assert record.restore_epoch == value

    def test_the_parser_reports_a_missing_epoch_as_none(self) -> None:
        record = parse_snapshot_record(json.dumps(_header()), line_number=1)
        assert isinstance(record, MetadataRecord)
        assert record.restore_epoch is None

    def test_control_a_non_string_model_name_is_refused(self) -> None:
        line = json.dumps(_header(embedding_model_name=123))
        with pytest.raises(MalformedMetadataError) as caught:
            parse_snapshot_record(line, line_number=1)
        assert "embedding_model_name" in str(caught.value)


class TestStoredEpochValidation:
    @pytest.mark.parametrize("stored", ["abc", "-2", "1.5", ""])
    def test_a_malformed_stored_epoch_fails_the_restore_and_writes_nothing(
        self, tmp_path: Path, stored: str
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "kept", 3)
        _set_epoch(db, stored)
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("added", 9)])

        result = _restore(db, snap, "--clear")

        assert _thought_ids(db) == {"kept"}
        assert _epoch(db) == stored
        assert result.exit_code != 0
        assert _EPOCH_KEY in result.output
        assert repr(stored) in result.output

    @pytest.mark.parametrize("stored", ["abc", "-2"])
    def test_a_malformed_stored_epoch_fails_the_snapshot_and_publishes_no_file(
        self, tmp_path: Path, stored: str
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _set_epoch(db, stored)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        out = out_dir / "s.jsonl"

        result = _take_snapshot(db, out)

        assert not out.exists()
        assert list(out_dir.iterdir()) == []
        assert result.exit_code != 0
        assert _EPOCH_KEY in result.output
        assert repr(stored) in result.output


class TestTheReader:
    """``read_restore_epoch`` is the one reader the CLI and the store share."""

    @staticmethod
    def _read(db_path: Path) -> int:
        from engrava.infrastructure.sqlite.core.restore_epoch import (
            read_restore_epoch,
        )

        async def _go() -> int:
            conn = await aiosqlite.connect(str(db_path))
            try:
                return await read_restore_epoch(conn)
            finally:
                await conn.close()

        return asyncio.run(_go())

    def test_the_key_constant_is_the_metadata_key(self) -> None:
        from engrava.infrastructure.sqlite.core.restore_epoch import (
            RESTORE_EPOCH_METADATA_KEY,
        )

        assert RESTORE_EPOCH_METADATA_KEY == _EPOCH_KEY

    def test_an_absent_key_reads_as_zero(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        assert self._read(db) == 0

    @pytest.mark.parametrize(("stored", "expected"), [("0", 0), ("7", 7), ("120", 120)])
    def test_a_stored_integer_is_read_back(
        self, tmp_path: Path, stored: str, expected: int
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _set_epoch(db, stored)
        assert self._read(db) == expected

    @pytest.mark.parametrize(
        "stored",
        [
            "abc",
            "-2",
            "1.5",
            "",
            " 3",
            "+3",
            "1_0",
            chr(0x0663),
            "3 ",
        ],  # chr(0x0663): Arabic-Indic 3
        ids=ascii,
    )
    def test_anything_else_raises_an_error_naming_the_key_and_the_value(
        self, tmp_path: Path, stored: str
    ) -> None:
        from engrava.infrastructure.sqlite.core.restore_epoch import (
            MalformedRestoreEpochError,
        )

        db = tmp_path / "t.db"
        _bootstrap(db)
        _set_epoch(db, stored)
        with pytest.raises(MalformedRestoreEpochError) as caught:
            self._read(db)
        assert _EPOCH_KEY in str(caught.value)
        assert repr(stored) in str(caught.value)

    def test_a_null_value_raises(self, tmp_path: Path) -> None:
        from engrava.infrastructure.sqlite.core.restore_epoch import (
            MalformedRestoreEpochError,
        )

        db = tmp_path / "t.db"
        _bootstrap(db)
        _sql(db, "INSERT INTO _metadata (key, value) VALUES (?, NULL)", (_EPOCH_KEY,))
        with pytest.raises(MalformedRestoreEpochError, match=_EPOCH_KEY):
            self._read(db)


# ---------------------------------------------------------------------------
# Restored revisions
# ---------------------------------------------------------------------------


class TestRestoredRevisionsGoAboveTheTargets:
    def test_a_merge_of_a_full_graph_lands_above_every_held_revision(self, tmp_path: Path) -> None:
        """Edges and actions cascade away with their thought, yet still come back above."""
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_graph(db, 7)
        snap = _write_snapshot(tmp_path / "s.jsonl", _graph(2))

        result = _restore(db, snap)

        assert _revisions(db) == {
            "thought:A": 8,
            "thought:B": 8,
            "edge:E": 8,
            "action:X": 8,
        }
        assert result.exit_code == 0, result.output

    @pytest.mark.parametrize("table", ["thought", "edge", "action"])
    def test_a_record_without_a_revision_lands_above_the_held_one(
        self, tmp_path: Path, table: str
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_graph(db, 7)
        record = {
            "thought": _thought("A"),
            "edge": _edge("E", "A", "B"),
            "action": _action("X", "A"),
        }[table]
        snap = _write_snapshot(tmp_path / "s.jsonl", [record])

        result = _restore(db, snap)

        assert _revisions(db)[f"{table}:{record[1][table + '_id']}"] == 8
        assert result.exit_code == 0, result.output

    def test_a_clear_restore_comes_back_above_what_the_cleared_rows_held(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_graph(db, 7)
        snap = _write_snapshot(tmp_path / "s.jsonl", _graph(2))

        result = _restore(db, snap, "--clear")

        assert _revisions(db) == {
            "thought:A": 8,
            "thought:B": 8,
            "edge:E": 8,
            "action:X": 8,
        }
        assert result.exit_code == 0, result.output

    def test_the_journal_override_comes_back_above_the_colliding_rows(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap_journalled(db, ["j-0", "j-1"])
        _sql(db, "UPDATE thought SET revision = 7")
        _set_epoch(db, "2")
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("j-0", 2), _thought("j-1", 2)])

        result = _restore(db, snap, "--orphan-journal-entries")

        assert _revisions(db) == {"thought:j-0": 8, "thought:j-1": 8}
        assert _epoch(db) == "3"
        assert result.exit_code == 0, result.output

    def test_a_re_embed_restore_comes_back_above_the_colliding_thought(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "t-1", 7)
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("t-1", 2)])

        _run_import(db, snap, re_embed=True, embedding_provider=_StubProvider())

        assert _revisions(db) == {"thought:t-1": 8}

    @pytest.mark.parametrize("clear", [False, True])
    def test_a_repeated_record_goes_above_the_copy_restored_before_it(
        self, tmp_path: Path, clear: bool
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        if clear:
            _put_thought(db, "unrelated", 1)
        records: list[_Record] = [
            _thought("A", 4),
            _thought("A", 2),
            _thought("B", 4),
            _thought("B", 2),
            _edge("E", "A", "B", 4),
            _edge("E", "A", "B", 2),
            _action("X", "A", 4),
            _action("X", "A", 2),
        ]
        snap = _write_snapshot(tmp_path / "s.jsonl", records)

        result = _restore(db, snap, *(["--clear"] if clear else []))

        assert _revisions(db) == {
            "thought:A": 5,
            "thought:B": 5,
            "edge:E": 5,
            "action:X": 5,
        }
        assert result.exit_code == 0, result.output

    def test_a_repeated_parent_goes_above_its_first_copy_and_still_cascades_its_children(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        records = [_thought("A", 4), _thought("B", 4), _edge("E", "A", "B", 4), _thought("A", 2)]
        snap = _write_snapshot(tmp_path / "s.jsonl", records)

        result = _restore(db, snap)

        assert _revisions(db) == {"thought:A": 5, "thought:B": 4}
        assert result.exit_code == 0, result.output

    def test_control_a_snapshot_revision_above_the_held_one_is_kept(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_graph(db, 7)
        snap = _write_snapshot(tmp_path / "s.jsonl", _graph(9))

        result = _restore(db, snap)

        assert _revisions(db) == {
            "thought:A": 9,
            "thought:B": 9,
            "edge:E": 9,
            "action:X": 9,
        }
        assert result.exit_code == 0, result.output

    def test_control_rows_the_target_does_not_hold_keep_the_snapshot_value(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        snap = _write_snapshot(tmp_path / "s.jsonl", _graph(4))

        result = _restore(db, snap)

        assert _revisions(db) == {
            "thought:A": 4,
            "thought:B": 4,
            "edge:E": 4,
            "action:X": 4,
        }
        assert result.exit_code == 0, result.output

    def test_control_rows_the_target_does_not_hold_and_the_snapshot_omits_get_the_default(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        snap = _write_snapshot(tmp_path / "s.jsonl", _graph(None))

        result = _restore(db, snap)

        assert _revisions(db) == {
            "thought:A": 0,
            "thought:B": 0,
            "edge:E": 0,
            "action:X": 0,
        }
        assert result.exit_code == 0, result.output


class TestTheRevisionFloorLeavesNothingBehind:
    @pytest.mark.parametrize("outcome", ["commits", "fails"])
    def test_control_no_temporary_table_survives_the_restore(
        self, tmp_path: Path, outcome: str
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_graph(db, 7)
        records = _graph(2)
        if outcome == "fails":
            bad = _thought("bad")
            bad[1]["no_such_column"] = 1
            records.append(bad)
        snap = _write_snapshot(tmp_path / "s.jsonl", records)

        async def _go() -> tuple[list[Any], bool]:
            conn = await _open_restore_connection(db)
            try:
                if outcome == "fails":
                    with pytest.raises(click.ClickException):
                        await _import_records_to_db(conn, snap)
                else:
                    await _import_records_to_db(conn, snap)
                cursor = await conn.execute("SELECT name FROM sqlite_temp_master")
                return [tuple(row) for row in await cursor.fetchall()], conn.in_transaction
            finally:
                await conn.close()

        leftovers, in_transaction = asyncio.run(_go())

        assert leftovers == []
        assert not in_transaction


# ---------------------------------------------------------------------------
# The journal
# ---------------------------------------------------------------------------


def _journal_state(db_path: Path) -> tuple[int, bool]:
    """Return the journal's row count and whether its hash chain verifies."""

    async def _go() -> bool:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        try:
            return (await SqliteEngravaCore(conn).verify_journal()).valid
        finally:
            await conn.close()

    count = _sql(db_path, "SELECT COUNT(*) FROM journal_entry")[0][0]
    return count, asyncio.run(_go())


class TestTheEpochWriteIsNotJournalled:
    @pytest.mark.parametrize(
        ("flags", "colliding", "expected_entries"),
        [
            pytest.param([], False, 2, id="journalled-merge-without-collision"),
            pytest.param(["--orphan-journal-entries"], True, 2, id="override"),
            pytest.param(["--clear"], False, 0, id="clear"),
        ],
    )
    def test_control_the_journal_stays_valid_and_gains_no_entry(
        self, tmp_path: Path, flags: list[str], colliding: bool, expected_entries: int
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap_journalled(db, ["j-0", "j-1"])
        assert _journal_state(db) == (2, True)
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("j-0" if colliding else "fresh")])

        result = _restore(db, snap, *flags)

        assert result.exit_code == 0, result.output
        assert _journal_state(db) == (expected_entries, True)

    def test_control_the_collision_gate_still_refuses_a_collision(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap_journalled(db, ["j-0", "j-1"])
        _set_epoch(db, "2")
        snap = _write_snapshot(tmp_path / "s.jsonl", [_thought("j-0", 2)])

        result = _restore(db, snap)

        assert result.exit_code != 0
        assert "--orphan-journal-entries" in result.output
        assert _epoch(db) == "2"
        assert _revisions(db) == {"thought:j-0": 0, "thought:j-1": 0}
        assert _journal_state(db) == (2, True)
