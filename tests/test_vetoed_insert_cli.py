"""The CLI reports a vetoed thought insert instead of printing a success row.

``engrava remember`` and ``engrava query 'CREATE THOUGHT ...'`` (bare and configured) exit 1
with the veto diagnostic and store nothing. ``engrava restore`` fails on a snapshot thought a
``BEFORE INSERT`` trigger skips, naming the snapshot line and the thought id, and its existing
rollback undoes the whole transaction: the target and its restore epoch stay as they were.
The trigger lives in the database file, so every connection a command opens sees it.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import SqliteEngravaCore
from engrava.cli.main import cli
from tests._vetoed_insert_support import MARKER, install_veto_trigger_sync
from tests.test_restore_epoch import (
    _bootstrap,
    _bootstrap_journalled,
    _epoch,
    _put_thought,
    _restore,
    _sql,
    _thought,
    _thought_ids,
    _write_snapshot,
)

if TYPE_CHECKING:
    from pathlib import Path

_CREATE = (
    "CREATE THOUGHT 'veto-q' SET thought_type = OBSERVATION, essence = 'e', "
    f"content = '{MARKER} via query', priority = P2, lifecycle_status = ACTIVE, source = 'cli'"
)
AUDITED = pytest.mark.parametrize("audited", [False, True], ids=["bare", "audited"])


def _database(path: Path, *, audited: bool) -> Path:
    async def build() -> None:
        conn = await aiosqlite.connect(str(path))
        try:
            await SqliteEngravaCore(conn, journal_enabled=True).ensure_schema()
            await conn.commit()
        finally:
            await conn.close()

    asyncio.run(build())
    install_veto_trigger_sync(str(path), audited=audited)
    return path


def _count(path: Path, table: str) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608 -- a test literal


class TestRememberAndQuery:
    @AUDITED
    def test_remember_exits_one_with_the_diagnostic_and_stores_nothing(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = _database(tmp_path / "r.db", audited=audited)

        result = CliRunner().invoke(cli, ["--db", str(db), "remember", f"{MARKER} remembered"])

        assert result.exit_code == 1
        assert "a BEFORE INSERT trigger on thought skipped the insert of" in result.output
        assert _count(db, "thought") == 0
        assert _count(db, "journal_entry") == 0
        assert _count(db, "audit_log") == 0

    def test_control_an_accepted_remember_stores_a_thought(self, tmp_path: Path) -> None:
        db = _database(tmp_path / "r.db", audited=True)
        result = CliRunner().invoke(cli, ["--db", str(db), "remember", "an accepted memory"])
        assert result.exit_code == 0, result.output
        assert _count(db, "thought") == 1

    @AUDITED
    def test_a_bare_query_exits_one_with_no_success_row(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = _database(tmp_path / "q.db", audited=audited)

        result = CliRunner().invoke(cli, ["--db", str(db), "query", _CREATE])

        assert result.exit_code == 1
        assert result.stdout == ""
        assert "skipped the insert of veto-q; nothing was stored" in result.stderr
        assert _count(db, "thought") == 0
        assert _count(db, "audit_log") == 0

    @AUDITED
    def test_a_configured_query_exits_one_with_no_success_row(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = _database(tmp_path / "q.db", audited=audited)
        config = tmp_path / "engrava.yaml"
        config.write_text(f"database:\n  path: {db}\njournal:\n  enabled: true\n", encoding="utf-8")

        result = CliRunner().invoke(cli, ["--config", str(config), "query", _CREATE])

        assert result.exit_code == 1
        assert result.stdout == ""
        assert "skipped the insert of veto-q; nothing was stored" in result.stderr
        assert _count(db, "thought") == 0
        assert _count(db, "journal_entry") == 0
        assert _count(db, "audit_log") == 0


def _veto_record(thought_id: str) -> tuple[str, dict[str, Any]]:
    table, data = _thought(thought_id)
    return table, {**data, "content": f"{MARKER} snapshot content for {thought_id}"}


def _arm(db: Path, *, audited: bool) -> None:
    install_veto_trigger_sync(str(db), audited=audited)


class TestRestore:
    def _assert_refused(self, result: Any, line: int, thought_id: str) -> None:  # noqa: ANN401
        assert result.exit_code == 1
        assert f"snapshot line {line}" in result.output
        assert thought_id in result.output
        assert "BEFORE INSERT trigger" in result.output

    @AUDITED
    def test_a_merge_restore_fails_and_leaves_the_target_and_epoch(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _arm(db, audited=audited)
        snapshot = _write_snapshot(tmp_path / "s.jsonl", [_thought("OK1"), _veto_record("VETOED")])
        epoch = _epoch(db)

        result = _restore(db, snapshot)

        self._assert_refused(result, 3, "VETOED")
        assert _thought_ids(db) == set()
        assert _epoch(db) == epoch
        assert _count(db, "audit_log") == 0

    @AUDITED
    def test_a_journal_gated_plain_insert_restore_fails_and_leaves_the_target(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap_journalled(db, ["J1"])
        _arm(db, audited=audited)
        snapshot = _write_snapshot(tmp_path / "s.jsonl", [_thought("OK1"), _veto_record("VETOED")])
        epoch = _epoch(db)

        result = _restore(db, snapshot)

        self._assert_refused(result, 3, "VETOED")
        assert _thought_ids(db) == {"J1"}
        assert _epoch(db) == epoch
        assert _count(db, "audit_log") == 0

    @AUDITED
    def test_a_clear_restore_fails_and_its_deletions_roll_back(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "HELD", 1)
        _arm(db, audited=audited)
        snapshot = _write_snapshot(tmp_path / "s.jsonl", [_thought("OK1"), _veto_record("VETOED")])
        epoch = _epoch(db)

        result = _restore(db, snapshot, "--clear")

        self._assert_refused(result, 3, "VETOED")
        assert _thought_ids(db) == {"HELD"}
        assert _epoch(db) == epoch
        assert _count(db, "audit_log") == 0

    @AUDITED
    def test_a_vetoed_replacement_of_an_existing_id_restores_the_old_row(
        self, tmp_path: Path, audited: bool
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "HELD", 4)
        _arm(db, audited=audited)
        snapshot = _write_snapshot(tmp_path / "s.jsonl", [_thought("NEW1"), _veto_record("HELD")])
        epoch = _epoch(db)

        result = _restore(db, snapshot)

        self._assert_refused(result, 3, "HELD")
        assert _thought_ids(db) == {"HELD"}
        content, revision = _sql(
            db, "SELECT content, revision FROM thought WHERE thought_id = 'HELD'"
        )[0]
        assert content == "held content"
        assert revision == 4
        assert _epoch(db) == epoch
        assert _count(db, "audit_log") == 0

    def test_control_a_restore_without_a_veto_still_restores(self, tmp_path: Path) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _arm(db, audited=True)
        snapshot = _write_snapshot(tmp_path / "s.jsonl", [_thought("OK1"), _thought("OK2")])

        result = _restore(db, snapshot)

        assert result.exit_code == 0, result.output
        assert _thought_ids(db) == {"OK1", "OK2"}
