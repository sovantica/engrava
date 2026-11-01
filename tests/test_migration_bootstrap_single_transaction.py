"""A fresh bootstrap is one write transaction built from the statements of the script.

``schema_core.sql`` used to run through ``executescript``, which commits before
it runs and as it goes, so it could not join a transaction taken to decide
whether to bootstrap at all. The bootstrap now splits the script into its
statements and runs them in a single ``BEGIN IMMEDIATE`` transaction whose last
statement is the version stamp. These tests pin what that must keep: the schema
is the one the script declares, everything lands in one transaction, and a
cancellation rolls the whole thing back like a failure does.
"""

from __future__ import annotations

import asyncio
import sqlite3
from importlib import resources
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from tests._migration_race_support import record_statements

if TYPE_CHECKING:
    from pathlib import Path


def _schema_sql() -> str:
    return (
        resources.files("engrava.infrastructure.sqlite")
        .joinpath("schema_core.sql")
        .read_text(encoding="utf-8")
    )


def _objects(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    """Every schema object in creation order: kind, name, table, and its SQL text."""
    return conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY rowid"
    ).fetchall()


async def test_the_split_statements_build_exactly_the_schema_the_script_declares(
    tmp_path: Path,
) -> None:
    """Running the statements one by one is the same as running the script."""
    reference = sqlite3.connect(tmp_path / "script.db")
    reference.executescript(_schema_sql())
    expected = _objects(reference)
    expected_version = reference.execute("PRAGMA user_version").fetchone()[0]
    reference.close()

    path = tmp_path / "bootstrapped.db"
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        await SqliteEngravaCore(db).ensure_schema()
    actual_conn = sqlite3.connect(path)
    try:
        actual = _objects(actual_conn)
        actual_version = actual_conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        actual_conn.close()

    assert [tuple(row) for row in actual] == [tuple(row) for row in expected]
    assert actual_version == expected_version


async def test_the_whole_bootstrap_runs_in_one_transaction_that_stamps_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    statements = record_statements(monkeypatch)
    async with aiosqlite.connect(tmp_path / "one.db") as db:
        db.row_factory = aiosqlite.Row
        await SqliteEngravaCore(db).ensure_schema()

    # No script is handed to the driver whole: every recorded statement is one.
    assert all(text.count("CREATE TABLE") <= 1 for text in statements)
    assert statements.count("BEGIN IMMEDIATE") == 1
    begin = statements.index("BEGIN IMMEDIATE")
    commit = statements.index("commit", begin)
    # The decision to bootstrap is taken from reads made after the lock: the version
    # is read again first, and the checks that the file is empty follow it. Only
    # the first version read (a hint of which path to take) precedes the lock.
    assert statements[begin + 1] == "PRAGMA user_version"
    assert [text for text in statements[:begin] if "sqlite_master" in text] == []
    assert [text for text in statements[begin:commit] if "sqlite_master" in text]
    stamps = [i for i, text in enumerate(statements) if "PRAGMA user_version =" in text]
    assert len(stamps) == 1
    assert begin < stamps[0] < commit
    # The stamp is the last statement of the transaction apart from the read-back.
    assert statements[stamps[0] + 1 : commit] == ["PRAGMA user_version"]


async def test_a_cancellation_mid_bootstrap_rolls_everything_back(tmp_path: Path) -> None:
    async with aiosqlite.connect(tmp_path / "cancelled.db") as db:
        db.row_factory = aiosqlite.Row
        core = SqliteEngravaCore(db)
        real_execute = db.execute

        async def _cancel_at_the_fts_table(sql: str, *args: object, **kwargs: object) -> object:
            if "CREATE VIRTUAL TABLE IF NOT EXISTS thought_fts" in sql:
                raise asyncio.CancelledError
            return await real_execute(sql, *args, **kwargs)

        db.execute = _cancel_at_the_fts_table  # type: ignore[method-assign]
        try:
            with pytest.raises(asyncio.CancelledError):
                await core.ensure_schema()
        finally:
            db.execute = real_execute  # type: ignore[method-assign]

        assert db.in_transaction is False
        version = await (await db.execute("PRAGMA user_version")).fetchone()
        assert version is not None
        assert version[0] == 0
        names = await (await db.execute("SELECT name FROM sqlite_master")).fetchall()
        assert list(names) == []

        await core.ensure_schema()
        version = await (await db.execute("PRAGMA user_version")).fetchone()
        assert version is not None
        assert version[0] == 22
