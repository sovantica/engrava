"""The CLI's read-only probe builds a URI on purpose and still reads a ``file:`` name as a file.

``_read_only_connection`` opens the database with a ``mode=ro`` URI built from the
absolute path, percent-encoded, so it is not routed through the read-write name
helper. A relative name that starts with ``file:`` must still be that file, and
not a same-named database one directory level down, on a SQLite built with URI
handling on or off.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from engrava.cli.memory_commands import _read_only_connection
from engrava.infrastructure.sqlite.aiosqlite_connect import read_only_uri

if TYPE_CHECKING:
    import pytest


def _stamp(path: Path, version: int) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(f"PRAGMA user_version = {version}")
        connection.commit()
    finally:
        connection.close()


async def test_a_file_prefixed_name_is_read_as_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _stamp(tmp_path / "file:probe.db", 5)
    _stamp(tmp_path / "probe.db", 9)

    async with _read_only_connection(Path("file:probe.db")) as conn:
        cursor = await conn.execute("PRAGMA user_version")
        row = await cursor.fetchone()

    assert row is not None
    assert row[0] == 5


async def test_the_probe_connects_by_the_shared_read_only_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI and the store builder spell the read-only URI with one function."""
    from engrava.cli import memory_commands

    monkeypatch.chdir(tmp_path)
    _stamp(tmp_path / "what?#50%.db", 5)
    built: list[tuple[Path, str]] = []
    connected: list[tuple[str, dict[str, object]]] = []
    real_uri = memory_commands.read_only_uri
    real_connect = memory_commands.connect

    def _uri_spy(path: Path) -> str:
        uri = real_uri(path)
        built.append((path, uri))
        return uri

    async def _connect_spy(database: str, **kwargs: object) -> object:
        connected.append((database, dict(kwargs)))
        return await real_connect(database, **kwargs)

    monkeypatch.setattr(memory_commands, "read_only_uri", _uri_spy)
    monkeypatch.setattr(memory_commands, "connect", _connect_spy)

    async with _read_only_connection(Path("what?#50%.db")) as conn:
        cursor = await conn.execute("PRAGMA user_version")
        row = await cursor.fetchone()

    assert row is not None
    assert row[0] == 5
    assert [path for path, _ in built] == [Path("what?#50%.db")]
    assert connected == [(built[0][1], {"uri": True})]
    assert built[0][1] == read_only_uri(Path("what?#50%.db"))
