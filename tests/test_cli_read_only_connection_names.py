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
