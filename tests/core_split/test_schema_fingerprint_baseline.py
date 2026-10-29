"""Schema-fingerprint baseline, captured at the base before any collaborator move.

For every historical core schema version (2 through 21) plus a fresh bootstrap
at head, ``ensure_schema`` is run to completion and the resulting
``PRAGMA user_version`` and the sorted, whitespace-normalised ``sqlite_master``
rows are recorded. This does not assert fresh-equals-migrated structural
parity -- ``tests/test_migration_upgrade_chains.py`` already owns that
property -- it is a pure regression baseline: the collaborator extractions in
this programme touch retrieval, lifecycle and metrics code, never schema DDL
or the migration registry, so this fingerprint must come out identical before
and after every one of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import aiosqlite
import pytest

from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests.test_migration_upgrade_chains import (
    _bootstrap_core_at_version,
    _norm_sql,
    _user_version,
)

_DATA_PATH = Path(__file__).parent / "data" / "schema_fingerprint.json"
_SEED_VERSIONS: list[int | None] = [None, *range(2, 22)]


async def _fingerprint_for(seed: int | None) -> dict[str, object]:
    """Bootstrap at ``seed`` (or fresh, when ``None``), migrate, and fingerprint."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    try:
        if seed is not None:
            await _bootstrap_core_at_version(conn, seed)
        store = SqliteEngravaCore(conn)
        await store.ensure_schema()
        user_version = await _user_version(conn)
        cursor = await conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name, tbl_name"
        )
        rows = await cursor.fetchall()
        norm_rows = [
            [row[0], row[1], row[2], _norm_sql(row[3]) if row[3] else row[3]] for row in rows
        ]
        return {"user_version": user_version, "rows": norm_rows}
    finally:
        await conn.close()


@pytest.mark.parametrize("seed", _SEED_VERSIONS, ids=lambda s: "fresh" if s is None else str(s))
async def test_schema_fingerprint_matches_the_base_baseline(seed: int | None) -> None:
    """``ensure_schema``'s resulting shape at this seed matches the base baseline.

    A planted mutation this test must catch: change one
    index definition in a migration step -- the normalised ``sqlite_master``
    row for that index's seed version(s) then differs from the checked-in
    fingerprint and this assertion goes red.
    """
    checked_in = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    live = await _fingerprint_for(seed)
    assert live == checked_in[str(seed)], (
        f"schema fingerprint at seed={seed!r} drifted from the base baseline; "
        "if this is an intended schema/migration change, regenerate "
        "tests/core_split/data/schema_fingerprint.json"
    )
