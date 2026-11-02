"""A REFLECTION with a damaged stored payload does not block the delete that retires it.

A damaged thought is otherwise deleted like any other, so a healthy source must stay
deletable when a REFLECTION it fed has a payload column that cannot be decoded. The
REFLECTION is retired like any other (the flip never touches its payload columns); with
the journal on, both images read the damaged column as empty and the entry lists it
under ``damaged_columns``, as a delete's before-image does, without any stored text.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from engrava import SqliteEngravaCore
from engrava.domain.models.provenance import ProvenanceContext
from tests._corrupt_record_support import (
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    damage_thought,
    indexed_expressions_evaluate,
    malform_provenance,
    open_connection,
)
from tests._delete_reflection_support import DELETE_PATHS, REPORTED_WHEN_DELETED, make_world

if TYPE_CHECKING:
    from pathlib import Path

#: Hygiene GC is left out: a pass reads every ACTIVE thought and REFLECTION first and refuses a
#: damaged one with ``CorruptRecordError`` before it deletes anything, with or without this change.
_PATHS = [path for path in DELETE_PATHS if path != "hygiene_gc"]

#: The damages a payload can carry that are cheap to build (not the deep-nesting ones).
_DAMAGES = [
    damage
    for damage in THOUGHT_DAMAGES
    if damage.name
    in {
        "nul-after-object",
        "top-level-array",
        "invalid-utf8-metadata-text",
        "invalid-utf8-provenance-text",
        "provenance-fails-its-model",
        "both-columns",
    }
]


async def _payload_cells(world_conn: object, thought_id: str) -> tuple[object, object]:
    """The two payload columns of one row, as bytes."""
    cursor = await world_conn.execute(  # type: ignore[attr-defined]
        "SELECT CAST(metadata_json AS BLOB), CAST(provenance AS BLOB) FROM thought "
        "WHERE thought_id = ?",
        (thought_id,),
    )
    row = await cursor.fetchone()
    return row[0], row[1]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
async def test_a_damaged_reflection_is_retired_and_the_delete_goes_through(
    path: str, damage: Damage, tmp_path: Path
) -> None:
    world = await make_world(path, tmp_path, journal=True)
    try:
        await damage_thought(world.store._db, "r1", damage)
        before = await _payload_cells(world.store._db, "r1")

        assert await world.delete() == REPORTED_WHEN_DELETED[path]

        assert await world.status(world.target) is None
        assert await world.status("r1") == "ARCHIVED"
        assert await _payload_cells(world.store._db, "r1") == before
        entries = await world.journal()
        (updated,) = [delta for kind, target, delta in entries if kind == "UPDATE_THOUGHT"]
        assert updated["damaged_columns"] == list(damage.columns)
        assert updated["before"]["lifecycle_status"] == "ACTIVE"  # type: ignore[index]
        assert updated["after"]["lifecycle_status"] == "ARCHIVED"  # type: ignore[index]
        assert SENTINEL not in json.dumps(entries)
    finally:
        await world.close()


@pytest.mark.parametrize("path", DELETE_PATHS)
async def test_a_healthy_reflection_journals_no_damaged_columns(path: str, tmp_path: Path) -> None:
    world = await make_world(path, tmp_path, journal=True)
    try:
        await world.delete()

        (updated,) = [d for kind, _, d in await world.journal() if kind == "UPDATE_THOUGHT"]
        assert "damaged_columns" not in updated
    finally:
        await world.close()


async def test_a_reflection_whose_provenance_sqlite_cannot_parse_is_retired(
    tmp_path: Path,
) -> None:
    world = await make_world("delete_thought", tmp_path, journal=True)
    await world.store.update_thought("r1", provenance=ProvenanceContext(session_id="sess-xyz"))
    await world.close()
    malform_provenance(world.db_path, "sess-xyz")
    assert indexed_expressions_evaluate(world.db_path, "r1") is False

    conn = await open_connection(world.db_path)
    try:
        store = SqliteEngravaCore(conn, journal_enabled=True, ttl_strategy="delete")

        assert await store.delete_thought(world.target) is True

        cursor = await conn.execute("SELECT lifecycle_status FROM thought WHERE thought_id = 'r1'")
        assert (await cursor.fetchone())[0] == "ARCHIVED"
        cursor = await conn.execute(
            "SELECT delta FROM journal_entry WHERE mutation_type = 'UPDATE_THOUGHT' "
            "AND target_id = 'r1' ORDER BY sequence_number DESC LIMIT 1"
        )
        assert json.loads((await cursor.fetchone())[0])["damaged_columns"] == ["provenance"]
    finally:
        await conn.close()
