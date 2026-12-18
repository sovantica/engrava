"""``engrava restore`` refuses a payload the next ``snapshot`` would refuse.

``snapshot`` and ``export`` refuse a thought whose ``metadata_json`` or ``provenance``
(or an edge whose ``metadata_json``) cannot be decoded and validated the way every read
of the row does it. A restore that stored such a payload would leave a database whose
next snapshot fails. The snapshot record boundary therefore runs the same check on the
strings a snapshot carries and refuses the first damaged column with the table, the
column and the line, inside the restore transaction, so the target is left as it was.

The cases that pass on a build without the check (the ``control`` ones) pin what was
already refused or accepted, so the check changes nothing else.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import (
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.main import cli
from tests.test_snapshot_records import _dump_table, _seed_db

if TYPE_CHECKING:
    from pathlib import Path

_TABLES = ("thought", "edge", "embedding", "action", "journal_entry", "_metadata")
_DEPTH = 300


def _thought(thought_id: str, **columns: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return a thought ``data`` mapping with the required columns and ``columns``."""
    return {
        "thought_id": thought_id,
        "thought_type": "OBSERVATION",
        "essence": f"essence {thought_id}",
        "content": f"content {thought_id}",
        "priority": "P2",
        **columns,
    }


def _edge(edge_id: str, **columns: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return an edge ``data`` mapping between the two thoughts a test seeds."""
    return {
        "edge_id": edge_id,
        "from_thought_id": "valid",
        "to_thought_id": "valid",
        "edge_type": "RELATES_TO",
        **columns,
    }


def _write_snapshot(path: Path, records: list[tuple[str, dict[str, Any]]]) -> Path:
    """Write ``records`` as ``(table, data)`` lines after no header."""
    path.write_text(
        "\n".join(json.dumps({"_type": table, "data": data}) for table, data in records) + "\n",
        encoding="utf-8",
    )
    return path


def _seed_target(db_path: Path) -> None:
    """Give the target a journalled thought, an embedding identity and a restore epoch."""

    async def _go() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(conn, journal_enabled=True)
            await store.ensure_schema()
            # Through the journalled API, so the journal holds a real entry.
            await store.create_thought(
                ThoughtRecord(
                    thought_id="keep",
                    essence="kept essence",
                    content="kept content",
                    thought_type=ThoughtType.OBSERVATION,
                    source="test",
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    priority=Priority.P2,
                    created_cycle=1,
                    updated_cycle=1,
                )
            )
            await conn.execute(
                "INSERT OR REPLACE INTO _metadata (key, value) VALUES "
                "('embedding_model_name', 'seeded-model'), ('embedding_dimension', '3'), "
                "('restore_epoch', '4')"
            )
            await conn.commit()
        finally:
            await conn.close()

    asyncio.run(_go())


def _state(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Return every row of the tables a restore may touch, in a comparable form."""
    conn = sqlite3.connect(str(db_path))
    try:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()  # noqa: S608
            for table in _TABLES
        }
    finally:
        conn.close()


_NESTED = '{"a":' * _DEPTH + "1" + "}" * _DEPTH

#: ``(id, table, data, damaged column, red at the base)``.
_BAD_RECORDS: list[tuple[str, str, dict[str, Any], str, bool]] = [
    (
        "thought-array-metadata",
        "thought",
        _thought("bad", metadata_json="[]"),
        "metadata_json",
        True,
    ),
    (
        "thought-malformed-metadata",
        "thought",
        _thought("bad", metadata_json='{"a": '),
        "metadata_json",
        True,
    ),
    (
        "thought-nested-metadata",
        "thought",
        _thought("bad", metadata_json=_NESTED),
        "metadata_json",
        True,
    ),
    ("edge-array-metadata", "edge", _edge("bad", metadata_json="[]"), "metadata_json", True),
    (
        "thought-malformed-provenance",
        "thought",
        _thought("bad", provenance="{not json"),
        "provenance",
        True,
    ),
    ("thought-array-provenance", "thought", _thought("bad", provenance="[]"), "provenance", True),
    # Already refused by the scalar checks: the control that the change leaves alone.
    (
        "control-json-array-value",
        "thought",
        _thought("bad", metadata_json=[1, 2]),
        "metadata_json",
        False,
    ),
]


@pytest.mark.parametrize("clear", [True, False], ids=["clear", "merge"])
@pytest.mark.parametrize(
    ("table", "data", "column"),
    [pytest.param(table, data, column, id=case) for case, table, data, column, _ in _BAD_RECORDS],
)
def test_restore_refuses_a_payload_the_snapshot_would_refuse(
    tmp_path: Path, table: str, data: dict[str, Any], column: str, clear: bool
) -> None:
    """A bad record after a valid one is refused with table, column and line; nothing changes."""
    target = tmp_path / "target.db"
    _seed_target(target)
    before = _state(target)
    assert before["journal_entry"], "the seed left the journal empty"
    assert ("restore_epoch", "4") in before["_metadata"]
    snapshot = _write_snapshot(
        tmp_path / "snapshot.jsonl",
        [("thought", _thought("valid")), (table, data)],
    )
    arguments = ["--db", str(target), "restore", "-i", str(snapshot)]
    if clear:
        arguments.append("--clear")

    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 1, result.output
    assert f"line 2 for table {table!r}" in result.output
    assert f"column {column!r}" in result.output
    assert _state(target) == before


def test_a_refused_restore_into_a_fresh_target_stores_no_row(tmp_path: Path) -> None:
    """The same refusal on a target that did not exist leaves its tables empty."""
    target = tmp_path / "target.db"
    snapshot = _write_snapshot(
        tmp_path / "snapshot.jsonl",
        [("thought", _thought("valid")), ("thought", _thought("bad", metadata_json="[]"))],
    )

    result = CliRunner().invoke(cli, ["--db", str(target), "restore", "-i", str(snapshot)])

    assert result.exit_code == 1, result.output
    state = _state(target)
    assert state["thought"] == []
    assert state["edge"] == []


def test_round_trip_keeps_stored_payload_text_and_every_row(tmp_path: Path) -> None:
    """The populated four-table fixture restores column for column, text exactly, epoch moved."""
    source = tmp_path / "source.db"
    _seed_db(source)
    duplicate_keys = '{"a": 1, "a": 2}'
    conn = sqlite3.connect(source)
    try:
        # An empty payload (reads as empty metadata) and one with a repeated key.
        conn.execute("UPDATE thought SET metadata_json = '' WHERE thought_id = 'thought-001'")
        conn.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'thought-002'",
            (duplicate_keys,),
        )
        conn.execute("UPDATE edge SET metadata_json = ?", (duplicate_keys,))
        conn.commit()
    finally:
        conn.close()
    snapshot = tmp_path / "snapshot.jsonl"
    taken = CliRunner().invoke(cli, ["--db", str(source), "snapshot", "-o", str(snapshot)])
    assert taken.exit_code == 0, taken.output
    target = tmp_path / "target.db"

    result = CliRunner().invoke(cli, ["--db", str(target), "restore", "-i", str(snapshot)])

    assert result.exit_code == 0, result.output
    for table in ("thought", "edge", "embedding", "action"):
        source_rows = asyncio.run(_dump_table(source, table))
        assert source_rows, f"seed left {table} empty"
        assert asyncio.run(_dump_table(target, table)) == source_rows, table
    stored = {
        row["thought_id"]: row["metadata_json"]
        for row in asyncio.run(_dump_table(target, "thought"))
    }
    assert stored["thought-001"] == ""
    assert stored["thought-002"] == duplicate_keys
    (edge,) = asyncio.run(_dump_table(target, "edge"))
    assert edge["metadata_json"] == duplicate_keys
    # The epoch of the restored database, as the next snapshot records it in its header.
    again = tmp_path / "again.jsonl"
    next_snapshot = CliRunner().invoke(cli, ["--db", str(target), "snapshot", "-o", str(again)])
    assert next_snapshot.exit_code == 0, next_snapshot.output
    header = json.loads(again.read_text(encoding="utf-8").splitlines()[0])
    assert header["restore_epoch"] == 1
    first = json.loads(snapshot.read_text(encoding="utf-8").splitlines()[0])
    assert first["restore_epoch"] == 0
