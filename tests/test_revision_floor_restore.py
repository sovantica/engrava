"""A restore under the revision floor: a restored row's revision is the highest of three values.

A restore writes its rows with ``INSERT OR REPLACE``, so the ``AFTER INSERT`` trigger of each
table runs for them. A restored row therefore comes back with the highest of:

* the revision the snapshot records for it;
* one above the revision the target held for that id when the restore began (the per-id floor
  the restore keeps itself);
* one above the target's ``revision_floor`` (the highest revision any deleted row held, which
  the deletes of ``--clear`` raise too), when the snapshot's revision is at or below it.

The restore code is unchanged; these tests pin the result. The restores run through the CLI, the
way ``tests/test_restore_epoch.py`` runs them, whose builders they share. Every pre-restore token
stays refused, because the restore also advances the epoch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import SqliteEngravaCore
from tests._conditional_delete_support import run_cli
from tests._revision_floor_support import SUBJECTS, Subject, floor_of
from tests._token_support import connect
from tests.test_restore_epoch import (
    _action,
    _bootstrap,
    _edge,
    _put_action,
    _put_edge,
    _put_thought,
    _restore,
    _revisions,
    _sql,
    _thought,
    _write_snapshot,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite

Stores = tuple[SqliteEngravaCore, "aiosqlite.Connection"]


@pytest.fixture
async def stores(tmp_path: Path) -> AsyncIterator[Stores]:
    """One journaling store on a file-backed WAL database, and its connection."""
    conn = await connect(str(tmp_path / "floor.db"), wal=True)
    await SqliteEngravaCore(conn).ensure_schema()
    await conn.commit()
    yield SqliteEngravaCore(conn, journal_enabled=True), conn
    await conn.close()


@pytest.fixture(params=SUBJECTS, ids=["thought", "edge", "action"])
async def subject(request: pytest.FixtureRequest, stores: Stores) -> Subject:
    store, db = stores
    seeded: Subject = request.param(store, db)
    await seeded.seed()
    return seeded


def _raise_the_floor_to(db: Path, revision: int) -> None:
    """Delete a thought that held ``revision``: the floor is that high from then on."""
    _put_thought(db, "gone", revision)
    _sql(db, "DELETE FROM thought WHERE thought_id = 'gone'")


def _floor(db: Path) -> list[tuple[str]]:
    """The stored ``revision_floor`` as the one row it is, or no row when the key is absent."""
    return _sql(db, "SELECT value FROM _metadata WHERE key = 'revision_floor'")


class TestAMergeRestoreIntoATargetWithAFloor:
    """The target deleted a row at revision 5, so its floor is 5."""

    def test_a_row_the_target_never_held_comes_back_above_the_floor_unless_it_is_above_it_already(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "P1", 50)
        _put_thought(db, "P2", 50)
        _raise_the_floor_to(db, 5)
        records = [
            _thought("A", 2),
            _thought("B", 9),
            _thought("C", 5),
            _edge("E1", "P1", "P2", 5),
            _action("X1", "P1", 8),
            _action("X2", "P1", 5),
            _action("X3", "P1", 0),
        ]
        snapshot = _write_snapshot(tmp_path / "s.jsonl", records)

        result = _restore(db, snapshot)

        assert _revisions(db) == {
            "thought:P1": 50,
            "thought:P2": 50,
            "thought:A": 6,
            "thought:B": 9,
            "thought:C": 6,
            "edge:E1": 6,
            "action:X1": 8,
            "action:X2": 6,
            "action:X3": 6,
        }
        assert _floor(db) == [("5",)], "a restore does not move the floor"
        assert result.exit_code == 0, result.output

    def test_a_row_below_the_floor_that_the_snapshot_gives_no_revision_comes_back_above_it(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _raise_the_floor_to(db, 5)
        snapshot = _write_snapshot(
            tmp_path / "s.jsonl",
            [
                _thought("A"),
                _thought("B"),
                _edge("E", "A", "B"),
                _action("X", "A"),
            ],
        )

        result = _restore(db, snapshot)

        assert _revisions(db) == {
            "thought:A": 6,
            "thought:B": 6,
            "edge:E": 6,
            "action:X": 6,
        }
        assert _floor(db) == [("5",)]
        assert result.exit_code == 0, result.output

    def test_each_row_takes_the_highest_of_the_snapshots_the_held_and_the_floors_value(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        for parent in ("P1", "P2", "P3"):
            _put_thought(db, parent, 50)
        # What the target holds under the ids the snapshot names, and does not hold under others.
        _put_thought(db, "TA", 7)
        _put_thought(db, "TB", 12)
        _put_edge(db, "EA", "P1", "P2", 7)
        _put_edge(db, "EB", "P2", "P1", 12)
        _put_action(db, "XA", "P1", 7)
        _put_action(db, "XB", "P1", 12)
        _raise_the_floor_to(db, 10)
        records = [
            _thought("TA", 3),
            _thought("TB", 2),
            _thought("TC", 20),
            _thought("TD", 4),
            _edge("EA", "P1", "P2", 3),
            _edge("EB", "P2", "P1", 2),
            _edge("EC", "P1", "P3", 20),
            _edge("ED", "P3", "P1", 4),
            _action("XA", "P1", 3),
            _action("XB", "P1", 2),
            _action("XC", "P1", 20),
            _action("XD", "P1", 4),
        ]
        snapshot = _write_snapshot(tmp_path / "s.jsonl", records)

        result = _restore(db, snapshot)

        # Held at 7, so 8 by the per-id floor, which the floor of 10 then lifts to 11.
        # Held at 12, so 13: the per-id floor is the highest. Not held and at 20: the snapshot's.
        # Not held and at 4: below the floor of 10, so 11.
        assert _revisions(db) == {
            "thought:P1": 50,
            "thought:P2": 50,
            "thought:P3": 50,
            "thought:TA": 11,
            "thought:TB": 13,
            "thought:TC": 20,
            "thought:TD": 11,
            "edge:EA": 11,
            "edge:EB": 13,
            "edge:EC": 20,
            "edge:ED": 11,
            "action:XA": 11,
            "action:XB": 13,
            "action:XC": 20,
            "action:XD": 11,
        }
        assert _floor(db) == [("10",)]
        assert result.exit_code == 0, result.output


class TestTheDocumentedExample:
    """The backup guide's example: held at 7, recorded as 2 in the snapshot, comes back at 8."""

    @pytest.mark.parametrize(
        ("deleted_at", "flags", "expected"),
        [
            (None, (), 8),
            (7, (), 8),
            (9, (), 10),
            (None, ("--clear",), 8),
            (9, ("--clear",), 10),
        ],
        ids=[
            "merge",
            "merge-a-row-deleted-at-7",
            "merge-a-row-deleted-at-9",
            "clear",
            "clear-after-9",
        ],
    )
    def test_a_thought_held_at_revision_7_comes_back_at_8_unless_the_floor_is_above_7(
        self, tmp_path: Path, deleted_at: int | None, flags: tuple[str, ...], expected: int
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "A", 7)
        if deleted_at is not None:
            _raise_the_floor_to(db, deleted_at)
        snapshot = _write_snapshot(tmp_path / "s.jsonl", [_thought("A", 2)])

        result = _restore(db, snapshot, *flags)

        assert _revisions(db) == {"thought:A": expected}
        assert result.exit_code == 0, result.output


class TestAClearRestoreOfANonEmptyTarget:
    """``--clear`` deletes everything first, and those deletes raise the floor."""

    def test_the_floor_its_deletes_raise_lifts_the_rows_the_target_did_not_hold(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        _put_thought(db, "A", 4)
        _put_thought(db, "B", 4)
        _put_edge(db, "E", "A", "B", 4)
        _put_action(db, "X", "A", 4)
        snapshot = _write_snapshot(
            tmp_path / "s.jsonl",
            [
                _thought("C", 4),
                _thought("D", 9),
                _edge("F1", "C", "D", 4),
                _edge("F2", "D", "C", 9),
                _action("Y1", "C", 4),
                _action("Y2", "D", 9),
            ],
        )

        result = _restore(db, snapshot, "--clear")

        assert _revisions(db) == {
            "thought:C": 5,
            "thought:D": 9,
            "edge:F1": 5,
            "edge:F2": 9,
            "action:Y1": 5,
            "action:Y2": 9,
        }
        assert _floor(db) == [("4",)]
        assert result.exit_code == 0, result.output

    def test_control_an_empty_target_has_no_floor_and_keeps_the_snapshots_revisions(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "t.db"
        _bootstrap(db)
        snapshot = _write_snapshot(
            tmp_path / "s.jsonl",
            [_thought("C", 0), _thought("D", 3), _edge("F", "C", "D", 1), _action("Y", "C", 0)],
        )

        result = _restore(db, snapshot, "--clear")

        assert _revisions(db) == {"thought:C": 0, "thought:D": 3, "edge:F": 1, "action:Y": 0}
        assert _floor(db) == [("-1",)]
        assert result.exit_code == 0, result.output


class TestEveryPreRestoreTokenIsStillRefused:
    """The epoch refuses it, and the revision the floor gives the restored row refuses it too."""

    @pytest.mark.parametrize(
        "flags", [("--clear",), ("--orphan-journal-entries",)], ids=["clear", "merge"]
    )
    async def test_a_token_read_before_the_restore_is_refused_after_it(
        self,
        subject: Subject,
        stores: Stores,
        tmp_path: Path,
        flags: tuple[str, ...],
    ) -> None:
        _, db = stores
        token = await subject.reach(2)
        await db.commit()
        snapshot = str(tmp_path / "snapshot.jsonl")
        await run_cli(db, "snapshot", "-o", snapshot)
        await subject.delete()

        await run_cli(db, "restore", "-i", snapshot, *flags)

        assert await floor_of(db) is not None
        assert await subject.revision() > 2, "the row comes back above the revision the token names"
        await subject.refuse(token)
