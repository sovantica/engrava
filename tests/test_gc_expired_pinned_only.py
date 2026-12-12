"""``gc --expired`` asks for sqlite-vec only when it is going to delete.

Under the ``delete`` strategy an expiry pass whose expired rows are all pinned
deletes nothing, so it strands no vector and has no reason to load the module that
maintains the vec0 index. These tests withhold nothing: they spy on the module
loader and count how often the command asks for it, on a store whose index is
persisted, so a command that asked anyway would be seen asking.

The clock the command counts with and the clock the expiry sweep judges with are
two reads of the wall clock. The race tests move the sweep's clock a day ahead, which is
what a row crossing its expiry between the two reads looks like.
"""

from __future__ import annotations

import asyncio
import datetime
import types
from typing import TYPE_CHECKING

import aiosqlite
from click.testing import CliRunner

from engrava import (
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from engrava.cli.main import cli
from engrava.infrastructure.sqlite import vector_sqlite_vec
from tests.test_deletion_blast_radius import (
    _PERSISTED_VECTOR_INDEX,
    _VECTOR_DIMENSION,
    _reopen_with_vector_index,
    _sync_embedding_rowids,
    _sync_vec_rowids,
    _write_ttl_config,
    sqlite_vec_required,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from click.testing import Result

pytestmark = sqlite_vec_required

_LONG_PAST = "2020-01-01T00:00:00+00:00"
_LOADER = "engrava.infrastructure.sqlite.vector_sqlite_vec.load_sqlite_vec"
_ZERO_DELETED = "Cleaned up 0 expired thoughts (strategy: delete)."
_PINNED_KEPT = "Kept 1 pinned thoughts with an expired TTL."


def _thought(
    thought_id: str,
    *,
    expires_at: str | None = None,
    pinned: bool = False,
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence-{thought_id}",
        content=f"content-{thought_id}",
        priority=Priority.P3,
        lifecycle_status=lifecycle_status,
        created_cycle=1,
        updated_cycle=1,
        source="test",
        confidence=0.9,
        expires_at=expires_at,
        pinned=pinned,
    )


def _in(delta: datetime.timedelta) -> str:
    return (datetime.datetime.now(datetime.UTC) + delta).isoformat()


def _build(db_path: Path, thoughts: list[ThoughtRecord]) -> Path:
    """Write ``thoughts``, each with one vector, behind a persisted vec0 index."""

    async def setup() -> None:
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(db=conn, embedding_provider=None, auto_embed=False)
        await store.ensure_schema()
        await store._configure_vector_backend(
            backend_name=_PERSISTED_VECTOR_INDEX,
            embedding_dimension=_VECTOR_DIMENSION,
        )
        for index, thought in enumerate(thoughts):
            await store.create_thought(thought)
            await store.store_embedding(thought.thought_id, [0.1 * (index + 1), 0.2, 0.3])
        await conn.commit()
        await conn.close()

    asyncio.run(setup())
    return db_path


class _LoaderSpy:
    """Counts the calls the command makes to the sqlite-vec loader."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        real = vector_sqlite_vec.load_sqlite_vec

        async def spy(db: aiosqlite.Connection) -> bool:
            self.calls += 1
            return await real(db)

        monkeypatch.setattr(_LOADER, spy)


def _shifted_datetime(delta: datetime.timedelta) -> types.SimpleNamespace:
    """A stand-in for the ``datetime`` module whose ``now()`` reads ``delta`` ahead."""

    class _Shifted(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> _Shifted:
            return cls.fromtimestamp((datetime.datetime.now(tz) + delta).timestamp(), tz)

    shim = types.SimpleNamespace(**vars(datetime))
    shim.datetime = _Shifted
    return shim


def _shift_sweep_clock(monkeypatch: pytest.MonkeyPatch, delta: datetime.timedelta) -> None:
    """Make the expiry sweep read a clock ``delta`` ahead of the command's own."""
    monkeypatch.setattr(
        "engrava.infrastructure.sqlite.core.lifecycle.datetime", _shifted_datetime(delta)
    )


def _gc(db_path: Path, tmp_path: Path) -> Result:
    config = _write_ttl_config(tmp_path / "delete.yaml", db_path, "delete")
    return CliRunner().invoke(
        cli, ["--db", str(db_path), "--config", str(config), "gc", "--expired"]
    )


def _thought_ids(db_path: Path) -> set[str]:
    with _reopen_with_vector_index(db_path) as conn:
        return {str(row[0]) for row in conn.execute("SELECT thought_id FROM thought")}


def _embedding_rowids(db_path: Path) -> dict[str, int]:
    """The ``embedding`` rowid each thought's vector is indexed under, read before the command."""
    with _reopen_with_vector_index(db_path) as conn:
        return _sync_embedding_rowids(conn)


def _rowids_of(rowids: dict[str, int], *thought_ids: str) -> set[int]:
    return {rowids[tid] for tid in thought_ids}


def _index_rowids(db_path: Path) -> set[int]:
    """Every rowid the vec0 index holds, whether or not a surviving row still owns it."""
    with _reopen_with_vector_index(db_path) as conn:
        return _sync_vec_rowids(conn)


def test_only_pinned_expired_rows_do_not_ask_for_sqlite_vec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is deleted, so the loader is never asked and the pinned row survives."""
    db = _build(tmp_path / "a.db", [_thought("pin", expires_at=_LONG_PAST, pinned=True)])
    rowids = _embedding_rowids(db)
    spy = _LoaderSpy(monkeypatch)

    result = _gc(db, tmp_path)

    assert result.exit_code == 0, result.output
    assert spy.calls == 0
    lines = result.output.splitlines()
    assert _ZERO_DELETED in lines
    assert _PINNED_KEPT in lines
    assert _thought_ids(db) == {"pin"}
    assert _index_rowids(db) == _rowids_of(rowids, "pin")


def test_a_row_that_expires_after_the_count_is_left_for_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count saw only a pinned row, so there is no sweep and no loader call."""
    db = _build(
        tmp_path / "b.db",
        [
            _thought("pin", expires_at=_LONG_PAST, pinned=True),
            _thought("late", expires_at=_in(datetime.timedelta(hours=1))),
        ],
    )
    rowids = _embedding_rowids(db)
    spy = _LoaderSpy(monkeypatch)
    _shift_sweep_clock(monkeypatch, datetime.timedelta(days=1))

    result = _gc(db, tmp_path)

    assert result.exit_code == 0, result.output
    assert spy.calls == 0
    assert _thought_ids(db) == {"pin", "late"}
    assert _index_rowids(db) == _rowids_of(rowids, "pin", "late")

    # The next invocation counts the row as expired, prepares the purge and sweeps it.
    monkeypatch.setattr("engrava.cli.main.datetime", _shifted_datetime(datetime.timedelta(days=1)))
    result = _gc(db, tmp_path)

    assert result.exit_code == 0, result.output
    assert spy.calls > 0
    assert _thought_ids(db) == {"pin"}
    assert _index_rowids(db) == _rowids_of(rowids, "pin")


def test_a_counted_candidate_still_purges_every_vector_the_sweep_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count found one unpinned row; a second crosses expiry before the sweep.

    Both are deleted by the sweep, and both vectors must go with them.
    """
    db = _build(
        tmp_path / "c.db",
        [
            _thought("counted", expires_at=_LONG_PAST),
            _thought("late", expires_at=_in(datetime.timedelta(hours=1))),
            _thought("keep"),
        ],
    )
    rowids = _embedding_rowids(db)
    spy = _LoaderSpy(monkeypatch)
    _shift_sweep_clock(monkeypatch, datetime.timedelta(days=1))

    result = _gc(db, tmp_path)

    assert result.exit_code == 0, result.output
    assert spy.calls > 0
    assert _thought_ids(db) == {"keep"}
    assert _index_rowids(db) == _rowids_of(rowids, "keep")


def test_the_archived_pass_still_runs_after_a_pinned_only_expiry_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned-only expiry pass reports both outcomes: the archived pair is collected."""
    db = _build(
        tmp_path / "d.db",
        [
            _thought("pin", expires_at=_LONG_PAST, pinned=True),
            _thought("boxed", lifecycle_status=LifecycleStatus.ARCHIVED),
        ],
    )

    rowids = _embedding_rowids(db)

    result = _gc(db, tmp_path)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert _ZERO_DELETED in lines
    assert _PINNED_KEPT in lines
    assert any(line.startswith("Collected 1 archived") for line in lines), result.output
    assert _thought_ids(db) == {"pin"}
    assert _index_rowids(db) == _rowids_of(rowids, "pin")
