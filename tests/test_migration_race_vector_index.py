"""Two processes open one sqlite-vec store whose index is behind: one rebuilds, the other waits.

The in-process tests of the rebuild's wait (``test_vector_index_rebuild_contention.py``) hold the
lock inside one event loop. These run the opener in a spawned child that is held before its
``BEGIN IMMEDIATE``, with the test process as the peer that holds the write lock, so the wait is
between two processes on one file and the busy interval is the opener's own, shortened to 0.2 s.
The harness is the one of ``test_migration_contention.py``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from engrava.infrastructure.sqlite.contention import VECTOR_INDEX_REBUILD_STEP
from tests._migration_race_support import ChildSpec, run_against_peer_lock, run_held_then_peer
from tests._vector_index_support import needs_sqlite_vec, stale_head, stored_counters
from tests.test_migration_race_core import _create, _user_version

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.integration, needs_sqlite_vec]

_HEAD = 22

#: The opener's own busy wait, much shorter than the time a peer holds on for.
_BUSY_SECONDS = 0.2

#: How long the peer keeps its lock: several busy intervals, inside any budget below.
_HOLD_SECONDS = 1.5

_BEGIN = ("BEGIN IMMEDIATE",)


def _count(result: dict[str, Any], statement: str) -> int:
    """How many times the child issued a statement that starts with ``statement``."""
    return sum(1 for text in result["trace"] if text.startswith(statement))


def _rebuilds(result: dict[str, Any]) -> int:
    """How many times the child emptied the whole index, which is what a rebuild starts with.

    The incremental sync of a current index deletes from it too, but only the rows of
    ``embedding_vec`` that have no live carrier, with a ``WHERE``.
    """
    return sum(1 for text in result["trace"] if text == "DELETE FROM embedding_vec")


def _configure(tmp_path: Path, db_path: Path, *, wal_mode: bool) -> Path:
    """Write a configuration that opens ``db_path`` with the sqlite-vec backend."""
    config = tmp_path / "engrava.yaml"
    config.write_text(
        f"database:\n  path: {db_path}\n  wal_mode: {str(wal_mode).lower()}\n"
        "extensions:\n  vector:\n    backend: sqlite-vec\n    dimension: 3\n",
        encoding="utf-8",
    )
    return config


@pytest.mark.parametrize("journal_mode", ["wal", "delete"])
def test_the_rebuild_waits_out_a_peer_lock_held_past_one_busy_interval(
    tmp_path: Path, journal_mode: str
) -> None:
    """A core-21 file with an embedding: the upgrade and the rebuild each meet the peer's lock."""
    db_path = tmp_path / "upgrade.db"
    asyncio.run(_create(db_path, 21, journal_mode))
    config = _configure(tmp_path, db_path, wal_mode=journal_mode == "wal")

    result = run_against_peer_lock(
        ChildSpec(
            "factory",
            str(db_path),
            config_path=str(config),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=_BEGIN,
            hold_every=True,
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=_HOLD_SECONDS,
        max_holds=2,
    )

    assert result["error"] is None, result["error"]
    # The upgrade's write unit and the rebuild's were each held, and each was issued again.
    assert result["held_count"] == 2
    assert _count(result, "BEGIN IMMEDIATE") >= 4
    assert _rebuilds(result) == 1
    assert _user_version(db_path) == _HEAD
    # The upgrade seeds the change counter at 0 whatever the table holds, so "current" is 0 = 0.
    assert stored_counters(db_path) == ("0", "0")


def test_the_rebuild_draws_on_the_budget_the_upgrade_spent(tmp_path: Path) -> None:
    """Each wait is inside the budget; their sum is not, so the rebuild is the step that fails."""
    db_path = tmp_path / "shared.db"
    asyncio.run(_create(db_path, 21, "delete"))
    config = _configure(tmp_path, db_path, wal_mode=False)

    result = run_against_peer_lock(
        ChildSpec(
            "factory",
            str(db_path),
            config_path=str(config),
            busy_seconds=_BUSY_SECONDS,
            budget_seconds=2.4,
            hold_statements=_BEGIN,
            hold_every=True,
            trace=True,
        ),
        db_path,
        tmp_path,
        peer_statements=_BEGIN,
        hold_seconds=_HOLD_SECONDS,
        max_holds=2,
    )

    assert result["error"]["type"] == "WriteContentionError"
    assert VECTOR_INDEX_REBUILD_STEP in result["error"]["message"]
    assert result["held_count"] == 2
    # The upgrade committed; the rebuild never began, and the counters say the index is behind.
    assert _user_version(db_path) == _HEAD
    assert _rebuilds(result) == 0
    assert stored_counters(db_path) == ("0", "-1")


def test_a_waiter_held_before_its_lock_finds_the_peer_rebuilt_and_does_not_rebuild_again(
    tmp_path: Path,
) -> None:
    """A peer rebuilds after the waiter decided the index was behind, before it had the lock."""
    db_path = tmp_path / "converge.db"
    asyncio.run(stale_head(db_path))
    config = _configure(tmp_path, db_path, wal_mode=False)

    waiter, peer = run_held_then_peer(
        ChildSpec(
            "factory",
            str(db_path),
            config_path=str(config),
            busy_seconds=_BUSY_SECONDS,
            hold_statements=_BEGIN,
            trace=True,
        ),
        ChildSpec(
            "factory",
            str(db_path),
            config_path=str(config),
            busy_seconds=_BUSY_SECONDS,
            trace=True,
        ),
        tmp_path,
    )

    assert waiter["error"] is None, waiter["error"]
    assert peer["error"] is None, peer["error"]
    assert waiter["held_at"] is not None
    assert _rebuilds(peer) == 1
    assert _rebuilds(waiter) == 0
    assert stored_counters(db_path) == ("3", "3")
