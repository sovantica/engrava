"""``engrava migrate`` says whether this invocation upgraded the schema.

It prints ``Schema upgraded: <path> (<from> -> <to>)`` when the migrator of this very
invocation committed a step, and ``Schema up to date: <path>`` otherwise, a fresh
bootstrap and a database a peer upgraded first included. The version range comes from the
steps this invocation committed, decided under the write lock, never from a before and
after reading of ``user_version``: a peer's steps are not this invocation's to report.
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
from click.testing import CliRunner, Result

from engrava.cli.main import cli
from engrava.infrastructure.sqlite.contention import ContentionBudget
from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator
from tests._migration_race_support import ChildSpec, run_held_then_peer
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version, _seed_legacy_rows

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    import pytest

_STEP_22 = "core migration to schema version 22"
_STEP_21 = "core migration to schema version 21"


def _build(path: Path, version: int) -> None:
    """Create ``path`` at core ``version`` with the legacy rows the upgrade must keep."""

    async def _go() -> None:
        async with aiosqlite.connect(path) as db:
            await db.execute("PRAGMA journal_mode=wal")
            await _bootstrap_core_at_version(db, version)
            await _seed_legacy_rows(db)

    asyncio.run(_go())


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _migrate(path: Path) -> tuple[int, str]:
    result = CliRunner().invoke(cli, ["--db", str(path), "migrate"])
    return result.exit_code, result.output


def test_a_genuine_upgrade_prints_the_upgrade_line(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    _build(db_path, 21)

    code, output = _migrate(db_path)

    assert code == 0, output
    assert output == f"Schema upgraded: {db_path} (21 -> 22)\n"
    assert _user_version(db_path) == 22


def test_a_longer_upgrade_names_the_whole_range(tmp_path: Path) -> None:
    db_path = tmp_path / "older.db"
    _build(db_path, 19)

    code, output = _migrate(db_path)

    assert code == 0, output
    assert output == f"Schema upgraded: {db_path} (19 -> 22)\n"


def test_a_second_run_says_up_to_date(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    _build(db_path, 21)
    _migrate(db_path)

    code, output = _migrate(db_path)

    assert code == 0, output
    assert output == f"Schema up to date: {db_path}\n"


def test_a_fresh_bootstrap_says_up_to_date(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.db"

    code, output = _migrate(db_path)

    assert code == 0, output
    assert output == f"Schema up to date: {db_path}\n"
    assert _user_version(db_path) == 22


def test_a_refused_database_prints_no_success_line(tmp_path: Path) -> None:
    db_path = tmp_path / "newer.db"
    _build(db_path, 21)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA user_version = 99")
    conn.close()

    code, output = _migrate(db_path)

    assert code == 1
    assert "Schema up to date" not in output
    assert "Schema upgraded" not in output


def test_a_peer_that_upgraded_first_leaves_the_waiting_invocation_up_to_date(
    tmp_path: Path,
) -> None:
    """One invocation is held after reading 21; a peer commits 22; only the peer reports it."""
    db_path = tmp_path / "race.db"
    _build(db_path, 21)

    held, peer = run_held_then_peer(
        ChildSpec("cli", str(db_path), hold_statements=("BEGIN IMMEDIATE",)),
        ChildSpec("cli", str(db_path)),
        tmp_path,
    )

    assert peer["exit_code"] == 0, peer["output"]
    assert held["exit_code"] == 0, held["output"]
    assert peer["output"] == f"Schema upgraded: {db_path} (21 -> 22)\n"
    assert held["output"] == f"Schema up to date: {db_path}\n"


def _migrate_with_a_peer_before(
    monkeypatch: pytest.MonkeyPatch, path: Path, *, before_step: str, peer_stops_at: int | None
) -> tuple[Result, Result]:
    """Run ``migrate`` twice on ``path``; the second runs just before the first's ``before_step``.

    The peer is a whole second CLI invocation, run to its end while the first has read the old
    version and not yet taken the write lock for ``before_step``. With ``peer_stops_at`` the peer
    stops after that schema version, so it commits only some of the steps.

    Returns:
        The results of the first invocation and of the peer.
    """
    state = {"fired": False, "peer": False}
    peers: list[Result] = []
    write_unit = ContentionBudget.write_unit
    steps = CoreSchemaMigrator._core_migration_steps

    async def held_write_unit(
        self: ContentionBudget,
        db: aiosqlite.Connection,
        step: str,
        body: Callable[[], Awaitable[Any]],
    ) -> Any:  # noqa: ANN401
        if step == before_step and not state["fired"]:
            state["fired"] = True
            state["peer"] = True
            try:
                peers.append(await asyncio.to_thread(_invoke_migrate, path))
            finally:
                state["peer"] = False
        return await write_unit(self, db, step, body)

    def limited_steps(self: CoreSchemaMigrator) -> Any:  # noqa: ANN401
        found = steps(self)
        if state["peer"] and peer_stops_at is not None:
            return tuple(step for step in found if step[0] <= peer_stops_at)
        return found

    monkeypatch.setattr(ContentionBudget, "write_unit", held_write_unit)
    monkeypatch.setattr(CoreSchemaMigrator, "_core_migration_steps", limited_steps)
    first = _invoke_migrate(path)
    (peer,) = peers
    return first, peer


def _invoke_migrate(path: Path) -> Result:
    return CliRunner().invoke(cli, ["--db", str(path), "migrate"])


def test_each_invocation_reports_the_steps_it_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From 20: A commits 21, B commits 22, A resumes at head: A 20 -> 21, B 21 -> 22."""
    db_path = tmp_path / "pair.db"
    _build(db_path, 20)

    first, peer = _migrate_with_a_peer_before(
        monkeypatch, db_path, before_step=_STEP_22, peer_stops_at=None
    )

    assert (first.exit_code, peer.exit_code) == (0, 0), (first.output, peer.output)
    assert first.output == f"Schema upgraded: {db_path} (20 -> 21)\n"
    assert peer.output == f"Schema upgraded: {db_path} (21 -> 22)\n"
    assert _user_version(db_path) == 22


def test_steps_that_are_not_contiguous_are_reported_one_range_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commits 20, a peer commits 21, A commits 22: two ranges, 19 -> 20 and 21 -> 22."""
    db_path = tmp_path / "gap.db"
    _build(db_path, 19)

    first, peer = _migrate_with_a_peer_before(
        monkeypatch, db_path, before_step=_STEP_21, peer_stops_at=21
    )

    assert (first.exit_code, peer.exit_code) == (0, 0), (first.output, peer.output)
    assert first.output == f"Schema upgraded: {db_path} (19 -> 20, 21 -> 22)\n"
    assert peer.output == f"Schema upgraded: {db_path} (20 -> 21)\n"
    assert _user_version(db_path) == 22
