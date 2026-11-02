"""``gc --expired --dry-run`` previews what the real run does, archived collection included.

Under ``ttl.strategy: archive`` a real run that moves expired rows to the archive skips the
archived collection that follows, so its dry run must not print "Would delete N archived
thoughts" for a delete the real run will not make. With nothing to archive the collection
runs, and so does its preview. Under ``delete`` it always runs.
"""

from __future__ import annotations

import asyncio
import datetime
import shutil
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from click.testing import CliRunner, Result

from engrava import LifecycleStatus, Priority, SqliteEngravaCore, ThoughtRecord, ThoughtType
from engrava.cli.main import cli

if TYPE_CHECKING:
    from pathlib import Path

_PAST = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=1)).isoformat()


def _thought(
    thought_id: str,
    *,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    pinned: bool = False,
    expired: bool = False,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        essence=thought_id,
        content=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        source="test",
        lifecycle_status=status,
        priority=Priority.P2,
        created_cycle=1,
        updated_cycle=1,
        pinned=pinned,
        expires_at=_PAST if expired else None,
    )


def _build(path: Path, *thoughts: ThoughtRecord) -> Path:
    async def setup() -> None:
        conn = await aiosqlite.connect(str(path))
        conn.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(conn)
        await store.ensure_schema()
        for thought in thoughts:
            await store.create_thought(thought)
        await conn.commit()
        await conn.close()

    asyncio.run(setup())
    return path


def _config(tmp_path: Path, db: Path, strategy: str) -> Path:
    config = tmp_path / "engrava.yaml"
    config.write_text(f"database:\n  path: {db}\nttl:\n  strategy: {strategy}\n", encoding="utf-8")
    return config


def _gc(db: Path, config: Path | None, *flags: str) -> Result:
    arguments = ["--db", str(db)]
    if config is not None:
        arguments += ["--config", str(config)]
    result = CliRunner().invoke(cli, [*arguments, "gc", "--expired", *flags])
    assert result.exit_code == 0, result.output
    return result


def _ids(db: Path) -> dict[str, str]:
    conn = sqlite3.connect(db)
    try:
        return dict(conn.execute("SELECT thought_id, lifecycle_status FROM thought"))
    finally:
        conn.close()


_ARCHIVED = _thought("archived", status=LifecycleStatus.ARCHIVED)


class TestUnderTheArchiveStrategy:
    def test_an_unpinned_expired_row_skips_the_archived_preview_like_the_real_run(
        self, tmp_path: Path
    ) -> None:
        db = _build(tmp_path / "a.db", _thought("old", expired=True), _ARCHIVED)
        real_db = tmp_path / "real.db"
        shutil.copy(db, real_db)

        dry = _gc(db, None, "--dry-run")
        real = _gc(real_db, None)

        assert _ids(db) == {"old": "ACTIVE", "archived": "ARCHIVED"}  # the dry run changed nothing
        assert dry.output == "Would archive 1 expired thoughts.\n"
        assert real.output == "Cleaned up 1 expired thoughts (strategy: archive).\n"
        assert _ids(real_db) == {"old": "ARCHIVED", "archived": "ARCHIVED"}  # not collected

    def test_only_pinned_expired_rows_keep_the_archived_preview_like_the_real_run(
        self, tmp_path: Path
    ) -> None:
        db = _build(tmp_path / "b.db", _thought("pin", pinned=True, expired=True), _ARCHIVED)
        real_db = tmp_path / "real.db"
        shutil.copy(db, real_db)

        dry = _gc(db, None, "--dry-run")
        real = _gc(real_db, None)

        assert _ids(db) == {"pin": "ACTIVE", "archived": "ARCHIVED"}
        assert dry.output == (
            "Would archive 0 expired thoughts.\n"
            "Would keep 1 pinned thoughts with an expired TTL.\n"
            "Would delete 1 archived thoughts, plus their edges, embeddings, and actions.\n"
            "Would keep 0 archived thoughts because they are protected.\n"
        )
        assert real.output == (
            "Cleaned up 0 expired thoughts (strategy: archive).\n"
            "Kept 1 pinned thoughts with an expired TTL.\n"
            "Collected 1 archived thoughts.\n"
        )
        assert _ids(real_db) == {"pin": "ACTIVE"}  # the archived row is gone

    def test_nothing_expired_keeps_the_archived_preview(self, tmp_path: Path) -> None:
        db = _build(tmp_path / "c.db", _thought("live"), _ARCHIVED)

        dry = _gc(db, None, "--dry-run")

        assert dry.output == (
            "No expired thoughts to cleanup.\n"
            "Would delete 1 archived thoughts, plus their edges, embeddings, and actions.\n"
            "Would keep 0 archived thoughts because they are protected.\n"
        )


class TestUnderTheDeleteStrategy:
    def test_the_archived_preview_still_prints(self, tmp_path: Path) -> None:
        db = _build(tmp_path / "d.db", _thought("old", expired=True), _ARCHIVED)
        config = _config(tmp_path, db, "delete")
        real_db = tmp_path / "real.db"
        shutil.copy(db, real_db)

        dry = _gc(db, config, "--dry-run")
        real = _gc(real_db, config)

        assert _ids(db) == {"old": "ACTIVE", "archived": "ARCHIVED"}
        assert dry.output == (
            "Would delete 1 expired thoughts.\n"
            "Would delete 1 archived thoughts, plus their edges, embeddings, and actions.\n"
            "Would keep 0 archived thoughts because they are protected.\n"
        )
        assert real.output == (
            "Cleaned up 1 expired thoughts (strategy: delete).\nCollected 1 archived thoughts.\n"
        )
        assert _ids(real_db) == {}


@pytest.mark.parametrize("strategy", ["archive", "delete"])
def test_the_dry_run_never_changes_the_database(tmp_path: Path, strategy: str) -> None:
    db = _build(tmp_path / "e.db", _thought("old", expired=True), _ARCHIVED)
    config = _config(tmp_path, db, strategy)

    _gc(db, config, "--dry-run")

    assert _ids(db) == {"old": "ACTIVE", "archived": "ARCHIVED"}
