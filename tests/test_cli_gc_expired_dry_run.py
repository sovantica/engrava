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
import types
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from click.testing import CliRunner, Result

from engrava import LifecycleStatus, Priority, SqliteEngravaCore, ThoughtRecord, ThoughtType
from engrava.cli import main as cli_main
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
        try:
            conn.row_factory = aiosqlite.Row
            store = SqliteEngravaCore(conn)
            await store.ensure_schema()
            for thought in thoughts:
                await store.create_thought(thought)
            await conn.commit()
        finally:
            await conn.close()

    asyncio.run(setup())
    return path


@pytest.fixture(autouse=True)
def _no_configuration_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the caller's ``ENGRAVA_CONFIG`` and ``ENGRAVA_DB`` out of every command run here.

    A run without ``--config`` would otherwise load whatever file the variable names (its
    ``ttl.strategy`` and ``journal`` decide what ``gc --expired`` prints and does).
    """
    monkeypatch.delenv("ENGRAVA_CONFIG", raising=False)
    monkeypatch.delenv("ENGRAVA_DB", raising=False)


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


def _journaled_targets(db: Path) -> list[str]:
    conn = sqlite3.connect(db)
    try:
        return [row[0] for row in conn.execute("SELECT target_id FROM journal_entry")]
    finally:
        conn.close()


class TestTheJournalRecordsWhatTheSweepPurges:
    """``gc --expired`` reads ``journal.enabled`` from the config the way ``gc`` itself does."""

    @pytest.mark.parametrize("strategy", ["archive", "delete"])
    def test_a_configured_journal_records_the_purged_thought(
        self, tmp_path: Path, strategy: str
    ) -> None:
        db = _build(tmp_path / "j.db", _thought("old", expired=True))
        config = tmp_path / "engrava.yaml"
        config.write_text(
            f"database:\n  path: {db}\nttl:\n  strategy: {strategy}\njournal:\n  enabled: true\n",
            encoding="utf-8",
        )
        assert _journaled_targets(db) == []

        _gc(db, config)

        assert "old" in _journaled_targets(db)

    @pytest.mark.parametrize(
        ("strategy", "left"), [("archive", {"old": "ARCHIVED"}), ("delete", {})]
    )
    def test_without_the_journal_section_the_purge_is_not_journaled(
        self, tmp_path: Path, strategy: str, left: dict[str, str]
    ) -> None:
        db = _build(tmp_path / "n.db", _thought("old", expired=True))

        _gc(db, _config(tmp_path, db, strategy))

        assert _ids(db) == left  # the purge ran
        assert _journaled_targets(db) == []


class TestThePreviewCountsARowAtItsExpiryInstant:
    """The dry run reads its own clock; frozen at the row's expiry instant, it counts the row."""

    @pytest.mark.parametrize(
        ("expires_after_us", "first_line"),
        [
            (1, "No expired thoughts to cleanup."),
            (0, "Would archive 1 expired thoughts."),
            (-1, "Would archive 1 expired thoughts."),
        ],
        ids=["one-us-after", "at-the-instant", "one-us-before"],
    )
    def test_the_preview_follows_the_boundary_exactly(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        expires_after_us: int,
        first_line: str,
    ) -> None:
        # A non-zero microsecond part keeps the stored text and the bound "now" the same shape.
        now = datetime.datetime(2030, 6, 1, 12, 0, 0, 500_000, tzinfo=datetime.UTC)

        class _Clock(datetime.datetime):
            @classmethod
            def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
                return now if tz is None else now.astimezone(tz)

        shim = types.SimpleNamespace(
            **{name: getattr(datetime, name) for name in dir(datetime) if not name.startswith("__")}
        )
        shim.datetime = _Clock
        thought = _thought("edge")
        thought = thought.model_copy(
            update={
                "expires_at": (now + datetime.timedelta(microseconds=expires_after_us)).isoformat()
            }
        )
        db = _build(tmp_path / "edge.db", thought)
        monkeypatch.setattr(cli_main, "datetime", shim)

        result = _gc(db, None, "--dry-run")

        # With nothing expired the archived collection's preview follows; only the first line
        # belongs to the expiry boundary.
        assert result.output.splitlines()[0] == first_line
