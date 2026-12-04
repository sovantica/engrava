"""The thought rows of the token matrix: which paths leave a held token valid, which make it stale.

A caller reads a thought, something else runs, and the caller writes with the
token it holds. Whether that write is accepted is the contract:

* paths that only maintain engine-owned bookkeeping leave the token valid: an
  action's outcome score landing on its thought, the rebind of a reflection's
  centroid when a member is re-embedded, a confirmation, a deduplication hit,
  an access record and a flush of buffered accesses;
* paths that change the row's lifecycle make it stale: the hygiene archive, the
  TTL archive and retiring an orphan reflection;
* ``engrava restore`` into the same database makes it stale through the epoch,
  also for a row restored at the very revision the token names.

Each case first proves the path really ran (an effect only that path produces),
so "still valid" cannot be the result of a path that did nothing.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    CallbackProvider,
    EdgeRecord,
    EdgeType,
    HygienePolicyConfig,
    LifecycleStatus,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtType,
    VerificationStatus,
)
from engrava.cli.main import cli
from engrava.infrastructure.sqlite.centroid import CENTROID_MODEL_NAME
from tests._token_support import connect as open_connection
from tests._token_support import forget_the_revision_floor, row_of, thought, token_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite


def _topic_embed(text: str) -> list[float]:
    """A deterministic 3-d embedding: cooking text and everything else differ."""
    return [0.0, 1.0, 0.0] if "cooking" in text.lower() else [1.0, 0.0, 0.0]


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection(str(tmp_path / "matrix.db"), wal=True)
    await SqliteEngravaCore(conn).ensure_schema()
    await conn.commit()
    yield conn
    await conn.close()


async def _write_with(store: SqliteEngravaCore, thought_id: str, token: str) -> None:
    await store.update_thought(
        thought_id,
        essence="written after the path ran",
        expected_revision=token,  # type: ignore[arg-type]
    )


async def _expire(db: aiosqlite.Connection, thought_id: str) -> None:
    await db.execute(
        "UPDATE thought SET expires_at = '2000-01-01T00:00:00+00:00' WHERE thought_id = ?",
        (thought_id,),
    )
    await db.commit()


# ---------------------------------------------------------------------------
# Paths that leave the token valid
# ---------------------------------------------------------------------------


async def _action_outcome(db: aiosqlite.Connection) -> tuple[SqliteEngravaCore, str]:
    store = SqliteEngravaCore(db)
    await store.create_thought(thought("t-1"))
    await store.create_action(
        ActionRecord(
            action_id="a-1",
            source_thought_id="t-1",
            action_type=ActionType.CLI_OUTPUT,
            intent="do the thing",
            status=ActionStatus.PLANNED,
            verification_status=VerificationStatus.PENDING,
        )
    )
    token = await token_for(store, "t-1")

    await store.update_action("a-1", status=ActionStatus.EXECUTING)
    await store.update_action(
        "a-1",
        status=ActionStatus.CONFIRMED,
        verification_status=VerificationStatus.CONFIRMED,
    )
    stored = await row_of(db, "t-1")
    assert stored is not None
    assert stored["action_outcome_score"] == 1.0
    return store, token


async def _reflection_rebind(db: aiosqlite.Connection) -> tuple[SqliteEngravaCore, str]:
    provider = CallbackProvider(callback=_topic_embed, dimension=3, model_name="topic-3")
    store = SqliteEngravaCore(db, embedding_provider=provider, auto_embed=True)
    for source in ("src-1", "src-2"):
        await store.create_thought(thought(source, essence="python asyncio"))
    await store.create_thought(
        thought("refl", thought_type=ThoughtType.REFLECTION, consolidated_from=["src-1", "src-2"])
    )
    for source in ("src-1", "src-2"):
        await store.create_edge(
            EdgeRecord(
                edge_id=f"e-{source}",
                from_thought_id="refl",
                to_thought_id=source,
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
            )
        )
    token = await token_for(store, "refl")
    held = await row_of(db, "refl")

    await store.update_thought("src-1", essence="cooking sourdough")

    cursor = await db.execute("SELECT model_name FROM embedding WHERE owner_id = 'refl'")
    embedding = await cursor.fetchone()
    assert embedding is not None
    assert embedding["model_name"] == CENTROID_MODEL_NAME
    now = await row_of(db, "refl")
    assert now is not None
    assert held is not None
    assert now["revision"] == held["revision"]
    return store, token


async def _telemetry(db: aiosqlite.Connection, how: str) -> tuple[SqliteEngravaCore, str]:
    store = SqliteEngravaCore(db, access_tracking_enabled=True)
    await store.create_thought(thought("t-1", content="shared"))
    token = await token_for(store, "t-1")
    # Reading the token buffered an access; apply it so the counters are settled
    # before the operation under test, and measure the operation against them.
    await store.flush_access_buffer()
    settled = await row_of(db, "t-1")
    assert settled is not None
    if how == "confirm_thought":
        await store.confirm_thought("t-1")
        counter = "confirmation_count"
    elif how == "dedup_hit":
        await store.create_thought(thought("t-dup", content="shared"), deduplicate=True)
        counter = "confirmation_count"
    elif how == "record_access":
        await store.record_access("t-1")
        counter = "access_count"
    else:
        await store.get_thought("t-1")
        assert await store.flush_access_buffer() == 1
        counter = "access_count"
    stored = await row_of(db, "t-1")
    assert stored is not None
    # The operation's own increment, and nothing else: it ran, and the rest stood still.
    assert stored[counter] == settled[counter] + 1, how  # type: ignore[operator]
    other = "access_count" if counter == "confirmation_count" else "confirmation_count"
    assert stored[other] == settled[other], how
    assert stored["revision"] == settled["revision"], how
    return store, token


KEEPS_VALID = {
    "update_action-outcome-score": _action_outcome,
    "reflection-centroid-rebind": _reflection_rebind,
    **{
        name: (lambda db, name=name: _telemetry(db, name))
        for name in ("confirm_thought", "dedup_hit", "record_access", "flush_access_buffer")
    },
}


class TestPathsThatLeaveTheTokenValid:
    """Engine-owned bookkeeping never invalidates a token."""

    @pytest.mark.parametrize("path", sorted(KEEPS_VALID))
    async def test_the_write_with_the_held_token_is_accepted(
        self, db: aiosqlite.Connection, path: str
    ) -> None:
        store, token = await KEEPS_VALID[path](db)
        target = "refl" if path == "reflection-centroid-rebind" else "t-1"

        await _write_with(store, target, token)

        stored = await row_of(db, target)
        assert stored is not None
        assert stored["essence"] == "written after the path ran"


# ---------------------------------------------------------------------------
# Paths that make the token stale
# ---------------------------------------------------------------------------


async def _hygiene_archive(db: aiosqlite.Connection) -> tuple[SqliteEngravaCore, str]:
    policy = HygienePolicyConfig(enabled=True, min_inactivity_age_seconds=0, eviction_threshold=0.5)
    store = SqliteEngravaCore(db, hygiene_policy=policy)
    await store.create_thought(thought("t-1", updated_cycle=0, action_outcome_score=0.0))
    token = await token_for(store, "t-1")
    result = await store.run_hygiene(current_cycle=1000)
    assert result.archived_count == 1
    return store, token


async def _ttl_archive(db: aiosqlite.Connection) -> tuple[SqliteEngravaCore, str]:
    store = SqliteEngravaCore(db, ttl_strategy="archive")
    await store.create_thought(thought("t-1"))
    await _expire(db, "t-1")
    token = await token_for(store, "t-1")
    assert (await store.cleanup_expired()).expired_count == 1
    return store, token


async def _retire_orphan(db: aiosqlite.Connection) -> tuple[SqliteEngravaCore, str]:
    store = SqliteEngravaCore(db)
    await store.create_thought(thought("source", lifecycle_status=LifecycleStatus.DONE))
    await store.create_thought(
        thought("t-1", thought_type=ThoughtType.REFLECTION, consolidated_from=["source"])
    )
    await store.create_edge(
        EdgeRecord(
            edge_id="e-1",
            from_thought_id="t-1",
            to_thought_id="source",
            edge_type=EdgeType.CONSOLIDATED_FROM,
            weight=1.0,
            created_cycle=0,
        )
    )
    token = await token_for(store, "t-1")
    assert await store.retire_orphan_reflections() == 1
    return store, token


MAKES_STALE = {
    "hygiene-archive": _hygiene_archive,
    "cleanup-expired-archive": _ttl_archive,
    "retire-orphan-reflections": _retire_orphan,
}


class TestPathsThatMakeTheTokenStale:
    """A lifecycle change bumps the revision, so the held token is refused."""

    @pytest.mark.parametrize("path", sorted(MAKES_STALE))
    async def test_the_write_with_the_held_token_is_refused(
        self, db: aiosqlite.Connection, path: str
    ) -> None:
        store, token = await MAKES_STALE[path](db)
        before = await row_of(db, "t-1")
        assert before is not None
        assert before["lifecycle_status"] == LifecycleStatus.ARCHIVED.value

        with pytest.raises(StaleDataError):
            await _write_with(store, "t-1", token)

        assert await row_of(db, "t-1") == before


# ---------------------------------------------------------------------------
# engrava restore
# ---------------------------------------------------------------------------


def _run_cli(path: str, *args: str) -> None:
    result = CliRunner().invoke(cli, ["--db", path, *args])
    assert result.exit_code == 0, result.output


class TestRestoreIntoTheSameDatabase:
    """The epoch makes the token stale even when the restored row has the same revision."""

    @pytest.mark.parametrize(
        "floor_edited", [True, False], ids=["epoch-alone", "floor-lifts-the-row"]
    )
    async def test_the_held_token_is_stale_for_a_row_restored_at_the_same_revision(
        self, db: aiosqlite.Connection, tmp_path: Path, *, floor_edited: bool
    ) -> None:
        store = SqliteEngravaCore(db, journal_enabled=True)
        await store.create_thought(thought("t-1"))
        await store.update_thought("t-1", essence="revised once")
        await db.commit()
        snapshot = str(tmp_path / "snapshot.jsonl")
        path = str(tmp_path / "matrix.db")
        await asyncio.to_thread(_run_cli, path, "snapshot", "-o", snapshot)
        token = await token_for(store, "t-1")
        held = await row_of(db, "t-1")
        assert held is not None
        await store.delete_thought("t-1")
        if floor_edited:
            # The delete raised the revision floor to the revision the token names, so the floor
            # is put back: the epoch alone has to refuse the token here.
            await forget_the_revision_floor(db)
        await asyncio.to_thread(_run_cli, path, "restore", "-i", snapshot)
        restored = await row_of(db, "t-1")
        assert restored is not None
        if floor_edited:
            assert restored["revision"] == held["revision"]
        else:
            # The floor is the revision the delete removed, so the restored row goes above it.
            assert restored["revision"] > held["revision"]

        with pytest.raises(StaleDataError):
            await _write_with(store, "t-1", token)

        assert await row_of(db, "t-1") == restored
        # Control: a token read after the restore is accepted.
        await _write_with(store, "t-1", await token_for(store, "t-1"))
