"""Engine-owned columns are refused on update, and ``confirm_thought`` records a confirmation.

``confirmation_count``, ``access_count``, ``last_accessed_at`` and
``action_outcome_score`` are maintained by the engine. ``update_thought`` and
``update_edge`` refuse them with ``EngineOwnedFieldError`` instead of writing
them (a thought) or dropping them silently (an edge), and
``confirm_thought`` is the public way to record one confirmation. A dedup hit
and ``confirm_thought`` no longer refresh ``updated_at``.

Every case goes through a public entry point. The seams are the ones the
neighbouring suites use: a one-shot wrapper that runs a competing write right
after a read, a spy on the read that records the connection's transaction
state, and sentinels that raise when the connection check or the write lock is
reached. State is read back with raw SQL, never from a return value.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    ConnectionQuarantinedError,
    EdgeRecord,
    EdgeType,
    EngineOwnedFieldError,
    EngravaCoreProtocol,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    ThoughtNotFoundError,
    ThoughtRecord,
    ThoughtType,
    VerificationStatus,
)
from engrava.domain.exceptions import EngravaError
from engrava.domain.models import MetadataValue

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------

#: The four names, each with a value that differs from the stored one on a
#: freshly created thought, and the same names with the value that equals it.
_DIFFERENT_VALUES: list[tuple[str, object]] = [
    ("confirmation_count", 99),
    ("access_count", 7),
    ("last_accessed_at", "2020-01-01T00:00:00+00:00"),
    ("action_outcome_score", 0.5),
]
_EQUAL_VALUES: list[tuple[str, object]] = [
    ("confirmation_count", 0),
    ("access_count", 0),
    ("last_accessed_at", None),
    ("action_outcome_score", None),
]
_OWNED_NAMES = [name for name, _ in _DIFFERENT_VALUES]

_STAMP = "2001-01-01T00:00:00+00:00"


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    """In-memory SQLite with the head schema (journal table included)."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    bootstrap = SqliteEngravaCore(conn, journal_enabled=True)
    await bootstrap.ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    """Store with journaling on, so every write is observable in the journal."""
    return SqliteEngravaCore(db, journal_enabled=True)


def _thought(
    thought_id: str = "t-1",
    *,
    content: str | None = None,
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    metadata: dict[str, MetadataValue] | None = None,
    **extra: object,
) -> ThoughtRecord:
    """Build a minimal thought whose counters are all at their defaults."""
    fields: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": "essence",
        "content": content if content is not None else f"content of {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": status,
        "created_cycle": 0,
        "updated_cycle": 0,
        "source": "test",
        "metadata": metadata if metadata is not None else {},
    }
    fields.update(extra)
    return ThoughtRecord.model_validate(fields)


def _edge(edge_id: str = "e-1") -> EdgeRecord:
    """Build an edge between ``t-1`` and ``t-2``."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id="t-1",
        to_thought_id="t-2",
        edge_type=EdgeType.ASSOCIATED,
        weight=0.5,
        created_cycle=0,
        source=KnowledgeSource.EXPERIENCE,
    )


async def _row(db: aiosqlite.Connection, table: str, key: str, value: str) -> dict[str, object]:
    """Read a row straight from storage, as a plain dict."""
    cursor = await db.execute(f"SELECT * FROM {table} WHERE {key} = ?", (value,))  # noqa: S608 -- table/key are test literals, value is bound
    row = await cursor.fetchone()
    assert row is not None
    return dict(row)


async def _journal_count(db: aiosqlite.Connection) -> int:
    """Count the journal entries on the connection."""
    cursor = await db.execute("SELECT COUNT(*) FROM journal_entry")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


def _changed_columns(before: dict[str, object], after: dict[str, object]) -> set[str]:
    """Return the names of the columns whose stored value differs."""
    return {key for key in before if before[key] != after[key]}


def _interleave_once(
    store: SqliteEngravaCore,
    method_name: str,
    intruder: Callable[[], Awaitable[object]],
) -> None:
    """Run ``intruder`` once, right after ``method_name`` first returns.

    The wrapped method is the operation's read, so the competing write lands
    between that read and the operation's own write.
    """
    original = getattr(store, method_name)
    fired = False

    async def wrapper(*args: object, **kwargs: object) -> object:
        nonlocal fired
        result = await original(*args, **kwargs)
        if not fired:
            fired = True
            await intruder()
        return result

    # Deliberate test seam: shadows one method on this one instance.
    setattr(store, method_name, wrapper)


class _ReachedError(Exception):
    """Raised by a sentinel: the code under test got as far as that point."""


class _SentinelLock:
    """Stands in for ``_write_lock``: entering it records the visit and raises."""

    def __init__(self, reached: list[str], raises: type[Exception] = _ReachedError) -> None:
        self._reached = reached
        self._raises = raises

    async def __aenter__(self) -> None:
        self._reached.append("write_lock")
        msg = "write_lock"
        raise self._raises(msg)

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _arm_sentinels(store: SqliteEngravaCore, *, row_read: str) -> list[str]:
    """Replace the connection check, the write lock and a row read with sentinels.

    Args:
        store: The store to arm.
        row_read: Name of the store's row-read method to replace.

    Returns:
        The list the sentinels append to when they are reached.
    """
    reached: list[str] = []

    def _check() -> None:
        reached.append("connection_check")
        msg = "connection_check"
        raise _ReachedError(msg)

    async def _read(*_args: object, **_kwargs: object) -> object:
        reached.append("row_read")
        msg = "row_read"
        raise _ReachedError(msg)

    store._ensure_connection_usable = _check  # type: ignore[method-assign] -- deliberate test seam
    store._write_lock = _SentinelLock(reached)  # type: ignore[assignment] -- deliberate test seam
    setattr(store, row_read, _read)
    return reached


# ---------------------------------------------------------------------------
# update_thought refuses the four names
# ---------------------------------------------------------------------------


class TestUpdateThoughtRefusal:
    """``update_thought`` raises before it reads, writes or journals anything."""

    @pytest.mark.parametrize(("name", "value"), [*_DIFFERENT_VALUES, *_EQUAL_VALUES])
    async def test_each_name_alone_is_refused_and_nothing_changes(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        name: str,
        value: object,
    ) -> None:
        """A value equal to the stored one is refused as well as a different one."""
        await store.create_thought(_thought())
        before = await _row(db, "thought", "thought_id", "t-1")
        journal_before = await _journal_count(db)

        with pytest.raises(EngineOwnedFieldError) as info:
            await store.update_thought("t-1", **{name: value})

        assert await _row(db, "thought", "thought_id", "t-1") == before
        assert await _journal_count(db) == journal_before
        assert info.value.fields == (name,)
        assert info.value.entity_type == "ThoughtRecord"
        assert name in str(info.value)

    async def test_error_is_an_engrava_error_exported_from_the_package(self) -> None:
        """The refusal can be caught on its own, or with every other engrava error."""
        assert issubclass(EngineOwnedFieldError, EngravaError)

    async def test_confirmation_count_refusal_points_to_confirm_thought(
        self, store: SqliteEngravaCore
    ) -> None:
        """The message names the replacement only when it is the replacement."""
        await store.create_thought(_thought())

        with pytest.raises(EngineOwnedFieldError) as confirmation:
            await store.update_thought("t-1", confirmation_count=3)
        with pytest.raises(EngineOwnedFieldError) as access:
            await store.update_thought("t-1", access_count=3)

        assert "confirm_thought()" in str(confirmation.value)
        assert "confirm_thought" not in str(access.value)

    async def test_two_names_with_an_ordinary_field_list_both_and_write_nothing(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
    ) -> None:
        """The error lists the engine-owned names, sorted; the ordinary field is not written."""
        await store.create_thought(_thought())
        before = await _row(db, "thought", "thought_id", "t-1")
        journal_before = await _journal_count(db)

        with pytest.raises(EngineOwnedFieldError) as info:
            await store.update_thought(
                "t-1", priority=Priority.P1, confirmation_count=3, access_count=2
            )

        assert await _row(db, "thought", "thought_id", "t-1") == before
        assert await _journal_count(db) == journal_before
        assert info.value.fields == ("access_count", "confirmation_count")

    async def test_all_four_names_are_listed_sorted(self, store: SqliteEngravaCore) -> None:
        """The ``fields`` tuple is sorted whatever order the call names them in."""
        await store.create_thought(_thought())

        with pytest.raises(EngineOwnedFieldError) as info:
            await store.update_thought(
                "t-1",
                last_accessed_at=_STAMP,
                confirmation_count=1,
                action_outcome_score=0.1,
                access_count=1,
            )

        assert info.value.fields == (
            "access_count",
            "action_outcome_score",
            "confirmation_count",
            "last_accessed_at",
        )

    @pytest.mark.parametrize("name", _OWNED_NAMES)
    @pytest.mark.parametrize(
        ("thought_id", "other"),
        [
            pytest.param("missing", {}, id="nonexistent-id"),
            pytest.param("t-1", {"lifecycle_status": LifecycleStatus.CREATED}, id="bad-transition"),
            pytest.param("t-1", {"created_at": "2001-01-01T00:00:00+00:00"}, id="created-at"),
            pytest.param("t-1", {"confidence": 7.0}, id="invalid-value"),
            pytest.param("t-1", {"metadata": {"nested": ["not", "scalar"]}}, id="bad-metadata"),
        ],
    )
    async def test_the_refusal_outranks_every_other_error(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        name: str,
        thought_id: str,
        other: dict[str, object],
    ) -> None:
        """Whatever else is wrong with the call, the engine-owned name is what is reported."""
        await store.create_thought(_thought())
        before = await _row(db, "thought", "thought_id", "t-1")

        with pytest.raises(EngineOwnedFieldError) as info:
            await store.update_thought(thought_id, **{name: 1, **other})

        assert await _row(db, "thought", "thought_id", "t-1") == before
        assert info.value.fields == (name,)

    async def test_a_quarantined_store_still_reports_the_refused_argument(
        self, store: SqliteEngravaCore
    ) -> None:
        """The refusal precedes the connection check, so quarantine does not mask it."""
        await store.create_thought(_thought())
        await store._quarantine_connection("test")
        try:
            with pytest.raises(EngineOwnedFieldError):
                await store.update_thought("t-1", confirmation_count=3)
            with pytest.raises(ConnectionQuarantinedError):
                await store.update_thought("t-1", essence="ordinary edit")
        finally:
            # The quarantine closes the connection on a detached task; let it
            # finish so the fixture's own close does not wait on it.
            assert store._quarantine_close_task is not None
            await asyncio.gather(store._quarantine_close_task, return_exceptions=True)

    async def test_the_refusal_comes_before_the_check_the_lock_and_the_read(
        self, store: SqliteEngravaCore
    ) -> None:
        """No later step is reached: each would raise its own sentinel."""
        await store.create_thought(_thought())
        reached = _arm_sentinels(store, row_read="_get_thought_row")

        with pytest.raises(EngineOwnedFieldError):
            await store.update_thought("t-1", confirmation_count=3)

        assert reached == []


# ---------------------------------------------------------------------------
# update_edge refuses the four names
# ---------------------------------------------------------------------------


class TestUpdateEdgeRefusal:
    """``update_edge`` refuses the same names, ahead of the row read."""

    async def _seed(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_thought("t-1"))
        await store.create_thought(_thought("t-2"))
        await store.create_edge(_edge())

    @pytest.mark.parametrize(("name", "value"), [*_DIFFERENT_VALUES, *_EQUAL_VALUES])
    async def test_each_name_alone_is_refused_and_nothing_changes(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        name: str,
        value: object,
    ) -> None:
        """The edge, its revision and the journal are exactly as they were."""
        await self._seed(store)
        before = await _row(db, "edge", "edge_id", "e-1")
        journal_before = await _journal_count(db)

        with pytest.raises(EngineOwnedFieldError) as info:
            await store.update_edge("e-1", **{name: value})

        assert await _row(db, "edge", "edge_id", "e-1") == before
        assert await _journal_count(db) == journal_before
        assert info.value.fields == (name,)
        assert info.value.entity_type == "EdgeRecord"

    @pytest.mark.parametrize("name", _OWNED_NAMES)
    async def test_a_nonexistent_edge_still_reports_the_refusal(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, name: str
    ) -> None:
        """The refusal outranks the missing-edge ``ValueError``."""
        journal_before = await _journal_count(db)

        with pytest.raises(EngineOwnedFieldError) as info:
            await store.update_edge("missing", **{name: 1})

        assert await _journal_count(db) == journal_before
        assert info.value.fields == (name,)
        assert info.value.entity_type == "EdgeRecord"

    async def test_the_refusal_comes_before_the_lock_and_the_read(
        self, store: SqliteEngravaCore
    ) -> None:
        """No later step is reached: each would raise its own sentinel."""
        await self._seed(store)
        reached = _arm_sentinels(store, row_read="_get_edge_row")

        with pytest.raises(EngineOwnedFieldError):
            await store.update_edge("e-1", confirmation_count=3)

        assert reached == []

    async def test_an_ordinary_edge_update_still_works(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Control: the refusal is about the four names only."""
        await self._seed(store)

        updated = await store.update_edge("e-1", weight=0.9)

        assert (await _row(db, "edge", "edge_id", "e-1"))["weight"] == 0.9
        assert updated.weight == 0.9


# ---------------------------------------------------------------------------
# confirm_thought
# ---------------------------------------------------------------------------


class TestConfirmThought:
    """One call records one confirmation, exactly as a dedup hit does."""

    async def test_it_adds_one_and_returns_the_read_back_record(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Two calls add two and a dedup hit between them adds one more."""
        await store.create_thought(_thought())
        before = await _row(db, "thought", "thought_id", "t-1")

        first = await store.confirm_thought("t-1")
        assert (await _row(db, "thought", "thought_id", "t-1"))["confirmation_count"] == 1
        await store.create_thought(_thought("t-2", content="content of t-1"), deduplicate=True)
        assert (await _row(db, "thought", "thought_id", "t-1"))["confirmation_count"] == 2
        last = await store.confirm_thought("t-1")

        after = await _row(db, "thought", "thought_id", "t-1")
        assert _changed_columns(before, after) == {"confirmation_count"}
        assert after["confirmation_count"] == 3
        assert first.confirmation_count == 1
        assert last.confirmation_count == 3
        assert last.updated_at == before["updated_at"]
        assert last.updated_cycle == before["updated_cycle"]
        assert last.lifecycle_status is LifecycleStatus.ACTIVE
        assert last == await store.get_thought("t-1")

    async def test_the_bump_is_relative_to_the_stored_count(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """A confirmation landing between the read and the write is counted too."""
        await store.create_thought(_thought())

        async def _intruder() -> None:
            await db.execute(
                "UPDATE thought SET confirmation_count = confirmation_count + 1 "
                "WHERE thought_id = ?",
                ("t-1",),
            )

        _interleave_once(store, "_get_thought_row", _intruder)

        returned = await store.confirm_thought("t-1")

        stored = (await _row(db, "thought", "thought_id", "t-1"))["confirmation_count"]
        assert stored == 2
        assert returned.confirmation_count == 2

    async def test_the_before_image_is_read_inside_the_write_transaction(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The first read already sits in the transaction that writes the bump."""
        await store.create_thought(_thought())
        original = store._get_thought_row
        in_transaction: list[bool] = []

        async def spy(thought_id: str) -> aiosqlite.Row | None:
            in_transaction.append(db.in_transaction)
            return await original(thought_id)

        store._get_thought_row = spy  # type: ignore[method-assign] -- deliberate test seam

        await store.confirm_thought("t-1")

        assert in_transaction[0] is True
        assert all(in_transaction)

    async def test_the_connection_is_checked_before_the_lock_is_taken(
        self, store: SqliteEngravaCore
    ) -> None:
        """With both replaced by distinct sentinels, the check's is the one raised."""
        await store.create_thought(_thought())

        class _CheckReachedError(Exception):
            pass

        class _LockReachedError(Exception):
            pass

        def _check() -> None:
            raise _CheckReachedError

        store._ensure_connection_usable = _check  # type: ignore[method-assign] -- deliberate test seam
        store._write_lock = _SentinelLock([], raises=_LockReachedError)  # type: ignore[assignment] -- deliberate test seam

        with pytest.raises(_CheckReachedError):
            await store.confirm_thought("t-1")

    async def test_it_waits_for_the_write_lock_held_by_another_task(
        self, store: SqliteEngravaCore
    ) -> None:
        """The lock is task-reentrant, so it is held from a different task."""
        await store.create_thought(_thought())
        held = asyncio.Event()
        release = asyncio.Event()

        async def _holder() -> None:
            async with store._write_lock:
                held.set()
                await release.wait()

        holder = asyncio.create_task(_holder())
        await held.wait()
        confirm = asyncio.create_task(store.confirm_thought("t-1"))

        done, _pending = await asyncio.wait({confirm}, timeout=0.3)
        assert not done

        release.set()
        await holder
        result = await asyncio.wait_for(confirm, timeout=5)
        assert result.confirmation_count == 1

    async def test_it_runs_no_insert_hook(self, store: SqliteEngravaCore) -> None:
        """No preparation seam, ``on_store`` or derivation dispatch runs for a confirmation."""
        await store.create_thought(_thought())
        calls: list[str] = []
        prepare = store.prepare_thought_for_insert
        on_store = store._hooks.on_store
        dispatch = store._dispatch_derivation

        async def prepare_spy(thought: ThoughtRecord) -> ThoughtRecord:
            calls.append("prepare_thought_for_insert")
            return await prepare(thought)

        async def on_store_spy(thought: ThoughtRecord) -> ThoughtRecord:
            calls.append("on_store")
            return await on_store(thought)

        async def dispatch_spy(source: ThoughtRecord) -> None:
            calls.append("derivation")
            await dispatch(source)

        store.prepare_thought_for_insert = prepare_spy  # type: ignore[method-assign] -- deliberate test seam
        store._hooks.on_store = on_store_spy  # type: ignore[method-assign] -- deliberate test seam
        store._dispatch_derivation = dispatch_spy  # type: ignore[method-assign] -- deliberate test seam

        # The spies are live: a plain create reaches all three.
        await store.create_thought(_thought("t-2"))
        assert calls == ["prepare_thought_for_insert", "on_store", "derivation"]
        calls.clear()

        await store.confirm_thought("t-1")

        assert calls == []

    async def test_it_appends_one_update_entry_that_differs_only_in_the_count(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The journal entry's two images differ in ``confirmation_count`` alone."""
        await store.create_thought(_thought())
        journal_before = await _journal_count(db)

        await store.confirm_thought("t-1")

        assert await _journal_count(db) == journal_before + 1
        assert store._journal is not None
        entries = await store._journal.get_entries(target_id="t-1", mutation_type="UPDATE_THOUGHT")
        assert len(entries) == 1
        before_image = entries[0].delta["before"]
        after_image = entries[0].delta["after"]
        assert isinstance(before_image, dict)
        assert isinstance(after_image, dict)
        assert _changed_columns(before_image, after_image) == {"confirmation_count"}
        assert (await store.verify_journal()).valid

    async def test_a_missing_thought_raises_and_writes_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Nothing is written or journaled, and no transaction is left open."""
        journal_before = await _journal_count(db)

        with pytest.raises(ThoughtNotFoundError):
            await store.confirm_thought("missing")

        assert await _journal_count(db) == journal_before
        assert not db.in_transaction

    @pytest.mark.parametrize("status", list(LifecycleStatus))
    async def test_a_thought_in_any_lifecycle_status_can_be_confirmed(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, status: LifecycleStatus
    ) -> None:
        """The status is left alone, as it is on a dedup hit."""
        await store.create_thought(_thought(status=status))

        returned = await store.confirm_thought("t-1")

        row = await _row(db, "thought", "thought_id", "t-1")
        assert row["lifecycle_status"] == status.value
        assert row["confirmation_count"] == 1
        assert returned.lifecycle_status is status

    async def test_an_invalidated_thought_keeps_its_status_and_valid_until(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Invalidation sets ``valid_until`` and keeps the status; confirming touches neither."""
        await store.create_thought(_thought())
        await store.invalidate_thought("t-1", "2030-01-01T00:00:00+00:00")
        before = await _row(db, "thought", "thought_id", "t-1")

        await store.confirm_thought("t-1")

        after = await _row(db, "thought", "thought_id", "t-1")
        assert _changed_columns(before, after) == {"confirmation_count"}
        assert after["valid_until"] == before["valid_until"]
        assert after["lifecycle_status"] == LifecycleStatus.ACTIVE.value

    async def test_the_revision_is_not_bumped(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """A confirmation is telemetry: the revision a held read carries stays valid."""
        await store.create_thought(_thought())
        before = (await _row(db, "thought", "thought_id", "t-1"))["revision"]

        await store.confirm_thought("t-1")
        await store.confirm_thought("t-1")

        assert (await _row(db, "thought", "thought_id", "t-1"))["revision"] == before


class TestConfirmThoughtInsideASuspendedWindow:
    """Inside ``suspend_auto_commit()`` the window's exit decides, not the call."""

    @pytest.fixture
    async def two_connections(
        self, tmp_path: Path
    ) -> AsyncIterator[tuple[SqliteEngravaCore, aiosqlite.Connection]]:
        """A store and a second connection to the same database file."""
        path = str(tmp_path / "confirm.db")
        writer = await aiosqlite.connect(path)
        writer.row_factory = aiosqlite.Row
        await writer.execute("PRAGMA journal_mode = WAL")
        store = SqliteEngravaCore(writer)
        await store.ensure_schema()
        await store.create_thought(_thought())
        reader = await aiosqlite.connect(path)
        reader.row_factory = aiosqlite.Row
        yield store, reader
        await reader.close()
        await writer.close()

    @staticmethod
    async def _stored_count(connection: aiosqlite.Connection) -> int:
        row = await _row(connection, "thought", "thought_id", "t-1")
        return int(str(row["confirmation_count"]))

    async def test_a_second_connection_sees_the_bump_only_after_the_window_exits(
        self, two_connections: tuple[SqliteEngravaCore, aiosqlite.Connection]
    ) -> None:
        """Nothing is committed by the call itself."""
        store, reader = two_connections

        async with store.suspend_auto_commit():
            returned = await store.confirm_thought("t-1")
            assert returned.confirmation_count == 1
            assert await self._stored_count(reader) == 0

        assert await self._stored_count(reader) == 1

    async def test_an_exception_escaping_the_window_rolls_the_bump_back(
        self, two_connections: tuple[SqliteEngravaCore, aiosqlite.Connection]
    ) -> None:
        """The bump belongs to the window, so it is undone with it."""
        store, reader = two_connections

        async def _abandoned_window() -> None:
            async with store.suspend_auto_commit():
                await store.confirm_thought("t-1")
                msg = "abandon the window"
                raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="abandon the window"):
            await _abandoned_window()

        assert await self._stored_count(reader) == 0
        assert await self._stored_count(store._db) == 0


# ---------------------------------------------------------------------------
# Confirmations no longer refresh updated_at
# ---------------------------------------------------------------------------


class TestDedupHitLeavesUpdatedAt:
    """Every dedup entry path bumps the count and leaves ``updated_at`` and ``revision``."""

    @staticmethod
    async def _via_create_thought(store: SqliteEngravaCore, content: str) -> None:
        await store.create_thought(_thought("dup", content=content), deduplicate=True)

    @staticmethod
    async def _via_remember(store: SqliteEngravaCore, content: str) -> None:
        await store.remember(content, deduplicate=True)

    @staticmethod
    async def _via_get_or_create(store: SqliteEngravaCore, content: str) -> None:
        _, created = await store.get_or_create(_thought("dup", content=content))
        assert created is False

    @staticmethod
    async def _via_bulk_store(store: SqliteEngravaCore, content: str) -> None:
        await store.bulk_store([_thought("dup", content=content)], deduplicate=True)

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param(_via_create_thought, id="create_thought"),
            pytest.param(_via_remember, id="remember"),
            pytest.param(_via_get_or_create, id="get_or_create"),
            pytest.param(_via_bulk_store, id="bulk_store"),
        ],
    )
    async def test_a_hit_after_a_caller_set_updated_at_keeps_it(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, str], Awaitable[None]],
    ) -> None:
        """The caller's stamp, the revision and every other column survive the hit."""
        await store.create_thought(_thought("t-1", content="the same words"))
        await store.update_thought("t-1", updated_at=_STAMP)
        before = await _row(db, "thought", "thought_id", "t-1")

        await path(store, "the same words")

        after = await _row(db, "thought", "thought_id", "t-1")
        assert after["confirmation_count"] == 1
        assert after["updated_at"] == _STAMP
        assert after["revision"] == before["revision"]
        assert _changed_columns(before, after) == {"confirmation_count"}


# ---------------------------------------------------------------------------
# Read-only view and protocol
# ---------------------------------------------------------------------------


class TestReadOnlyAndProtocol:
    """``confirm_thought`` is a declared write capability that a read-only view blocks."""

    async def test_the_read_only_view_blocks_it(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The wrapped store is not touched."""
        await store.create_thought(_thought())
        view = ReadOnlyEngrava(store)

        with pytest.raises(ReadOnlyViolationError, match="confirm_thought"):
            await view.confirm_thought("t-1")

        assert (await _row(db, "thought", "thought_id", "t-1"))["confirmation_count"] == 0

    async def test_the_core_protocol_declares_it(self) -> None:
        """A write capability belongs on the writable protocol, next to ``record_access``."""
        assert callable(getattr(EngravaCoreProtocol, "confirm_thought", None))
        assert callable(getattr(EngravaCoreProtocol, "record_access", None))


# ---------------------------------------------------------------------------
# Controls: what the change must not move
# ---------------------------------------------------------------------------


class TestControls:
    """Paths next to the refusal keep their behaviour."""

    async def test_a_caller_set_updated_at_is_stored(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """``updated_at`` stays caller-settable."""
        await store.create_thought(_thought())

        await store.update_thought("t-1", updated_at=_STAMP)

        assert (await _row(db, "thought", "thought_id", "t-1"))["updated_at"] == _STAMP

    async def test_updated_at_is_stamped_when_the_caller_gives_none(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """An ordinary edit still refreshes the stamp."""
        await store.create_thought(_thought())
        await store.update_thought("t-1", updated_at=_STAMP)

        await store.update_thought("t-1", essence="changed")

        assert (await _row(db, "thought", "thought_id", "t-1"))["updated_at"] != _STAMP

    async def test_record_access_leaves_updated_at_alone(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Access telemetry never wrote ``updated_at``."""
        await store.create_thought(_thought())
        before = await _row(db, "thought", "thought_id", "t-1")

        await store.record_access("t-1")

        after = await _row(db, "thought", "thought_id", "t-1")
        assert _changed_columns(before, after) == {"access_count", "last_accessed_at"}

    async def test_flush_access_buffer_leaves_updated_at_alone(
        self, db: aiosqlite.Connection
    ) -> None:
        """A flushed access batch writes the two access columns only."""
        tracked = SqliteEngravaCore(db, journal_enabled=True, access_tracking_enabled=True)
        await tracked.create_thought(_thought())
        before = await _row(db, "thought", "thought_id", "t-1")
        await tracked.get_thought("t-1")

        assert await tracked.flush_access_buffer() == 1

        after = await _row(db, "thought", "thought_id", "t-1")
        assert _changed_columns(before, after) == {"access_count", "last_accessed_at"}

    async def test_the_insert_path_still_stores_the_counters(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Only the update methods refuse; a record may be created with counters."""
        await store.create_thought(
            _thought(confirmation_count=4, access_count=2, action_outcome_score=0.25)
        )

        row = await _row(db, "thought", "thought_id", "t-1")
        assert row["confirmation_count"] == 4
        assert row["access_count"] == 2
        assert row["action_outcome_score"] == 0.25

    async def test_update_action_still_recomputes_the_outcome_score(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The derived score moves with the action and the thought's revision does not."""
        await store.create_thought(_thought())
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
        before = await _row(db, "thought", "thought_id", "t-1")

        await store.update_action("a-1", status=ActionStatus.EXECUTING)
        await store.update_action(
            "a-1", status=ActionStatus.CONFIRMED, verification_status=VerificationStatus.CONFIRMED
        )

        after = await _row(db, "thought", "thought_id", "t-1")
        assert after["action_outcome_score"] == 1.0
        assert after["revision"] == before["revision"]

    async def test_upsert_by_hash_still_updates_a_matched_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The hash upsert reaches ``update_thought`` with ordinary fields only."""
        await store.create_thought(_thought(content="upsert me"))

        result = await store.upsert_by_hash(
            _thought("other", content="upsert me", metadata={"k": "v"})
        )

        assert result.thought_id == "t-1"
        assert (await _row(db, "thought", "thought_id", "t-1"))["metadata_json"] == '{"k": "v"}'

    async def test_invalidate_thought_still_closes_the_interval(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Invalidation goes through ``update_thought``."""
        await store.create_thought(_thought())

        await store.invalidate_thought("t-1", "2030-01-01T00:00:00+00:00")

        assert (await _row(db, "thought", "thought_id", "t-1"))["valid_until"] is not None

    async def test_restore_thought_still_restores_an_archived_thought(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """``restore_thought`` owns its guarded write and is unaffected."""
        await store.create_thought(_thought())
        await store.update_thought("t-1", lifecycle_status=LifecycleStatus.ARCHIVED)

        await store.restore_thought("t-1")

        assert (await _row(db, "thought", "thought_id", "t-1"))["lifecycle_status"] == "ACTIVE"

    async def test_retire_orphan_reflections_still_archives_an_orphan(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """A REFLECTION whose sources have all left ACTIVE is retired through ``update_thought``."""
        await store.create_thought(_thought("src", status=LifecycleStatus.ARCHIVED))
        await store.create_thought(_thought("ref", thought_type=ThoughtType.REFLECTION))
        await store.create_edge(
            EdgeRecord(
                edge_id="e-ref-src",
                from_thought_id="ref",
                to_thought_id="src",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )

        assert await store.retire_orphan_reflections() == 1

        assert (await _row(db, "thought", "thought_id", "ref"))["lifecycle_status"] == "ARCHIVED"

    async def test_evolve_still_accepts_the_names(self) -> None:
        """The refusal is a store rule; the domain model still builds such a record."""
        evolved = _thought().evolve(
            confirmation_count=5,
            access_count=3,
            last_accessed_at=_STAMP,
            action_outcome_score=0.5,
        )

        assert evolved.confirmation_count == 5
        assert evolved.access_count == 3
        assert evolved.last_accessed_at is not None
        assert evolved.action_outcome_score == 0.5
