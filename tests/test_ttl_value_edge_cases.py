"""Two edges of the ``expires_after_seconds`` check.

* **A TTL that fits at the check but not at the insert.** The up-front check counts the
  expiry from "now"; the insert counts it again from a later "now", taken after the
  preparation seam and the locks. A TTL landing exactly at the end of the ``datetime``
  range passes the first and would leak a bare ``OverflowError`` from the second. The
  insert refuses it with the same ``ValueError`` that names the argument, before any
  row is written.
* **A huge integer.** ``repr`` of an ``int`` past Python's integer-to-string digit limit
  raises its own ``ValueError``, which would hide the argument's name. The message
  describes such a value by its size instead of printing it.
"""

from __future__ import annotations

import datetime
import reprlib
import sqlite3
import types
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite import engrava_core as core_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    Entry = Callable[[SqliteEngravaCore, ThoughtRecord, int], Awaitable[object]]
    MakeStore = Callable[..., Awaitable["_AdvancingStore"]]

_T0 = datetime.datetime(2026, 10, 28, 12, 0, 0, tzinfo=datetime.UTC)
# The largest whole-second TTL whose expiry, counted from ``_T0``, still fits a datetime.
# (Integer arithmetic: ``total_seconds()`` is a float and rounds a value this large up.)
_SPAN = datetime.datetime.max.replace(tzinfo=datetime.UTC) - _T0
_LAST_FITTING_TTL = _SPAN.days * 86_400 + _SPAN.seconds


def _thought(thought_id: str, content: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


class _AdvancingStore(SqliteEngravaCore):
    """A store whose preparation seam moves a test clock on, as a slow seam would."""

    current: datetime.datetime = _T0
    advance_seconds: int = 0
    seam_calls: int = 0

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.seam_calls += 1
        self.current += datetime.timedelta(seconds=self.advance_seconds)
        return await super().prepare_thought_for_insert(thought)


def _install_clock(monkeypatch: pytest.MonkeyPatch, store: _AdvancingStore) -> None:
    """Make ``engrava_core`` read "now" from ``store.current`` (a real ``datetime`` subclass)."""

    class _Now(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> _Now:
            at = store.current if tz is None else store.current.astimezone(tz)
            return cls(
                at.year,
                at.month,
                at.day,
                at.hour,
                at.minute,
                at.second,
                at.microsecond,
                tzinfo=at.tzinfo,
            )

    namespace = types.SimpleNamespace(
        **{name: getattr(datetime, name) for name in dir(datetime) if not name.startswith("__")}
    )
    namespace.datetime = _Now
    monkeypatch.setattr(core_module, "datetime", namespace)


@pytest.fixture
async def make_store(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[MakeStore]:
    """Build a store, then install the test clock; ``advance_seconds`` is the seam's step."""
    connections: list[aiosqlite.Connection] = []

    async def _make(advance_seconds: int, *, path: str = ":memory:") -> _AdvancingStore:
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = _AdvancingStore(conn)
        await store.ensure_schema()
        store.current = _T0
        store.advance_seconds = advance_seconds
        _install_clock(monkeypatch, store)
        return store

    yield _make
    monkeypatch.undo()
    for conn in connections:
        await conn.close()


async def _plain(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: int) -> object:
    return await store.create_thought(thought, expires_after_seconds=ttl)


async def _dedup(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: int) -> object:
    return await store.create_thought(thought, expires_after_seconds=ttl, deduplicate=True)


async def _get_or_create(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: int) -> object:
    return await store.get_or_create(thought, expires_after_seconds=ttl)


async def _upsert(store: SqliteEngravaCore, thought: ThoughtRecord, ttl: int) -> object:
    return await store.upsert_by_hash(thought, expires_after_seconds=ttl)


_ENTRY_POINTS = [
    pytest.param(_plain, id="create_thought"),
    pytest.param(_dedup, id="create_thought-deduplicate"),
    pytest.param(_get_or_create, id="get_or_create"),
    pytest.param(_upsert, id="upsert_by_hash"),
]


async def _row_count(store: SqliteEngravaCore) -> int:
    cursor = await store._db.execute("SELECT COUNT(*) AS n FROM thought")
    row = await cursor.fetchone()
    assert row is not None
    return int(row["n"])


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
class TestATtlThatFitsAtTheCheckButNotAtTheInsert:
    async def test_the_insert_refuses_with_a_value_error_naming_the_argument(
        self, make_store: MakeStore, entry: Entry
    ) -> None:
        store = await make_store(2)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL)

        assert type(excinfo.value) is ValueError
        assert store.seam_calls == 1  # the up-front check passed; the insert is what refused
        assert await _row_count(store) == 0

    async def test_the_same_ttl_fits_while_the_clock_stands_still(
        self, make_store: MakeStore, entry: Entry
    ) -> None:
        """The control: the boundary TTL is accepted, and expires at the last second."""
        store = await make_store(0)

        await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL)

        cursor = await store._db.execute("SELECT expires_at FROM thought WHERE thought_id = 'new'")
        row = await cursor.fetchone()
        assert row is not None
        assert row["expires_at"] == "9999-12-31T23:59:59+00:00"

    async def test_one_second_past_the_boundary_is_refused_before_the_seam_runs(
        self, make_store: MakeStore, entry: Entry
    ) -> None:
        """The up-front check refuses at the first instant."""
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds"):
            await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL + 1)

        assert store.seam_calls == 0
        assert await _row_count(store) == 0


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
@pytest.mark.parametrize("ttl", [10**5000, -(10**5000)], ids=["huge-positive", "huge-negative"])
class TestAHugeIntegerStillNamesTheArgument:
    async def test_value_error_naming_the_argument_without_printing_the_number(
        self, make_store: MakeStore, entry: Entry, ttl: int
    ) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await entry(store, _thought("new", "fresh content"), ttl)

        assert "Exceeds the limit" not in str(excinfo.value)
        assert len(str(excinfo.value)) < 200
        assert await _row_count(store) == 0

    async def test_the_message_gives_the_sign_and_size(
        self, make_store: MakeStore, entry: Entry, ttl: int
    ) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await entry(store, _thought("new", "fresh content"), ttl)

        sign = "negative" if ttl < 0 else "positive"
        assert f"a {sign} integer of {ttl.bit_length()} bits" in str(excinfo.value)


class TestTheMessageStaysBounded:
    async def test_a_long_string_is_shortened(self, make_store: MakeStore) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await store.create_thought(
                _thought("new", "fresh content"),
                expires_after_seconds="9" * 10_000,  # type: ignore[arg-type]
            )

        assert len(str(excinfo.value)) < 200

    async def test_an_ordinary_bad_value_is_still_printed(self, make_store: MakeStore) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="got -5"):
            await store.create_thought(_thought("new", "fresh content"), expires_after_seconds=-5)


class _Unprintable:
    def __repr__(self) -> str:
        msg = "no repr"
        raise RuntimeError(msg)


class _BadBitLength(int):
    """An ``int`` subclass whose ``bit_length`` fails, as a hostile or broken one could."""

    def bit_length(self) -> int:
        msg = "no bit length"
        raise RuntimeError(msg)


class _NamelessMeta(type):
    """A metaclass whose classes cannot be asked for their ``__name__``."""

    @property
    def __name__(cls) -> str:  # type: ignore[override]
        msg = "no name"
        raise RuntimeError(msg)


class _Nameless(metaclass=_NamelessMeta):
    """A value whose type cannot be introspected by name."""


def _reprlib_shows_an_int_past_the_digit_limit() -> bool:
    """Whether this Python's ``reprlib`` describes an int past the digit limit by its size.

    Newer releases do (3.13 and 3.14 here); older ones (3.11 and 3.12) raise the int's own
    ``ValueError``, and the message falls back to a fixed text.
    """
    try:
        reprlib.repr([10**5000])
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
@pytest.mark.parametrize(
    "ttl",
    [[10**5000], (10**5000,), {"seconds": -(10**5000)}],
    ids=["list", "tuple", "dict"],
)
class TestAnIntPastTheDigitLimitInsideAValueStillNamesTheArgument:
    async def test_the_message_shows_the_int_by_its_size_or_falls_back_to_a_fixed_text(
        self, make_store: MakeStore, entry: Entry, ttl: object
    ) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await entry(store, _thought("new", "fresh content"), ttl)  # type: ignore[arg-type]

        message = str(excinfo.value)
        if _reprlib_shows_an_int_past_the_digit_limit():
            assert "instance with roughly" in message
        else:
            assert "an unprintable value" in message
        assert await _row_count(store) == 0


class TestAnObjectWithAFaultyReprIsStillNamed:
    async def test_the_message_names_the_argument_and_stays_short(
        self, make_store: MakeStore
    ) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await store.create_thought(
                _thought("new", "fresh content"),
                expires_after_seconds=_Unprintable(),  # type: ignore[arg-type]
            )

        assert len(str(excinfo.value)) < 200


def _peer_can_begin_immediate(path: str) -> bool:
    """Whether a second connection can take the write lock right now."""
    peer = sqlite3.connect(path, timeout=0.2, isolation_level=None)
    try:
        peer.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        return False
    finally:
        peer.close()
    return True


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
class TestALateRefusalInsideASuspendedWindow:
    """The insert refuses after the call opened its own ``BEGIN IMMEDIATE``.

    Outside a window the probe rolls that back; inside one it must not leave it open.
    The call closes what it opened, and only that.
    """

    async def test_an_empty_window_is_left_with_no_transaction_open(
        self, make_store: MakeStore, entry: Entry, tmp_path: Path
    ) -> None:
        path = str(tmp_path / "late.db")
        store = await make_store(2, path=path)

        async with store.suspend_auto_commit():
            with pytest.raises(ValueError, match="expires_after_seconds"):
                await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL)

            assert store._db.in_transaction is False
            assert _peer_can_begin_immediate(path)

        assert await _row_count(store) == 0

    async def test_the_up_front_refusal_in_the_same_window_is_the_reference(
        self, make_store: MakeStore, entry: Entry, tmp_path: Path
    ) -> None:
        """The control: a refusal at the first instant leaves the same state."""
        path = str(tmp_path / "early.db")
        store = await make_store(0, path=path)

        async with store.suspend_auto_commit():
            with pytest.raises(ValueError, match="expires_after_seconds"):
                await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL + 1)

            assert store._db.in_transaction is False
            assert _peer_can_begin_immediate(path)

    async def test_a_pending_caller_write_survives_the_refusal_and_commits_at_exit(
        self, make_store: MakeStore, entry: Entry, tmp_path: Path
    ) -> None:
        path = str(tmp_path / "pending.db")
        store = await make_store(2, path=path)

        async with store.suspend_auto_commit():
            await store.create_thought(_thought("pending", "written before the refusal"))
            with pytest.raises(ValueError, match="expires_after_seconds"):
                await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL)

            assert store._db.in_transaction is True
            assert not _peer_can_begin_immediate(path)

        assert store._db.in_transaction is False
        cursor = await store._db.execute("SELECT thought_id FROM thought ORDER BY thought_id")
        assert [row["thought_id"] for row in await cursor.fetchall()] == ["pending"]
        peer = sqlite3.connect(path)
        try:
            assert peer.execute("SELECT thought_id FROM thought").fetchall() == [("pending",)]
        finally:
            peer.close()

    async def test_a_caller_transaction_opened_with_raw_sql_is_left_open(
        self, make_store: MakeStore, entry: Entry, tmp_path: Path
    ) -> None:
        path = str(tmp_path / "raw.db")
        store = await make_store(2, path=path)

        async with store.suspend_auto_commit():
            await store._db.execute("BEGIN IMMEDIATE")
            with pytest.raises(ValueError, match="expires_after_seconds"):
                await entry(store, _thought("new", "fresh content"), _LAST_FITTING_TTL)

            assert store._db.in_transaction is True


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
@pytest.mark.parametrize(
    "ttl",
    [_BadBitLength(-5), _BadBitLength(10**30), _Nameless()],
    ids=["int-subclass-negative", "int-subclass-oversized", "metaclass-without-name"],
)
class TestAFormatterThatCannotInspectTheValueStillNamesTheArgument:
    async def test_the_refusal_is_a_value_error_with_a_fixed_description(
        self, make_store: MakeStore, entry: Entry, ttl: object
    ) -> None:
        store = await make_store(0)

        with pytest.raises(ValueError, match="expires_after_seconds") as excinfo:
            await entry(store, _thought("new", "fresh content"), ttl)  # type: ignore[arg-type]

        assert "an unprintable value" in str(excinfo.value)
        assert len(str(excinfo.value)) < 200
        assert await _row_count(store) == 0
