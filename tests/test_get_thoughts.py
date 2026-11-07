"""``get_thoughts``: many thoughts by id in one call, and how it differs from a loop.

The batch read returns, position by position, the record ``get_thought`` would return for
that id (``None`` where the id has no row), but it works in phases: every chunk of ids is
read first, every found row is mapped in input order, one call stages the accesses, and then
the ``on_retrieve`` hooks run one at a time. Where a loop and the batch agree, and where they
differ because of those phases, is pinned here, one claim per test.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import inspect
import logging
import re
import traceback
import types
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    ConnectionQuarantinedError,
    CorruptRecordError,
    DefaultEngravaHooks,
    EngravaReadProtocol,
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.infrastructure.sqlite import engrava_core as engrava_core_module
from tests._corrupt_record_support import (
    SENTINEL,
    TEXT_INVALID,
    RecordingHandler,
    damage_thought,
    new_store,
    open_connection,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

_PAST = "2020-01-01T00:00:00Z"
_SELECT_FROM_THOUGHT = re.compile(r"^\s*SELECT\b.*\bFROM thought\b", re.IGNORECASE | re.DOTALL)


def _thought(thought_id: str, **overrides: object) -> ThoughtRecord:
    params: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": f"essence of {thought_id}",
        "content": f"content of {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "source": "test",
    }
    params.update(overrides)
    return ThoughtRecord(**params)  # type: ignore[arg-type]


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db)


@pytest.fixture
async def tracking_store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db, access_tracking_enabled=True)


@pytest.fixture
def reader(db: aiosqlite.Connection) -> SqliteEngravaCore:
    """A store over the same connection that has cached nothing yet.

    Reading through it runs the statements a store runs once (the database encoding, the
    column list), so a statement count over it shows whether a call reached the database.
    """
    return SqliteEngravaCore(db)


class _Statements:
    """Every statement the connection ran while it was installed as the trace callback."""

    def __init__(self) -> None:
        self.sql: list[str] = []

    def __call__(self, statement: str) -> None:
        self.sql.append(statement)

    def selects_from_thought(self) -> list[str]:
        return [sql for sql in self.sql if _SELECT_FROM_THOUGHT.match(sql)]


@contextlib.asynccontextmanager
async def _tracing(db: aiosqlite.Connection) -> AsyncIterator[_Statements]:
    seen = _Statements()
    await db.set_trace_callback(seen)
    try:
        yield seen
    finally:
        await db.set_trace_callback(None)


def _deltas(store: SqliteEngravaCore) -> dict[str, int]:
    """Drain the access buffer and return each id's staged count delta."""
    return {thought_id: delta for thought_id, delta, _ in store._access_buffer.drain()}


def _ids(records: Sequence[ThoughtRecord | None]) -> list[str | None]:
    return [None if record is None else record.thought_id for record in records]


async def _seed_mixed(store: SqliteEngravaCore) -> None:
    """Rows a search hit can point at, whatever their state: live, expired, archived, hidden."""
    await store.create_thought(_thought("a"))
    await store.create_thought(_thought("b"))
    await store.create_thought(_thought("expired", expires_at=_PAST))
    await store.create_thought(_thought("archived", lifecycle_status=LifecycleStatus.ARCHIVED))
    await store.create_thought(_thought("private", visibility=ThoughtVisibility.PRIVATE))
    await store.create_thought(_thought("scoped", metadata={"scope": "someone-else"}))


class _TaggingHooks(DefaultEngravaHooks):
    """Hooks whose retrieval step tags the record and notes the id, touching nothing else."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.calls.append(thought.thought_id)
        return thought.model_copy(update={"essence": f"{thought.essence} [hooked]"})


class TestShape:
    """What comes back for a mixed input: the length, the order, the gaps, the duplicates."""

    async def test_positions_follow_the_input_with_none_for_a_missing_id(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed_mixed(store)

        records = await store.get_thoughts(["a", "b", "missing", "a", "expired", "archived"])

        assert _ids(records) == ["a", "b", None, "a", "expired", "archived"]
        assert all(isinstance(record, ThoughtRecord) for record in records if record is not None)

    async def test_a_duplicate_is_an_equal_but_distinct_record(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed_mixed(store)

        records = await store.get_thoughts(["a", "b", "missing", "a"])

        assert records[3] == records[0]
        assert records[3] is not records[0]

    async def test_each_record_equals_what_get_thought_returns(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed_mixed(store)
        ids = ["scoped", "a", "missing", "private", "b"]

        records = await store.get_thoughts(ids)

        assert records == [await store.get_thought(thought_id) for thought_id in ids]

    async def test_no_filter_applies_to_expired_archived_private_or_other_scope_rows(
        self, store: SqliteEngravaCore
    ) -> None:
        await _seed_mixed(store)
        listed = {record.thought_id for record in await store.list_thoughts(limit=50)}
        assert "expired" not in listed  # the listing does filter; the batch read must not

        records = await store.get_thoughts(["expired", "archived", "private", "scoped"])

        assert _ids(records) == ["expired", "archived", "private", "scoped"]

    async def test_an_empty_input_returns_an_empty_list_and_runs_no_statement(
        self, store: SqliteEngravaCore, reader: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await _seed_mixed(store)

        async with _tracing(db) as seen:
            records = await reader.get_thoughts([])
        async with _tracing(db) as control:
            await SqliteEngravaCore(db).get_thoughts(["a"])

        assert records == []
        assert seen.sql == []
        assert control.selects_from_thought()  # control: a cold read does reach the database

    async def test_a_tuple_is_a_sequence_too(self, store: SqliteEngravaCore) -> None:
        await _seed_mixed(store)

        assert _ids(await store.get_thoughts(("b", "missing", "a"))) == ["b", None, "a"]

    async def test_a_hook_that_changes_the_id_keeps_its_position(
        self, db: aiosqlite.Connection
    ) -> None:
        class _Renaming(DefaultEngravaHooks):
            async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
                return thought.model_copy(update={"thought_id": f"renamed-{thought.thought_id}"})

        store = SqliteEngravaCore(db, hooks=_Renaming())
        await _seed_mixed(store)

        records = await store.get_thoughts(["b", "missing", "a"])

        assert _ids(records) == ["renamed-b", None, "renamed-a"]


class TestRefusedInput:
    """A value that is not a sequence of ``str`` is refused before any statement runs."""

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param("a", id="str"),
            pytest.param("abc", id="longer-str"),
            pytest.param(b"a", id="bytes"),
            pytest.param(bytearray(b"ab"), id="bytearray"),
        ],
    )
    async def test_a_single_str_or_bytes_value_raises_type_error(
        self,
        store: SqliteEngravaCore,
        reader: SqliteEngravaCore,
        db: aiosqlite.Connection,
        bad: object,
    ) -> None:
        await store.create_thought(_thought("a"))

        async with _tracing(db) as seen:
            with pytest.raises(TypeError):
                await reader.get_thoughts(bad)  # type: ignore[arg-type]

        assert seen.sql == []

    async def test_a_number_raises_type_error_even_when_a_text_row_has_that_digit_text(
        self, store: SqliteEngravaCore, reader: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("123"))
        assert await store.get_thought("123") is not None

        async with _tracing(db) as seen:
            with pytest.raises(TypeError, match=r"thought_ids\[0\]"):
                await reader.get_thoughts([123])  # type: ignore[list-item]

        assert seen.sql == []

    async def test_a_none_element_raises_type_error_naming_its_position(
        self, store: SqliteEngravaCore, reader: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a"))

        async with _tracing(db) as seen:
            with pytest.raises(TypeError, match=r"thought_ids\[1\]"):
                await reader.get_thoughts(["a", None])  # type: ignore[list-item]

        assert seen.sql == []

    async def test_the_first_offending_position_is_the_one_named(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(TypeError, match=r"thought_ids\[2\]"):
            await store.get_thoughts(["a", "b", 7, None])  # type: ignore[list-item]

    async def test_a_refused_input_stages_nothing_and_runs_no_hook(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _TaggingHooks()
        store = SqliteEngravaCore(db, hooks=hooks, access_tracking_enabled=True)
        await store.create_thought(_thought("a"))

        with pytest.raises(TypeError):
            await store.get_thoughts(["a", None])  # type: ignore[list-item]

        assert _deltas(store) == {}
        assert hooks.calls == []


class TestEquivalenceWithTheLoop:
    """With pure hooks over unchanged rows, the batch and a loop of ``get_thought`` agree."""

    async def test_records_hook_calls_and_access_counts_equal_the_loops(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _TaggingHooks()
        store = SqliteEngravaCore(db, hooks=hooks, access_tracking_enabled=True)
        await _seed_mixed(store)
        ids = ["b", "a", "missing", "a", "expired", "b", "a", "gone"]
        hooks.calls.clear()
        _deltas(store)

        looped = [await store.get_thought(thought_id) for thought_id in ids]
        looped_calls = list(hooks.calls)
        looped_deltas = _deltas(store)
        hooks.calls.clear()

        batched = await store.get_thoughts(ids)

        assert looped_deltas == {"b": 2, "a": 3, "expired": 1}
        assert batched == looped
        assert hooks.calls == looped_calls
        assert _deltas(store) == looped_deltas

    async def test_every_occurrence_the_batch_staged_carries_one_timestamp(
        self, tracking_store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _seed_mixed(tracking_store)
        _deltas(tracking_store)
        ticks = iter(range(1_000))

        class _Clock(datetime.datetime):
            @classmethod
            def now(cls, tz: datetime.tzinfo | None = None) -> _Clock:  # type: ignore[override]
                stamp = datetime.datetime(2030, 1, 1, tzinfo=tz) + datetime.timedelta(
                    seconds=next(ticks)
                )
                return cls.fromtimestamp(stamp.timestamp(), tz)

        clock = types.SimpleNamespace(**{**vars(datetime), "datetime": _Clock})
        monkeypatch.setattr(engrava_core_module, "datetime", clock)
        ids = ["a", "b", "expired", "a", "missing"]

        for thought_id in ids:
            await tracking_store.get_thought(thought_id)
        looped = {stamp for _, _, stamp in tracking_store._access_buffer.drain()}
        await tracking_store.get_thoughts(ids)
        batched = {stamp for _, _, stamp in tracking_store._access_buffer.drain()}

        assert len(looped) > 1  # control: the clock moves between a loop's reads
        assert len(batched) == 1

    async def test_nothing_is_staged_when_tracking_is_off(self, store: SqliteEngravaCore) -> None:
        await _seed_mixed(store)

        await store.get_thoughts(["a", "b", "a"])

        assert _deltas(store) == {}
        assert await store.flush_access_buffer() == 0

    async def test_nothing_is_staged_under_suppress_access_tracking(
        self, tracking_store: SqliteEngravaCore
    ) -> None:
        await _seed_mixed(tracking_store)
        _deltas(tracking_store)

        async with tracking_store.suppress_access_tracking():
            await tracking_store.get_thoughts(["a", "b", "a"])

        assert _deltas(tracking_store) == {}
        assert await tracking_store.flush_access_buffer() == 0

    async def test_control_tracking_on_and_not_suppressed_stages_every_occurrence(
        self, tracking_store: SqliteEngravaCore
    ) -> None:
        await _seed_mixed(tracking_store)
        _deltas(tracking_store)

        await tracking_store.get_thoughts(["a", "b", "a", "missing"])

        assert _deltas(tracking_store) == {"a": 2, "b": 1}

    async def test_a_missing_id_stages_nothing_and_runs_no_hook(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _TaggingHooks()
        store = SqliteEngravaCore(db, hooks=hooks, access_tracking_enabled=True)

        assert await store.get_thoughts(["missing", "gone"]) == [None, None]

        assert _deltas(store) == {}
        assert hooks.calls == []


class _StoreAwareHooks(DefaultEngravaHooks):
    """Hooks that can reach the store they run in."""

    store: SqliteEngravaCore

    def __init__(self) -> None:
        self.calls: list[str] = []


class _DeletingHooks(_StoreAwareHooks):
    """While retrieving ``a``, delete ``b``."""

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.calls.append(thought.thought_id)
        if thought.thought_id == "a":
            await self.store.delete_thought("b")
        return thought


class _BufferReadingHooks(_StoreAwareHooks):
    """Note the staged delta of the record being retrieved, as the hook sees it."""

    def __init__(self) -> None:
        super().__init__()
        self.deltas_seen: list[int] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        pending = self.store._access_buffer.snapshot().get(thought.thought_id, (0, ""))
        self.deltas_seen.append(pending[0])
        return thought


class _CountingHooks(_StoreAwareHooks):
    """Copy the store's mapper counter into the returned record's essence."""

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        mapped = self.store.mapped  # type: ignore[attr-defined]
        return thought.model_copy(update={"essence": str(mapped)})


class _CountingStore(SqliteEngravaCore):
    """A store whose mapper counts its calls."""

    mapped = 0

    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        self.mapped += 1
        return super()._row_to_thought(row)


class _FailingMapperStore(SqliteEngravaCore):
    """A store whose mapper refuses thought ``b``."""

    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        if row["thought_id"] == "b":
            msg = "the mapper refuses b"
            raise ValueError(msg)
        return super()._row_to_thought(row)


class _ObservedHooks(_StoreAwareHooks):
    """Note each retrieval; leave the record alone."""

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.calls.append(thought.thought_id)
        return thought


class _MutatingHooks(_StoreAwareHooks):
    """Change the record's mutable ``metadata`` and report the new value in the essence."""

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        count = int(thought.metadata.get("n", 0)) + 1  # type: ignore[call-overload]
        thought.metadata["n"] = count
        return thought.model_copy(update={"essence": str(thought.metadata["n"])})


class TestTheStatedDifferences:
    """What the phases change compared with a loop, each shown against the loop itself."""

    async def test_a_hook_that_deletes_a_later_thought_does_not_hide_it_from_the_batch(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _DeletingHooks()
        store = SqliteEngravaCore(db, hooks=hooks)
        hooks.store = store
        await store.create_thought(_thought("a"))
        await store.create_thought(_thought("b"))

        batched = await store.get_thoughts(["a", "b"])

        assert _ids(batched) == ["a", "b"]
        assert hooks.calls == ["a", "b"]
        # Control: the loop reads b after a's hook deleted it.
        await store.create_thought(_thought("b"))
        hooks.calls.clear()
        looped = [await store.get_thought("a"), await store.get_thought("b")]
        assert _ids(looped) == ["a", None]
        assert hooks.calls == ["a"]

    async def test_a_hook_sees_every_occurrence_already_staged(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _BufferReadingHooks()
        store = SqliteEngravaCore(db, hooks=hooks, access_tracking_enabled=True)
        hooks.store = store
        await store.create_thought(_thought("a"))
        await store.create_thought(_thought("b"))

        await store.get_thoughts(["a", "b", "a"])
        batched = list(hooks.deltas_seen)
        hooks.deltas_seen.clear()
        _deltas(store)
        for thought_id in ["a", "b", "a"]:
            await store.get_thought(thought_id)

        assert batched == [2, 1, 2]
        assert hooks.deltas_seen == [1, 1, 2]  # control: the loop stages as it goes

    async def test_a_duplicate_id_gets_its_own_record_so_a_hook_cannot_leak_between_them(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _MutatingHooks()
        store = SqliteEngravaCore(db, hooks=hooks)
        await store.create_thought(_thought("a"))

        batched = await store.get_thoughts(["a", "a"])
        looped = [await store.get_thought("a"), await store.get_thought("a")]

        assert [record.essence for record in batched if record] == ["1", "1"]
        assert looped == batched

    async def test_a_failing_mapper_raises_before_anything_is_staged_or_any_hook_runs(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _ObservedHooks()
        store = _FailingMapperStore(db, hooks=hooks, access_tracking_enabled=True)
        await store.create_thought(_thought("a"))
        await store.create_thought(_thought("b"))
        hooks.calls.clear()

        with pytest.raises(ValueError, match="the mapper refuses b"):
            await store.get_thoughts(["a", "b"])

        assert _deltas(store) == {}
        assert hooks.calls == []
        # Control: the loop has already staged a and run its hook when b fails.

        async def loop() -> None:
            for thought_id in ["a", "b"]:
                await store.get_thought(thought_id)

        with pytest.raises(ValueError, match="the mapper refuses b"):
            await loop()
        assert _deltas(store) == {"a": 1}
        assert hooks.calls == ["a"]

    async def test_a_mapper_counter_reaches_its_end_value_before_the_first_hook(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _CountingHooks()
        store = _CountingStore(db, hooks=hooks)
        hooks.store = store
        await store.create_thought(_thought("a"))
        await store.create_thought(_thought("b"))
        store.mapped = 0

        batched = await store.get_thoughts(["a", "b"])
        store.mapped = 0
        looped = [await store.get_thought("a"), await store.get_thought("b")]

        assert [record.essence for record in batched if record] == ["2", "2"]
        assert [record.essence for record in looped if record] == ["1", "2"]

    async def test_a_full_buffer_evicts_and_warns_but_every_record_is_returned(
        self, tracking_store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        ids = [f"t-{n}" for n in range(6)]
        for thought_id in ids:
            await tracking_store.create_thought(_thought(thought_id))
        tracking_store._access_buffer = engrava_core_module._AccessBuffer(cap=5)

        with caplog.at_level(logging.WARNING):
            records = await tracking_store.get_thoughts(ids)

        assert _ids(records) == ids
        assert len(tracking_store._access_buffer) == 5
        evictions = [r for r in caplog.records if "access buffer full" in r.getMessage()]
        assert len(evictions) == 1


class TestChunks:
    """The distinct ids are read in chunks of 999: one statement per chunk."""

    @pytest.mark.parametrize(("count", "selects"), [(999, 1), (1000, 2), (2500, 3)])
    async def test_the_result_is_complete_and_in_order_with_one_select_per_chunk(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, count: int, selects: int
    ) -> None:
        ids = [f"t-{n:05d}" for n in range(count)]
        await store.bulk_store([_thought(thought_id) for thought_id in ids])
        # A stride coprime to every count below visits each id once, out of index order.
        shuffled = [ids[(n * 7) % count] for n in range(count)]
        assert sorted(shuffled) == ids
        assert shuffled != ids

        async with _tracing(db) as seen:
            records = await store.get_thoughts(shuffled)

        assert _ids(records) == shuffled
        assert len(seen.selects_from_thought()) == selects

    async def test_a_repeated_id_is_read_once(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        ids = [f"t-{n:03d}" for n in range(999)]
        await store.bulk_store([_thought(thought_id) for thought_id in ids])

        async with _tracing(db) as seen:
            records = await store.get_thoughts([*ids, *ids, "t-000"])

        assert len(records) == 1999
        assert len(seen.selects_from_thought()) == 1

    async def test_the_statement_binds_the_ids_it_does_not_quote_them(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        hostile = "x') OR ('1'='1"
        await store.create_thought(_thought(hostile))
        await store.create_thought(_thought("other"))

        records = await store.get_thoughts([hostile])

        assert _ids(records) == [hostile]


@pytest.fixture
async def damaged_connection() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
def log() -> Iterator[RecordingHandler]:
    """Every record any engrava logger emits, at DEBUG, formatted as a deployment would."""
    handler = RecordingHandler()
    logger = logging.getLogger("engrava")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(previous)


class TestDamagedRecord:
    """A damaged row anywhere in the input fails the call before any effect."""

    @pytest.mark.parametrize("damage", TEXT_INVALID, ids=repr)
    async def test_the_first_damaged_record_in_input_order_is_named_and_nothing_leaks(
        self,
        damaged_connection: aiosqlite.Connection,
        log: RecordingHandler,
        damage: object,
    ) -> None:
        hooks = _ObservedHooks()
        store = await new_store(damaged_connection, access_tracking_enabled=True, hooks=hooks)
        for thought_id in ("ok", "bad1", "bad2"):
            await store.create_thought(_thought(thought_id))
        await damage_thought(damaged_connection, "bad1", damage)  # type: ignore[arg-type]
        await damage_thought(damaged_connection, "bad2", damage)  # type: ignore[arg-type]
        hooks.calls.clear()

        with pytest.raises(CorruptRecordError) as caught:
            await store.get_thoughts(["ok", "bad2", "bad1"])

        error = caught.value
        assert (error.record_kind, error.record_id) == ("thought", "bad2")
        assert SENTINEL not in str(error)
        assert SENTINEL not in "".join(traceback.format_exception(error))
        assert error.__cause__ is None
        assert error.__context__ is None
        assert all(SENTINEL not in line for line in log.formatted())
        assert _deltas(store) == {}
        assert hooks.calls == []

    async def test_input_order_decides_which_damaged_record_is_named(
        self, damaged_connection: aiosqlite.Connection
    ) -> None:
        store = await new_store(damaged_connection)
        for thought_id in ("ok", "bad1", "bad2"):
            await store.create_thought(_thought(thought_id))
        await damage_thought(damaged_connection, "bad1", TEXT_INVALID[0])
        await damage_thought(damaged_connection, "bad2", TEXT_INVALID[0])

        with pytest.raises(CorruptRecordError) as caught:
            await store.get_thoughts(["ok", "bad1", "bad2"])

        assert caught.value.record_id == "bad1"

    async def test_control_the_healthy_rows_around_a_damaged_one_read_when_it_is_left_out(
        self, damaged_connection: aiosqlite.Connection
    ) -> None:
        store = await new_store(damaged_connection)
        for thought_id in ("ok", "bad1"):
            await store.create_thought(_thought(thought_id))
        await damage_thought(damaged_connection, "bad1", TEXT_INVALID[0])

        assert _ids(await store.get_thoughts(["ok", "ok"])) == ["ok", "ok"]


class _RaisingHooks(_StoreAwareHooks):
    """Raise while retrieving ``b``."""

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.calls.append(thought.thought_id)
        if thought.thought_id == "b":
            msg = "the hook refuses b"
            raise RuntimeError(msg)
        return thought


class TestHookFailure:
    """A hook that raises stops the call; everything found was already staged."""

    async def test_the_hooks_stop_at_the_failure_and_every_occurrence_stays_staged(
        self, db: aiosqlite.Connection
    ) -> None:
        hooks = _RaisingHooks()
        store = SqliteEngravaCore(db, hooks=hooks, access_tracking_enabled=True)
        await store.create_thought(_thought("a"))
        await store.create_thought(_thought("b"))
        hooks.calls.clear()

        with pytest.raises(RuntimeError, match="the hook refuses b"):
            await store.get_thoughts(["a", "b", "a"])

        assert hooks.calls == ["a", "b"]
        assert _deltas(store) == {"a": 2, "b": 1}


class _Extended(ThoughtRecord):
    """A record type a subclass of the store might produce."""

    marker: str = "extended"


class _ExtendingStore(SqliteEngravaCore):
    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        return _Extended(**super()._row_to_thought(row).model_dump())


class TestSeams:
    """The mapper seam and the connection check apply to the batch read."""

    async def test_a_subclass_mapper_provides_the_record_at_every_position(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _ExtendingStore(db)
        await store.create_thought(_thought("a"))
        await store.create_thought(_thought("b"))

        records = await store.get_thoughts(["a", "missing", "b", "a"])

        assert [type(record) for record in records] == [_Extended, type(None), _Extended, _Extended]

    @pytest.mark.parametrize("ids", [["a"], []], ids=["with-ids", "empty"])
    async def test_a_quarantined_connection_fails_fast_also_for_an_empty_input(
        self, store: SqliteEngravaCore, ids: list[str]
    ) -> None:
        await store.create_thought(_thought("a"))
        await store._quarantine_connection("test")
        try:
            with pytest.raises(ConnectionQuarantinedError):
                await store.get_thoughts(ids)
        finally:
            # The quarantine closes the connection on a detached task; let it
            # finish so the fixture's own close does not wait on it.
            assert store._quarantine_close_task is not None
            await asyncio.gather(store._quarantine_close_task, return_exceptions=True)


class _SpyingStore(SqliteEngravaCore):
    """A store that notes whether access tracking was suppressed when the batch read arrived."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.reached: list[tuple[list[str], bool]] = []

    async def get_thoughts(self, thought_ids: Sequence[str]) -> list[ThoughtRecord | None]:
        self.reached.append((list(thought_ids), self._suppress_access_tracking.get()))
        return await super().get_thoughts(thought_ids)


class TestProtocolAndView:
    """The read protocol declares the batch read, and the read-only view forwards it."""

    async def test_the_store_and_the_view_satisfy_the_read_protocol(
        self, store: SqliteEngravaCore
    ) -> None:
        assert isinstance(store, EngravaReadProtocol)
        assert isinstance(ReadOnlyEngrava(store), EngravaReadProtocol)

    def test_the_protocol_declares_the_stores_signature(self) -> None:
        declared = inspect.signature(EngravaReadProtocol.get_thoughts)
        stored = inspect.signature(SqliteEngravaCore.get_thoughts)

        assert list(declared.parameters) == ["self", "thought_ids"]
        assert str(declared.return_annotation) == str(stored.return_annotation)
        assert str(declared.parameters["thought_ids"].annotation) == str(
            stored.parameters["thought_ids"].annotation
        )

    def test_a_structural_implementer_without_the_read_no_longer_satisfies_the_protocol(
        self,
    ) -> None:
        """The cost the addition carries: ``runtime_checkable`` matches on member names."""
        members = {
            name: (lambda _self, *_args, **_kwargs: None)
            for name in dir(EngravaReadProtocol)
            if not name.startswith("_")
        }
        complete = type("Complete", (), members)
        without = type("Without", (), {k: v for k, v in members.items() if k != "get_thoughts"})

        assert isinstance(complete(), EngravaReadProtocol)
        assert not isinstance(without(), EngravaReadProtocol)

    async def test_the_view_forwards_to_the_store_and_returns_the_stores_list(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _SpyingStore(db)
        await _seed_mixed(store)
        view = ReadOnlyEngrava(store)

        through_view = await view.get_thoughts(["b", "missing", "a", "b"])

        assert store.reached == [(["b", "missing", "a", "b"], True)]
        assert through_view is not None  # the inherited protocol stub would return None
        assert through_view == await store.get_thoughts(["b", "missing", "a", "b"])
        assert _ids(through_view) == ["b", None, "a", "b"]

    async def test_the_view_stages_no_access_and_a_direct_read_still_does(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _SpyingStore(db, access_tracking_enabled=True)
        await _seed_mixed(store)
        _deltas(store)
        view = ReadOnlyEngrava(store)

        await view.get_thoughts(["a", "b", "a"])
        staged_through_view = _deltas(store)
        await store.get_thoughts(["a", "b", "a"])

        assert staged_through_view == {}
        assert _deltas(store) == {"a": 2, "b": 1}

    async def test_the_view_refuses_what_the_store_refuses(self, db: aiosqlite.Connection) -> None:
        view = ReadOnlyEngrava(SqliteEngravaCore(db))

        with pytest.raises(TypeError):
            await view.get_thoughts("a")


_REPO = Path(__file__).resolve().parent.parent


class TestDocs:
    """The documentation shows the batch read where the loop used to be, and states its contract."""

    def test_the_readme_example_hydrates_its_hits_with_get_thoughts(self) -> None:
        readme = (_REPO / "README.md").read_text(encoding="utf-8")
        start = readme.index("async def main() -> None:")
        block = readme[start : readme.index("asyncio.run(main())", start)]

        assert "store.get_thoughts(" in block
        assert "store.get_thought(" not in block

    def test_the_api_reference_example_hydrates_a_hybrid_result_with_get_thoughts(self) -> None:
        reference = (_REPO / "docs" / "api-reference.md").read_text(encoding="utf-8")
        start = reference.index('search_hybrid("query text"')
        block = reference[start : reference.index("```", start)]

        assert "store.get_thoughts(" in block
        assert "store.get_thought(" not in block

    def test_the_api_reference_states_the_contract_and_the_protocol_member(self) -> None:
        reference = (_REPO / "docs" / "api-reference.md").read_text(encoding="utf-8")

        assert "| `await get_thoughts(thought_ids)` |" in reference
        assert "##### Reading many thoughts by id" in reference
        protocol = reference[reference.index("### `EngravaReadProtocol`") :]
        assert "`get_thoughts`" in protocol.split("### `EngravaCoreProtocol`")[0]
        view = reference[reference.index("`get_action_versioned(action_id)` work through") :]
        assert "`get_thoughts(thought_ids)`" in view.split("### `EngravaManager`")[0]

    @pytest.mark.parametrize(
        "page", ["docs/concepts.md", "docs/extensions.md", "docs/extension-hooks.md"]
    )
    def test_the_pages_that_list_the_caller_facing_reads_name_get_thoughts(self, page: str) -> None:
        assert "`get_thoughts" in (_REPO / page).read_text(encoding="utf-8")

    def test_the_upgrade_notes_carry_an_item_for_the_method_the_protocol_member_and_the_subclass(
        self,
    ) -> None:
        notes = (_REPO / "docs" / "upgrade.md").read_text(encoding="utf-8")
        section = notes[notes.index("### 0.7.2 -> 0.8.0") : notes.index("### 0.7.1 -> 0.7.2")]
        item = section[section.index("**New: `get_thoughts()`") :].split("\n**New: a delete")[0]

        assert "EngravaReadProtocol" in item
        assert "overrides `get_thought()`" in item
