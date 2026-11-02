"""A cycle provider whose ``current_cycle()`` raises surfaces as ``CycleProviderError``.

A configured provider that returns a bad value has always been refused with the typed
``CycleProviderError``. A provider that *raises* used to send its own exception straight out
of ``search_hybrid``, ``recall``, ``run_hygiene`` and ``consolidate``. The store now wraps an
``Exception`` the provider raises in ``CycleProviderError`` chained to it, names only the
provider's type in the message, and lets a ``BaseException`` that is not an ``Exception``
(a cancellation, ``KeyboardInterrupt``, ``SystemExit``), a ``CycleProviderError`` and a
``CorruptRecordError`` the provider raised itself through unchanged.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CallableCycleProvider,
    CorruptRecordError,
    CycleProviderError,
    DreamingConfig,
    HygienePolicyConfig,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaticCycleProvider,
    ThoughtRecord,
    ThoughtType,
)
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from engrava import CycleProvider

    MakeStore = Callable[..., Awaitable[SqliteEngravaCore]]
    Operation = Callable[..., Awaitable[object]]

_ORIGINAL_TEXT = "boom"


class RaisingCycleProvider:
    """A provider whose ``current_cycle()`` raises the exception it was handed."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    def current_cycle(self) -> int:
        self.calls += 1
        raise self.error


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="alpha topic",
        content="alpha topic content body",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def make_store() -> AsyncIterator[MakeStore]:
    """Build stores with hygiene and dreaming on, closing every connection afterwards."""
    connections: list[aiosqlite.Connection] = []

    async def _make(
        cycle_provider: CycleProvider | None, *, access_tracking: bool = False
    ) -> SqliteEngravaCore:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        connections.append(conn)
        store = SqliteEngravaCore(
            conn,
            access_tracking_enabled=access_tracking,
            hygiene_policy=HygienePolicyConfig(enabled=True, dry_run=False),
            cycle_provider=cycle_provider,
        )
        store._dreaming_extension = DreamingExtension(config=DreamingConfig(enabled=True))
        await store.ensure_schema()
        await store.create_thought(_thought("t1"))
        return store

    yield _make
    for conn in connections:
        await conn.close()


async def _search_hybrid(store: SqliteEngravaCore, **kwargs: int) -> object:
    return await store.search_hybrid("alpha", **kwargs)


async def _recall(store: SqliteEngravaCore, **kwargs: int) -> object:
    return await store.recall("alpha", **kwargs)


async def _run_hygiene(store: SqliteEngravaCore, **kwargs: int) -> object:
    return await store.run_hygiene(**kwargs)


async def _consolidate(store: SqliteEngravaCore, **kwargs: int) -> object:
    return await store.consolidate(**kwargs)


_OPERATIONS: dict[str, Operation] = {
    "search_hybrid": _search_hybrid,
    "recall": _recall,
    "run_hygiene": _run_hygiene,
    "consolidate": _consolidate,
}
_EVERY_OPERATION = pytest.mark.parametrize(
    "operation", list(_OPERATIONS.values()), ids=list(_OPERATIONS)
)


async def _thought_rows(store: SqliteEngravaCore) -> list[tuple[object, ...]]:
    cursor = await store._db.execute("SELECT * FROM thought ORDER BY thought_id")
    return [tuple(row) for row in await cursor.fetchall()]


class TestARaisingProviderIsTyped:
    @_EVERY_OPERATION
    async def test_the_provider_exception_becomes_cycle_provider_error(
        self, make_store: MakeStore, operation: Operation
    ) -> None:
        original = RuntimeError(_ORIGINAL_TEXT)
        provider = RaisingCycleProvider(original)
        store = await make_store(provider)

        with pytest.raises(CycleProviderError) as raised:
            await operation(store)

        assert raised.value.__cause__ is original
        assert type(provider).__name__ in str(raised.value)
        assert _ORIGINAL_TEXT not in str(raised.value)
        assert provider.calls == 1

    @pytest.mark.parametrize("error_type", [ValueError, TypeError, KeyError, OSError, Exception])
    async def test_every_exception_type_is_wrapped(
        self, make_store: MakeStore, error_type: type[Exception]
    ) -> None:
        original = error_type(_ORIGINAL_TEXT)
        store = await make_store(RaisingCycleProvider(original))

        with pytest.raises(CycleProviderError) as raised:
            await store.search_hybrid("alpha")

        assert raised.value.__cause__ is original

    async def test_a_callable_provider_whose_callable_raises_is_wrapped(
        self, make_store: MakeStore
    ) -> None:
        original = RuntimeError(_ORIGINAL_TEXT)

        def _raise() -> int:
            raise original

        store = await make_store(CallableCycleProvider(_raise))

        with pytest.raises(CycleProviderError) as raised:
            await store.recall("alpha")

        assert raised.value.__cause__ is original
        assert "CallableCycleProvider" in str(raised.value)
        assert _ORIGINAL_TEXT not in str(raised.value)


class TestWhatIsNotWrapped:
    @_EVERY_OPERATION
    @pytest.mark.parametrize(
        "error_type",
        [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
        ids=lambda t: t.__name__,
    )
    async def test_a_base_exception_propagates_as_itself(
        self,
        make_store: MakeStore,
        operation: Operation,
        error_type: type[BaseException],
    ) -> None:
        original = error_type()
        store = await make_store(RaisingCycleProvider(original))

        with pytest.raises(error_type) as raised:
            await operation(store)

        assert raised.value is original
        assert raised.value.__cause__ is None

    @_EVERY_OPERATION
    async def test_a_cycle_provider_error_the_provider_raises_propagates_as_itself(
        self, make_store: MakeStore, operation: Operation
    ) -> None:
        original = CycleProviderError("the provider's own reason")
        store = await make_store(RaisingCycleProvider(original))

        with pytest.raises(CycleProviderError) as raised:
            await operation(store)

        assert raised.value is original
        assert raised.value.reason == "the provider's own reason"
        assert raised.value.__cause__ is None

    @_EVERY_OPERATION
    async def test_a_corrupt_record_error_the_provider_raises_propagates_as_itself(
        self, make_store: MakeStore, operation: Operation
    ) -> None:
        """A provider may read the store, and a damaged record stays named from every path."""
        original = CorruptRecordError("thought", "t1", ("metadata_json",), ("ValidationError",))
        store = await make_store(RaisingCycleProvider(original))

        with pytest.raises(CorruptRecordError) as raised:
            await operation(store)

        assert raised.value is original
        assert raised.value.record_id == "t1"
        assert raised.value.__cause__ is None


class TestARaisingProviderIsNotTouchedWhenNotNeeded:
    @_EVERY_OPERATION
    async def test_an_explicit_current_cycle_never_calls_the_provider(
        self, make_store: MakeStore, operation: Operation
    ) -> None:
        provider = RaisingCycleProvider(RuntimeError(_ORIGINAL_TEXT))
        store = await make_store(provider)

        await operation(store, current_cycle=5)

        assert provider.calls == 0

    async def test_an_explicit_zero_never_calls_the_provider(self, make_store: MakeStore) -> None:
        provider = RaisingCycleProvider(RuntimeError(_ORIGINAL_TEXT))
        store = await make_store(provider)

        await store.search_hybrid("alpha", current_cycle=0)

        assert provider.calls == 0

    async def test_transaction_time_recency_never_calls_the_provider(
        self, make_store: MakeStore
    ) -> None:
        provider = RaisingCycleProvider(RuntimeError(_ORIGINAL_TEXT))
        store = await make_store(provider)

        await store.search_hybrid("alpha", recency_now="2026-01-01T00:00:00+00:00")

        assert provider.calls == 0

    async def test_a_valid_provider_still_supplies_the_cycle(self, make_store: MakeStore) -> None:
        store = await make_store(StaticCycleProvider(7))

        assert store._resolve_current_cycle(None) == 7


class TestARaisingProviderWritesNothing:
    @pytest.mark.parametrize(
        "operation", [_run_hygiene, _consolidate], ids=["hygiene", "consolidate"]
    )
    async def test_the_pending_access_event_stays_in_the_buffer(
        self, make_store: MakeStore, operation: Operation
    ) -> None:
        store = await make_store(
            RaisingCycleProvider(RuntimeError(_ORIGINAL_TEXT)), access_tracking=True
        )
        await store.get_thought("t1")  # buffers one access event; writes nothing
        rows_before = await _thought_rows(store)
        buffer_before = dict(store._access_buffer._pending)
        assert len(buffer_before) == 1

        with pytest.raises(CycleProviderError):
            await operation(store)

        assert await _thought_rows(store) == rows_before
        assert dict(store._access_buffer._pending) == buffer_before

    @pytest.mark.parametrize(
        "operation", [_run_hygiene, _consolidate], ids=["hygiene", "consolidate"]
    )
    async def test_a_valid_provider_writes_the_access_event(
        self, make_store: MakeStore, operation: Operation
    ) -> None:
        """The positive control: the same store with a valid provider flushes the event."""
        store = await make_store(StaticCycleProvider(1000), access_tracking=True)
        await store.get_thought("t1")
        assert len(store._access_buffer) == 1

        await operation(store)

        assert len(store._access_buffer) == 0
        cursor = await store._db.execute("SELECT access_count FROM thought WHERE thought_id = 't1'")
        row = await cursor.fetchone()
        assert row is not None
        assert row["access_count"] == 1


_HOSTILE_TEXT = "hostile"


class _NameRaisesMeta(type):
    """A metaclass whose classes raise ``LookupError`` when ``__name__`` is read."""

    @property
    def __name__(cls) -> str:
        raise LookupError(_HOSTILE_TEXT)


class _EveryLookupRaisesMeta(type):
    """A metaclass whose classes raise ``LookupError`` on any attribute read."""

    def __getattribute__(cls, name: str) -> object:
        raise LookupError(name)


class ProviderWithRaisingName(RaisingCycleProvider, metaclass=_NameRaisesMeta):
    """A provider whose class cannot be asked for its name the ordinary way."""


class ProviderWithHostileMeta(RaisingCycleProvider, metaclass=_EveryLookupRaisesMeta):
    """A provider whose class raises on every attribute read."""


class _HostileName(str):
    """A ``str`` subclass whose formatting raises."""

    __slots__ = ()

    def __format__(self, format_spec: str) -> str:
        raise LookupError(_HOSTILE_TEXT)

    def __str__(self) -> str:
        raise LookupError(_HOSTILE_TEXT)


class ProviderWithHostileName(RaisingCycleProvider):
    """A provider whose class name is a ``str`` subclass that cannot be formatted."""


ProviderWithHostileName.__name__ = _HostileName("ProviderWithHostileName")


async def _cycle_provider_error(
    operation: Operation, store: SqliteEngravaCore
) -> CycleProviderError:
    """Return the ``CycleProviderError`` the operation raises, or fail without a traceback.

    A provider class that raises on any read breaks pytest's own formatting of a chained
    traceback that shows one of its instances, so an escape is reported by type name only.
    """
    escaped = "nothing"
    try:
        await operation(store)
    except CycleProviderError as caught:
        return caught
    except Exception as unexpected:  # noqa: BLE001
        escaped = type(unexpected).__qualname__
    pytest.fail(f"expected CycleProviderError, got {escaped}", pytrace=False)


# Looked up by name inside the test: pytest formats a failing test's arguments, and doing that to
# a class that raises on every read would abort the whole run instead of reporting the failure.
_RESISTING_PROVIDER_TYPES: dict[str, type[RaisingCycleProvider]] = {
    "ProviderWithRaisingName": ProviderWithRaisingName,
    "ProviderWithHostileMeta": ProviderWithHostileMeta,
    "ProviderWithHostileName": ProviderWithHostileName,
}


class TestTheProviderTypeNameIsReadSafely:
    """Naming the provider's type never runs the provider's own code."""

    @_EVERY_OPERATION
    @pytest.mark.parametrize("type_name", list(_RESISTING_PROVIDER_TYPES))
    async def test_a_provider_type_that_resists_being_named_is_still_wrapped(
        self, make_store: MakeStore, operation: Operation, type_name: str
    ) -> None:
        original = RuntimeError(_ORIGINAL_TEXT)
        store = await make_store(_RESISTING_PROVIDER_TYPES[type_name](original))

        error = await _cycle_provider_error(operation, store)

        assert error.__cause__ is original
        assert type_name in str(error)
        assert _ORIGINAL_TEXT not in str(error)

    async def test_an_ordinary_providers_message_is_unchanged(self, make_store: MakeStore) -> None:
        store = await make_store(RaisingCycleProvider(RuntimeError(_ORIGINAL_TEXT)))

        with pytest.raises(CycleProviderError) as raised:
            await store.search_hybrid("alpha")

        reason = "RaisingCycleProvider.current_cycle() raised instead of returning a cycle"
        assert raised.value.reason == reason
        assert str(raised.value) == f"invalid cycle provider value: {reason}"
