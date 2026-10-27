"""Parity for the token: protocols, the store and the read-only view declare the same shapes.

``expected_revision`` is a keyword-only argument with a ``None`` default on
four store methods, and ``get_thought_versioned`` is a new read. Anything that
stands in for the store has to say the same, or a caller passing the token
through it would meet a ``TypeError`` instead of the answer the store gives:

* ``EngravaCoreProtocol`` (and Dreaming's narrower store protocol, which the
  store must keep satisfying) declare the keyword; the read protocol declares
  the new read;
* ``ReadOnlyEngrava`` blocks all four writes with the keyword in their shapes,
  and forwards the versioned read under its read block, staging no access.
"""

from __future__ import annotations

import contextlib
import inspect
from typing import TYPE_CHECKING

import pytest

from engrava import (
    EngravaCoreProtocol,
    EngravaReadProtocol,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
)
from engrava.domain.protocols.dreaming import DreamingStoreProtocol
from tests._token_support import connect as open_connection
from tests._token_support import thought, token_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import aiosqlite

WRITES_WITH_THE_KEYWORD = [
    "update_thought",
    "restore_thought",
    "invalidate_thought",
    "upsert_by_hash",
]
CORE_PROTOCOL_WRITES = ["update_thought", "restore_thought", "upsert_by_hash"]


def _keyword(signature: inspect.Signature) -> inspect.Parameter:
    parameter = signature.parameters["expected_revision"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    return parameter


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


class TestDeclarations:
    """The store and the protocols carry the keyword; the read protocol carries the read."""

    @pytest.mark.parametrize("name", WRITES_WITH_THE_KEYWORD)
    def test_the_store_declares_the_keyword(self, name: str) -> None:
        parameter = _keyword(inspect.signature(getattr(SqliteEngravaCore, name)))

        assert parameter.annotation == "RevisionToken | None"

    @pytest.mark.parametrize("name", CORE_PROTOCOL_WRITES)
    def test_the_core_protocol_declares_the_keyword_as_the_store_does(self, name: str) -> None:
        declared = _keyword(inspect.signature(getattr(EngravaCoreProtocol, name)))
        stored = _keyword(inspect.signature(getattr(SqliteEngravaCore, name)))

        assert declared.annotation == stored.annotation

    def test_the_dreaming_store_protocol_declares_it_so_the_store_still_satisfies_it(self) -> None:
        declared = _keyword(inspect.signature(DreamingStoreProtocol.update_thought))
        stored = _keyword(inspect.signature(SqliteEngravaCore.update_thought))

        assert declared.annotation == stored.annotation

    def test_the_read_protocol_declares_the_versioned_read(self) -> None:
        declared = inspect.signature(EngravaReadProtocol.get_thought_versioned)
        stored = inspect.signature(SqliteEngravaCore.get_thought_versioned)

        assert list(declared.parameters) == ["self", "thought_id"]
        assert str(declared.return_annotation) == str(stored.return_annotation)

    def test_the_core_protocol_inherits_the_versioned_read(self) -> None:
        assert callable(getattr(EngravaCoreProtocol, "get_thought_versioned", None))

    async def test_the_store_and_the_view_satisfy_the_protocols(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)

        assert isinstance(store, EngravaCoreProtocol)
        assert isinstance(store, EngravaReadProtocol)
        assert isinstance(ReadOnlyEngrava(store), EngravaReadProtocol)

    def test_a_structural_implementer_without_the_read_no_longer_satisfies_the_read_protocol(
        self,
    ) -> None:
        """The cost the addition carries: ``runtime_checkable`` matches on member names."""
        members = {
            name: (lambda _self, *_args, **_kwargs: None)
            for name in dir(EngravaReadProtocol)
            if not name.startswith("_")
        }
        complete = type("Complete", (), members)
        without = type(
            "Without", (), {k: v for k, v in members.items() if k != "get_thought_versioned"}
        )

        assert isinstance(complete(), EngravaReadProtocol)
        assert not isinstance(without(), EngravaReadProtocol)


class _Recorder:
    """Stands in for the wrapped store and records which capabilities were reached."""

    def __init__(self, inner: SqliteEngravaCore) -> None:
        self.inner = inner
        self.reached: list[tuple[str, bool]] = []
        self.suppressed = False

    @contextlib.asynccontextmanager
    async def suppress_access_tracking(self) -> AsyncIterator[None]:
        self.suppressed = True
        try:
            async with self.inner.suppress_access_tracking():
                yield
        finally:
            self.suppressed = False


def _forwarder(name: str) -> Callable[..., Awaitable[object]]:
    async def forward(recorder: _Recorder, *args: object, **kwargs: object) -> object:
        recorder.reached.append((name, recorder.suppressed))
        return await getattr(recorder.inner, name)(*args, **kwargs)

    forward.__name__ = name
    return forward


# The structural check in the view's constructor needs real members, so every
# capability the view could forward or block is installed on the class.
for _capability in sorted(
    {name for name in dir(EngravaCoreProtocol) if not name.startswith("_")}
    | set(WRITES_WITH_THE_KEYWORD)
):
    setattr(_Recorder, _capability, _forwarder(_capability))


class TestTheReadOnlyView:
    """Four blockers keep the store's shape; the versioned read is forwarded as a read."""

    @pytest.mark.parametrize("name", WRITES_WITH_THE_KEYWORD)
    def test_the_blocker_declares_the_keyword_the_store_declares(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        store = SqliteEngravaCore(db)
        view = ReadOnlyEngrava(store)

        blocker = _keyword(inspect.signature(getattr(view, name)))
        stored = _keyword(inspect.signature(getattr(store, name)))

        assert blocker.annotation == stored.annotation

    @pytest.mark.parametrize("name", WRITES_WITH_THE_KEYWORD)
    async def test_a_call_with_the_keyword_is_refused_by_name_and_reaches_nothing(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        recorder = _Recorder(SqliteEngravaCore(db))
        view = ReadOnlyEngrava(recorder)  # type: ignore[arg-type]
        arguments: tuple[object, ...] = {
            "update_thought": ("t-1",),
            "restore_thought": ("t-1",),
            "invalidate_thought": ("t-1", "2030-01-01T00:00:00Z"),
            "upsert_by_hash": (thought(),),
        }[name]

        with pytest.raises(ReadOnlyViolationError) as caught:
            await getattr(view, name)(*arguments, expected_revision="rv1.anything")

        assert caught.value.operation == name
        assert recorder.reached == []

    async def test_the_view_forwards_the_versioned_read_under_suppression(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db, access_tracking_enabled=True)
        await store.create_thought(thought())
        await store.flush_access_buffer()
        recorder = _Recorder(store)
        view = ReadOnlyEngrava(recorder)  # type: ignore[arg-type]

        through_view = await view.get_thought_versioned("t-1")

        assert recorder.reached == [("get_thought_versioned", True)]
        assert through_view is not None
        assert through_view.token == await token_for(store)
        assert through_view.record == await store.get_thought("t-1")
        # The view's read staged nothing; only the two direct reads above did.
        assert await store.flush_access_buffer() == 1

    async def test_the_view_returns_none_for_an_absent_id(self, db: aiosqlite.Connection) -> None:
        view = ReadOnlyEngrava(SqliteEngravaCore(db))

        assert await view.get_thought_versioned("missing") is None

    async def test_a_token_read_through_the_view_is_usable_on_the_store(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(thought())
        versioned = await ReadOnlyEngrava(store).get_thought_versioned("t-1")
        assert versioned is not None

        written = await store.update_thought(
            "t-1", essence="written", expected_revision=versioned.token
        )

        assert written.essence == "written"
