"""Parity for the edge and action token: protocols, the store and the read-only view agree.

``expected_revision`` is a keyword-only argument with a ``None`` default on
three more store methods, and ``get_edge_versioned`` and ``get_action_versioned``
are two more reads. Anything that stands in for the store has to say the same,
or a caller passing the token through it would meet a ``TypeError`` instead of
the answer the store gives:

* ``EngravaCoreProtocol`` declares the keyword on ``update_edge`` and
  ``update_action`` (``invalidate_edge`` is on neither protocol); the read
  protocol declares the two reads;
* ``ReadOnlyEngrava`` blocks all three writes with the keyword in their shapes,
  and forwards both reads under its read block, staging no access.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest

from engrava import (
    EngravaCoreProtocol,
    EngravaReadProtocol,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    VerificationStatus,
)
from tests._token_entity_support import (
    ENTITY_METHODS,
    NEW_VALID_UNTIL,
    action_token,
    edge_token,
    seed_graph,
)
from tests._token_support import connect as open_connection
from tests.test_revision_token_parity import _Recorder

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

CORE_PROTOCOL_WRITES = ["update_edge", "update_action"]
VERSIONED_READS = ["get_edge_versioned", "get_action_versioned"]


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
    """The store and the protocols carry the keyword; the read protocol carries the reads."""

    @pytest.mark.parametrize("name", ENTITY_METHODS)
    def test_the_store_declares_the_keyword(self, name: str) -> None:
        parameter = _keyword(inspect.signature(getattr(SqliteEngravaCore, name)))

        assert parameter.annotation == "RevisionToken | None"

    @pytest.mark.parametrize("name", CORE_PROTOCOL_WRITES)
    def test_the_core_protocol_declares_the_keyword_as_the_store_does(self, name: str) -> None:
        declared = _keyword(inspect.signature(getattr(EngravaCoreProtocol, name)))
        stored = _keyword(inspect.signature(getattr(SqliteEngravaCore, name)))

        assert declared.annotation == stored.annotation

    def test_update_edge_keeps_its_free_form_changes(self) -> None:
        """The keyword sits before ``**changes``, which still takes every other field."""
        for target in (SqliteEngravaCore, EngravaCoreProtocol):
            parameters = inspect.signature(target.update_edge).parameters
            assert list(parameters) == ["self", "edge_id", "expected_revision", "changes"]
            assert parameters["changes"].kind is inspect.Parameter.VAR_KEYWORD

    @pytest.mark.parametrize("name", VERSIONED_READS)
    def test_the_read_protocol_declares_the_versioned_read(self, name: str) -> None:
        declared = inspect.signature(getattr(EngravaReadProtocol, name))
        stored = inspect.signature(getattr(SqliteEngravaCore, name))

        assert list(declared.parameters) == list(stored.parameters)
        assert str(declared.return_annotation) == str(stored.return_annotation)

    @pytest.mark.parametrize("name", VERSIONED_READS)
    def test_the_core_protocol_inherits_the_versioned_read(self, name: str) -> None:
        assert callable(getattr(EngravaCoreProtocol, name, None))

    async def test_the_store_and_the_view_satisfy_the_protocols(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)

        assert isinstance(store, EngravaCoreProtocol)
        assert isinstance(store, EngravaReadProtocol)
        assert isinstance(ReadOnlyEngrava(store), EngravaReadProtocol)

    @pytest.mark.parametrize("missing", VERSIONED_READS)
    def test_a_structural_implementer_without_a_read_no_longer_satisfies_the_read_protocol(
        self, missing: str
    ) -> None:
        """The cost the addition carries: ``runtime_checkable`` matches on member names."""
        members = {
            name: (lambda _self, *_args, **_kwargs: None)
            for name in dir(EngravaReadProtocol)
            if not name.startswith("_")
        }
        complete = type("Complete", (), members)
        without = type("Without", (), {k: v for k, v in members.items() if k != missing})

        assert isinstance(complete(), EngravaReadProtocol)
        assert not isinstance(without(), EngravaReadProtocol)


class TestTheReadOnlyView:
    """Three blockers keep the store's shape; the versioned reads are forwarded as reads."""

    @pytest.mark.parametrize("name", ENTITY_METHODS)
    def test_the_blocker_declares_the_keyword_the_store_declares(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        store = SqliteEngravaCore(db)
        view = ReadOnlyEngrava(store)

        blocker = _keyword(inspect.signature(getattr(view, name)))
        stored = _keyword(inspect.signature(getattr(store, name)))

        assert blocker.annotation == stored.annotation

    @pytest.mark.parametrize("name", ENTITY_METHODS)
    async def test_a_call_with_the_keyword_is_refused_by_name_and_reaches_nothing(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        recorder = _Recorder(SqliteEngravaCore(db))
        view = ReadOnlyEngrava(recorder)  # type: ignore[arg-type]  # a recording stand-in for the wrapped store
        arguments: tuple[object, ...] = {
            "update_edge": ("e-1",),
            "invalidate_edge": ("e-1", NEW_VALID_UNTIL),
            "update_action": ("a-1",),
        }[name]

        with pytest.raises(ReadOnlyViolationError) as caught:
            await getattr(view, name)(*arguments, expected_revision="rv1.anything")

        assert caught.value.operation == name
        assert recorder.reached == []

    @pytest.mark.parametrize("name", VERSIONED_READS)
    async def test_the_view_forwards_the_versioned_read_under_suppression(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        store = SqliteEngravaCore(db, access_tracking_enabled=True)
        await seed_graph(store)
        await store.flush_access_buffer()
        recorder = _Recorder(store)
        view = ReadOnlyEngrava(recorder)  # type: ignore[arg-type]  # a recording stand-in for the wrapped store
        entity_id = "e-1" if name == "get_edge_versioned" else "a-1"

        through_view = await getattr(view, name)(entity_id)

        assert recorder.reached == [(name, True)]
        assert through_view is not None
        direct = await getattr(store, name)(entity_id)
        assert through_view == direct
        assert await store.flush_access_buffer() == 0

    @pytest.mark.parametrize("name", VERSIONED_READS)
    async def test_the_view_returns_none_for_an_absent_id(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        view = ReadOnlyEngrava(SqliteEngravaCore(db))

        assert await getattr(view, name)("missing") is None

    async def test_a_token_read_through_the_view_is_usable_on_the_store(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await seed_graph(store)
        view = ReadOnlyEngrava(store)
        edge_read = await view.get_edge_versioned("e-1")
        action_read = await view.get_action_versioned("a-1")
        assert edge_read is not None
        assert action_read is not None
        assert edge_read.token == await edge_token(store)
        assert action_read.token == await action_token(store)

        edge = await store.update_edge("e-1", weight=0.9, expected_revision=edge_read.token)
        action = await store.update_action(
            "a-1",
            verification_status=VerificationStatus.PARTIAL,
            expected_revision=action_read.token,
        )

        assert edge.weight == 0.9
        assert action.verification_status is VerificationStatus.PARTIAL
