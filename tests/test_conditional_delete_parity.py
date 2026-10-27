"""Parity for the conditional delete: the store, the protocol and the read-only view say the same.

``expected_revision`` is a keyword-only argument with a ``None`` default on
``delete_thought`` and ``delete_edge``. Anything that stands in for the store
has to say the same, or a caller passing the token through it would meet a
``TypeError`` instead of the answer the store gives:

* ``EngravaCoreProtocol`` declares the keyword on both deletes;
* ``ReadOnlyEngrava`` blocks both deletes with the keyword in their shapes, so a
  pass-through call is refused by name, and reaches nothing.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest

from engrava import (
    EngravaCoreProtocol,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
)
from engrava.domain.protocols.dreaming import DreamingStoreProtocol
from tests._token_support import connect as open_connection
from tests._token_support import spy_on

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

DELETES = ["delete_thought", "delete_edge"]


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
    @pytest.mark.parametrize("name", DELETES)
    def test_the_store_declares_the_keyword(self, name: str) -> None:
        parameter = _keyword(inspect.signature(getattr(SqliteEngravaCore, name)))

        assert parameter.annotation == "RevisionToken | None"

    @pytest.mark.parametrize("name", DELETES)
    def test_the_core_protocol_declares_the_keyword_as_the_store_does(self, name: str) -> None:
        declared = _keyword(inspect.signature(getattr(EngravaCoreProtocol, name)))
        stored = _keyword(inspect.signature(getattr(SqliteEngravaCore, name)))

        assert declared.annotation == stored.annotation

    @pytest.mark.parametrize("name", DELETES)
    def test_the_id_stays_the_only_positional_parameter(self, name: str) -> None:
        for owner in (SqliteEngravaCore, EngravaCoreProtocol, ReadOnlyEngrava):
            positional = [
                p.name
                for p in inspect.signature(getattr(owner, name)).parameters.values()
                if p.kind is not inspect.Parameter.KEYWORD_ONLY and p.name != "self"
            ]
            assert len(positional) == 1, owner

    async def test_the_store_still_satisfies_the_protocols(self, db: aiosqlite.Connection) -> None:
        store = SqliteEngravaCore(db)

        assert isinstance(store, EngravaCoreProtocol)
        assert isinstance(store, DreamingStoreProtocol)


class TestTheReadOnlyView:
    @pytest.mark.parametrize("name", DELETES)
    def test_the_blocker_declares_the_keyword_the_store_declares(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        store = SqliteEngravaCore(db)
        view = ReadOnlyEngrava(store)

        blocker = _keyword(inspect.signature(getattr(view, name)))
        stored = _keyword(inspect.signature(getattr(store, name)))

        assert blocker.annotation == stored.annotation

    @pytest.mark.parametrize("name", DELETES)
    async def test_a_call_with_the_keyword_is_refused_by_name_and_reaches_nothing(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        store = SqliteEngravaCore(db)
        reached = spy_on(store, name)
        view = ReadOnlyEngrava(store)

        with pytest.raises(ReadOnlyViolationError) as caught:
            await getattr(view, name)("x-1", expected_revision="rv1.anything")

        assert caught.value.operation == name
        assert reached == []

    @pytest.mark.parametrize("name", DELETES)
    async def test_a_call_without_the_keyword_is_refused_as_before(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        with pytest.raises(ReadOnlyViolationError) as caught:
            await getattr(ReadOnlyEngrava(SqliteEngravaCore(db)), name)("x-1")

        assert caught.value.operation == name
