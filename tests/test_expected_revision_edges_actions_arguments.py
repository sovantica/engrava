"""Argument refusals for ``expected_revision`` on edges and actions: before anything is read.

A token that cannot belong to the call is a mistake in the call's arguments, so
it is refused before the row is read, with ``InvalidRevisionTokenError`` and not
``StaleDataError``: a malformed string, a version prefix the engine does not
know, a token for another entity type, and a token for another id of the same
type. The order among the argument errors is fixed too (an engine-owned field
first, then the token, then ``invalidate_edge``'s malformed ``valid_until``).

The cases also pin that an explicit ``expected_revision=None`` is the same call
as leaving the keyword out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    ActionNotFoundError,
    ActionStatus,
    EngineOwnedFieldError,
    InvalidRevisionTokenError,
    RevisionToken,
    SqliteEngravaCore,
)
from engrava.domain.models._revision_token import encode_revision_token
from tests._token_entity_support import (
    ENTITY_METHODS,
    NEW_VALID_UNTIL,
    OMITTED,
    TARGETS,
    action_token,
    call_change,
    edge_token,
    entity_row,
    move_the_row,
    seed_graph,
    seed_second_entities,
)
from tests._token_support import connect as open_connection
from tests._token_support import count, forge_token, token_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable

    import aiosqlite


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    store = SqliteEngravaCore(db, journal_enabled=True)
    await seed_graph(store)
    await seed_second_entities(store)
    return store


def statements_seen(db: aiosqlite.Connection) -> list[str]:
    """Record every statement the connection is given from now on and pass it through."""
    seen: list[str] = []
    original = db.execute

    async def spy(sql: str, parameters: object = None) -> object:
        seen.append(sql)
        return await original(sql, parameters)

    db.execute = spy  # type: ignore[method-assign,assignment]  # the spy wraps this connection's own method
    return seen


def _kind_of_target(method: str) -> str:
    return TARGETS[method][0]


async def _tokens_that_cannot_belong(
    store: SqliteEngravaCore, method: str
) -> dict[str, str | object]:
    """One token per way a token can fail to belong to a call on ``method``'s target."""
    table, entity_id = TARGETS[method]
    other_table = "action" if table == "edge" else "edge"
    same_type_other_id = (
        await edge_token(store, "e-2") if table == "edge" else await action_token(store, "a-2")
    )
    return {
        "not-a-token": "not a token",
        "empty": "",
        "unknown-prefix": forge_token({"e": 0, "t": table, "i": entity_id, "r": 0}, prefix="rv9."),
        "wrong-type": 12345,
        "a-thought-token": await token_for(store, "t-1"),
        "another-entity-type": encode_revision_token(
            epoch=0, entity=other_table, entity_id=entity_id, revision=0
        ),
        "boolean-revision": forge_token({"e": 0, "t": table, "i": entity_id, "r": True}),
        "negative-revision": forge_token({"e": 0, "t": table, "i": entity_id, "r": -1}),
        "same-type-another-id": same_type_other_id,
    }


KINDS = [
    "not-a-token",
    "empty",
    "unknown-prefix",
    "wrong-type",
    "a-thought-token",
    "another-entity-type",
    "boolean-revision",
    "negative-revision",
    "same-type-another-id",
]


class TestATokenThatCannotBelongToTheCall:
    """``InvalidRevisionTokenError``, raised before any statement runs."""

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_it_is_refused_and_nothing_is_read_or_written(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str, kind: str
    ) -> None:
        table, entity_id = TARGETS[method]
        token = (await _tokens_that_cannot_belong(store, method))[kind]
        before = await entity_row(db, table, entity_id)
        journal_before = await count(db, "journal_entry")
        seen = statements_seen(db)

        with pytest.raises(InvalidRevisionTokenError):
            await call_change(store, method, token)

        assert seen == []
        assert await entity_row(db, table, entity_id) == before
        assert await count(db, "journal_entry") == journal_before

    async def test_control_the_two_rows_of_the_other_id_case_are_at_the_same_revision(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Control: the id, not the revision, is what makes the token foreign."""
        first = await entity_row(db, "edge", "e-1")
        second = await entity_row(db, "edge", "e-2")
        assert first is not None
        assert second is not None
        assert first["revision"] == second["revision"] == 0
        first_action = await entity_row(db, "action", "a-1")
        second_action = await entity_row(db, "action", "a-2")
        assert first_action is not None
        assert second_action is not None
        assert first_action["revision"] == second_action["revision"] == 0

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_it_wins_over_an_absent_row(self, store: SqliteEngravaCore, method: str) -> None:
        """A malformed token on an id that does not exist is still an argument error."""
        garbage = RevisionToken("garbage")
        call: Awaitable[object]
        if method == "update_edge":
            call = store.update_edge("nope", weight=0.2, expected_revision=garbage)
        elif method == "invalidate_edge":
            call = store.invalidate_edge("nope", NEW_VALID_UNTIL, expected_revision=garbage)
        else:
            call = store.update_action(
                "nope", status=ActionStatus.EXECUTING, expected_revision=garbage
            )

        with pytest.raises(InvalidRevisionTokenError):
            await call

    async def test_the_absent_row_error_is_what_a_good_token_for_it_meets(
        self, store: SqliteEngravaCore
    ) -> None:
        """Contrast with the case above: a well-formed token gets the not-found errors."""
        forged_edge = encode_revision_token(epoch=0, entity="edge", entity_id="nope", revision=0)
        forged_action = encode_revision_token(
            epoch=0, entity="action", entity_id="nope", revision=0
        )

        with pytest.raises(ValueError, match="Edge not found"):
            await store.update_edge("nope", weight=0.2, expected_revision=forged_edge)
        with pytest.raises(ActionNotFoundError):
            await store.update_action(
                "nope", status=ActionStatus.EXECUTING, expected_revision=forged_action
            )


class TestTheOrderAmongArgumentErrors:
    """Engine-owned field, then the token, then ``invalidate_edge``'s ``valid_until``."""

    @pytest.mark.parametrize("field_name", ["access_count", "confirmation_count"])
    async def test_an_engine_owned_field_wins_over_a_stale_token(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, field_name: str
    ) -> None:
        stale = await edge_token(store)
        await move_the_row(store, "update_edge")
        before = await entity_row(db, "edge", "e-1")

        with pytest.raises(EngineOwnedFieldError) as caught:
            await store.update_edge("e-1", expected_revision=stale, **{field_name: 3})

        assert caught.value.fields == (field_name,)
        assert await entity_row(db, "edge", "e-1") == before

    async def test_an_engine_owned_field_wins_over_a_malformed_token_and_reads_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        seen = statements_seen(db)

        with pytest.raises(EngineOwnedFieldError):
            await store.update_edge(
                "e-1", expected_revision=RevisionToken("garbage"), last_accessed_at="x"
            )

        assert seen == []

    async def test_a_malformed_valid_until_with_a_stale_token_is_a_value_error_before_any_read(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        stale = await edge_token(store)
        await move_the_row(store, "update_edge")
        seen = statements_seen(db)

        with pytest.raises(ValueError, match="ISO-8601") as caught:
            await store.invalidate_edge("e-1", "not a date", expected_revision=stale)

        assert not isinstance(caught.value, InvalidRevisionTokenError)
        assert seen == []

    async def test_a_malformed_token_wins_over_a_malformed_valid_until(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        seen = statements_seen(db)

        with pytest.raises(InvalidRevisionTokenError):
            await store.invalidate_edge(
                "e-1", "not a date", expected_revision=RevisionToken("garbage")
            )

        assert seen == []


class TestAnExplicitNoneIsTheOmittedKeyword:
    """``expected_revision=None`` is the same as leaving the keyword out."""

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_the_result_the_rows_and_the_journal_are_the_same(self, method: str) -> None:
        outcomes = []
        for token in (OMITTED, None):
            conn = await open_connection()
            try:
                store = SqliteEngravaCore(conn, journal_enabled=True)
                await store.ensure_schema()
                await seed_graph(store)
                result = await call_change(store, method, token)
                table, entity_id = TARGETS[method]
                outcomes.append(
                    (
                        result,
                        await entity_row(conn, table, entity_id),
                        await count(conn, "journal_entry"),
                    )
                )
            finally:
                await conn.close()

        assert outcomes[0] == outcomes[1]
        assert outcomes[0][1] is not None
        assert outcomes[0][1]["revision"] == 1

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_the_call_does_not_read_the_epoch(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        """Without an expectation the plain row read runs, with no epoch columns."""
        seen = statements_seen(db)

        await call_change(store, method, None)

        assert seen
        assert not [sql for sql in seen if "_epoch_present" in sql]
