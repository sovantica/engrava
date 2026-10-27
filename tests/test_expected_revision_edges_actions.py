"""``expected_revision`` on ``update_edge``, ``invalidate_edge`` and ``update_action``: the order.

The token a caller holds across calls makes a later write refuse, with
``StaleDataError``, when the edge or action changed since the read. These cases
pin the round trip and the order of refusals, the same one thoughts have:

1. argument errors (pinned in ``test_expected_revision_edges_actions_arguments.py``);
2. the row read: an absent edge is ``ValueError``, an absent action
   ``ActionNotFoundError``, as today;
3. the early check: a stale token is ``StaleDataError``;
4. everything the call validates on its own: the field and metadata checks of
   ``update_edge``, the transition check of ``update_action`` and the interval
   ordering of ``invalidate_edge``.

Each precedence case pairs an error the call would raise anyway (the control,
issued with the keyword omitted on the same state, which is why it also runs on
a build that has no token) with the same call under a stale token, which must
raise ``StaleDataError`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from engrava import (
    ActionNotFoundError,
    ActionStatus,
    InvalidRevisionTokenError,
    InvalidTransitionError,
    RevisionToken,
    SqliteEngravaCore,
    StaleDataError,
    VerificationStatus,
)
from engrava.domain.models._revision_token import decode_revision_token, encode_revision_token
from tests._token_entity_support import (
    ENTITY_METHODS,
    NEW_VALID_UNTIL,
    OMITTED,
    TARGETS,
    call_change,
    entity_row,
    invalidate_edge_with,
    move_the_row,
    seed_graph,
    token_for_method,
    update_action_with,
    update_edge_with,
)
from tests._token_support import connect as open_connection
from tests._token_support import count

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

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
    return store


class TestTheRoundTrip:
    """Read, write with the token; a second write with the same token is refused."""

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_read_write_then_the_spent_token_is_stale(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        table, entity_id = TARGETS[method]
        token = await token_for_method(store, method)
        token_revision = decode_revision_token(token).revision

        await call_change(store, method, token)
        before = await entity_row(db, table, entity_id)
        journal_before = await count(db, "journal_entry")
        assert before is not None
        assert before["revision"] == token_revision + 1

        with pytest.raises(StaleDataError) as caught:
            await call_change(store, method, token)

        assert await entity_row(db, table, entity_id) == before
        assert await count(db, "journal_entry") == journal_before
        assert caught.value.entity_type == ("EdgeRecord" if table == "edge" else "ActionRecord")
        assert caught.value.entity_id == entity_id
        assert caught.value.expected_version == token_revision

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_a_token_read_after_the_first_write_is_accepted(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        """Contrast: only the spent token refuses; a fresh one lets the next change through."""
        table, entity_id = TARGETS[method]
        await call_change(store, method, await token_for_method(store, method))

        await call_change(store, method, await token_for_method(store, method), variant=1)

        stored = await entity_row(db, table, entity_id)
        assert stored is not None
        assert stored["revision"] == 2

    @pytest.mark.parametrize("method", ENTITY_METHODS)
    async def test_a_token_made_stale_by_an_interleaved_write_is_refused(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        table, entity_id = TARGETS[method]
        stale = await token_for_method(store, method)
        await move_the_row(store, method)
        before = await entity_row(db, table, entity_id)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError) as caught:
            await call_change(store, method, stale)

        assert await entity_row(db, table, entity_id) == before
        assert await count(db, "journal_entry") == journal_before
        assert caught.value.entity_id == entity_id
        assert caught.value.expected_version == decode_revision_token(stale).revision


class TestUpdateEdgeNoLongerIgnoresTheKeyword:
    """``update_edge`` used to take ``expected_revision=`` as a free field and ignore it.

    The two cases build their token with the private codec, so they need no
    versioned read and pin the behaviour change on its own.
    """

    async def test_a_stale_token_is_refused_not_ignored(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.update_edge("e-1", weight=0.6)
        stale = encode_revision_token(epoch=0, entity="edge", entity_id="e-1", revision=0)
        before = await entity_row(db, "edge", "e-1")

        with pytest.raises(StaleDataError) as caught:
            await store.update_edge("e-1", weight=0.9, expected_revision=stale)

        assert caught.value.expected_version == 0
        assert await entity_row(db, "edge", "e-1") == before

    async def test_a_value_that_is_not_a_token_is_refused_not_ignored(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        before = await entity_row(db, "edge", "e-1")

        with pytest.raises(InvalidRevisionTokenError):
            await store.update_edge("e-1", weight=0.9, expected_revision=RevisionToken("garbage"))

        assert await entity_row(db, "edge", "e-1") == before


class TestAbsentRows:
    """The row read comes before the early check, with today's error for an absent row."""

    async def test_a_deleted_edge_reports_the_not_found_error_it_always_did(
        self, store: SqliteEngravaCore
    ) -> None:
        stale = await token_for_method(store, "update_edge")
        await store.delete_edge("e-1")

        with pytest.raises(ValueError, match="Edge not found"):
            await store.update_edge("e-1", weight=0.2, expected_revision=stale)
        with pytest.raises(ValueError, match="Edge not found"):
            await store.invalidate_edge("e-1", NEW_VALID_UNTIL, expected_revision=stale)

    async def test_a_deleted_action_reports_the_not_found_error_it_always_did(
        self, store: SqliteEngravaCore
    ) -> None:
        stale = await token_for_method(store, "update_action")
        await store.delete_thought("t-1")

        with pytest.raises(ActionNotFoundError):
            await store.update_action("a-1", status=ActionStatus.EXECUTING, expected_revision=stale)

    async def test_a_well_formed_token_for_an_absent_id_reports_not_found(
        self, store: SqliteEngravaCore
    ) -> None:
        """There is no row to compare the token with, so the early check cannot run."""
        edge_forged = encode_revision_token(epoch=0, entity="edge", entity_id="nope", revision=0)
        action_forged = encode_revision_token(
            epoch=0, entity="action", entity_id="nope", revision=0
        )

        with pytest.raises(ValueError, match="Edge not found"):
            await store.update_edge("nope", weight=0.2, expected_revision=edge_forged)
        with pytest.raises(ValueError, match="Edge not found"):
            await store.invalidate_edge("nope", NEW_VALID_UNTIL, expected_revision=edge_forged)
        with pytest.raises(ActionNotFoundError):
            await store.update_action(
                "nope", status=ActionStatus.EXECUTING, expected_revision=action_forged
            )


@dataclass(frozen=True)
class Case:
    """One call that would raise ``plain_error`` anyway, on a state a competing write set up."""

    run: Callable[[SqliteEngravaCore, object], Awaitable[object]]
    plain_error: type[Exception]
    intrude: Callable[[SqliteEngravaCore], Awaitable[object]]
    holds: str
    edge_overrides: dict[str, object] = field(default_factory=dict)


async def _bump_edge(store: SqliteEngravaCore) -> None:
    await store.update_edge("e-1", weight=0.75)


async def _bump_action(store: SqliteEngravaCore) -> None:
    await store.update_action("a-1", verification_status=VerificationStatus.PARTIAL)


async def _move_valid_from_past_the_new_bound(store: SqliteEngravaCore) -> None:
    await store.update_edge("e-1", valid_from="2040-01-01T00:00:00Z", valid_until=None)


def _update_edge(**changes: object) -> Callable[[SqliteEngravaCore, object], Awaitable[object]]:
    async def run(store: SqliteEngravaCore, token: object) -> object:
        return await update_edge_with(store, token, **changes)

    return run


async def _planned_to_confirmed(store: SqliteEngravaCore, token: object) -> object:
    return await update_action_with(store, token, status=ActionStatus.CONFIRMED)


async def _invalidate(store: SqliteEngravaCore, token: object) -> object:
    return await invalidate_edge_with(store, token, NEW_VALID_UNTIL)


CASES = {
    "illegal-transition": Case(
        _planned_to_confirmed, InvalidTransitionError, _bump_action, "action"
    ),
    "invalid-field-value": Case(_update_edge(weight=5.0), ValidationError, _bump_edge, "edge"),
    "invalid-metadata": Case(
        _update_edge(metadata={"blob": "x" * 70_000}), ValueError, _bump_edge, "edge"
    ),
    "inverted-interval": Case(
        _invalidate,
        ValueError,
        _move_valid_from_past_the_new_bound,
        "edge",
        edge_overrides={"valid_from": "2020-01-01T00:00:00Z"},
    ),
}


async def _seeded(db: aiosqlite.Connection, case: Case) -> SqliteEngravaCore:
    """A seeded store. It needs no token API, so the controls can run on a build without one."""
    store = SqliteEngravaCore(db, journal_enabled=True)
    await seed_graph(store, **case.edge_overrides)
    return store


async def _prepared(db: aiosqlite.Connection, case: Case) -> tuple[SqliteEngravaCore, str]:
    """A seeded store, and a token the case holds that a competing write then makes stale."""
    store = await _seeded(db, case)
    token = await token_for_method(
        store, "update_edge" if case.holds == "edge" else "update_action"
    )
    await case.intrude(store)
    return store, token


class TestPrecedence:
    """A stale token wins over every validation that depends on the stored row."""

    @pytest.mark.parametrize("name", sorted(CASES))
    async def test_control_the_call_raises_its_own_error_without_a_token(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        """Control: on the state the competing write left, the call raises its own error."""
        case = CASES[name]
        store = await _seeded(db, case)
        await case.intrude(store)

        with pytest.raises(case.plain_error) as caught:
            await case.run(store, OMITTED)

        assert not isinstance(caught.value, StaleDataError)

    @pytest.mark.parametrize("name", sorted(CASES))
    async def test_a_stale_token_is_reported_instead(
        self, db: aiosqlite.Connection, name: str
    ) -> None:
        case = CASES[name]
        store, token = await _prepared(db, case)
        before_edge = await entity_row(db, "edge", "e-1")
        before_action = await entity_row(db, "action", "a-1")
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await case.run(store, token)

        assert await entity_row(db, "edge", "e-1") == before_edge
        assert await entity_row(db, "action", "a-1") == before_action
        assert await count(db, "journal_entry") == journal_before
