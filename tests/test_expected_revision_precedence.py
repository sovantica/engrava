"""The order of refusals with ``expected_revision``: argument errors, the row, the token, the rest.

With a token the engine decides in a fixed order, so a caller can tell what a
refusal means:

1. argument errors, in this order: an engine-owned field, a token that cannot
   belong to the call, ``invalidate_thought``'s malformed ``valid_until``;
2. the row read: an absent row is ``ThoughtNotFoundError``;
3. the early check: a stale token is ``StaleDataError``;
4. everything the call validates on its own: the ``ARCHIVED`` check, the
   ``created_at`` guard, the lifecycle transition, the field and metadata
   checks and ``invalidate_thought``'s interval ordering.

Each case below pairs an error the call would raise anyway (the control, issued
without a token on the same state) with the same call under a stale token, which
must raise ``StaleDataError`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from engrava import (
    EngineOwnedFieldError,
    InvalidRevisionTokenError,
    InvalidTransitionError,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtNotFoundError,
)
from tests._token_support import connect as open_connection
from tests._token_support import count, row_of, spy_on, thought, token_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import aiosqlite

_INVERTED_FROM = "2040-01-01T00:00:00Z"
_VALID_UNTIL = "2030-01-01T00:00:00Z"


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db, journal_enabled=True)


@dataclass(frozen=True)
class Case:
    """One call that would raise ``plain_error`` anyway, on a state a competing write set up."""

    run: Callable[[SqliteEngravaCore, dict[str, object]], Awaitable[object]]
    plain_error: type[Exception]
    seed_archived: bool = False
    seed: dict[str, object] = field(default_factory=dict)
    intrude: Callable[[SqliteEngravaCore], Awaitable[object]] | None = None


async def _bump(store: SqliteEngravaCore) -> None:
    await store.update_thought("t-1", priority=Priority.P1)


async def _restore_it(store: SqliteEngravaCore) -> None:
    await store.restore_thought("t-1")


async def _move_valid_from(store: SqliteEngravaCore) -> None:
    await store.update_thought("t-1", valid_from=_INVERTED_FROM)


def _update(
    **changes: object,
) -> Callable[[SqliteEngravaCore, dict[str, object]], Awaitable[object]]:
    async def run(store: SqliteEngravaCore, extra: dict[str, object]) -> object:
        return await store.update_thought("t-1", **changes, **extra)  # type: ignore[arg-type]

    return run


async def _restore(store: SqliteEngravaCore, extra: dict[str, object]) -> object:
    return await store.restore_thought("t-1", **extra)  # type: ignore[arg-type]


async def _invalidate(store: SqliteEngravaCore, extra: dict[str, object]) -> object:
    return await store.invalidate_thought("t-1", _VALID_UNTIL, **extra)  # type: ignore[arg-type]


async def _write_to(store: SqliteEngravaCore, method: str, thought_id: str, token: str) -> object:
    """Call one of the three methods that read the row before anything else."""
    if method == "update_thought":
        return await store.update_thought(thought_id, expected_revision=token)  # type: ignore[arg-type]
    if method == "restore_thought":
        return await store.restore_thought(thought_id, expected_revision=token)  # type: ignore[arg-type]
    return await store.invalidate_thought(thought_id, _VALID_UNTIL, expected_revision=token)  # type: ignore[arg-type]


CASES = {
    "illegal-transition": Case(
        _update(lifecycle_status=LifecycleStatus.CREATED), InvalidTransitionError, intrude=_bump
    ),
    "changed-created-at": Case(
        _update(created_at="2000-01-01T00:00:00Z"), ValueError, intrude=_bump
    ),
    "invalid-field-value": Case(_update(priority="P9"), ValidationError, intrude=_bump),
    "invalid-metadata": Case(_update(metadata={"blob": "x" * 70_000}), ValueError, intrude=_bump),
    "string-status": Case(
        _update(lifecycle_status="DONE"),
        InvalidTransitionError,
        seed_archived=True,
        intrude=_bump,
    ),
    "bytes-status": Case(
        _update(lifecycle_status=b"DONE"),
        InvalidTransitionError,
        seed_archived=True,
        intrude=_bump,
    ),
    "restore-no-longer-archived": Case(
        _restore, InvalidTransitionError, seed_archived=True, intrude=_restore_it
    ),
    "inverted-interval": Case(
        _invalidate,
        ValueError,
        seed={"valid_from": "2020-01-01T00:00:00Z"},
        intrude=_move_valid_from,
    ),
}


class TestAStaleTokenBeatsTheCallsOwnValidation:
    """Step 3 comes before step 4, for every check step 4 holds."""

    @pytest.mark.parametrize("name", sorted(CASES))
    async def test_the_stale_token_is_reported_not_the_validation_error(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, name: str
    ) -> None:
        case = CASES[name]
        await store.create_thought(thought("t-1", **case.seed))
        if case.seed_archived:
            await store.update_thought("t-1", lifecycle_status=LifecycleStatus.ARCHIVED)
        stale = await token_for(store)
        assert case.intrude is not None
        await case.intrude(store)
        before = await row_of(db)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError):
            await case.run(store, {"expected_revision": stale})

        assert await row_of(db) == before
        assert await count(db, "journal_entry") == journal_before
        # The control: on this very state, without a token, the call's own error is raised.
        with pytest.raises(case.plain_error):
            await case.run(store, {})
        assert await row_of(db) == before

    @pytest.mark.parametrize("name", sorted(CASES))
    async def test_a_fresh_token_leaves_the_calls_own_validation_in_place(
        self, store: SqliteEngravaCore, name: str
    ) -> None:
        """With a current token the validation still runs, so step 4 is not skipped."""
        case = CASES[name]
        await store.create_thought(thought("t-1", **case.seed))
        if case.seed_archived:
            await store.update_thought("t-1", lifecycle_status=LifecycleStatus.ARCHIVED)
        assert case.intrude is not None
        await case.intrude(store)
        fresh = await token_for(store)

        with pytest.raises(case.plain_error):
            await case.run(store, {"expected_revision": fresh})


class TestArgumentErrorsComeFirst:
    """Step 1 is checked before the row is read, in its own fixed order."""

    async def test_an_engine_owned_field_beats_a_stale_token(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought())
        stale = await token_for(store)
        await _bump(store)
        before = await row_of(db)

        with pytest.raises(EngineOwnedFieldError):
            await store.update_thought("t-1", confirmation_count=3, expected_revision=stale)

        assert await row_of(db) == before

    async def test_an_engine_owned_field_beats_a_malformed_token(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought())

        with pytest.raises(EngineOwnedFieldError):
            await store.update_thought("t-1", access_count=3, expected_revision="garbage")  # type: ignore[arg-type]

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought", "invalidate_thought"])
    async def test_a_malformed_token_beats_an_absent_row(
        self, store: SqliteEngravaCore, method: str
    ) -> None:
        reads = spy_on(store, "_get_thought_row")

        with pytest.raises(InvalidRevisionTokenError):
            await _write_to(store, method, "nope", "garbage")

        assert reads == []

    @pytest.mark.parametrize("method", ["update_thought", "restore_thought", "invalidate_thought"])
    async def test_a_well_formed_token_for_an_absent_row_is_not_found(
        self, store: SqliteEngravaCore, method: str
    ) -> None:
        await store.create_thought(thought("t-2"))
        token = await token_for(store, "t-2")
        await store.delete_thought("t-2")
        # A well-formed token naming the absent id: the row read comes before the check.
        with pytest.raises(ThoughtNotFoundError):
            await _write_to(store, method, "t-2", token)

    async def test_a_malformed_valid_until_beats_a_stale_token(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought())
        stale = await token_for(store)
        await _bump(store)

        with pytest.raises(ValueError):
            await store.invalidate_thought("t-1", "not a timestamp", expected_revision=stale)

    async def test_a_malformed_token_beats_a_malformed_valid_until(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought())

        with pytest.raises(InvalidRevisionTokenError):
            await store.invalidate_thought("t-1", "not a timestamp", expected_revision="garbage")  # type: ignore[arg-type]

    async def test_a_stale_token_beats_the_row_state_validation_of_invalidate(
        self, store: SqliteEngravaCore
    ) -> None:
        """Pairs with the inverted-interval case: that check reads row state, so it is step 4."""
        await store.create_thought(thought("t-1", valid_from="2020-01-01T00:00:00Z"))
        stale = await token_for(store)
        await _move_valid_from(store)

        with pytest.raises(StaleDataError):
            await store.invalidate_thought("t-1", _VALID_UNTIL, expected_revision=stale)
