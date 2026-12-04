"""``expected_revision`` on the four thought writes: the round trip, the refusals, the upsert.

The token a caller holds across calls makes a later write refuse, with
``StaleDataError``, when the thought changed since the read. These cases pin
that on each of ``update_thought``, ``restore_thought``, ``invalidate_thought``
and ``upsert_by_hash``, and the two token-validation boundaries: a token that
cannot belong to the call is refused before anything is read, except in
``upsert_by_hash``, where the id can only be compared once the content-hash
probe has found a row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    InvalidRevisionTokenError,
    SqliteEngravaCore,
    StaleDataError,
)
from engrava.domain.models._revision_token import decode_revision_token, encode_revision_token
from tests._token_support import (
    METHODS,
    OMITTED,
    call,
    count,
    forge_token,
    move_the_row,
    row_of,
    seed,
    spy_on,
    thought,
    token_for,
)
from tests._token_support import connect as open_connection

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db, journal_enabled=True)


class TestTheRoundTrip:
    """Read, think, write with the token; a second write with the same token is refused."""

    async def test_read_write_then_the_spent_token_is_stale(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought())
        versioned = await store.get_thought_versioned("t-1")
        assert versioned is not None
        token_revision = decode_revision_token(versioned.token).revision

        written = await store.update_thought(
            "t-1", essence="first write", expected_revision=versioned.token
        )
        assert written.essence == "first write"
        before = await row_of(db)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError) as caught:
            await store.update_thought(
                "t-1", essence="second write", expected_revision=versioned.token
            )

        assert await row_of(db) == before
        assert await count(db, "journal_entry") == journal_before
        assert caught.value.entity_type == "ThoughtRecord"
        assert caught.value.entity_id == "t-1"
        assert caught.value.expected_version == token_revision
        assert before is not None
        assert before["essence"] == "first write"
        assert before["revision"] == token_revision + 1

    async def test_a_fresh_token_from_the_returned_state_works_again(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought())
        for step in range(3):
            token = await token_for(store)
            written = await store.update_thought(
                "t-1", essence=f"step {step}", expected_revision=token
            )
            assert written.essence == f"step {step}"


class TestEachMethod:
    """Every one of the four methods refuses a stale token and accepts a fresh one."""

    @pytest.mark.parametrize("method", METHODS)
    async def test_a_token_made_stale_by_an_interleaved_write_is_refused(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        await seed(store, method)
        stale = await token_for(store)
        await move_the_row(store)
        before = await row_of(db)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError) as caught:
            await call(store, method, stale)

        assert await row_of(db) == before
        assert await count(db, "journal_entry") == journal_before
        assert caught.value.entity_id == "t-1"
        assert caught.value.expected_version == decode_revision_token(stale).revision

    @pytest.mark.parametrize("method", METHODS)
    async def test_a_fresh_token_is_accepted(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str
    ) -> None:
        await seed(store, method)
        await move_the_row(store)
        fresh = await token_for(store)
        revision_before = (await row_of(db) or {})["revision"]

        written = await call(store, method, fresh)

        assert written.thought_id == "t-1"
        assert (await row_of(db) or {})["revision"] == revision_before + 1  # type: ignore[operator]

    @pytest.mark.parametrize("method", METHODS)
    async def test_an_explicit_none_behaves_exactly_like_omitting_the_keyword(
        self, method: str
    ) -> None:
        results = []
        for token in (OMITTED, None):
            conn = await open_connection()
            try:
                await SqliteEngravaCore(conn).ensure_schema()
                store = SqliteEngravaCore(conn, journal_enabled=True)
                await seed(store, method)
                written = await call(store, method, token)
                results.append(
                    (
                        written.model_dump(exclude={"updated_at", "created_at"}),
                        (await row_of(conn) or {}) | {"updated_at": None, "created_at": None},
                        await count(conn, "journal_entry"),
                    )
                )
            finally:
                await conn.close()

        assert results[0] == results[1]


def _forged(**payload: object) -> str:
    base: dict[str, object] = {"e": 0, "t": "thought", "i": "t-1", "r": 0}
    return forge_token({**base, **payload})


BAD_TOKENS = [
    pytest.param("not-a-token", id="malformed"),
    pytest.param("rv2." + "A" * 8, id="unknown-prefix"),
    pytest.param(_forged(t="edge"), id="entity-edge"),
    pytest.param(_forged(t="action"), id="entity-action"),
    pytest.param(_forged(r=True), id="bool-revision"),
    pytest.param(_forged(e=True), id="bool-epoch"),
    pytest.param(_forged(r=-1), id="negative-revision"),
    pytest.param(_forged(e=-1), id="negative-epoch"),
    pytest.param(5, id="not-a-string"),
]
ARGUMENT_ERRORS_BEFORE_ANY_READ = ["update_thought", "restore_thought", "invalidate_thought"]


class TestTokenValidation:
    """A token that cannot belong to the call is an argument error, refused up front."""

    @pytest.mark.parametrize("method", ARGUMENT_ERRORS_BEFORE_ANY_READ)
    @pytest.mark.parametrize("bad", BAD_TOKENS)
    async def test_nothing_is_read_or_written(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, method: str, bad: object
    ) -> None:
        await seed(store, method)
        plain = spy_on(store, "_get_thought_row")
        versioned = spy_on(store, "_get_thought_row_versioned")
        before = await row_of(db)
        changes_before = db.total_changes
        journal_before = await count(db, "journal_entry")

        with pytest.raises(InvalidRevisionTokenError):
            await call(store, method, bad)

        assert plain == []
        assert versioned == []
        assert await row_of(db) == before
        assert db.total_changes == changes_before
        assert await count(db, "journal_entry") == journal_before

    @pytest.mark.parametrize("method", ARGUMENT_ERRORS_BEFORE_ANY_READ)
    async def test_another_id_is_refused_before_any_read(
        self, store: SqliteEngravaCore, method: str
    ) -> None:
        await seed(store, method)
        other = encode_revision_token(epoch=0, entity="thought", entity_id="t-2", revision=0)
        plain = spy_on(store, "_get_thought_row")
        versioned = spy_on(store, "_get_thought_row_versioned")

        with pytest.raises(InvalidRevisionTokenError, match="different thought"):
            await call(store, method, other)

        assert plain == []
        assert versioned == []

    @pytest.mark.parametrize("method", ARGUMENT_ERRORS_BEFORE_ANY_READ)
    async def test_the_spy_does_see_the_read_of_a_good_token(
        self, store: SqliteEngravaCore, method: str
    ) -> None:
        """Control for the cases above: an empty log means something only if reads are logged."""
        await seed(store, method)
        good = await token_for(store)
        versioned = spy_on(store, "_get_thought_row_versioned")

        await call(store, method, good)

        assert versioned

    @pytest.mark.parametrize("bad", BAD_TOKENS)
    async def test_upsert_refuses_syntax_version_and_entity_before_the_probe(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, bad: object
    ) -> None:
        await seed(store, "upsert_by_hash")
        probes = spy_on(store, "_get_thought_by_content_hash")
        before = await row_of(db)
        changes_before = db.total_changes

        with pytest.raises(InvalidRevisionTokenError):
            await call(store, "upsert_by_hash", bad)

        assert probes == []
        assert await row_of(db) == before
        assert db.total_changes == changes_before
