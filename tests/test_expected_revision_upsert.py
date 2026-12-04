"""``upsert_by_hash`` with ``expected_revision``: only the exploratory probe, and its own order.

With an expectation the caller asserts that a row holding this content exists
and has not moved. The call therefore runs the exploratory probe only: a miss is
stale on the spot, with no preparation seam, no decisive probe and no insert; a
hit must be the row the token names; and the matched row's revision and the
restore epoch are checked before anything is written, a no-op included, so a
no-op under a stale token is refused rather than silently succeeding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    InvalidRevisionTokenError,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtRecord,
)
from engrava.domain.models._revision_token import decode_revision_token
from tests._token_support import (
    EPOCH_KEY,
    count,
    forge_token,
    move_the_row,
    row_of,
    set_epoch,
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
    store = SqliteEngravaCore(db, journal_enabled=True)
    await store.create_thought(thought("t-1"))
    return store


def candidate(**overrides: object) -> ThoughtRecord:
    """A candidate with ``t-1``'s content; by default it differs from ``t-1`` in essence."""
    params: dict[str, object] = {"content": "content of t-1", "essence": "a new essence"}
    params.update(overrides)
    return thought("candidate", **params)


def same_as_stored() -> ThoughtRecord:
    """A candidate whose mutable fields already equal ``t-1``'s: a no-op upsert."""
    return thought("candidate", content="content of t-1", essence="essence of t-1")


class TestTheHitCases:
    """Every hit goes through the exploratory probe, and the token decides the outcome."""

    async def test_a_fresh_token_with_changes_updates(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await token_for(store)
        revision_before = (await row_of(db) or {})["revision"]

        written = await store.upsert_by_hash(candidate(), expected_revision=token)

        assert written.thought_id == "t-1"
        assert written.essence == "a new essence"
        stored = await row_of(db)
        assert stored is not None
        assert stored["essence"] == "a new essence"
        assert stored["revision"] == revision_before + 1  # type: ignore[operator]

    async def test_a_stale_token_with_changes_raises(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        stale = await token_for(store)
        await move_the_row(store)
        before = await row_of(db)
        journal_before = await count(db, "journal_entry")

        with pytest.raises(StaleDataError) as caught:
            await store.upsert_by_hash(candidate(), expected_revision=stale)

        assert await row_of(db) == before
        assert await count(db, "journal_entry") == journal_before
        assert caught.value.entity_id == "t-1"
        assert caught.value.expected_version == decode_revision_token(stale).revision

    async def test_a_stale_token_with_no_changes_raises(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """The no-op case: without the check on the no-change route this would succeed."""
        stale = await token_for(store)
        await move_the_row(store)
        before = await row_of(db)
        # The interleaved write changed priority; make the candidate equal the stored row.
        candidate_now = thought(
            "candidate", content="content of t-1", essence="essence of t-1", priority=Priority.P1
        )
        assert before is not None
        assert before["priority"] == candidate_now.priority.value

        with pytest.raises(StaleDataError):
            await store.upsert_by_hash(candidate_now, expected_revision=stale)

        assert await row_of(db) == before

    async def test_a_fresh_token_with_no_changes_returns_the_row_and_writes_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await token_for(store)
        before = await row_of(db)
        changes_before = db.total_changes
        journal_before = await count(db, "journal_entry")

        returned = await store.upsert_by_hash(same_as_stored(), expected_revision=token)

        assert returned.thought_id == "t-1"
        assert await row_of(db) == before
        assert db.total_changes == changes_before
        assert await count(db, "journal_entry") == journal_before
        assert not db.in_transaction

    async def test_a_token_from_before_a_restore_is_stale_even_with_no_changes(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await token_for(store)
        await set_epoch(db, "1")

        with pytest.raises(StaleDataError):
            await store.upsert_by_hash(same_as_stored(), expected_revision=token)

        assert not db.in_transaction

    async def test_a_token_for_another_row_raises_after_the_probe_with_nothing_written(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought("t-2"))
        other = await token_for(store, "t-2")
        before = await row_of(db)
        rows_before = await count(db, "thought")
        changes_before = db.total_changes
        probes = spy_on(store, "_get_thought_by_content_hash")

        with pytest.raises(InvalidRevisionTokenError, match="different thought"):
            await store.upsert_by_hash(candidate(), expected_revision=other)

        assert len(probes) == 1
        assert await row_of(db) == before
        assert await count(db, "thought") == rows_before
        assert db.total_changes == changes_before
        assert not db.in_transaction


class TestTheMissCase:
    """No row holds this content: stale on the spot, inserting nothing, running no seam."""

    async def test_a_miss_raises_stale_and_runs_neither_the_seam_nor_the_decisive_probe(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await token_for(store)
        rows_before = await count(db, "thought")
        changes_before = db.total_changes
        probes = spy_on(store, "_get_thought_by_content_hash")
        seam = spy_on(store, "prepare_thought_for_insert")

        with pytest.raises(StaleDataError) as caught:
            await store.upsert_by_hash(
                thought("brand-new", content="content nobody stored"),
                expected_revision=token,
            )

        assert await count(db, "thought") == rows_before
        assert db.total_changes == changes_before
        assert len(probes) == 1
        assert seam == []
        assert caught.value.entity_type == "ThoughtRecord"
        assert caught.value.entity_id == "t-1"
        assert caught.value.expected_version == decode_revision_token(token).revision
        assert not db.in_transaction

    async def test_a_token_whose_row_was_deleted_is_a_miss(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        token = await token_for(store)
        await store.delete_thought("t-1")
        probes = spy_on(store, "_get_thought_by_content_hash")

        with pytest.raises(StaleDataError):
            await store.upsert_by_hash(candidate(), expected_revision=token)

        assert len(probes) == 1
        assert await count(db, "thought") == 0


class TestTheOrderAroundTheCandidateValidation:
    """The candidate's own validation stays before the probe, after the token's syntax."""

    @staticmethod
    def _too_big() -> ThoughtRecord:
        return candidate(metadata={"blob": "x" * 70_000})

    async def test_an_invalid_candidate_beats_a_stale_token(self, store: SqliteEngravaCore) -> None:
        stale = await token_for(store)
        await move_the_row(store)
        probes = spy_on(store, "_get_thought_by_content_hash")

        with pytest.raises(ValueError, match="metadata"):
            await store.upsert_by_hash(self._too_big(), expected_revision=stale)

        assert probes == []

    async def test_an_invalid_candidate_beats_a_token_for_another_row(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("t-2"))
        other = await token_for(store, "t-2")

        with pytest.raises(ValueError, match="metadata"):
            await store.upsert_by_hash(self._too_big(), expected_revision=other)

    async def test_a_malformed_token_beats_an_invalid_candidate(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(InvalidRevisionTokenError):
            await store.upsert_by_hash(self._too_big(), expected_revision="garbage")  # type: ignore[arg-type]

    async def test_a_token_for_another_entity_type_beats_an_invalid_candidate(
        self, store: SqliteEngravaCore
    ) -> None:
        edge_token = forge_token({"e": 0, "t": "edge", "i": "t-1", "r": 0})

        with pytest.raises(InvalidRevisionTokenError):
            await store.upsert_by_hash(self._too_big(), expected_revision=edge_token)  # type: ignore[arg-type]


async def test_the_epoch_key_helper_matches_the_stored_key(
    store: SqliteEngravaCore, db: aiosqlite.Connection
) -> None:
    """Control for ``set_epoch``: the tests above move the epoch under the engine's own key."""
    await set_epoch(db, "4")

    cursor = await db.execute("SELECT value FROM _metadata WHERE key = ?", (EPOCH_KEY,))
    row = await cursor.fetchone()
    assert row is not None
    assert row["value"] == "4"
    versioned = await store.get_thought_versioned("t-1")
    assert versioned is not None
    assert decode_revision_token(versioned.token).epoch == 4
