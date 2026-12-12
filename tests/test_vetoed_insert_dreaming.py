"""Dreaming is unchanged: a vetoed reflection is skipped by its existing compensation.

Controls only; no dreaming code changed. A reflection's id is a fresh ``uuid4``, so when a
``BEFORE INSERT`` trigger vetoes its insert the core now raises ``EngravaError``, dreaming's
handler runs its compensating delete, which finds nothing under that id, and the pass goes on
with the next cluster. A veto of an auxiliary insert after the reflection was stored is
compensated by deleting the stored reflection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import EngravaError, SqliteEngravaCore, ThoughtRecord, ThoughtType
from engrava.domain.dreaming import CENTROID_MODEL_NAME
from tests._token_support import connect, thought
from tests._vetoed_insert_support import MARKER, audit_count, install_veto_trigger, scalar
from tests.test_delete_retires_reflections import _BagOfWords, _dreaming

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

VETOED_CLUSTER = [f"{MARKER} alpha river stone {word}" for word in ("one", "two", "three")]
ACCEPTED_CLUSTER = [f"bravo mountain cloud {word}" for word in ("one", "two", "three")]


async def _counts(db: aiosqlite.Connection) -> tuple[int, int, int]:
    return (
        await scalar(db, "SELECT COUNT(*) FROM thought"),
        await scalar(db, "SELECT COUNT(*) FROM edge"),
        await scalar(db, "SELECT COUNT(*) FROM embedding"),
    )


async def _owned_embedding_models(db: aiosqlite.Connection, owner_id: str) -> list[str]:
    """The model name of every embedding row the thought owns."""
    cursor = await db.execute(
        "SELECT model_name FROM embedding WHERE owner_id = ? ORDER BY model_name", (owner_id,)
    )
    return [str(row[0]) for row in await cursor.fetchall()]


async def _reflections(db: aiosqlite.Connection) -> int:
    return await scalar(db, "SELECT COUNT(*) FROM thought WHERE thought_type = 'REFLECTION'")


async def _members(store: SqliteEngravaCore, texts: list[str], prefix: str) -> None:
    for index, text in enumerate(texts):
        await store.create_thought(thought(f"{prefix}{index}", content=text, essence=text[:100]))


class _AuxiliaryVetoCore(SqliteEngravaCore):
    """An adapter that stores a reflection and then inserts an auxiliary, vetoed thought.

    It records, for every REFLECTION that reached ``create_thought``, the id and the exact
    error (or ``None``) the call ended with.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.reflection_outcomes: list[tuple[str, BaseException | None]] = []

    async def create_thought(self, thought: ThoughtRecord, **kwargs: object) -> ThoughtRecord:
        try:
            stored = await super().create_thought(thought, **kwargs)  # type: ignore[arg-type]
            if thought.thought_type is ThoughtType.REFLECTION and "alpha" in thought.content:
                await super().create_thought(
                    _plain_thought(f"aux-{thought.thought_id}", f"{MARKER} auxiliary")
                )
        except Exception as exc:
            if thought.thought_type is ThoughtType.REFLECTION:
                self.reflection_outcomes.append((thought.thought_id, exc))
            raise
        if thought.thought_type is ThoughtType.REFLECTION:
            self.reflection_outcomes.append((thought.thought_id, None))
        return stored


def _plain_thought(thought_id: str, content: str) -> ThoughtRecord:
    return thought(thought_id, content=content)


@pytest.fixture
async def world() -> AsyncIterator[tuple[aiosqlite.Connection, SqliteEngravaCore]]:
    db = await connect()
    store = SqliteEngravaCore(db, embedding_provider=_BagOfWords(), auto_embed=True)
    await store.ensure_schema()
    await db.commit()
    yield db, store
    await db.close()


async def test_a_vetoed_reflection_is_compensated_by_its_own_id_and_the_next_cluster_is_created(
    world: tuple[aiosqlite.Connection, SqliteEngravaCore],
) -> None:
    db, store = world
    await _members(store, VETOED_CLUSTER, "a")
    await _members(store, ACCEPTED_CLUSTER, "b")
    await install_veto_trigger(db, audited=True)
    created: list[tuple[str, BaseException | None]] = []
    original_create = store.create_thought
    deletes: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []
    original_delete = store.delete_thought

    async def create_spy(thought: ThoughtRecord, **kwargs: object) -> ThoughtRecord:
        try:
            stored = await original_create(thought, **kwargs)  # type: ignore[arg-type]
        except Exception as exc:
            if thought.thought_type is ThoughtType.REFLECTION:
                created.append((thought.thought_id, exc))
            raise
        if thought.thought_type is ThoughtType.REFLECTION:
            created.append((thought.thought_id, None))
        return stored

    async def delete_spy(thought_id: str, *args: object, **kwargs: object) -> bool:
        before = await _counts(db)
        outcome = await original_delete(thought_id, *args, **kwargs)  # type: ignore[arg-type]
        deletes.append((thought_id, before, await _counts(db)))
        return outcome

    store.create_thought = create_spy  # type: ignore[method-assign]
    store.delete_thought = delete_spy  # type: ignore[method-assign]

    result = await _dreaming().run_consolidation(store, current_cycle=5)

    rejected = [(rid, exc) for rid, exc in created if exc is not None]
    accepted = [rid for rid, exc in created if exc is None]
    assert len(rejected) == 1
    rejected_id, error = rejected[0]
    assert type(error) is EngravaError
    assert rejected_id in str(error)
    assert len(accepted) == 1
    assert [target for target, _, _ in deletes] == [rejected_id]
    assert deletes[0][1] == deletes[0][2]
    assert result.reflections_created == 1
    assert await _reflections(db) == 1
    assert await audit_count(db) == 0
    assert await _owned_embedding_models(db, accepted[0]) == [CENTROID_MODEL_NAME]
    assert (
        await scalar(
            db,
            "SELECT COUNT(*) FROM edge WHERE from_thought_id = ? "
            "AND edge_type = 'CONSOLIDATED_FROM'",
            accepted[0],
        )
        == 3
    )


async def test_an_auxiliary_veto_is_compensated_and_a_retry_recreates_the_reflection() -> None:
    db = await connect()
    store = _AuxiliaryVetoCore(db, embedding_provider=_BagOfWords(), auto_embed=True)
    try:
        await store.ensure_schema()
        await db.commit()
        await _members(store, [text.replace(MARKER, "") for text in VETOED_CLUSTER], "a")
        await install_veto_trigger(db, audited=True)
        before = await _counts(db)
        deletes: list[str] = []
        original_delete = store.delete_thought

        async def delete_spy(thought_id: str, *args: object, **kwargs: object) -> bool:
            deletes.append(thought_id)
            return await original_delete(thought_id, *args, **kwargs)  # type: ignore[arg-type]

        store.delete_thought = delete_spy  # type: ignore[method-assign]

        first = await _dreaming().run_consolidation(store, current_cycle=5)

        assert first.reflections_created == 0
        [(stored_id, error)] = store.reflection_outcomes
        assert type(error) is EngravaError
        assert deletes == [stored_id]
        assert await _counts(db) == before
        assert await audit_count(db) == 0

        await _members(store, ACCEPTED_CLUSTER, "b")
        second = await _dreaming().run_consolidation(store, current_cycle=6)
        assert second.reflections_created == 1
        assert await _reflections(db) == 1

        # The trigger goes; the adapter keeps inserting its auxiliary thought, which is
        # now accepted, so the skipped cluster's reflection is recreated and kept.
        await db.execute("DROP TRIGGER veto_thought_insert")
        await db.commit()
        store.reflection_outcomes.clear()
        third = await _dreaming().run_consolidation(store, current_cycle=7)

        assert third.reflections_created == 1
        [(retried_id, retried_error)] = store.reflection_outcomes
        assert retried_error is None
        assert retried_id != stored_id
        assert await _reflections(db) == 2
        assert await _owned_embedding_models(db, retried_id) == [CENTROID_MODEL_NAME]
        member_edges = await db.execute(
            "SELECT to_thought_id FROM edge WHERE from_thought_id = ? "
            "AND edge_type = 'CONSOLIDATED_FROM' ORDER BY to_thought_id",
            (retried_id,),
        )
        assert [row[0] for row in await member_edges.fetchall()] == ["a0", "a1", "a2"]
    finally:
        await db.close()
