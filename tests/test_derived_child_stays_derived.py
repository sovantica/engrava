"""A derived child stays derived, with or without its provenance edge.

``derive_existing`` never runs a producer over a source that is itself a derived
record. It used to recognise one by an outgoing ``DERIVED_FROM`` edge only, so a
child persisted with ``DerivedRecord.attach_provenance_edge=False`` looked like an
ordinary source and every backfill ran the producer over it again. A derived
child's id is the content address of its content, so a thought whose id equals
``_derived_thought_id(content)`` is now skipped too, at no query cost. The check
holds for a child as the seam wrote it: after its content is edited the id no
longer matches, and the thought is a source again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    DefaultEngravaHooks,
    DeriveContext,
    DerivedRecord,
    DeriveGates,
    DeriveResult,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.infrastructure.sqlite.engrava_core import _derived_thought_id

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from engrava.domain.models.thought import ThoughtRecord


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    yield conn
    await conn.close()


def _thought(thought_id: str, content: str) -> CoreThoughtRecord:
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence="essence",
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
    )


class _Echo(DefaultEngravaHooks):
    """Derive one child: the source content plus a marker. Records every source it saw."""

    def __init__(self, *, attach_edge: bool) -> None:
        self.attach_edge = attach_edge
        self.seen: list[str] = []

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        self.seen.append(thought.thought_id)
        return [
            DerivedRecord(
                content=f"{thought.content} [d]",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
                attach_provenance_edge=self.attach_edge,
            )
        ]


def _store(db: aiosqlite.Connection, producer: _Echo) -> SqliteEngravaCore:
    """A store whose automatic trigger is off, so only an explicit backfill derives."""
    return SqliteEngravaCore(db, hooks=producer, derive_gates=DeriveGates(enabled=False))


async def _backfilled_child(
    db: aiosqlite.Connection, *, attach_edge: bool
) -> tuple[SqliteEngravaCore, _Echo, str]:
    """Backfill the source once; return the store, the producer and the child's id."""
    producer = _Echo(attach_edge=attach_edge)
    store = _store(db, producer)
    await store.create_thought(_thought("src-1", "X"))
    first = await store.derive_existing("src-1")
    assert first == DeriveResult(thought_id="src-1", created=1, reused=0, skipped=0)
    child_id = _derived_thought_id("X [d]")
    assert await store.get_thought(child_id) is not None
    assert producer.seen == ["src-1"]
    return store, producer, child_id


async def _edge_count(db: aiosqlite.Connection) -> int:
    cursor = await db.execute("SELECT COUNT(*) FROM edge")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


class TestAChildWithoutItsEdge:
    async def test_is_skipped_by_a_backfill(self, db: aiosqlite.Connection) -> None:
        store, producer, child_id = await _backfilled_child(db, attach_edge=False)
        assert await _edge_count(db) == 0

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id, created=0, reused=0, skipped=0)
        assert producer.seen == ["src-1"]
        assert await store.get_thought(_derived_thought_id("X [d] [d]")) is None

    async def test_every_later_backfill_skips_it_too(self, db: aiosqlite.Connection) -> None:
        store, producer, child_id = await _backfilled_child(db, attach_edge=False)

        for _ in range(3):
            assert await store.derive_existing(child_id) == DeriveResult(thought_id=child_id)

        assert producer.seen == ["src-1"]

    async def test_is_derived_as_a_source_after_its_content_is_edited(
        self, db: aiosqlite.Connection
    ) -> None:
        store, producer, child_id = await _backfilled_child(db, attach_edge=False)
        await store.update_thought(child_id, content="edited content")

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id, created=1, reused=0, skipped=0)
        assert producer.seen == ["src-1", child_id]
        assert await store.get_thought(_derived_thought_id("edited content [d]")) is not None

    async def test_an_ordinary_source_is_still_derived(self, db: aiosqlite.Connection) -> None:
        producer = _Echo(attach_edge=False)
        store = _store(db, producer)
        await store.create_thought(_thought("src-2", "plain source"))

        result = await store.derive_existing("src-2")

        assert result == DeriveResult(thought_id="src-2", created=1, reused=0, skipped=0)
        assert producer.seen == ["src-2"]


class TestAChildWithItsEdge:
    async def test_is_still_skipped(self, db: aiosqlite.Connection) -> None:
        store, producer, child_id = await _backfilled_child(db, attach_edge=True)
        assert await _edge_count(db) == 1

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id)
        assert producer.seen == ["src-1"]

    async def test_stays_skipped_after_its_content_is_edited(
        self, db: aiosqlite.Connection
    ) -> None:
        """The edge check stays: an edited child with its edge is still not a source."""
        store, producer, child_id = await _backfilled_child(db, attach_edge=True)
        await store.update_thought(child_id, content="edited content")

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id)
        assert producer.seen == ["src-1"]


class TestTheAutomaticTriggerConsultsNoMarker:
    async def test_an_ordinary_thought_at_a_content_address_is_still_derived_on_store(
        self, db: aiosqlite.Connection
    ) -> None:
        """The skip is the backfill's alone: an on-store write derives from such a thought."""
        producer = _Echo(attach_edge=False)
        store = SqliteEngravaCore(db, hooks=producer, derive_gates=DeriveGates(enabled=True))
        content = "written at its own content address"
        await store.create_thought(_thought(_derived_thought_id(content), content))

        assert producer.seen == [_derived_thought_id(content)]
        assert await store.get_thought(_derived_thought_id(f"{content} [d]")) is not None

    async def test_a_backfill_skips_that_thought(self, db: aiosqlite.Connection) -> None:
        """A thought an application gave its content address on purpose is skipped by backfill."""
        producer = _Echo(attach_edge=False)
        store = _store(db, producer)
        content = "written at its own content address"
        thought_id = _derived_thought_id(content)
        await store.create_thought(_thought(thought_id, content))

        result = await store.derive_existing(thought_id)

        assert result == DeriveResult(thought_id=thought_id)
        assert producer.seen == []
