"""Identical segments: one record each, one stored child per distinct content.

``StructuralSplitProducer.derive_records`` returns one record per segment,
byte-identical segments included. Derived children are content-addressed, so the
store keeps one child per distinct segment content: it is the child stored first,
carrying that occurrence's span (which may come from another source, because a
child's identity is global), ``segment_index`` on stored children may not be
dense, and a first backfill can report reused children. The producer's docs say
so, and these tests pin the behaviour they describe.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    DeriveGates,
    DeriveResult,
    LifecycleStatus,
    Priority,
    SplitMode,
    SqliteEngravaCore,
    StructuralSplitProducer,
    ThoughtType,
)
from engrava.extensions import structural_split

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    yield conn
    await conn.close()


def _source(thought_id: str, content: str) -> CoreThoughtRecord:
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


def _producer() -> StructuralSplitProducer:
    """Three-character windows with no overlap: 'abcabcabcxyz' repeats 'abc' three times."""
    return StructuralSplitProducer(
        split_mode=SplitMode.FIXED_WINDOW, window_size=3, window_unit="char"
    )


def _store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    return SqliteEngravaCore(db, hooks=_producer(), derive_gates=DeriveGates(enabled=False))


async def _children(
    db: aiosqlite.Connection, *, excluding: str
) -> list[tuple[str, dict[str, object]]]:
    cursor = await db.execute(
        "SELECT content, metadata_json FROM thought WHERE thought_id != ? ORDER BY content",
        (excluding,),
    )
    return [(row["content"], json.loads(row["metadata_json"])) for row in await cursor.fetchall()]


class TestRecordsReturned:
    async def test_derive_records_returns_one_record_per_segment_duplicates_included(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db)
        await store.create_thought(_source("s1", "abcabcabcxyz"))
        source = await store.get_thought("s1")
        assert source is not None

        records = await _producer().derive_records(source, None)  # type: ignore[arg-type]

        assert [r.content for r in records] == ["abc", "abc", "abc", "xyz"]
        assert [r.metadata["segment_index"] for r in records] == [0, 1, 2, 3]


class TestChildrenStored:
    async def test_one_child_per_distinct_content_with_a_sparse_segment_index(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db)
        await store.create_thought(_source("s1", "abcabcabcxyz"))

        result = await store.derive_existing("s1")

        assert result == DeriveResult(thought_id="s1", created=2, reused=2, skipped=0)
        children = await _children(db, excluding="s1")
        assert [content for content, _ in children] == ["abc", "xyz"]
        assert [meta["segment_index"] for _, meta in children] == [0, 3]
        abc_meta = children[0][1]
        assert (abc_meta["char_start"], abc_meta["char_end"]) == (0, 3)

    async def test_a_child_stored_by_another_source_keeps_that_sources_span(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db)
        await store.create_thought(_source("s1", "abcabcabcxyz"))
        await store.derive_existing("s1")
        await store.create_thought(_source("s2", "defabc"))

        result = await store.derive_existing("s2")

        # 'abc' is the second window of s2, but its child was stored from s1 first.
        assert result == DeriveResult(thought_id="s2", created=1, reused=1, skipped=0)
        cursor = await db.execute("SELECT metadata_json FROM thought WHERE content = 'abc'")
        rows = await cursor.fetchall()
        assert len(rows) == 1
        meta = json.loads(rows[0]["metadata_json"])
        assert (meta["segment_index"], meta["char_start"], meta["char_end"]) == (0, 0, 3)

    async def test_control_distinct_segments_give_one_child_each_and_a_dense_index(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db)
        await store.create_thought(_source("s3", "abcdefghi"))

        result = await store.derive_existing("s3")

        assert result == DeriveResult(thought_id="s3", created=3, reused=0, skipped=0)
        children = await _children(db, excluding="s3")
        assert sorted(meta["segment_index"] for _, meta in children) == [0, 1, 2]  # type: ignore[type-var]


class TestTheDocsSayWhatTheCodeDoes:
    def test_the_producer_docstrings_state_the_distinct_content_rule(self) -> None:
        module_doc = structural_split.__doc__ or ""
        class_doc = StructuralSplitProducer.__doc__ or ""
        method_doc = StructuralSplitProducer.derive_records.__doc__ or ""

        for doc in (module_doc, class_doc, method_doc):
            assert "distinct" in doc
        assert "one child thought per segment" not in module_doc
        assert "one child thought per structural segment" not in class_doc
        assert "derive one child each" not in method_doc
        assert "segment_index" in class_doc

    def test_the_guide_distinguishes_records_returned_from_children_stored(self) -> None:
        guide = (_REPO / "docs" / "extension-hooks.md").read_text(encoding="utf-8")

        assert "Records returned versus children stored" in guide
        assert "one record per segment" in guide
        assert "distinct* segment content" in guide
