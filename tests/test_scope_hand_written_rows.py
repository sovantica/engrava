"""Rows written by hand: a repeated metadata key, and text after a NUL byte.

Only hand-written SQL can store either; the store's own writes never do. Two
readers must still agree on such a row:

* **A repeated key.** SQLite's ``json_extract`` (every filter, every by-hash lookup) reads
  the **first** value of a repeated key; Python's decoder keeps the **last**. A stored row
  is therefore decoded first-wins, so a hydrated record, a filter and the scope lookup all
  see one value, and derivation and dedup never disagree about a row's scope.
* **Text after a NUL byte.** SQLite's ``json_valid`` accepts the part before the NUL, but
  the row cannot be decoded. The by-hash lookup skips it, as it skips any malformed row,
  instead of selecting it and failing while the record is built.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    DefaultEngravaHooks,
    DeriveContext,
    DerivedRecord,
    DerivedRecordError,
    DeriveGates,
    DeriveResult,
    EdgeRecord,
    EdgeType,
    FieldOp,
    FieldPredicate,
    KnowledgeSource,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.infrastructure.sqlite.engrava_core import (
    _derived_thought_id,
    _scoped_derived_thought_id,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from engrava.domain.models.thought import ThoughtRecord

_SAME = "Identical content for a dedup lookup."
_NUL = "\x00"


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    yield conn
    await conn.close()


def _thought(
    thought_id: str,
    content: str = _SAME,
    *,
    scope: object = "<absent>",
) -> CoreThoughtRecord:
    metadata: dict[str, object] = {}
    if scope != "<absent>":
        metadata["scope"] = scope
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence="essence",
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
        source_type=KnowledgeSource.EXPERIENCE,
        metadata=metadata,  # type: ignore[arg-type]
    )


async def _raw(db: aiosqlite.Connection, thought_id: str, raw_json: str) -> None:
    """Write ``raw_json`` as the stored metadata, the way hand-written SQL would."""
    await db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (raw_json, thought_id)
    )
    await db.commit()


async def _stored_text(db: aiosqlite.Connection, thought_id: str) -> str:
    cursor = await db.execute(
        "SELECT metadata_json FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row[0])


async def _count(db: aiosqlite.Connection, table: str = "thought") -> int:
    cursor = await db.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _confirmations(db: aiosqlite.Connection, thought_id: str) -> int:
    cursor = await db.execute(
        "SELECT confirmation_count FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _edges(db: aiosqlite.Connection) -> list[tuple[str, str]]:
    cursor = await db.execute("SELECT from_thought_id, to_thought_id FROM edge")
    return sorted((str(r[0]), str(r[1])) for r in await cursor.fetchall())


def _eq(key: str, value: object) -> MetadataFilter:
    return MetadataFilter([FieldPredicate(f"$.{key}", FieldOp.EQ, value)])  # type: ignore[arg-type]


class TestARepeatedKeyIsReadFirstWins:
    async def test_get_thought_returns_the_first_value(self, db: aiosqlite.Connection) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-1"))
        await _raw(db, "t-1", '{"k": "first", "k": "second", "other": 1}')

        record = await store.get_thought("t-1")

        assert record is not None
        assert record.metadata == {"k": "first", "other": 1}

    async def test_a_nested_object_is_read_first_wins_too(self, db: aiosqlite.Connection) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-1"))
        await _raw(db, "t-1", '{"n": {"x": 1, "x": 2}, "n": {"x": 3}}')

        record = await store.get_thought("t-1")

        assert record is not None
        assert record.metadata == {"n": {"x": 1}}

    async def test_a_metadata_filter_and_the_hydrated_record_agree(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-1"))
        await _raw(db, "t-1", '{"k": "first", "k": "second"}')

        first = await store.list_thoughts(filters=_eq("k", "first"))
        second = await store.list_thoughts(filters=_eq("k", "second"))

        assert [r.thought_id for r in first] == ["t-1"]
        assert first[0].metadata["k"] == "first"
        assert second == []
        assert await store.count_thoughts(filters=_eq("k", "first")) == 1
        assert await store.count_thoughts(filters=_eq("k", "second")) == 0

    async def test_a_row_without_a_repeat_decodes_as_python_decodes_it(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        metadata = {"a": 1, "b": {"c": {"z": 0}, "d": None}, "e": "text", "f": 1.5, "g": True}
        await store.create_thought(_thought("t-1"))
        await _raw(db, "t-1", json.dumps(metadata))

        record = await store.get_thought("t-1")

        assert record is not None
        assert record.metadata == metadata

    async def test_an_update_of_other_fields_leaves_the_stored_text_alone(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-1"))
        raw = '{"k": "first", "k": "second"}'
        await _raw(db, "t-1", raw)

        await store.update_thought("t-1", priority=Priority.P1)

        assert await _stored_text(db, "t-1") == raw

    async def test_edge_metadata_is_read_first_wins_through_get_and_filter(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("t-a", "one"))
        await store.create_thought(_thought("t-b", "two"))
        await store.create_edge(
            EdgeRecord(
                edge_id="e-1",
                from_thought_id="t-a",
                to_thought_id="t-b",
                edge_type=EdgeType.ASSOCIATED,
                weight=0.5,
                created_cycle=0,
                source=KnowledgeSource.EXPERIENCE,
            )
        )
        await db.execute(
            "UPDATE edge SET metadata_json = ? WHERE edge_id = 'e-1'",
            ('{"k": 1, "k": 2}',),
        )
        await db.commit()

        listed = await store.list_edges(filters=_eq("k", 1))
        missed = await store.list_edges(filters=_eq("k", 2))

        assert [e.edge_id for e in listed] == ["e-1"]
        assert listed[0].metadata == {"k": 1}
        assert missed == []


class _Echo(DefaultEngravaHooks):
    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=f"{thought.content} [d]",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
            )
        ]


def _deriving(db: aiosqlite.Connection, *, on_error: str = "raise") -> SqliteEngravaCore:
    return SqliteEngravaCore(
        db,
        hooks=_Echo(),
        derive_gates=DeriveGates(enabled=False, on_error=on_error),  # type: ignore[arg-type]
    )


class TestDerivationFromARepeatedScopeKey:
    async def test_the_child_takes_the_first_scope_and_its_edge_joins_one_scope(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _deriving(db)
        await store.create_thought(_thought("src", "X"))
        await _raw(db, "src", '{"scope": "a", "scope": "b"}')

        result = await store.derive_existing("src")

        child = _scoped_derived_thought_id("a", "X [d]")
        assert result == DeriveResult(thought_id="src", created=1, reused=0, skipped=0)
        assert json.loads(await _stored_text(db, child)) == {"scope": "a"}
        assert await _edges(db) == [(child, "src")]
        cursor = await db.execute(
            "SELECT COUNT(*) FROM thought WHERE thought_id = ?",
            (_scoped_derived_thought_id("b", "X [d]"),),
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0

    async def test_an_off_grammar_first_value_is_refused(self, db: aiosqlite.Connection) -> None:
        store = _deriving(db)
        await store.create_thought(_thought("src", "X"))
        await _raw(db, "src", '{"scope": 7, "scope": "a"}')

        with pytest.raises(DerivedRecordError, match="grammar"):
            await store.derive_existing("src")

        assert await _count(db) == 1
        assert await _edges(db) == []

    async def test_a_valid_first_value_is_accepted_whatever_follows(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _deriving(db)
        await store.create_thought(_thought("src", "X"))
        await _raw(db, "src", '{"scope": "a", "scope": 7}')

        result = await store.derive_existing("src")

        assert result.created == 1
        assert await _edges(db) == [(_scoped_derived_thought_id("a", "X [d]"), "src")]

    async def test_a_scoped_child_with_a_repeated_key_is_still_recognised(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _deriving(db)
        child_id = _scoped_derived_thought_id("a", "X [d]")
        await store.create_thought(_thought(child_id, "X [d]"))
        await _raw(db, child_id, '{"scope": "a", "scope": "b"}')

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id)
        assert await _count(db) == 1

    async def test_a_default_scope_source_with_a_repeated_null_is_the_default_scope(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _deriving(db)
        await store.create_thought(_thought("src", "X"))
        await _raw(db, "src", '{"scope": null, "scope": "b"}')

        await store.derive_existing("src")

        assert await _stored_text(db, _derived_thought_id("X [d]")) == "{}"


class TestDedupOnARepeatedScopeKey:
    async def test_a_hit_from_the_first_scope_returns_a_record_in_that_scope(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("old"))
        await _raw(db, "old", '{"scope": "a", "scope": "b"}')

        record, created = await store.get_or_create(_thought("new", scope="a"))

        assert (created, record.thought_id) == (False, "old")
        assert record.metadata["scope"] == "a"
        assert await _confirmations(db, "old") == 1

    async def test_a_candidate_in_the_last_scope_is_not_a_hit(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("old"))
        await _raw(db, "old", '{"scope": "a", "scope": "b"}')

        record, created = await store.get_or_create(_thought("new", scope="b"))

        assert (created, record.thought_id) == (True, "new")
        assert await _confirmations(db, "old") == 0

    async def test_dedup_on_create_returns_a_record_in_the_first_scope(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("old"))
        await _raw(db, "old", '{"scope": "a", "scope": "b"}')

        record = await store.create_thought(_thought("new", scope="a"), deduplicate=True)

        assert record.thought_id == "old"
        assert record.metadata["scope"] == "a"

    async def test_an_upsert_that_changes_nothing_leaves_the_stored_text_alone(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("old"))
        raw = '{"scope": "a", "scope": "b"}'
        await _raw(db, "old", raw)

        stored = await store.upsert_by_hash(_thought("new", scope="a"))

        assert stored.thought_id == "old"
        assert stored.metadata["scope"] == "a"
        assert await _stored_text(db, "old") == raw


async def _via_get_or_create(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.get_or_create(thought)


async def _via_upsert(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.upsert_by_hash(thought)


async def _via_create_dedup(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.create_thought(thought, deduplicate=True)


async def _via_bulk_dedup(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.bulk_store([thought], deduplicate=True)


_PATHS: dict[str, Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]]] = {
    "get_or_create": _via_get_or_create,
    "upsert_by_hash": _via_upsert,
    "create_thought_dedup": _via_create_dedup,
    "bulk_store_dedup": _via_bulk_dedup,
}


class TestARowWithTextAfterANulByte:
    """SQLite calls it valid JSON and reads the scope before the NUL; it cannot be decoded."""

    @pytest.mark.parametrize("path", sorted(_PATHS))
    @pytest.mark.parametrize(
        ("scope", "raw"),
        [
            ("<absent>", "{}" + _NUL + "garbage"),
            ("a", '{"scope": "a"}' + _NUL + "garbage"),
            ("<absent>", "{}" + _NUL),
            ("a", '{"scope": "a"}' + _NUL),
            ("a", '{"scope": "a"}' + _NUL + '{"scope": "a"}'),
        ],
        ids=[
            "default-garbage",
            "named-garbage",
            "default-trailing",
            "named-trailing",
            "named-twice",
        ],
    )
    async def test_every_by_hash_path_skips_it_and_inserts(
        self,
        db: aiosqlite.Connection,
        path: str,
        scope: str,
        raw: str,
    ) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("old"))
        await _raw(db, "old", raw)
        sqlite_says = await db.execute("SELECT json_valid(metadata_json) FROM thought")
        valid_row = await sqlite_says.fetchone()
        assert valid_row is not None
        assert valid_row[0] == 1  # the premise: SQLite does not call it malformed

        await _PATHS[path](store, _thought("new", scope=scope))

        assert await _count(db) == 2
        assert await _confirmations(db, "old") == 0
        assert await _stored_text(db, "old") == raw
        assert await _stored_text(db, "new") == ("{}" if scope == "<absent>" else '{"scope": "a"}')

    async def test_a_valid_row_beside_it_is_still_the_match(self, db: aiosqlite.Connection) -> None:
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("bad"))
        await _raw(db, "bad", '{"scope": "a"}' + _NUL + "garbage")
        await store.create_thought(_thought("good", scope="a"))

        record, created = await store.get_or_create(_thought("new", scope="a"))

        assert (created, record.thought_id) == (False, "good")

    async def test_an_escaped_nul_inside_a_string_is_ordinary_valid_json(
        self, db: aiosqlite.Connection
    ) -> None:
        """The text has no NUL byte: the scope is off-grammar, so it is skipped as a scope."""
        store = SqliteEngravaCore(db)
        await store.create_thought(_thought("old"))
        await _raw(db, "old", '{"scope": "a\\u0000b"}')

        record, created = await store.get_or_create(_thought("new", scope="a"))

        assert (created, record.thought_id) == (True, "new")
        loaded = await store.get_thought("old")
        assert loaded is not None
        assert loaded.metadata == {"scope": "a\x00b"}
