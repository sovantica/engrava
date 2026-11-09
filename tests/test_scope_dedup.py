"""By-hash deduplication stays inside the candidate's scope.

Identical content in two scopes is two rows: ``get_or_create`` and
``create_thought(deduplicate=True)`` confirm only a row of their own scope,
``bulk_store`` collapses only inside a scope, and ``upsert_by_hash`` updates
only a row of its own scope and never re-tags another scope's row. The absent
``scope`` key and ``null`` are one default scope, and dedup there is ordinary
dedup. A row holding an off-grammar scope, or ``metadata_json`` that is not
valid JSON, is never a match.
"""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava.domain.models.thought import ThoughtRecord

_SAME = "The user prefers concise explanations over verbose ones."


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    s = SqliteEngravaCore(db)
    await s._probe_fts()
    return s


def _thought(
    thought_id: str,
    *,
    scope: object = "<absent>",
    content: str = _SAME,
    essence: str = "essence",
    priority: Priority = Priority.P2,
    extra: dict[str, object] | None = None,
) -> CoreThoughtRecord:
    metadata: dict[str, object] = dict(extra or {})
    if scope != "<absent>":
        metadata["scope"] = scope
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=essence,
        content=content,
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
        source_type=KnowledgeSource.EXPERIENCE,
        metadata=metadata,  # type: ignore[arg-type]
    )


async def _count(db: aiosqlite.Connection) -> int:
    cursor = await db.execute("SELECT COUNT(*) FROM thought")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _stored(db: aiosqlite.Connection, thought_id: str) -> dict[str, object]:
    cursor = await db.execute(
        "SELECT metadata_json, confirmation_count, essence, priority, updated_at, revision "
        "FROM thought WHERE thought_id = ?",
        (thought_id,),
    )
    row = await cursor.fetchone()
    assert row is not None
    return {
        "metadata": json.loads(row[0]),
        "confirmations": row[1],
        "essence": row[2],
        "priority": row[3],
        "updated_at": row[4],
        "revision": row[5],
    }


async def _legacy(db: aiosqlite.Connection, thought_id: str, raw_json: str) -> None:
    await db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (raw_json, thought_id)
    )
    await db.commit()


class TestGetOrCreate:
    async def test_content_stored_in_another_scope_creates_a_row_and_confirms_nothing(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a"))
        before = await _stored(db, "a-1")

        record, created = await store.get_or_create(_thought("b-1", scope="team-b"))

        assert created is True
        assert record.thought_id == "b-1"
        assert await _count(db) == 2
        assert await _stored(db, "a-1") == before
        assert before["confirmations"] == 0

    async def test_the_same_scope_is_a_hit_and_confirms_that_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a"))

        record, created = await store.get_or_create(_thought("a-2", scope="team-a"))

        assert created is False
        assert record.thought_id == "a-1"
        assert (await _stored(db, "a-1"))["confirmations"] == 1
        assert await _count(db) == 1

    async def test_the_default_scope_get_or_create_confirms_the_existing_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("d-1"))

        record, created = await store.get_or_create(_thought("d-2"))

        assert (created, record.thought_id) == (False, "d-1")
        assert (await _stored(db, "d-1"))["confirmations"] == 1

    async def test_an_absent_key_and_null_are_the_one_default_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("d-1"))
        await store.create_thought(
            _thought("d-2", content="other content", scope=None),
        )

        explicit_null, created_null = await store.get_or_create(_thought("d-3", scope=None))
        absent, created_absent = await store.get_or_create(_thought("d-4", content="other content"))

        assert (created_null, explicit_null.thought_id) == (False, "d-1")
        assert (created_absent, absent.thought_id) == (False, "d-2")
        assert await _count(db) == 2

    async def test_a_scoped_candidate_does_not_match_a_default_row_and_the_reverse(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("d-1"))

        scoped, scoped_created = await store.get_or_create(_thought("a-1", scope="team-a"))
        default, default_created = await store.get_or_create(_thought("d-2"))

        assert (scoped_created, scoped.thought_id) == (True, "a-1")
        assert (default_created, default.thought_id) == (False, "d-1")
        assert (await _stored(db, "d-1"))["confirmations"] == 1
        assert (await _stored(db, "a-1"))["confirmations"] == 0

    async def test_each_scope_finds_its_own_row_among_several(
        self, store: SqliteEngravaCore
    ) -> None:
        for thought_id, scope in (("d", "<absent>"), ("a", "team-a"), ("b", "team-b")):
            await store.create_thought(_thought(thought_id, scope=scope))

        for expected, scope in (("b", "team-b"), ("d", "<absent>"), ("a", "team-a")):
            record, created = await store.get_or_create(_thought(f"new-{expected}", scope=scope))
            assert (created, record.thought_id) == (False, expected)

    async def test_a_scope_differing_only_in_case_or_punctuation_is_another_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a"))

        for index, scope in enumerate(["team-b", "team_a", "team.a", "team-a2", "team-"]):
            _, created = await store.get_or_create(_thought(f"x-{index}", scope=scope))
            assert created is True, scope

        assert (await _stored(db, "a-1"))["confirmations"] == 0


class TestCreateThoughtWithDedup:
    async def test_dedup_confirms_only_a_row_of_the_same_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a"))

        other = await store.create_thought(_thought("b-1", scope="team-b"), deduplicate=True)
        same = await store.create_thought(_thought("a-2", scope="team-a"), deduplicate=True)

        assert other.thought_id == "b-1"
        assert same.thought_id == "a-1"
        assert (await _stored(db, "a-1"))["confirmations"] == 1
        assert (await _stored(db, "b-1"))["confirmations"] == 0
        assert await _count(db) == 2

    async def test_dedup_in_the_default_scope_reuses_the_existing_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("d-1"))

        hit = await store.create_thought(_thought("d-2"), deduplicate=True)

        assert hit.thought_id == "d-1"
        assert await _count(db) == 1


class TestBulkStore:
    async def test_dedup_collapses_inside_a_scope_and_never_across_scopes(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        batch = [
            _thought("a-1", scope="team-a"),
            _thought("b-1", scope="team-b"),
            _thought("a-2", scope="team-a"),
            _thought("d-1"),
            _thought("d-2"),
            _thought("b-2", scope="team-b"),
        ]

        persisted = await store.bulk_store(batch, deduplicate=True)

        assert [record.thought_id for record in persisted] == [
            "a-1",
            "b-1",
            "a-1",
            "d-1",
            "d-1",
            "b-1",
        ]
        assert await _count(db) == 3
        assert (await _stored(db, "a-1"))["confirmations"] == 1
        assert (await _stored(db, "b-1"))["confirmations"] == 1
        assert (await _stored(db, "d-1"))["confirmations"] == 1

    async def test_dedup_against_rows_stored_earlier_respects_the_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a"))

        persisted = await store.bulk_store(
            [_thought("b-1", scope="team-b"), _thought("a-2", scope="team-a")], deduplicate=True
        )

        assert [record.thought_id for record in persisted] == ["b-1", "a-1"]
        assert await _count(db) == 2


class TestUpsertByHash:
    async def test_it_never_retags_another_scopes_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(
            _thought("a-1", scope="team-a", essence="a essence", extra={"k": "a"})
        )
        before = await _stored(db, "a-1")

        stored = await store.upsert_by_hash(
            _thought("b-1", scope="team-b", essence="b essence", extra={"k": "b"})
        )

        assert stored.thought_id == "b-1"
        assert await _stored(db, "a-1") == before
        assert (await _stored(db, "b-1"))["metadata"] == {"scope": "team-b", "k": "b"}
        assert await _count(db) == 2

    async def test_it_updates_a_row_of_its_own_scope_in_place(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a", essence="old"))
        await store.create_thought(_thought("b-1", scope="team-b", essence="b old"))

        stored = await store.upsert_by_hash(
            _thought("a-2", scope="team-a", essence="new", priority=Priority.P1)
        )

        assert stored.thought_id == "a-1"
        assert (await _stored(db, "a-1"))["essence"] == "new"
        assert (await _stored(db, "a-1"))["priority"] == Priority.P1.value
        assert (await _stored(db, "b-1"))["essence"] == "b old"
        assert await _count(db) == 2

    async def test_a_default_candidate_leaves_a_scoped_row_alone(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-1", scope="team-a", essence="a essence"))
        before = await _stored(db, "a-1")

        stored = await store.upsert_by_hash(_thought("d-1", essence="default essence"))

        assert stored.thought_id == "d-1"
        assert await _stored(db, "a-1") == before
        assert (await _stored(db, "d-1"))["metadata"] == {}

    async def test_a_scoped_candidate_leaves_a_default_row_alone(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("d-1", essence="default essence"))
        before = await _stored(db, "d-1")

        stored = await store.upsert_by_hash(_thought("a-1", scope="team-a"))

        assert stored.thought_id == "a-1"
        assert await _stored(db, "d-1") == before

    async def test_the_default_scope_upsert_updates_the_matched_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("d-1", essence="old"))

        stored = await store.upsert_by_hash(_thought("d-2", essence="new"))

        assert stored.thought_id == "d-1"
        assert (await _stored(db, "d-1"))["essence"] == "new"
        assert await _count(db) == 1

    async def test_a_scope_change_in_the_candidate_does_not_move_the_matched_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """A matched row is in the candidate's scope, so an upsert keeps its scope."""
        await store.create_thought(_thought("a-1", scope="team-a", extra={"k": 1}))

        await store.upsert_by_hash(_thought("a-2", scope="team-a", extra={"k": 2}))

        assert (await _stored(db, "a-1"))["metadata"] == {"scope": "team-a", "k": 2}


class _Seam(SqliteEngravaCore):
    """A store whose preparation seam rewrites the candidate's scope, or writes a rival row."""

    seam_scope: object = "<keep>"
    rival: CoreThoughtRecord | None = None

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        prepared = await super().prepare_thought_for_insert(thought)
        if self.rival is not None:
            rival, self.rival = self.rival, None
            await self.create_thought(rival)
        if self.seam_scope != "<keep>":
            return prepared.evolve(metadata={**prepared.metadata, "scope": self.seam_scope})
        return prepared


@pytest.fixture
async def seamed(db: aiosqlite.Connection) -> _Seam:
    s = _Seam(db)
    await s._probe_fts()
    return s


class TestTheDecisiveProbeUsesThePreparedScope:
    async def test_get_or_create_looks_up_the_scope_the_seam_left(
        self, seamed: _Seam, db: aiosqlite.Connection
    ) -> None:
        await seamed.create_thought(_thought("b-1", scope="team-b"))
        seamed.seam_scope = "team-b"

        record, created = await seamed.get_or_create(_thought("a-1", scope="team-a"))

        assert (created, record.thought_id) == (False, "b-1")
        assert (await _stored(db, "b-1"))["confirmations"] == 1
        assert await _count(db) == 1

    async def test_upsert_by_hash_looks_up_the_scope_the_seam_left(
        self, seamed: _Seam, db: aiosqlite.Connection
    ) -> None:
        await seamed.create_thought(_thought("b-1", scope="team-b", essence="old"))
        seamed.seam_scope = "team-b"

        stored = await seamed.upsert_by_hash(_thought("a-1", scope="team-a", essence="new"))

        assert stored.thought_id == "b-1"
        assert (await _stored(db, "b-1"))["essence"] == "new"
        assert await _count(db) == 1

    async def test_a_rival_row_of_the_same_scope_that_lands_between_the_probes_is_a_hit(
        self, seamed: _Seam, db: aiosqlite.Connection
    ) -> None:
        seamed.rival = _thought("rival", scope="team-a")

        record, created = await seamed.get_or_create(_thought("a-1", scope="team-a"))

        assert (created, record.thought_id) == (False, "rival")
        assert await _count(db) == 1

    async def test_a_rival_row_of_another_scope_that_lands_between_the_probes_is_not(
        self, seamed: _Seam, db: aiosqlite.Connection
    ) -> None:
        seamed.rival = _thought("rival", scope="team-b")

        record, created = await seamed.get_or_create(_thought("a-1", scope="team-a"))

        assert (created, record.thought_id) == (True, "a-1")
        assert (await _stored(db, "rival"))["confirmations"] == 0
        assert await _count(db) == 2

    async def test_upsert_by_hash_ignores_a_rival_row_of_another_scope(
        self, seamed: _Seam, db: aiosqlite.Connection
    ) -> None:
        seamed.rival = _thought("rival", scope="team-b", essence="rival essence")

        stored = await seamed.upsert_by_hash(_thought("a-1", scope="team-a"))

        assert stored.thought_id == "a-1"
        assert (await _stored(db, "rival"))["essence"] == "rival essence"
        assert await _count(db) == 2


class TestALegacyRowIsNeverAMatch:
    """Rows written before the check, or by raw SQL, whose scope the grammar refuses."""

    @pytest.mark.parametrize(
        "raw",
        [
            '{"scope": 7}',
            '{"scope": 0}',
            '{"scope": true}',
            '{"scope": false}',
            '{"scope": 1.5}',
            '{"scope": {"team": "a"}}',
            '{"scope": {}}',
            '{"scope": []}',
            '{"scope": ["a"]}',
            '{"scope": ""}',
            '{"scope": "A"}',
            '{"scope": "-a"}',
            '{"scope": "a b"}',
            '{"scope": "' + "a" * 65 + '"}',
        ],
    )
    async def test_it_matches_neither_a_default_nor_a_scoped_candidate(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, raw: str
    ) -> None:
        await store.create_thought(_thought("old"))
        await _legacy(db, "old", raw)

        default, default_created = await store.get_or_create(_thought("d-1"))
        scoped, scoped_created = await store.get_or_create(_thought("a-1", scope="team-a"))

        assert (default_created, default.thought_id) == (True, "d-1")
        assert (scoped_created, scoped.thought_id) == (True, "a-1")
        stored = await _stored(db, "old")
        assert stored["confirmations"] == 0
        assert stored["metadata"] == json.loads(raw)

    async def test_the_integer_one_and_true_are_not_a_scope_either(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """SQLite's json_extract returns 1 for both, and neither is a string scope."""
        await store.create_thought(_thought("one", content="c1"))
        await store.create_thought(_thought("yes", content="c2"))
        await _legacy(db, "one", '{"scope": 1}')
        await _legacy(db, "yes", '{"scope": true}')

        _, created_one = await store.get_or_create(_thought("n-1", content="c1", scope="1"))
        _, created_yes = await store.get_or_create(_thought("n-2", content="c2", scope="true"))

        assert (created_one, created_yes) == (True, True)

    async def test_upsert_by_hash_inserts_beside_it_and_leaves_it_as_it_is(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("old", essence="old essence"))
        await _legacy(db, "old", '{"scope": 7}')
        before = await _stored(db, "old")

        stored = await store.upsert_by_hash(_thought("new", extra={"x": "y"}))

        assert stored.thought_id == "new"
        assert await _stored(db, "old") == before
        assert await _count(db) == 2

    async def test_dedup_on_create_inserts_beside_it(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("old"))
        await _legacy(db, "old", '{"scope": "A"}')

        fresh = await store.create_thought(_thought("new"), deduplicate=True)

        assert fresh.thought_id == "new"
        assert (await _stored(db, "old"))["confirmations"] == 0

    @pytest.mark.parametrize("raw", ["{bad", "", "not json", '{"scope": NaN}'])
    async def test_a_row_whose_metadata_is_not_valid_json_is_never_a_match_and_never_aborts(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, raw: str
    ) -> None:
        await store.create_thought(_thought("old"))
        await _legacy(db, "old", raw)

        record, created = await store.get_or_create(_thought("new"))

        assert (created, record.thought_id) == (True, "new")
        cursor = await db.execute("SELECT metadata_json FROM thought WHERE thought_id = 'old'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == raw

    async def test_a_null_scope_row_is_the_default_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("old"))
        await _legacy(db, "old", '{"scope": null}')

        record, created = await store.get_or_create(_thought("new"))

        assert (created, record.thought_id) == (False, "old")


class TestTheLookup:
    def test_the_scope_is_a_required_keyword(self) -> None:
        parameter = inspect.signature(SqliteEngravaCore._get_thought_by_content_hash).parameters[
            "scope"
        ]

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty

    async def test_calling_it_without_a_scope_is_a_type_error(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(TypeError):
            await store._get_thought_by_content_hash("0" * 64)  # type: ignore[call-arg]

    async def test_the_lookup_narrows_by_the_hash_index_first(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        statements: list[str] = []
        await db.set_trace_callback(statements.append)
        try:
            await store.get_or_create(_thought("a-1", scope="team-a"))
        finally:
            await db.set_trace_callback(lambda _statement: None)
        lookups = [s for s in statements if "content_hash" in s and s.lstrip().startswith("SELECT")]
        assert lookups, statements

        cursor = await db.execute(f"EXPLAIN QUERY PLAN {lookups[0]}")
        plan = " ".join(str(row[3]) for row in await cursor.fetchall())

        assert "idx_thought_content_hash" in plan
