"""The scope grammar is checked on every thought write that stores metadata.

A thought's scope is the string at ``metadata["scope"]``. A write that stores a
``scope`` outside ``^[a-z0-9][a-z0-9_.:-]{0,63}$`` is refused with ``ValueError``
and writes nothing; ``null`` and the absent key are the default scope and pass.
The check runs on ``create_thought``, ``remember``, ``get_or_create``,
``upsert_by_hash``, ``bulk_store`` and on ``update_thought`` only when the call
supplies ``metadata``. It does not run on edges, nor on a whole-store restore,
and existing rows are never rewritten.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import aiosqlite
import pytest
from click.testing import CliRunner

from engrava import (
    CoreThoughtRecord,
    DefaultEngravaHooks,
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.cli.main import cli

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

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


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    s = SqliteEngravaCore(db)
    await s._probe_fts()
    return s


def _thought(
    thought_id: str,
    *,
    content: str | None = None,
    metadata: dict[str, object] | None = None,
) -> CoreThoughtRecord:
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=content if content is not None else f"content of {thought_id}",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
        source_type=KnowledgeSource.EXPERIENCE,
        metadata=metadata or {},  # type: ignore[arg-type]
    )


async def _count(db: aiosqlite.Connection, sql: str = "SELECT COUNT(*) FROM thought") -> int:
    cursor = await db.execute(sql)
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _stored_metadata(db: aiosqlite.Connection, thought_id: str) -> dict[str, object]:
    cursor = await db.execute(
        "SELECT metadata_json FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    decoded: dict[str, object] = json.loads(row[0])
    return decoded


async def _legacy_scope(db: aiosqlite.Connection, thought_id: str, raw_json: str) -> None:
    """Write ``raw_json`` as the stored metadata, the way a pre-0.8.0 row came to hold it."""
    await db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (raw_json, thought_id)
    )
    await db.commit()


#: The shapes the grammar newly refuses, with one string per rule it breaks.
REFUSED = [
    pytest.param(7, id="int"),
    pytest.param(0, id="zero"),
    pytest.param(1.5, id="float"),
    pytest.param(True, id="true"),
    pytest.param(False, id="false"),
    pytest.param({}, id="empty-object"),
    pytest.param({"name": "a"}, id="object"),
    pytest.param("", id="empty-string"),
    pytest.param("A", id="uppercase"),
    pytest.param("-a", id="leading-hyphen"),
    pytest.param("_a", id="leading-underscore"),
    pytest.param("a b", id="space"),
    pytest.param("a\n", id="trailing-newline"),
    pytest.param("a" * 65, id="65-chars"),
]

#: Values every write path accepts: the default scope in both spellings, and valid names.
ACCEPTED = [
    pytest.param("a", id="a"),
    pytest.param("team.ops:1", id="dotted-colon"),
    pytest.param("a" * 64, id="64-chars"),
    pytest.param(None, id="null"),
]


async def _via_create(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.create_thought(thought)


async def _via_create_dedup(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.create_thought(thought, deduplicate=True)


async def _via_remember(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.remember(thought.content, metadata=thought.metadata)


async def _via_get_or_create(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.get_or_create(thought)


async def _via_upsert(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.upsert_by_hash(thought)


async def _via_bulk(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.bulk_store([thought])


async def _via_bulk_dedup(store: SqliteEngravaCore, thought: ThoughtRecord) -> None:
    await store.bulk_store([thought], deduplicate=True)


WRITES: dict[str, Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]]] = {
    "create_thought": _via_create,
    "create_thought_dedup": _via_create_dedup,
    "remember": _via_remember,
    "get_or_create": _via_get_or_create,
    "upsert_by_hash": _via_upsert,
    "bulk_store": _via_bulk,
    "bulk_store_dedup": _via_bulk_dedup,
}


@pytest.fixture(params=sorted(WRITES))
def write(
    request: pytest.FixtureRequest,
) -> Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]]:
    return WRITES[request.param]  # type: ignore[no-any-return]


class TestARefusedScopeWritesNothing:
    @pytest.mark.parametrize("scope", REFUSED)
    async def test_every_insert_path_refuses_it(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        write: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]],
        scope: object,
    ) -> None:
        with pytest.raises(ValueError, match="scope"):
            await write(store, _thought("t-bad", metadata={"scope": scope}))

        assert await _count(db) == 0

    @pytest.mark.parametrize("scope", REFUSED)
    async def test_update_thought_refuses_it_and_leaves_the_row_as_it_was(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, scope: object
    ) -> None:
        await store.create_thought(_thought("t-1", metadata={"scope": "a", "keep": 1}))
        before = await store.get_thought("t-1")
        assert before is not None

        with pytest.raises(ValueError, match="scope"):
            await store.update_thought("t-1", metadata={"scope": scope})  # type: ignore[dict-item]

        assert await _stored_metadata(db, "t-1") == {"scope": "a", "keep": 1}
        after = await store.get_thought("t-1")
        assert after is not None
        assert after.model_dump() == before.model_dump()

    @pytest.mark.parametrize("scope", REFUSED)
    async def test_the_message_names_the_value(
        self, store: SqliteEngravaCore, scope: object
    ) -> None:
        with pytest.raises(ValueError, match="scope") as caught:
            await store.create_thought(_thought("t-bad", metadata={"scope": scope}))

        assert repr(scope)[:60] in str(caught.value)

    @pytest.mark.parametrize("scope", REFUSED)
    async def test_nothing_is_journaled_for_a_refused_write(
        self, db: aiosqlite.Connection, scope: object
    ) -> None:
        store = SqliteEngravaCore(db, journal_enabled=True)
        await store._probe_fts()

        with pytest.raises(ValueError, match="scope"):
            await store.create_thought(_thought("t-bad", metadata={"scope": scope}))

        assert await _count(db, "SELECT COUNT(*) FROM journal_entry") == 0


class TestAnAcceptedScope:
    @pytest.mark.parametrize("scope", ACCEPTED)
    async def test_every_insert_path_stores_it_as_given(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        write: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]],
        scope: object,
    ) -> None:
        await write(store, _thought("t-ok", metadata={"scope": scope}))

        assert await _count(db) == 1
        cursor = await db.execute("SELECT metadata_json FROM thought")
        row = await cursor.fetchone()
        assert row is not None
        assert json.loads(row[0]) == {"scope": scope}

    async def test_the_absent_key_passes_on_every_insert_path(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        write: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]],
    ) -> None:
        await write(store, _thought("t-ok", metadata={"other": "x"}))

        cursor = await db.execute("SELECT metadata_json FROM thought")
        row = await cursor.fetchone()
        assert row is not None
        assert json.loads(row[0]) == {"other": "x"}

    @pytest.mark.parametrize("scope", ACCEPTED)
    async def test_update_thought_accepts_it(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, scope: object
    ) -> None:
        await store.create_thought(_thought("t-1"))

        await store.update_thought("t-1", metadata={"scope": scope})  # type: ignore[dict-item]

        assert await _stored_metadata(db, "t-1") == {"scope": scope}

    async def test_only_the_top_level_key_is_the_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("t-1", metadata={"nested": {"scope": 7}, "tags": "A"}))

        assert await _stored_metadata(db, "t-1") == {"nested": {"scope": 7}, "tags": "A"}


class TestAListInMetadataIsStillRefused:
    """Control: a list was refused everywhere in metadata before, and still is."""

    async def test_a_list_valued_scope_is_refused_on_create(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        with pytest.raises(ValueError):
            await store.create_thought(_thought("t-bad", metadata={"scope": ["a"]}))

        assert await _count(db) == 0

    async def test_a_list_valued_scope_is_refused_on_update(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("t-1"))

        with pytest.raises(ValueError):
            await store.update_thought("t-1", metadata={"scope": []})

        assert await _stored_metadata(db, "t-1") == {}


class TestAHitIsCheckedToo:
    """The candidate is validated up front, so a hit refuses a bad scope like a miss does."""

    async def test_get_or_create_refuses_on_a_hit_and_leaves_the_row_alone(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("t-1", content="same"))

        with pytest.raises(ValueError, match="scope"):
            await store.get_or_create(_thought("t-2", content="same", metadata={"scope": 7}))

        stored = await store.get_thought("t-1")
        assert stored is not None
        assert stored.confirmation_count == 0
        assert await _count(db) == 1

    async def test_upsert_by_hash_refuses_on_a_hit_and_leaves_the_row_alone(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("t-1", content="same", metadata={"k": "v"}))

        with pytest.raises(ValueError, match="scope"):
            await store.upsert_by_hash(
                _thought("t-2", content="same", metadata={"scope": "A", "k": "w"})
            )

        assert await _stored_metadata(db, "t-1") == {"k": "v"}

    async def test_create_thought_with_dedup_refuses_on_a_hit_and_leaves_the_row_alone(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(_thought("t-1", content="same"))

        with pytest.raises(ValueError, match="scope"):
            await store.create_thought(
                _thought("t-2", content="same", metadata={"scope": True}), deduplicate=True
            )

        stored = await store.get_thought("t-1")
        assert stored is not None
        assert stored.confirmation_count == 0


class _Scoping(SqliteEngravaCore):
    """A store whose preparation seam rewrites the candidate's scope."""

    scope_after_seam: object = None

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        prepared = await super().prepare_thought_for_insert(thought)
        return prepared.evolve(metadata={**prepared.metadata, "scope": self.scope_after_seam})


class TestTheFinalPreparedMetadataIsChecked:
    """A scope the preparation seam introduces is checked on what it returns."""

    @pytest.mark.parametrize("scope", [7, "A", True, {}, ""])
    async def test_every_insert_path_refuses_a_scope_the_seam_set(
        self,
        db: aiosqlite.Connection,
        write: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[None]],
        scope: object,
    ) -> None:
        seamed = _Scoping(db)
        await seamed._probe_fts()
        seamed.scope_after_seam = scope

        with pytest.raises(ValueError, match="scope"):
            await write(seamed, _thought("t-1"))

        assert await _count(db) == 0

    async def test_a_valid_scope_the_seam_set_is_stored(
        self, db: aiosqlite.Connection, write: Callable[..., Awaitable[None]]
    ) -> None:
        seamed = _Scoping(db)
        await seamed._probe_fts()
        seamed.scope_after_seam = "from.seam"

        await write(seamed, _thought("t-1"))

        cursor = await db.execute("SELECT metadata_json FROM thought")
        row = await cursor.fetchone()
        assert row is not None
        assert json.loads(row[0]) == {"scope": "from.seam"}


class _SeamCounting(SqliteEngravaCore):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.seam_calls = 0

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.seam_calls += 1
        return await super().prepare_thought_for_insert(thought)


class TestTheSeamOnlySeesAValidatedCandidate:
    """A single-record write checks the scope before the preparation seam runs."""

    @pytest.mark.parametrize(
        "path",
        [
            "create_thought",
            "create_thought_dedup",
            "remember",
            "get_or_create",
            "upsert_by_hash",
        ],
    )
    async def test_a_refused_candidate_never_reaches_the_seam(
        self, db: aiosqlite.Connection, path: str
    ) -> None:
        counting = _SeamCounting(db)
        await counting._probe_fts()

        with pytest.raises(ValueError, match="scope"):
            await WRITES[path](counting, _thought("t-bad", metadata={"scope": "A"}))

        assert counting.seam_calls == 0

    async def test_an_accepted_candidate_reaches_it_once(self, db: aiosqlite.Connection) -> None:
        counting = _SeamCounting(db)
        await counting._probe_fts()

        await counting.create_thought(_thought("t-ok", metadata={"scope": "a"}))

        assert counting.seam_calls == 1


class _BadProvenanceSeam(SqliteEngravaCore):
    """A seam that returns a record with both an off-grammar scope and a bad provenance."""

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        prepared = await super().prepare_thought_for_insert(thought)
        return prepared.model_copy(
            update={"metadata": {"scope": "A"}, "provenance": "not a provenance context"}
        )


class TestTheScopeIsCheckedRightAfterTheMetadata:
    """Each path judges the scope beside the metadata shape, ahead of the provenance."""

    @pytest.mark.parametrize("path", sorted(WRITES))
    async def test_a_scope_error_outranks_a_provenance_error_on_the_candidate(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, path: str
    ) -> None:
        candidate = _thought("t-bad", metadata={"scope": "A"}).model_copy(
            update={"provenance": "not a provenance context"}
        )

        with pytest.raises(ValueError, match="scope"):
            await WRITES[path](store, candidate)

        assert await _count(db) == 0

    @pytest.mark.parametrize("path", sorted(WRITES))
    async def test_a_scope_error_outranks_a_provenance_error_on_what_the_seam_returns(
        self, db: aiosqlite.Connection, path: str
    ) -> None:
        seamed = _BadProvenanceSeam(db)
        await seamed._probe_fts()

        with pytest.raises(ValueError, match="scope"):
            await WRITES[path](seamed, _thought("t-bad"))

        assert await _count(db) == 0


class TestBulkStoreKeepsItsContracts:
    async def test_a_bad_scope_rolls_the_whole_batch_back(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        batch = [
            _thought("ok-1", content="one"),
            _thought("ok-2", content="two", metadata={"scope": "a"}),
            _thought("bad", content="three", metadata={"scope": "A"}),
        ]

        with pytest.raises(ValueError, match="scope"):
            await store.bulk_store(batch)

        assert await _count(db) == 0

    async def test_an_earlier_duplicate_id_outranks_a_later_bad_scope(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        batch = [
            _thought("dup", content="one"),
            _thought("dup", content="two"),
            _thought("bad", content="three", metadata={"scope": 7}),
        ]

        with pytest.raises(ValueError, match="already exists"):
            await store.bulk_store(batch)

        assert await _count(db) == 0

    async def test_earlier_items_still_dispatch_on_store_before_a_bad_scope_raises(
        self, db: aiosqlite.Connection
    ) -> None:
        seen: list[str] = []

        class _Recording(DefaultEngravaHooks):
            async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
                seen.append(thought.thought_id)
                return thought

        store = SqliteEngravaCore(db, hooks=_Recording())
        await store._probe_fts()
        batch = [
            _thought("ok-1", content="one"),
            _thought("ok-2", content="two"),
            _thought("bad-3", content="three", metadata={"scope": "A"}),
        ]

        with pytest.raises(ValueError, match="scope"):
            await store.bulk_store(batch)

        assert seen == ["ok-1", "ok-2"]
        assert await _count(db) == 0

    async def test_the_seam_runs_for_the_whole_batch_before_the_check(
        self, db: aiosqlite.Connection
    ) -> None:
        """Validation stays per item in the insert phase, as the other checks are."""
        prepared: list[str] = []

        class _Counting(SqliteEngravaCore):
            async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
                prepared.append(thought.thought_id)
                return await super().prepare_thought_for_insert(thought)

        store = _Counting(db)
        await store._probe_fts()
        batch = [
            _thought("bad-1", content="one", metadata={"scope": 7}),
            _thought("ok-2", content="two"),
        ]

        with pytest.raises(ValueError, match="scope"):
            await store.bulk_store(batch)

        assert prepared == ["bad-1", "ok-2"]

    async def test_inside_a_callers_window_a_bad_scope_raises_at_its_item_like_any_other_error(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """Under a caller's transaction the earlier items stay in it, whatever the error is."""

        async def survivors(bad_metadata: dict[str, object]) -> int:
            async with store.suspend_auto_commit():
                with pytest.raises(ValueError, match=r"metadata|scope"):
                    await store.bulk_store(
                        [
                            _thought("a-ok", content="one"),
                            _thought("a-bad", content="two", metadata=bad_metadata),
                            _thought("a-never", content="three"),
                        ]
                    )
                count = await _count(db)
                await db.rollback()
            return count

        assert await survivors({"scope": 7}) == await survivors({"blob": "x" * 70_000})


class TestALegacyRowIsNotRewritten:
    """A row written before the check keeps an off-grammar scope until a caller repairs it."""

    @pytest.fixture
    async def legacy(self, store: SqliteEngravaCore, db: aiosqlite.Connection) -> str:
        await store.create_thought(_thought("t-old", metadata={"keep": "yes"}))
        await _legacy_scope(db, "t-old", '{"scope": 7, "keep": "yes"}')
        return "t-old"

    async def test_an_update_that_writes_no_metadata_keeps_the_value(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, legacy: str
    ) -> None:
        updated = await store.update_thought(legacy, priority=Priority.P1)

        assert updated.priority is Priority.P1
        assert await _stored_metadata(db, legacy) == {"scope": 7, "keep": "yes"}

    async def test_an_update_of_other_fields_keeps_the_value(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, legacy: str
    ) -> None:
        await store.update_thought(legacy, essence="new essence", pinned=True)

        assert await _stored_metadata(db, legacy) == {"scope": 7, "keep": "yes"}

    async def test_an_update_that_writes_an_invalid_scope_is_refused(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, legacy: str
    ) -> None:
        with pytest.raises(ValueError, match="scope"):
            await store.update_thought(legacy, metadata={"scope": 8})

        assert await _stored_metadata(db, legacy) == {"scope": 7, "keep": "yes"}

    async def test_the_same_invalid_value_written_again_is_refused(
        self, store: SqliteEngravaCore, legacy: str
    ) -> None:
        with pytest.raises(ValueError, match="scope"):
            await store.update_thought(legacy, metadata={"scope": 7, "keep": "yes"})

    async def test_an_update_that_writes_a_valid_scope_repairs_it(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, legacy: str
    ) -> None:
        await store.update_thought(legacy, metadata={"scope": "fixed", "keep": "yes"})

        assert await _stored_metadata(db, legacy) == {"scope": "fixed", "keep": "yes"}

    async def test_an_update_that_drops_the_key_repairs_it(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, legacy: str
    ) -> None:
        await store.update_thought(legacy, metadata={"keep": "yes"})

        assert await _stored_metadata(db, legacy) == {"keep": "yes"}

    async def test_the_orphan_sweep_archives_a_reflection_holding_one(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        reflection = _thought("r-old").evolve(
            thought_type=ThoughtType.REFLECTION,
            source_type=KnowledgeSource.DREAMING,
            source="dreaming:r-old",
        )
        await store.create_thought(reflection)
        await _legacy_scope(db, "r-old", '{"scope": {"team": "a"}}')

        retired = await store.retire_orphan_reflections()

        assert retired == 1
        cursor = await db.execute("SELECT lifecycle_status FROM thought WHERE thought_id = 'r-old'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == LifecycleStatus.ARCHIVED.value
        assert await _stored_metadata(db, "r-old") == {"scope": {"team": "a"}}


class TestEdgesAndRestoresAreExempt:
    async def test_create_edge_accepts_any_scope_in_edge_metadata(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("t-1", content="one"))
        await store.create_thought(_thought("t-2", content="two"))

        edge = await store.create_edge(
            EdgeRecord(
                edge_id="e-1",
                from_thought_id="t-1",
                to_thought_id="t-2",
                edge_type=EdgeType.ASSOCIATED,
                weight=0.5,
                created_cycle=0,
                source=KnowledgeSource.EXPERIENCE,
                metadata={"scope": 7},
            )
        )

        assert edge.metadata == {"scope": 7}
        cursor = await db.execute("SELECT metadata_json FROM edge WHERE edge_id = 'e-1'")
        row = await cursor.fetchone()
        assert row is not None
        assert json.loads(row[0]) == {"scope": 7}

    async def test_update_edge_accepts_any_scope_in_edge_metadata(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("t-1", content="one"))
        await store.create_thought(_thought("t-2", content="two"))
        await store.create_edge(
            EdgeRecord(
                edge_id="e-1",
                from_thought_id="t-1",
                to_thought_id="t-2",
                edge_type=EdgeType.ASSOCIATED,
                weight=0.5,
                created_cycle=0,
                source=KnowledgeSource.EXPERIENCE,
            )
        )

        updated = await store.update_edge("e-1", metadata={"scope": 7})

        assert updated.metadata == {"scope": 7}
        cursor = await db.execute("SELECT metadata_json FROM edge WHERE edge_id = 'e-1'")
        row = await cursor.fetchone()
        assert row is not None
        assert json.loads(row[0]) == {"scope": 7}

    def test_a_cli_restore_puts_back_an_off_grammar_scope_verbatim(self, tmp_path: Path) -> None:
        runner = CliRunner()
        source = tmp_path / "source.db"
        assert runner.invoke(cli, ["--db", str(source), "migrate"]).exit_code == 0

        async def seed() -> None:
            conn = await aiosqlite.connect(str(source))
            conn.row_factory = aiosqlite.Row
            seeded = SqliteEngravaCore(conn)
            await seeded.create_thought(_thought("t-odd", content="odd"))
            await seeded.create_thought(_thought("t-ok", content="ok", metadata={"scope": "a"}))
            await _legacy_scope(conn, "t-odd", '{"scope": {"team": "a"}, "n": 1}')
            await conn.close()

        asyncio.run(seed())
        snapshot = tmp_path / "scopes.jsonl"
        result = runner.invoke(cli, ["--db", str(source), "snapshot", "-o", str(snapshot)])
        assert result.exit_code == 0, result.output

        target = tmp_path / "target.db"
        result = runner.invoke(cli, ["--db", str(target), "restore", "-i", str(snapshot)])
        assert result.exit_code == 0, result.output

        async def read() -> dict[str, str]:
            conn = await aiosqlite.connect(str(target))
            cursor = await conn.execute("SELECT thought_id, metadata_json FROM thought")
            rows = await cursor.fetchall()
            await conn.close()
            return {str(r[0]): str(r[1]) for r in rows}

        restored = asyncio.run(read())
        assert json.loads(restored["t-odd"]) == {"scope": {"team": "a"}, "n": 1}
        assert json.loads(restored["t-ok"]) == {"scope": "a"}


class TestTheUpgradeNoteQuery:
    """The query the upgrade notes give for listing off-grammar scopes agrees with the grammar."""

    _DOCUMENTS: ClassVar[list[str]] = [
        "{}",
        '{"scope": null}',
        '{"scope": "a"}',
        '{"scope": "team.ops:1"}',
        '{"scope": "9x"}',
        '{"scope": "a-b_c"}',
        json.dumps({"scope": "a" * 64}),
        json.dumps({"scope": "a" * 65}),
        '{"scope": ""}',
        '{"scope": "A"}',
        '{"scope": "-a"}',
        '{"scope": "a b"}',
        '{"scope": "a\\n"}',
        '{"scope": "caf\\u00e9"}',
        '{"scope": "a\\u0000b"}',
        '{"scope": "ab\\u0000"}',
        '{"scope": 7}',
        '{"scope": 0}',
        '{"scope": 1.5}',
        '{"scope": true}',
        '{"scope": false}',
        '{"scope": {"a": 1}}',
        '{"scope": {}}',
        '{"scope": ["a"]}',
        '{"nested": {"scope": 7}}',
        json.dumps({"scope\x00": 7, "scope": "b"}),
        json.dumps({"scope\x00": 7}),
        json.dumps({"scope\x00": "a", "scope": "BAD"}),
        json.dumps({"scope\x00x": "a", "scope": "b"}),
        '{"scope": "a", "scope": 7}',
        '{"scope": 7, "scope": "a"}',
        '{"scope": "ab"}\x00xyz',
        "{bad",
        "",
    ]

    @staticmethod
    def _query() -> str:
        text = (Path(__file__).parent.parent / "docs" / "upgrade.md").read_text(encoding="utf-8")
        heading = "a thought write that stores an off-grammar `scope` now raises"
        start = text.index(heading)
        fence = text.index("```sql\n", start) + len("```sql\n")
        return text[fence : text.index("\n```", fence)]

    @pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
    async def test_it_lists_exactly_the_rows_the_grammar_refuses(self, encoding: str) -> None:
        from engrava.domain.scope import scope_key_of_json

        connection = sqlite3.connect(":memory:")
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        connection.execute("CREATE TABLE thought (thought_id TEXT, metadata_json TEXT)")
        connection.executemany(
            "INSERT INTO thought VALUES (?, ?)",
            [(str(index), document) for index, document in enumerate(self._DOCUMENTS)],
        )

        listed = {row[0] for row in connection.execute(self._query())}

        refused = {
            str(index)
            for index, document in enumerate(self._DOCUMENTS)
            if not (key := scope_key_of_json(document)).is_valid and not key.is_malformed
        }
        assert listed == refused, (listed ^ refused, encoding)
        assert len(refused) >= 14
