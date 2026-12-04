"""The counters that tell whether the sqlite-vec index is current.

``embedding_generation`` counts every insert, update and delete on ``embedding`` (triggers);
``vector_index_generation`` counts the changes the sqlite-vec backend mirrored. These tests
pin the counting rules, the mirroring of every carrier a delete removes, and the migration.
"""

from __future__ import annotations

from importlib import resources
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava.config import HygienePolicyConfig
from engrava.domain.enums import LifecycleStatus
from engrava.domain.exceptions import VectorDimensionMismatchError
from engrava.infrastructure.sqlite import engrava_core as core_module
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from engrava.infrastructure.sqlite.extension_migrations import _split_sql_statements
from tests._vector_index_support import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    MODEL,
    THRESHOLD,
    embedding_rowids,
    generations,
    needs_sqlite_vec,
    open_core,
    store_vectors,
    thought,
    vec_rowids,
)
from tests.test_migration_upgrade_chains import _bootstrap_core_at_version

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

_PAST = "2020-01-01T00:00:00+00:00"

pytestmark = pytest.mark.integration


async def _delta(
    store: SqliteEngravaCore, action: Callable[[], Awaitable[object]]
) -> tuple[int, int]:
    """Run *action* and return how far each counter moved."""
    before_e, before_v = await generations(store._db)
    await action()
    after_e, after_v = await generations(store._db)
    assert before_e is not None
    assert before_v is not None
    assert after_e is not None
    assert after_v is not None
    return after_e - before_e, after_v - before_v


@pytest.fixture
async def plain(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store without a vector backend: nothing mirrors, only the triggers count."""
    store = await open_core(tmp_path / "plain.db", backend="numpy")
    try:
        yield store
    finally:
        await store.close()


@pytest.fixture
async def mirrored(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store whose sqlite-vec backend mirrors every change it makes."""
    store = await open_core(tmp_path / "mirrored.db", backend="sqlite-vec")
    try:
        yield store
    finally:
        await store.close()


class TestTheTriggersCountEveryEvent:
    """``embedding_generation`` rises by one per trigger event, however the change is made."""

    @pytest.mark.parametrize("recursive", [False, True], ids=["recursive-off", "recursive-on"])
    async def test_each_kind_of_change_counts_once(
        self, plain: SqliteEngravaCore, recursive: bool
    ) -> None:
        db = plain._db
        await db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
        await plain.create_thought(thought("t1"))
        await plain.create_thought(thought("t2"))

        async def raw(sql: str, *params: object) -> None:
            await db.execute(sql, params)

        insert = (
            "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension, "
            "vector_blob, created_at) VALUES (?, 'THOUGHT', ?, 'm', 3, "
            "x'000000000000000000000000', '2026-01-01T00:00:00+00:00')"
        )

        async def e_delta(action: Callable[[], Awaitable[object]]) -> int:
            before, _ = await generations(db)
            await action()
            after, _ = await generations(db)
            assert before is not None
            assert after is not None
            return after - before

        assert await e_delta(lambda: plain.store_embedding("t1", AXIS_X, model_name=MODEL)) == 1
        # The same embedding id is an UPDATE of the row, one event.
        assert await e_delta(lambda: plain.store_embedding("t1", AXIS_Y, model_name=MODEL)) == 1
        # A no-op UPDATE still fires the trigger.
        assert await e_delta(lambda: raw("UPDATE embedding SET model_name = model_name")) == 1
        assert await e_delta(lambda: raw(insert, "raw-1", "t2")) == 1
        # INSERT OR REPLACE of an existing row: the insert trigger only, unless recursive
        # triggers are on, when the replaced row's delete trigger fires too.
        expected_replace = 2 if recursive else 1
        assert await e_delta(
            lambda: raw(insert.replace("INSERT", "INSERT OR REPLACE", 1), "raw-1", "t2")
        ) == (expected_replace)
        assert await e_delta(lambda: raw("DELETE FROM embedding WHERE embedding_id = 'raw-1'")) == 1
        # A statement that deletes several rows counts each of them.
        await raw(insert, "raw-2", "t2")
        await raw(insert, "raw-3", "t2")
        assert await e_delta(lambda: raw("DELETE FROM embedding WHERE owner_id = 't2'")) == 2

    @pytest.mark.parametrize("recursive", [False, True], ids=["recursive-off", "recursive-on"])
    async def test_a_cascade_counts_every_row_it_deletes(
        self, plain: SqliteEngravaCore, recursive: bool
    ) -> None:
        db = plain._db
        await db.execute(f"PRAGMA recursive_triggers={'ON' if recursive else 'OFF'}")
        await plain.create_thought(thought("t1"))
        for embedding_id, vector in (("a", AXIS_X), ("b", AXIS_Y)):
            await plain.store_embedding("t1", vector, model_name=MODEL, embedding_id=embedding_id)
        assert len(await embedding_rowids(db)) == 2

        # The foreign-key cascade removes both rows.
        await db.execute("DELETE FROM thought WHERE thought_id = 't1'")
        e_after, _ = await generations(db)

        assert await embedding_rowids(db) == []
        assert e_after == 4  # two stores, two cascaded deletes

    async def test_a_numpy_write_moves_only_the_change_count(
        self, plain: SqliteEngravaCore
    ) -> None:
        await plain.create_thought(thought("t1"))

        e_moved, v_moved = await _delta(
            plain, lambda: plain.store_embedding("t1", AXIS_X, model_name=MODEL)
        )

        assert (e_moved, v_moved) == (1, 0)

    async def test_a_new_database_starts_with_the_counters_seeded(
        self, plain: SqliteEngravaCore
    ) -> None:
        assert await generations(plain._db) == (0, -1)


@needs_sqlite_vec
class TestTheBackendCountsWhatItMirrors:
    """``vector_index_generation`` rises by exactly one per change the backend mirrored."""

    async def test_a_store_and_a_re_embed_each_count_once(
        self, mirrored: SqliteEngravaCore
    ) -> None:
        await mirrored.create_thought(thought("t1"))

        first = await _delta(
            mirrored, lambda: mirrored.store_embedding("t1", AXIS_X, model_name=MODEL)
        )
        again = await _delta(
            mirrored, lambda: mirrored.store_embedding("t1", AXIS_Y, model_name=MODEL)
        )

        assert first == (1, 1)
        assert again == (1, 1)
        assert await vec_rowids(mirrored._db) == await embedding_rowids(mirrored._db)

    async def test_the_counts_stay_level_through_a_whole_session(
        self, mirrored: SqliteEngravaCore
    ) -> None:
        e_start, v_start = await generations(mirrored._db)
        assert e_start is not None
        assert v_start is not None
        for index, vector in enumerate((AXIS_X, AXIS_Y, AXIS_Z)):
            await mirrored.create_thought(thought(f"t{index}"))
            await mirrored.store_embedding(f"t{index}", vector, model_name=MODEL)
        await mirrored.store_embedding("t0", AXIS_Z, model_name=MODEL)
        await mirrored.store_embedding(
            "t1", AXIS_X, model_name=MODEL, embedding_id="second-carrier"
        )
        await mirrored.delete_thought("t2")
        await mirrored.delete_thought("t1")

        e_end, v_end = await generations(mirrored._db)
        assert e_end is not None
        assert v_end is not None
        assert e_end - e_start == v_end - v_start
        assert await vec_rowids(mirrored._db) == await embedding_rowids(mirrored._db)

    async def test_a_residue_purge_counts_each_row_it_removes(
        self, mirrored: SqliteEngravaCore
    ) -> None:
        """Rows an older delete left behind are purged when the id is created again."""
        await mirrored.create_thought(thought("reused"))
        for embedding_id in ("a", "b"):
            await mirrored.store_embedding(
                "reused", AXIS_X, model_name=MODEL, embedding_id=embedding_id
            )
        await mirrored._db.commit()
        await mirrored._db.execute("PRAGMA foreign_keys=OFF")
        await mirrored._db.execute("DELETE FROM thought WHERE thought_id = 'reused'")
        await mirrored._db.commit()
        await mirrored._db.execute("PRAGMA foreign_keys=ON")
        assert len(await embedding_rowids(mirrored._db)) == 2

        moved = await _delta(mirrored, lambda: mirrored.create_thought(thought("reused")))

        assert moved == (2, 2)
        assert await embedding_rowids(mirrored._db) == []
        assert await vec_rowids(mirrored._db) == []

    async def test_bulk_store_counts_each_residue_row_it_purges(
        self, mirrored: SqliteEngravaCore
    ) -> None:
        await mirrored.create_thought(thought("reused"))
        await mirrored.store_embedding("reused", AXIS_X, model_name=MODEL)
        await mirrored._db.commit()
        await mirrored._db.execute("PRAGMA foreign_keys=OFF")
        await mirrored._db.execute("DELETE FROM thought WHERE thought_id = 'reused'")
        await mirrored._db.commit()
        await mirrored._db.execute("PRAGMA foreign_keys=ON")

        moved = await _delta(
            mirrored, lambda: mirrored.bulk_store([thought("reused"), thought("fresh")])
        )

        assert moved == (1, 1)
        assert await vec_rowids(mirrored._db) == await embedding_rowids(mirrored._db) == []

    async def test_a_rejected_vector_counts_nothing(self, mirrored: SqliteEngravaCore) -> None:
        """A write that fails is unwound with its mirror, and its count with them."""
        await mirrored.create_thought(thought("t1"))
        before = await generations(mirrored._db)

        with pytest.raises(VectorDimensionMismatchError):
            await mirrored.store_embedding("t1", [1.0, 0.0], model_name=MODEL)

        assert await generations(mirrored._db) == before
        assert await embedding_rowids(mirrored._db) == []


async def _two_carriers(store: SqliteEngravaCore, thought_id: str, **overrides: object) -> None:
    """Create a thought that owns two ``embedding`` rows, each mirrored in the index."""
    await store.create_thought(thought(thought_id, **overrides))
    for embedding_id, vector in (("first", AXIS_X), ("second", AXIS_Y)):
        await store.store_embedding(
            thought_id, vector, model_name=MODEL, embedding_id=f"{thought_id}-{embedding_id}"
        )
    await store._db.commit()
    assert len(await embedding_rowids(store._db)) == 2
    assert await vec_rowids(store._db) == await embedding_rowids(store._db)


@needs_sqlite_vec
class TestEveryCarrierOfAThoughtIsMirroredOnDelete:
    """A thought with two ``embedding`` rows loses both vectors in the unit that deletes it."""

    async def test_delete_thought(self, mirrored: SqliteEngravaCore) -> None:
        await _two_carriers(mirrored, "multi")

        moved = await _delta(mirrored, lambda: mirrored.delete_thought("multi"))

        assert await vec_rowids(mirrored._db) == []
        assert moved == (2, 2)

    async def test_ttl_cleanup(self, tmp_path: Path) -> None:
        store = await open_core(tmp_path / "ttl.db", ttl_strategy="delete")
        try:
            await _two_carriers(store, "multi", expires_at=_PAST)

            moved = await _delta(store, store.cleanup_expired)

            assert await store.get_thought("multi") is None
            assert await vec_rowids(store._db) == []
            assert moved == (2, 2)
        finally:
            await store.close()

    async def test_hygiene_purge(self, tmp_path: Path) -> None:
        policy = HygienePolicyConfig(
            enabled=True,
            eviction_threshold=0.0,
            auto_gc_enabled=True,
            gc_min_archive_age_cycles=0,
            gc_restore_window_seconds=0,
        )
        store = await open_core(tmp_path / "gc.db", hygiene_policy=policy)
        try:
            await _two_carriers(store, "multi", lifecycle_status=LifecycleStatus.ACTIVE)
            await store.update_thought(
                "multi", lifecycle_status=LifecycleStatus.ARCHIVED, archived_at_cycle=0
            )

            moved = await _delta(store, lambda: store.run_hygiene(current_cycle=1000))

            assert await store.get_thought("multi") is None
            assert await vec_rowids(store._db) == []
            assert moved == (2, 2)
        finally:
            await store.close()

    async def test_a_delete_that_vetoes_itself_mirrors_nothing(
        self, mirrored: SqliteEngravaCore
    ) -> None:
        """Only a delete that happened is mirrored: the other thought keeps both vectors."""
        await _two_carriers(mirrored, "multi")
        await mirrored.create_thought(thought("other"))
        await mirrored.store_embedding("other", AXIS_Z, model_name=MODEL)

        moved = await _delta(mirrored, lambda: mirrored.delete_thought("absent"))

        assert moved == (0, 0)
        assert len(await vec_rowids(mirrored._db)) == 3


class TestAFreshBootstrapInstallsTheCounters:
    """The bootstrap runs the script statement by statement in one write transaction."""

    async def test_exactly_the_three_triggers_and_both_seeds(self, tmp_path: Path) -> None:
        store = await open_core(tmp_path / "fresh.db", backend="numpy")
        try:
            cursor = await store._db.execute(
                "SELECT name, tbl_name, sql FROM sqlite_master "
                "WHERE type = 'trigger' AND name LIKE 'embedding_generation_%' ORDER BY name"
            )
            triggers = [
                (row[0], row[1], " ".join(str(row[2]).split())) for row in await cursor.fetchall()
            ]
            assert [(name, table) for name, table, _ in triggers] == [
                ("embedding_generation_delete", "embedding"),
                ("embedding_generation_insert", "embedding"),
                ("embedding_generation_update", "embedding"),
            ]
            for name, _, sql in triggers:
                event = name.rsplit("_", 1)[1].upper()
                # Counted before the change, and the whole body survives the whitespace split.
                assert f"BEFORE {event} ON embedding BEGIN" in sql
                assert sql.endswith("END")
            assert await generations(store._db) == (0, -1)
        finally:
            await store.close()

    def test_the_split_keeps_each_trigger_whole(self) -> None:
        schema = (
            resources.files("engrava.infrastructure.sqlite")
            .joinpath("schema_core.sql")
            .read_text(encoding="utf-8")
        )
        statements = [
            statement
            for statement in _split_sql_statements(schema)
            if "TRIGGER IF NOT EXISTS embedding_generation_" in statement
        ]
        assert len(statements) == 3
        for statement in statements:
            assert statement.rstrip().endswith("END;")
            assert statement.count("UPDATE _metadata") == 1


class TestTheMigrationInstallsTheCounters:
    """A core-21 database is migrated to core-22 with the triggers and not-current counters."""

    @staticmethod
    async def _migrated(seed: int) -> AsyncIterator[aiosqlite.Connection]:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        try:
            await _bootstrap_core_at_version(conn, seed)
            await SqliteEngravaCore(conn).ensure_schema()
            yield conn
        finally:
            await conn.close()

    @pytest.mark.parametrize("seed", [5, 12, 21])
    async def test_the_triggers_exist_and_the_counters_are_seeded(self, seed: int) -> None:
        async for conn in self._migrated(seed):
            cursor = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger' "
                "AND name LIKE 'embedding_generation_%' ORDER BY name"
            )
            names = [row[0] for row in await cursor.fetchall()]

            assert names == [
                "embedding_generation_delete",
                "embedding_generation_insert",
                "embedding_generation_update",
            ]
            assert await generations(conn) == (0, -1)

    async def test_a_value_already_there_is_kept(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        try:
            await _bootstrap_core_at_version(conn, 21)
            await conn.execute(
                "INSERT INTO _metadata (key, value) VALUES ('embedding_generation', '7')"
            )
            await conn.commit()

            await SqliteEngravaCore(conn).ensure_schema()

            assert await generations(conn) == (7, -1)
        finally:
            await conn.close()

    async def test_the_triggers_count_after_the_migration(self) -> None:
        async for conn in self._migrated(21):
            await conn.execute(
                "INSERT INTO thought (thought_id, thought_type, essence, content, priority) "
                "VALUES ('t1', 'OBSERVATION', 'e', 'c', 'P3')"
            )
            await conn.execute(
                "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
                "dimension, vector_blob, created_at) "
                "VALUES ('x', 'THOUGHT', 't1', 'm', 1, x'00000000', '2026-01-01T00:00:00+00:00')"
            )

            assert await generations(conn) == (1, -1)


@needs_sqlite_vec
class TestACarrierThatOutlivesTheDelete:
    """A carrier a user trigger moved to another thought stays in the table and the index."""

    async def test_its_vector_is_neither_purged_nor_counted(self, tmp_path: Path) -> None:
        path = tmp_path / "moved.db"
        store = await open_core(path)
        try:
            await store_vectors(store, {"a": AXIS_X})
            await store.create_thought(thought("b"))
            await store._db.execute(
                "CREATE TRIGGER move_carrier BEFORE DELETE ON thought BEGIN "
                "UPDATE embedding SET owner_id = 'b' WHERE owner_id = OLD.thought_id; END"
            )
            await store._db.commit()
            [rowid] = await embedding_rowids(store._db)
            changes_before, mirrored_before = await generations(store._db)
            assert changes_before is not None
            assert mirrored_before is not None

            await store.delete_thought("a")

            # The embedding row now belongs to "b" and keeps its vector in the index.
            assert await embedding_rowids(store._db) == [rowid]
            assert await vec_rowids(store._db) == [rowid]
            changes, mirrored = await generations(store._db)
            assert changes == changes_before + 1  # the trigger's own update
            assert mirrored == mirrored_before  # nothing was mirrored, so nothing is counted
            found = await store.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
            assert [thought_id for thought_id, _ in found] == ["b"]
        finally:
            await store.close()

        # NumPy reads the table and agrees, and the next read-write open makes the index current.
        exact = await open_core(path, backend="numpy")
        try:
            found = await exact.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
            assert [thought_id for thought_id, _ in found] == ["b"]
        finally:
            await exact.close()
        reopened = await open_core(path)
        try:
            changes, mirrored = await generations(reopened._db)
            assert changes == mirrored
            found = await reopened.search_similar(AXIS_X, top_k=5, threshold=THRESHOLD)
            assert [thought_id for thought_id, _ in found] == ["b"]
        finally:
            await reopened.close()


#: Five directions that clear the threshold for no other: a search for one finds that one only.
_FIVE_DIRECTIONS = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
]


@needs_sqlite_vec
class TestOnlyOneOfSeveralCarriersOutlivesTheDelete:
    """A trigger moves one of a thought's embedding rows away; only the others' vectors go.

    The purge hook takes the first carrier; the rest are checked together, so the survivor has
    to be the second of the rest or later (the third carrier) to show a check that stops early.
    """

    @pytest.mark.parametrize(
        ("carriers", "moved", "lookup_chunk"),
        [(2, 1, None), (3, 2, None), (5, 3, 2), (5, 4, 2)],
        ids=["second-of-two", "third-of-three", "fourth-of-five-in-pairs", "last-of-five-in-pairs"],
    )
    async def test_only_the_carriers_that_left_lose_their_vectors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        carriers: int,
        moved: int,
        lookup_chunk: int | None,
    ) -> None:
        if lookup_chunk is not None:
            monkeypatch.setattr(core_module, "_RESIDUE_LOOKUP_CHUNK", lookup_chunk)
        path = tmp_path / "some-moved.db"
        store = await open_core(path)
        try:
            await store.create_thought(thought("a"))
            await store.create_thought(thought("b"))
            for index in range(carriers):
                await store.store_embedding(
                    "a", _FIVE_DIRECTIONS[index], model_name=MODEL, embedding_id=f"a-{index}"
                )
            await store._db.execute(
                "CREATE TRIGGER move_one_carrier BEFORE DELETE ON thought BEGIN "  # noqa: S608
                "UPDATE embedding SET owner_id = 'b' "
                f"WHERE owner_id = OLD.thought_id AND embedding_id = 'a-{moved}'; END"
            )
            await store._db.commit()
            rowids = await embedding_rowids(store._db)
            assert len(rowids) == carriers
            kept = rowids[moved]
            changes_before, mirrored_before = await generations(store._db)
            assert changes_before is not None
            assert mirrored_before is not None
            assert changes_before == mirrored_before

            await store.delete_thought("a")

            # Only the moved row is left, and it keeps its vector; the rest were removed
            # and mirrored. The trigger's own update is a change nobody mirrored, so the
            # delete's changes are not all accounted for and the mirrored count stays put.
            assert await embedding_rowids(store._db) == [kept]
            assert await vec_rowids(store._db) == [kept]
            changes, mirrored = await generations(store._db)
            assert changes == changes_before + carriers
            assert mirrored == mirrored_before
            assert changes != mirrored  # not current: the next search leaves it to NumPy
            found = {
                index: [
                    thought_id
                    for thought_id, _ in await store.search_similar(
                        _FIVE_DIRECTIONS[index], top_k=5, threshold=THRESHOLD
                    )
                ]
                for index in range(carriers)
            }
        finally:
            await store.close()

        assert found == {index: (["b"] if index == moved else []) for index in range(carriers)}
        exact = await open_core(path, backend="numpy")
        try:
            for index in range(carriers):
                hits = await exact.search_similar(
                    _FIVE_DIRECTIONS[index], top_k=5, threshold=THRESHOLD
                )
                assert [thought_id for thought_id, _ in hits] == found[index]
        finally:
            await exact.close()

        # The next read-write open rebuilds the index, and the store is current again.
        reopened = await open_core(path)
        try:
            changes, mirrored = await generations(reopened._db)
            assert changes == mirrored
            hits = await reopened.search_similar(
                _FIVE_DIRECTIONS[moved], top_k=5, threshold=THRESHOLD
            )
            assert [thought_id for thought_id, _ in hits] == ["b"]
        finally:
            await reopened.close()
