"""Dreaming no longer swallows a damaged record; the unit that meets it writes nothing.

The reflections stage reads every cluster member once (a pre-pass for phrase
frequencies, whose records the write loop then uses) and checks each member for a link
to an active reflection (an edge read, then a read of the reflection). The dream-edge
stage reads each promoted thought's edges once, before its first edge. The member
reads used to catch every exception and log at DEBUG; they now let
``CorruptRecordError`` through. Each site is reached with a spy on the read, the error
propagates, and the stage has run no record write. Where an earlier read would meet
the stored row first, the test damages the row once that earlier read returns. The
write loops read no record again, so damage that appears after the single read is
never met: the injection tests damage a member or an edge just before the n-th read of
a method, for every n a former re-read could have had, and the stage either refuses
with no record write or completes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import CorruptRecordError, SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import EdgeType, KnowledgeSource, LifecycleStatus, Priority, ThoughtType
from engrava.domain.models import MetadataValue, ThoughtRecord
from engrava.domain.models.edge import EdgeRecord
from engrava.extensions.dreaming import DreamingExtension
from engrava.infrastructure.sqlite.centroid import CENTROID_MODEL_NAME
from tests._corrupt_record_support import (
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    damage_edge,
    damage_thought,
    open_connection,
)
from tests._corrupt_record_writes_support import StatementSpy, record_writes, world

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import aiosqlite

_CONTENT = {
    "A": "[USER] I practised violin pieces in the morning",
    "B": "[USER] I played violin scales after breakfast yesterday",
    "C": "[USER] I recorded violin etudes for my teacher",
    "D": "[USER] I tuned the violin strings before the lesson",
    "E": "[USER] I rehearsed violin duets with a friend",
    "F": "[USER] I polished the violin bow with rosin",
}
_LEAN = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.2, "E": 0.2, "F": 0.2}
_DAMAGES = [
    next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-metadata-text"),
]


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection, journaling: bool) -> SqliteEngravaCore:
    s = SqliteEngravaCore(conn, journal_enabled=journaling)
    await s.ensure_schema()
    return s


def _extension(
    *, promote_threshold: float = 1.0, gating: bool = True, edges: bool = False
) -> DreamingExtension:
    gates = DreamingGates(
        min_confirmations=0,
        min_age_cycles=0,
        min_cluster_size=3,
        cluster_algorithm="agglomerative",
        cluster_allowed_types=("OBSERVATION",),
        clustering_min_new_candidates=0,
        cluster_similarity_threshold=0.5,
        cold_start_clustering=False,
        cluster_quality_gating_enabled=gating,
    )
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=promote_threshold,
            self_filter_mode="any",
            max_p1_fraction=1.0,
            gates=gates,
            edges=EdgeCreationConfig(enabled=edges),
            clustering_backend="numpy",
        )
    )


def _observation(key: str) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {"source": {"is_self": False, "confidence": "high"}}
    return ThoughtRecord(
        thought_id=key,
        thought_type=ThoughtType.OBSERVATION,
        essence=_CONTENT[key][:60],
        content=_CONTENT[key],
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata,
    )


async def _add(store: SqliteEngravaCore, keys: str) -> None:
    for key in keys:
        await store.create_thought(_observation(key))
        await store.store_embedding(key, [1.0, _LEAN[key]] + [0.0] * 6, model_name="test")


async def _reflection_ids(conn: aiosqlite.Connection) -> list[str]:
    cursor = await conn.execute("SELECT thought_id FROM thought WHERE thought_type = 'REFLECTION'")
    return [r[0] for r in await cursor.fetchall()]


class _ReadSpy:
    """Counts the calls a store method receives, and can run a hook before one of them."""

    def __init__(self, store: SqliteEngravaCore, name: str) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.before_call: Callable[[int, tuple[object, ...]], Awaitable[None]] | None = None
        self.after_call: Callable[[int, tuple[object, ...]], Awaitable[None]] | None = None
        original = getattr(store, name)

        async def spied(*args: object, **kwargs: object) -> object:
            self.calls.append(args)
            index = len(self.calls)
            if self.before_call is not None:
                await self.before_call(index, args)
            result = await original(*args, **kwargs)
            if self.after_call is not None:
                await self.after_call(index, args)
            return result

        setattr(store, name, spied)


class TestTheMemberReads:
    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_the_pre_pass_read_lets_the_error_through(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
    ) -> None:
        await _add(store, "ABC")
        await damage_thought(conn, "B", damage)
        reads = _ReadSpy(store, "get_thought")
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await _extension()._create_reflections(store, [frozenset("ABC")], current_cycle=5)

        # The pre-pass read itself raised: neither member was read again in the stage.
        assert reads.calls == [("A",), ("B",)]
        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "B")
        assert caught.value.columns == damage.columns
        assert SENTINEL not in str(caught.value)
        assert record_writes(statements) == []
        assert await world(conn) == before


class TestTheLinkedReflectionCheck:
    async def _second_pass_setup(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> tuple[DreamingExtension, str]:
        extension = _extension()
        await _add(store, "ABC")
        assert (await extension.run_consolidation(store, current_cycle=5)).reflections_created == 1
        [reflection_id] = await _reflection_ids(conn)
        await _add(store, "DEF")
        return extension, reflection_id

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_active_reflection_is_named_not_skipped(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
    ) -> None:
        extension, reflection_id = await self._second_pass_setup(store, conn)
        reads = _ReadSpy(store, "get_thought")
        # Damaged only now, so the pass that created it and every earlier read stay clean.
        await damage_thought(conn, reflection_id, damage)
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await extension._create_reflections(store, [frozenset("ABCDEF")], current_cycle=6)

        assert (reflection_id,) in reads.calls  # the linked-reflection read was reached
        assert caught.value.record_id == reflection_id
        assert SENTINEL not in str(caught.value)
        assert record_writes(statements) == []
        assert await world(conn) == before

    async def test_a_damaged_lineage_edge_is_named_by_the_edge_read(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        extension, reflection_id = await self._second_pass_setup(store, conn)
        edges = _ReadSpy(store, "get_edges")
        cursor = await conn.execute(
            "SELECT edge_id FROM edge WHERE edge_type = 'CONSOLIDATED_FROM' "
            "AND to_thought_id = 'A' AND from_thought_id = ?",
            (reflection_id,),
        )
        row = await cursor.fetchone()
        assert row is not None
        edge_id = row[0]
        await damage_edge(conn, edge_id, EDGE_DAMAGES[0])
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await extension._create_reflections(store, [frozenset("ABCDEF")], current_cycle=6)

        assert any(call[0] == "A" for call in edges.calls)  # the edge read was reached
        assert (caught.value.record_kind, caught.value.record_id) == ("edge", edge_id)
        assert record_writes(statements) == []
        assert await world(conn) == before


class TestCompletedUnitsKeepTheirEffects:
    async def test_a_refusal_in_the_reflections_stage_leaves_promotion_whole(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        extension = _extension(promote_threshold=0.0)
        await _add(store, "ABC")
        original = extension._create_reflections
        stage: dict[str, list[str]] = {"statements": []}

        async def damaged_before_the_stage(*args: object, **kwargs: object) -> int:
            # Damaged once the promotion stage has returned, so the stage that reads the
            # members is the first to meet the row.
            await damage_thought(conn, "B", _DAMAGES[0])
            with StatementSpy(conn).watch() as statements:
                try:
                    return await original(*args, **kwargs)  # type: ignore[arg-type]
                finally:
                    stage["statements"].extend(statements)

        extension._create_reflections = damaged_before_the_stage  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError) as caught:
            await extension.run_consolidation(store, current_cycle=5)

        assert caught.value.record_id == "B"
        assert record_writes(stage["statements"]) == []
        assert await _reflection_ids(conn) == []
        cursor = await conn.execute("SELECT thought_id FROM thought WHERE priority = 'P1'")
        promoted = sorted(r[0] for r in await cursor.fetchall())
        assert promoted  # the completed promotion unit kept its effect
        if journaling:
            cursor = await conn.execute(
                "SELECT target_id, mutation_type FROM journal_entry "
                "WHERE mutation_type = 'UPDATE_THOUGHT' ORDER BY sequence_number"
            )
            journaled = sorted({r[0] for r in await cursor.fetchall()})
            assert set(promoted) <= set(journaled)
            assert (await store.verify_journal()).valid


class TestEdgeEdgeCase:
    async def test_the_dream_edge_pass_names_a_damaged_existing_edge(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """The edge stage lists a promoted thought's edges before it adds any."""
        extension = DreamingExtension(
            config=DreamingConfig(
                enabled=True,
                promote_threshold=0.0,
                max_p1_fraction=1.0,
                gates=DreamingGates(
                    min_confirmations=0, min_age_cycles=0, enable_reflections=False
                ),
                edges=EdgeCreationConfig(enabled=True),
                clustering_backend="numpy",
            )
        )
        await _add(store, "ABC")
        await store.create_edge(
            EdgeRecord(
                edge_id="pre",
                from_thought_id="A",
                to_thought_id="B",
                edge_type=EdgeType.ASSOCIATED,
                weight=1.0,
                created_cycle=1,
                source=KnowledgeSource.DREAMING,
            )
        )
        await damage_edge(conn, "pre", EDGE_DAMAGES[0])
        reads = _ReadSpy(store, "get_edges")

        with pytest.raises(CorruptRecordError) as caught:
            await extension.run_consolidation(store, current_cycle=5)

        assert reads.calls  # the edge read was reached
        assert (caught.value.record_kind, caught.value.record_id) == ("edge", "pre")


# ---------------------------------------------------------------------------
# Several clusters: the stage reads everything it will meet before its first write.
# ---------------------------------------------------------------------------


async def _add_group(store: SqliteEngravaCore, keys: str, axis: int) -> None:
    """Observations whose vectors share one axis (so each group is its own cluster)."""
    for key in keys:
        metadata: dict[str, MetadataValue] = {"source": {"is_self": False, "confidence": "high"}}
        await store.create_thought(
            ThoughtRecord(
                thought_id=key,
                thought_type=ThoughtType.OBSERVATION,
                essence=f"observation {key}",
                content=f"[USER] I wrote down observation number {key} about group {axis}",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="test",
                metadata=metadata,
            )
        )
        vector = [0.0] * 8
        vector[axis] = 1.0
        await store.store_embedding(key, vector, model_name="test")


class TestSeveralClusters:
    """Only the last cluster meets the damage; no earlier cluster has written by then."""

    @pytest.fixture(params=[["ABC", "DEF", "GHIJ"], ["ABC", "GHIJ"]], ids=["three", "two"])
    def groups(self, request: pytest.FixtureRequest) -> list[str]:
        return list(request.param)

    async def _prepare(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, groups: list[str]
    ) -> tuple[DreamingExtension, str]:
        """Every group stored; the last group's first three members already have a reflection."""
        for axis, keys in enumerate(groups):
            await _add_group(store, keys, axis)
        extension = _extension(gating=False)
        last = groups[-1]
        assert (
            await extension._create_reflections(store, [frozenset(last[:3])], current_cycle=4) == 1
        )
        [reflection_id] = await _reflection_ids(conn)
        return extension, reflection_id

    async def test_control_without_damage_every_cluster_is_written(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, groups: list[str]
    ) -> None:
        extension, _ = await self._prepare(store, conn, groups)

        created = await extension._create_reflections(
            store, [frozenset(g) for g in groups], current_cycle=6
        )

        assert created == len(groups)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_linked_reflection_in_the_last_cluster_stops_the_stage_unwritten(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        groups: list[str],
        damage: Damage,
    ) -> None:
        extension, reflection_id = await self._prepare(store, conn, groups)
        reads = _ReadSpy(store, "get_thought")
        await damage_thought(conn, reflection_id, damage)
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await extension._create_reflections(
                store, [frozenset(g) for g in groups], current_cycle=6
            )

        assert (reflection_id,) in reads.calls  # the linked-reflection read was reached
        assert (caught.value.record_kind, caught.value.record_id) == ("thought", reflection_id)
        assert SENTINEL not in str(caught.value)
        assert record_writes(statements) == []
        assert await world(conn) == before
        assert await _reflection_ids(conn) == [reflection_id]

    async def test_a_damaged_lineage_edge_in_the_last_cluster_stops_the_stage_unwritten(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, groups: list[str]
    ) -> None:
        extension, reflection_id = await self._prepare(store, conn, groups)
        last = groups[-1]
        cursor = await conn.execute(
            "SELECT edge_id FROM edge WHERE edge_type = 'CONSOLIDATED_FROM' "
            "AND from_thought_id = ? AND to_thought_id = ?",
            (reflection_id, last[0]),
        )
        row = await cursor.fetchone()
        assert row is not None
        edge_id = row[0]
        await damage_edge(conn, edge_id, EDGE_DAMAGES[0])
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await extension._create_reflections(
                store, [frozenset(g) for g in groups], current_cycle=6
            )

        assert (caught.value.record_kind, caught.value.record_id) == ("edge", edge_id)
        assert record_writes(statements) == []
        assert await world(conn) == before

    async def test_a_damaged_member_of_the_last_cluster_stops_the_stage_unwritten(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, groups: list[str]
    ) -> None:
        extension, _ = await self._prepare(store, conn, groups)
        await damage_thought(conn, groups[-1][-1], _DAMAGES[0])
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await extension._create_reflections(
                store, [frozenset(g) for g in groups], current_cycle=6
            )

        assert caught.value.record_id == groups[-1][-1]
        assert record_writes(statements) == []
        assert await world(conn) == before

    async def test_earlier_stages_keep_their_effects_and_their_journal(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        groups: list[str],
        journaling: bool,
    ) -> None:
        for axis, keys in enumerate(groups):
            await _add_group(store, keys, axis)
        extension = _extension(promote_threshold=0.0, gating=False)
        last = groups[-1]
        assert (
            await extension._create_reflections(store, [frozenset(last[:3])], current_cycle=4) == 1
        )
        [reflection_id] = await _reflection_ids(conn)
        original = extension._create_reflections
        stage: list[str] = []

        async def damaged_before_the_stage(*args: object, **kwargs: object) -> int:
            # Damaged once promotion has returned, so only the reflections stage meets it.
            await damage_thought(conn, reflection_id, _DAMAGES[0])
            spy = StatementSpy(conn)
            with spy.watch() as statements:
                try:
                    return await original(*args, **kwargs)  # type: ignore[arg-type]
                finally:
                    stage.extend(statements)

        extension._create_reflections = damaged_before_the_stage  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError) as caught:
            await extension.run_consolidation(store, current_cycle=6)

        assert caught.value.record_id == reflection_id
        assert record_writes(stage) == []
        assert await _reflection_ids(conn) == [reflection_id]
        cursor = await conn.execute("SELECT thought_id FROM thought WHERE priority = 'P1'")
        promoted = {r[0] for r in await cursor.fetchall()}
        assert promoted == {key for keys in groups for key in keys}
        if journaling:
            cursor = await conn.execute(
                "SELECT DISTINCT target_id FROM journal_entry "
                "WHERE mutation_type = 'UPDATE_THOUGHT'"
            )
            assert promoted <= {r[0] for r in await cursor.fetchall()}
            assert (await store.verify_journal()).valid


class TestSeveralPromotedThoughts:
    """The dream-edge stage reads every promoted thought's edges before it writes the first."""

    async def test_a_damaged_edge_of_the_last_promoted_thought_stops_the_stage_unwritten(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _add_group(store, "ABC", 0)
        await store.create_thought(
            ThoughtRecord(
                thought_id="X",
                thought_type=ThoughtType.NOTE,
                essence="a note",
                content="a note without an embedding",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source="test",
            )
        )
        await store.create_edge(
            EdgeRecord(
                edge_id="pre",
                from_thought_id="A",
                to_thought_id="X",
                edge_type=EdgeType.ASSOCIATED,
                weight=1.0,
                created_cycle=1,
                source=KnowledgeSource.DREAMING,
            )
        )
        extension = _extension(edges=True)
        promoted = ["C", "B", "A"]  # the damaged edge touches only the last one
        control = await extension._create_edges_for_promoted(store, ["C", "B"], current_cycle=5)
        assert control > 0  # the first two would write before reaching A
        await conn.execute("DELETE FROM edge WHERE edge_id != 'pre'")
        await conn.commit()
        await damage_edge(conn, "pre", EDGE_DAMAGES[0])
        reads = _ReadSpy(store, "get_edges")
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await extension._create_edges_for_promoted(store, promoted, current_cycle=5)

        assert any(call[0] == "A" for call in reads.calls)
        assert (caught.value.record_kind, caught.value.record_id) == ("edge", "pre")
        assert record_writes(statements) == []
        assert await world(conn) == before


# ---------------------------------------------------------------------------
# The write loops read no stored record again: damage that appears after the single
# read is never met, and damage met before it stops the stage with no record write.
# ---------------------------------------------------------------------------

_TWO_CLUSTERS = [frozenset("ABC"), frozenset("DEF")]


class TestTheReflectionLoopReadsNothingAgain:
    """Clusters ABC and DEF; member E is damaged at every point a read of it could fall."""

    async def _prepare(self, store: SqliteEngravaCore) -> DreamingExtension:
        await _add_group(store, "ABC", 0)
        await _add_group(store, "DEF", 1)
        return _extension(gating=False)

    async def test_each_member_and_its_links_are_read_once(self, store: SqliteEngravaCore) -> None:
        extension = await self._prepare(store)
        thoughts = _ReadSpy(store, "get_thought")
        edges = _ReadSpy(store, "get_edges")

        created = await extension._create_reflections(store, _TWO_CLUSTERS, current_cycle=5)

        assert created == 2
        assert sorted(thoughts.calls) == [(key,) for key in "ABCDEF"]
        assert sorted(edges.calls) == [(key,) for key in "ABCDEF"]

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    @pytest.mark.parametrize("read", ["get_thought", "get_edges"])
    async def test_damage_after_the_single_read_of_e_is_never_met(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
        read: str,
    ) -> None:
        """E is damaged the moment its read returns; the write loop does not read it again."""
        extension = await self._prepare(store)
        spy = StatementSpy(conn)
        reads = _ReadSpy(store, read)

        async def damage_e(_n: int, args: tuple[object, ...]) -> None:
            if args == ("E",):
                with spy.paused():
                    await damage_thought(conn, "E", damage)

        reads.after_call = damage_e

        with spy.watch() as statements:
            created = await extension._create_reflections(store, _TWO_CLUSTERS, current_cycle=5)

        assert created == 2
        assert reads.calls.count(("E",)) == 1
        assert len(await _reflection_ids(conn)) == 2
        assert record_writes(statements)  # the stage did write: nothing stopped it

    @pytest.mark.parametrize(
        ("read", "position"),
        [(read, n) for read in ("get_thought", "get_edges", "get_embedding") for n in range(1, 13)],
        ids=lambda value: str(value),  # noqa: PLW0108 - ids are called once per argument
    )
    async def test_damage_before_any_read_of_a_method_refuses_unwritten_or_is_never_met(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        read: str,
        position: int,
    ) -> None:
        """E is damaged just before the n-th call of ``read``, for n up to twice the member count.

        Each member is read once (``get_thought`` and ``get_edges`` six times, in the
        pre-pass; ``get_embedding`` six times, in the loop), so a position past six is
        a read that used to be a second one and no longer exists. The stage refuses
        with no record write when the damage precedes the one read of E (the fifth
        ``get_thought``), and otherwise completes: the records it holds were healthy
        when it read them.
        """
        extension = await self._prepare(store)
        spy = StatementSpy(conn)
        reads = _ReadSpy(store, read)
        fired: list[int] = []

        async def damage_e(n: int, _args: tuple[object, ...]) -> None:
            if n == position:
                fired.append(n)
                with spy.paused():
                    await damage_thought(conn, "E", _DAMAGES[0])

        reads.before_call = damage_e
        refuses = read == "get_thought" and position <= 5

        with spy.watch() as statements:
            if refuses:
                with pytest.raises(CorruptRecordError) as caught:
                    await extension._create_reflections(store, _TWO_CLUSTERS, current_cycle=5)
                assert caught.value.record_id == "E"
                assert SENTINEL not in str(caught.value)
                assert record_writes(statements) == []
                assert await _reflection_ids(conn) == []
            else:
                created = await extension._create_reflections(store, _TWO_CLUSTERS, current_cycle=5)
                assert created == 2
        # The reads E's damage can fall between: five (the refusal) or six calls in all.
        assert len(reads.calls) == (5 if refuses else 6)
        assert fired == ([position] if position <= len(reads.calls) else [])


class TestTheEdgeLoopReadsNothingAgain:
    """The edge that touches the last promoted thought is damaged at every point a read falls."""

    _PROMOTED = ("C", "B", "A")  # the damaged edge touches only the last one

    async def _prepare(self, store: SqliteEngravaCore) -> DreamingExtension:
        await _add_group(store, "ABC", 0)
        await store.create_thought(
            ThoughtRecord(
                thought_id="X",
                thought_type=ThoughtType.NOTE,
                essence="a note",
                content="a note without an embedding",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source="test",
            )
        )
        await store.create_edge(
            EdgeRecord(
                edge_id="pre",
                from_thought_id="A",
                to_thought_id="X",
                edge_type=EdgeType.ASSOCIATED,
                weight=1.0,
                created_cycle=1,
                source=KnowledgeSource.DREAMING,
            )
        )
        return _extension(edges=True)

    async def test_each_promoted_thoughts_edges_are_read_once(
        self, store: SqliteEngravaCore
    ) -> None:
        extension = await self._prepare(store)
        reads = _ReadSpy(store, "get_edges")

        created = await extension._create_edges_for_promoted(
            store, list(self._PROMOTED), current_cycle=5
        )

        assert created > 0
        assert sorted(reads.calls) == [("A",), ("B",), ("C",)]

    async def test_the_adjacency_follows_the_edges_the_stage_adds(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """No thought gets a second edge to a neighbour a thought before it already linked."""
        extension = await self._prepare(store)

        await extension._create_edges_for_promoted(store, list(self._PROMOTED), current_cycle=5)

        cursor = await conn.execute(
            "SELECT from_thought_id, to_thought_id FROM edge WHERE source = 'DREAMING' "
            "AND edge_type = 'ASSOCIATED'"
        )
        pairs = [tuple(sorted(row)) for row in await cursor.fetchall()]
        assert len(pairs) == len(set(pairs))

    async def test_damage_after_the_single_read_of_the_last_thought_is_never_met(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        extension = await self._prepare(store)
        spy = StatementSpy(conn)
        reads = _ReadSpy(store, "get_edges")

        async def damage_pre(_n: int, args: tuple[object, ...]) -> None:
            if args == ("A",):
                with spy.paused():
                    await damage_edge(conn, "pre", EDGE_DAMAGES[0])

        reads.after_call = damage_pre

        with spy.watch() as statements:
            created = await extension._create_edges_for_promoted(
                store, list(self._PROMOTED), current_cycle=5
            )

        assert created > 0
        assert len(reads.calls) == 3
        assert record_writes(statements)

    @pytest.mark.parametrize("position", range(1, 7))
    async def test_damage_before_any_edge_read_refuses_unwritten_or_is_never_met(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, position: int
    ) -> None:
        """Positions four to six are the reads that used to be the loop's second ones."""
        extension = await self._prepare(store)
        spy = StatementSpy(conn)
        reads = _ReadSpy(store, "get_edges")

        async def damage_pre(n: int, _args: tuple[object, ...]) -> None:
            if n == position:
                with spy.paused():
                    await damage_edge(conn, "pre", EDGE_DAMAGES[0])

        reads.before_call = damage_pre
        before = await world(conn)

        with spy.watch() as statements:
            if position <= 3:
                with pytest.raises(CorruptRecordError) as caught:
                    await extension._create_edges_for_promoted(
                        store, list(self._PROMOTED), current_cycle=5
                    )
                assert (caught.value.record_kind, caught.value.record_id) == ("edge", "pre")
                assert record_writes(statements) == []
                assert len(await world(conn)) == len(before)
            else:
                created = await extension._create_edges_for_promoted(
                    store, list(self._PROMOTED), current_cycle=5
                )
                assert created > 0
        assert len(reads.calls) == 3


class _SeamReadingStore(SqliteEngravaCore):
    """A store whose seam reads a stored record while the second reflection is prepared."""

    template: str | None = None
    prepared = 0

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        if thought.thought_type is ThoughtType.REFLECTION:
            self.prepared += 1
            if self.prepared == 2 and self.template is not None:
                await self.get_thought(self.template)
        return thought


class TestReflectionCreationDoesNotSwallowADamagedRecord:
    """A damaged record met inside ``create_thought`` ends the stage; the window unwinds it."""

    async def _stage(
        self, conn: aiosqlite.Connection, journaling: bool, *, damage: Damage | None
    ) -> tuple[_SeamReadingStore, DreamingExtension]:
        boot = SqliteEngravaCore(conn, journal_enabled=journaling)
        await boot.ensure_schema()
        await _add_group(boot, "ABC", 0)
        await _add_group(boot, "DEF", 1)
        await boot.create_thought(_observation("A").model_copy(update={"thought_id": "T"}))
        if damage is not None:
            await damage_thought(conn, "T", damage)
        seam = _SeamReadingStore(conn, journal_enabled=journaling)
        seam.template = "T"
        return seam, _extension(gating=False)

    async def test_control_without_damage_both_reflections_are_written(
        self, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        seam, extension = await self._stage(conn, journaling, damage=None)

        assert await extension._create_reflections(seam, _TWO_CLUSTERS, current_cycle=5) == 2
        assert seam.prepared == 2

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_the_seam_read_raises_and_the_first_reflection_is_rolled_back(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        seam, extension = await self._stage(conn, journaling, damage=damage)
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await extension._create_reflections(seam, _TWO_CLUSTERS, current_cycle=5)

        assert seam.prepared == 2  # the seam read was reached while the second one was prepared
        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "T")
        assert SENTINEL not in str(caught.value)
        assert await _reflection_ids(conn) == []
        assert await world(conn) == before

    async def test_a_damaged_record_met_while_the_centroid_is_stored_is_not_recovered_from(
        self, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        seam, extension = await self._stage(conn, journaling, damage=None)
        before = await world(conn)
        original = seam.store_embedding

        async def refusing(*args: object, **kwargs: object) -> object:
            if kwargs.get("model_name") == CENTROID_MODEL_NAME:
                raise CorruptRecordError(
                    record_kind="thought",
                    record_id="T",
                    columns=("metadata_json",),
                    cause_types=("ValidationError",),
                )
            return await original(*args, **kwargs)  # type: ignore[arg-type]

        seam.store_embedding = refusing  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError):
            await extension._create_reflections(seam, _TWO_CLUSTERS, current_cycle=5)

        assert await world(conn) == before


class TestPromotionHasNoWindow:
    """Each promotion commits on its own, so the guarantee is the pre-pass's.

    Damage present when the partition's candidates are listed is met there, before any
    promotion. Damage that appears afterwards leaves the promotions already made in place,
    each a complete effect with its journal entry.
    """

    async def test_damage_present_at_the_start_is_met_by_the_candidate_read_with_no_write(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await _add(store, "ABC")
        await damage_thought(conn, "C", _DAMAGES[0])
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await _extension(promote_threshold=0.0).run_consolidation(store, current_cycle=5)

        assert caught.value.record_id == "C"
        assert record_writes(statements) == []
        assert await world(conn) == before

    async def test_damage_that_appears_before_the_second_promotion_leaves_the_first_in_place(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        await _add(store, "ABC")
        spy = StatementSpy(conn)
        updates = _ReadSpy(store, "update_thought")
        written_before_the_second: list[int] = []

        async def damage_the_second(n: int, args: tuple[object, ...]) -> None:
            if n == 2:
                written_before_the_second.append(len(record_writes(statements)))
                with spy.paused():
                    await damage_thought(conn, str(args[0]), _DAMAGES[0])

        updates.before_call = damage_the_second

        with spy.watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await _extension(promote_threshold=0.0).run_consolidation(store, current_cycle=5)

        first, second = (str(call[0]) for call in updates.calls[:2])
        assert len(updates.calls) == 2  # the third was never attempted
        assert caught.value.record_id == second
        assert SENTINEL not in str(caught.value)
        # The first promotion stays: its write, and its journal entry when journaling is on.
        cursor = await conn.execute("SELECT thought_id FROM thought WHERE priority = 'P1'")
        assert [r[0] for r in await cursor.fetchall()] == [first]
        assert written_before_the_second[0] > 0
        assert len(record_writes(statements)) == written_before_the_second[0]  # nothing after it
        if journaling:
            cursor = await conn.execute(
                "SELECT target_id FROM journal_entry WHERE mutation_type = 'UPDATE_THOUGHT'"
            )
            assert [r[0] for r in await cursor.fetchall()] == [first]
            assert (await store.verify_journal()).valid
