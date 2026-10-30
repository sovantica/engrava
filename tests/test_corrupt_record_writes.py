"""A write that would change a damaged record is refused before the unit writes anything.

Every write path of a thought or edge other than a repair (a ``metadata=`` or
``provenance=`` replacement, ``delete_thought``, ``delete_edge``) raises
``CorruptRecordError`` for a damaged record, with journaling off and on. A statement
spy proves that the refusing unit ran no ``INSERT``, ``UPDATE`` or ``DELETE`` on a
thought, edge, action or journal row (a write that is rolled back later would still
show), and a before/after picture proves the rows and the journal are as they were.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    CorruptRecordError,
    HygienePolicyConfig,
    LifecycleStatus,
    SqliteEngravaCore,
    ThoughtType,
    VerificationStatus,
)
from tests._corrupt_record_support import (
    EDGE_DAMAGES,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    damage_edge,
    damage_thought,
    edge,
    new_store,
    open_connection,
    thought,
)
from tests._corrupt_record_writes_support import StatementSpy, record_writes, world

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import aiosqlite

#: A model-invalid metadata, a TEXT-invalid metadata and a model-invalid provenance.
_DAMAGES = [
    next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-metadata-text"),
    next(d for d in THOUGHT_DAMAGES if d.name == "provenance-fails-its-model"),
]
_LONG_AGO = "2000-01-01T00:00:00+00:00"


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


async def _assert_refused(
    conn: aiosqlite.Connection,
    call: Callable[[], Awaitable[object]],
    damage: Damage,
    *,
    kind: str = "thought",
    record_id: str = "damaged",
) -> CorruptRecordError:
    """Run ``call``: it raises the named error, runs no record write, changes nothing."""
    before = await world(conn)
    with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
        await call()
    assert record_writes(statements) == []
    assert await world(conn) == before
    error = caught.value
    assert (error.record_kind, error.record_id) == (kind, record_id)
    assert error.columns == damage.columns
    assert error.cause_types == damage.cause_types
    assert SENTINEL not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None
    return error


class TestSingleCallWrites:
    """One call is one unit: it checks before its first write."""

    @pytest.fixture
    async def store(self, conn: aiosqlite.Connection, journaling: bool) -> SqliteEngravaCore:
        s = await new_store(conn, journaling=journaling)
        await s.create_thought(thought("healthy"))
        await s.create_thought(thought("damaged"))
        return s

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_update_thought_that_does_not_replace_the_damage(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(conn, lambda: store.update_thought("damaged", essence="new"), damage)
        await _assert_refused(conn, lambda: store.update_thought("damaged", priority="P1"), damage)

    async def test_update_thought_replacing_one_column_of_a_doubly_damaged_row(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        both = next(d for d in THOUGHT_DAMAGES if d.name == "both-columns")
        await damage_thought(conn, "damaged", both)

        await _assert_refused(conn, lambda: store.update_thought("damaged", metadata={}), both)
        await _assert_refused(conn, lambda: store.update_thought("damaged", provenance=None), both)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_confirm_thought(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(conn, lambda: store.confirm_thought("damaged"), damage)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_invalidate_thought(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(
            conn, lambda: store.invalidate_thought("damaged", "2030-01-01T00:00:00+00:00"), damage
        )

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_restore_thought(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await store.update_thought("damaged", lifecycle_status=LifecycleStatus.ARCHIVED)
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(conn, lambda: store.restore_thought("damaged"), damage)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_supersede_thought_names_the_predecessor(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(
            conn, lambda: store.supersede_thought("damaged", thought("successor")), damage
        )

    async def test_update_edge_that_does_not_replace_the_damage(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await store.create_edge(edge("damaged-edge", "healthy", "damaged"))
        await damage_edge(conn, "damaged-edge", EDGE_DAMAGES[0])

        await _assert_refused(
            conn,
            lambda: store.update_edge("damaged-edge", weight=0.9),
            EDGE_DAMAGES[0],
            kind="edge",
            record_id="damaged-edge",
        )
        await _assert_refused(
            conn,
            lambda: store.invalidate_edge("damaged-edge", "2030-01-01T00:00:00+00:00"),
            EDGE_DAMAGES[0],
            kind="edge",
            record_id="damaged-edge",
        )

    @pytest.mark.parametrize("terminal", [ActionStatus.CONFIRMED, ActionStatus.FAILED])
    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_create_action_with_a_terminal_status_writes_no_action(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
        terminal: ActionStatus,
    ) -> None:
        await damage_thought(conn, "damaged", damage)
        action = _action("a-1", "damaged", terminal)

        await _assert_refused(conn, lambda: store.create_action(action), damage)

        cursor = await conn.execute("SELECT COUNT(*) FROM action")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0

    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_update_action_landing_a_terminal_status_writes_no_action(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await store.create_action(_action("a-1", "damaged", ActionStatus.PLANNED))
        await store.update_action("a-1", status=ActionStatus.EXECUTING)
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(
            conn, lambda: store.update_action("a-1", status=ActionStatus.CONFIRMED), damage
        )

    async def test_a_non_terminal_action_never_touches_the_source(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """Control: nothing is recomputed, so a damaged source does not stop the action."""
        await damage_thought(conn, "damaged", _DAMAGES[0])

        await store.create_action(_action("a-1", "damaged", ActionStatus.PLANNED))
        await store.update_action("a-1", status=ActionStatus.EXECUTING)

        cursor = await conn.execute("SELECT status FROM action WHERE action_id = 'a-1'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == "EXECUTING"

    async def test_a_terminal_action_on_a_healthy_source_still_recomputes(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """Control: the check names damage only; a healthy source is recomputed as before."""
        await damage_thought(conn, "damaged", _DAMAGES[0])

        await store.create_action(_action("a-ok", "healthy", ActionStatus.CONFIRMED))

        cursor = await conn.execute(
            "SELECT action_outcome_score FROM thought WHERE thought_id = 'healthy'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] is not None


def _action(action_id: str, source: str, status: ActionStatus) -> ActionRecord:
    return ActionRecord(
        action_id=action_id,
        source_thought_id=source,
        action_type=ActionType.TOOL_CALL,
        intent="do it",
        status=status,
        verification_status=VerificationStatus.PENDING,
    )


class TestExpiryCleanup:
    """``cleanup_expired`` checks every candidate before it archives or deletes the first."""

    @pytest.fixture(params=["archive", "delete"])
    def strategy(self, request: pytest.FixtureRequest) -> str:
        return str(request.param)

    @pytest.fixture
    async def store(
        self, conn: aiosqlite.Connection, journaling: bool, strategy: str
    ) -> SqliteEngravaCore:
        s = await new_store(conn, journaling=journaling, ttl_strategy=strategy)
        for name in ("expired-a", "damaged", "expired-z"):
            await s.create_thought(thought(name))
        await conn.execute(
            "UPDATE thought SET expires_at = ? WHERE thought_id LIKE '%e%'", (_LONG_AGO,)
        )
        await conn.commit()
        return s

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_candidate_refuses_the_whole_unit(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)
        await conn.execute(
            "UPDATE thought SET expires_at = ? WHERE thought_id = 'damaged'", (_LONG_AGO,)
        )
        await conn.commit()

        await _assert_refused(conn, store.cleanup_expired, damage)

    async def test_control_without_damage_the_same_unit_archives_or_deletes(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, strategy: str
    ) -> None:
        result = await store.cleanup_expired()

        assert result.expired_count == 3
        cursor = await conn.execute("SELECT COUNT(*) FROM thought")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == (3 if strategy == "archive" else 0)

    async def test_a_damaged_thought_that_has_not_expired_is_not_a_candidate(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        await store.create_thought(thought("not-expired"))
        await damage_thought(conn, "not-expired", _DAMAGES[0])

        result = await store.cleanup_expired()

        assert result.expired_count == 3

    async def test_a_pinned_damaged_thought_is_not_a_candidate(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """It is neither archived nor deleted, so the unit never writes it."""
        await damage_thought(conn, "damaged", _DAMAGES[0])
        await conn.execute(
            "UPDATE thought SET expires_at = ?, pinned = 1 WHERE thought_id = 'damaged'",
            (_LONG_AGO,),
        )
        await conn.commit()

        result = await store.cleanup_expired()

        assert (result.expired_count, result.pinned_kept_count) == (2, 1)


def _policy(**overrides: object) -> HygienePolicyConfig:
    params: dict[str, object] = {
        "enabled": True,
        "min_inactivity_age_seconds": 0,
        "eviction_threshold": 1.0,
        "auto_gc_enabled": True,
        "gc_min_archive_age_cycles": 0,
        "gc_restore_window_seconds": 0,
    }
    params.update(overrides)
    return HygienePolicyConfig(**params)  # type: ignore[arg-type]


class TestHygiene:
    """``run_hygiene`` after its access flush is one unit: archive and GC share one check."""

    @pytest.fixture
    async def store(self, conn: aiosqlite.Connection, journaling: bool) -> SqliteEngravaCore:
        s = await new_store(conn, journaling=journaling, hygiene_policy=_policy())
        # One cold thought the archive stage would archive, one hygiene-archived thought
        # the GC stage would reap.
        await s.create_thought(thought("cold", action_outcome_score=0.0))
        await s.create_thought(thought("damaged"))
        await conn.execute(
            "UPDATE thought SET lifecycle_status = 'ARCHIVED', archived_at_cycle = 1, "
            "archived_at = ? WHERE thought_id = 'damaged'",
            (_LONG_AGO,),
        )
        await conn.commit()
        return s

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_damage_met_at_the_gc_stage_leaves_the_archive_stage_unwritten(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(conn, lambda: store.run_hygiene(current_cycle=1000), damage)

        cursor = await conn.execute("SELECT lifecycle_status FROM thought WHERE thought_id='cold'")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == "ACTIVE"

    async def test_control_without_damage_both_stages_run(self, store: SqliteEngravaCore) -> None:
        result = await store.run_hygiene(current_cycle=1000)

        assert result.archived_count == 1
        assert result.gc_count >= 1

    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_a_damaged_active_thought_is_met_while_the_candidates_are_read(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await store.create_thought(thought("damaged-active"))
        await damage_thought(conn, "damaged-active", damage)

        await _assert_refused(
            conn,
            lambda: store.run_hygiene(current_cycle=1000),
            damage,
            record_id="damaged-active",
        )

    async def test_a_dry_run_reads_the_candidates_and_names_the_same_record(
        self, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        s = await new_store(conn, journaling=journaling, hygiene_policy=_policy(dry_run=True))
        await s.create_thought(thought("damaged"))
        await damage_thought(conn, "damaged", _DAMAGES[0])

        await _assert_refused(conn, lambda: s.run_hygiene(current_cycle=1000), _DAMAGES[0])


class TestOrphanRetirement:
    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_a_damaged_reflection_refuses_the_sweep_before_it_retires_any(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        s = await new_store(conn, journaling=journaling)
        await s.create_thought(
            thought("orphan", thought_type=ThoughtType.REFLECTION, source_type="DREAMING")
        )
        await s.create_thought(thought("damaged", thought_type=ThoughtType.REFLECTION))
        await damage_thought(conn, "damaged", damage)

        await _assert_refused(conn, s.retire_orphan_reflections, damage)
