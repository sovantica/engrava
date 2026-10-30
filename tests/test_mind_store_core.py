"""Standalone tests for engrava.

Verify that the core package works without any external-consumer dependencies.
These tests use only engrava types and SqliteEngravaCore.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    CoreThoughtRecord,
    EdgeRecord,
    EdgeType,
    EngravaError,
    InvalidTransitionError,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtNotFoundError,
    ThoughtType,
    ThoughtVisibility,
    VerificationStatus,
)
from engrava.domain.models.embedding import EmbeddingRecord
from engrava.infrastructure.sqlite.core import retrieval as _retrieval_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db(tmp_path: object) -> AsyncIterator[aiosqlite.Connection]:
    """Create an in-memory SQLite database with core schema."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    """Create a SqliteEngravaCore backed by the test database."""
    s = SqliteEngravaCore(db)
    await s._probe_fts()
    return s


def _make_thought(
    thought_id: str = "t-001",
    *,
    thought_type: ThoughtType = ThoughtType.TASK,
    essence: str = "Test thought",
    content: str = "Test thought content",
    priority: Priority = Priority.P2,
    lifecycle_status: LifecycleStatus = LifecycleStatus.CREATED,
    created_cycle: int = 0,
    updated_cycle: int = 0,
    source: str = "test",
    confidence: float = 0.8,
    source_type: KnowledgeSource = KnowledgeSource.EXPERIENCE,
    visibility: ThoughtVisibility = ThoughtVisibility.SELECTIVE,
) -> CoreThoughtRecord:
    """Helper to construct a core ThoughtRecord."""
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence,
        content=content,
        priority=priority,
        lifecycle_status=lifecycle_status,
        created_cycle=created_cycle,
        updated_cycle=updated_cycle,
        source=source,
        confidence=confidence,
        source_type=source_type,
        visibility=visibility,
    )


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------


class TestEnums:
    """Verify core enums are properly exported and functional."""

    def test_thought_type_values(self) -> None:
        assert ThoughtType.TASK.value == "TASK"
        assert ThoughtType.BELIEF.value == "BELIEF"
        assert len(ThoughtType) == 6

    def test_priority_ordering(self) -> None:
        assert Priority.P1 < Priority.P2
        assert Priority.P3 < Priority.P4

    def test_lifecycle_transitions(self) -> None:
        assert LifecycleStatus.CREATED.can_transition_to(LifecycleStatus.ACTIVE)
        assert not LifecycleStatus.ARCHIVED.can_transition_to(LifecycleStatus.CREATED)

    def test_edge_type_values(self) -> None:
        assert EdgeType.ASSOCIATED.value == "ASSOCIATED"
        assert EdgeType.SUPERSEDES.value == "SUPERSEDES"
        assert len(EdgeType) == 8

    def test_action_status_transitions(self) -> None:
        assert ActionStatus.PLANNED.can_transition_to(ActionStatus.EXECUTING)
        assert not ActionStatus.CONFIRMED.can_transition_to(ActionStatus.PLANNED)


# ---------------------------------------------------------------------------
# Exception tests
# ---------------------------------------------------------------------------


class TestExceptions:
    """Verify exception hierarchy."""

    def test_engrava_error_is_base(self) -> None:
        assert issubclass(ThoughtNotFoundError, EngravaError)
        assert issubclass(StaleDataError, EngravaError)
        assert issubclass(InvalidTransitionError, EngravaError)

    def test_thought_not_found_error(self) -> None:
        err = ThoughtNotFoundError("t-001")
        assert "t-001" in str(err)

    def test_stale_data_error(self) -> None:
        err = StaleDataError(
            entity_type="ThoughtRecord",
            entity_id="t-001",
            expected_version=5,
        )
        assert "t-001" in str(err)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestThoughtRecord:
    """Verify CoreThoughtRecord domain model."""

    def test_create_minimal(self) -> None:
        t = _make_thought()
        assert t.thought_id == "t-001"
        assert t.thought_type == ThoughtType.TASK
        assert t.confidence == 0.8

    def test_frozen(self) -> None:
        t = _make_thought()
        with pytest.raises(Exception):
            t.essence = "new"  # type: ignore[misc]

    def test_evolve(self) -> None:
        t = _make_thought()
        t2 = t.evolve(essence="Updated", updated_cycle=1)
        assert t2.essence == "Updated"
        assert t2.updated_cycle == 1
        assert t.essence == "Test thought"  # original unchanged

    def test_is_active(self) -> None:
        t = _make_thought(lifecycle_status=LifecycleStatus.ACTIVE)
        assert t.is_active()

    def test_can_transition_to(self) -> None:
        t = _make_thought(lifecycle_status=LifecycleStatus.CREATED)
        assert t.can_transition_to(LifecycleStatus.ACTIVE)
        assert not t.can_transition_to(LifecycleStatus.ARCHIVED)

    def test_is_archivable(self) -> None:
        t = _make_thought(lifecycle_status=LifecycleStatus.DONE)
        assert t.is_archivable()


class TestEmbeddingRecord:
    """Verify EmbeddingRecord created_at ISO-8601 validation."""

    def _make_embedding(self, created_at: str = "2026-03-11T00:00:00Z") -> EmbeddingRecord:
        import struct as _struct

        return EmbeddingRecord(
            embedding_id="emb-001",
            owner_type="THOUGHT",
            owner_id="t-001",
            model_name="all-MiniLM-L12-v2",
            dimension=3,
            vector_blob=_struct.pack("3f", 0.1, 0.2, 0.3),
            created_at=created_at,
        )

    def test_valid_iso8601_utc(self) -> None:
        emb = self._make_embedding("2026-03-11T00:00:00Z")
        assert emb.created_at == "2026-03-11T00:00:00Z"

    def test_valid_iso8601_offset(self) -> None:
        emb = self._make_embedding("2026-03-11T12:30:00+02:00")
        assert emb.created_at == "2026-03-11T12:30:00+02:00"

    def test_valid_iso8601_no_tz(self) -> None:
        emb = self._make_embedding("2026-03-11T00:00:00")
        assert emb.created_at == "2026-03-11T00:00:00"

    def test_invalid_created_at_rejects_banana(self) -> None:
        with pytest.raises(ValueError, match="ISO-8601"):
            self._make_embedding("banana")

    def test_invalid_created_at_rejects_partial(self) -> None:
        with pytest.raises(ValueError, match="ISO-8601"):
            self._make_embedding("2026-13-45")


# ---------------------------------------------------------------------------
# SqliteEngravaCore CRUD tests
# ---------------------------------------------------------------------------


class TestSqliteEngravaCoreThought:
    """Test thought CRUD on SqliteEngravaCore."""

    async def test_create_and_get(self, store: SqliteEngravaCore) -> None:
        t = _make_thought()
        created = await store.create_thought(t)
        assert created.thought_id == "t-001"

        fetched = await store.get_thought("t-001")
        assert fetched is not None
        assert fetched.thought_id == "t-001"
        assert fetched.essence == "Test thought"

    async def test_get_nonexistent(self, store: SqliteEngravaCore) -> None:
        result = await store.get_thought("nonexistent")
        assert result is None

    async def test_create_duplicate_raises(self, store: SqliteEngravaCore) -> None:
        t = _make_thought()
        await store.create_thought(t)
        with pytest.raises(ValueError, match="already exists"):
            await store.create_thought(t)

    async def test_update_thought(self, store: SqliteEngravaCore) -> None:
        t = _make_thought()
        await store.create_thought(t)
        updated = await store.update_thought("t-001", essence="Updated")
        assert updated.essence == "Updated"

    async def test_update_nonexistent_raises(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(ThoughtNotFoundError):
            await store.update_thought("nonexistent", essence="x")

    async def test_delete_thought(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought())
        assert await store.delete_thought("t-001")
        assert await store.get_thought("t-001") is None

    async def test_delete_nonexistent(self, store: SqliteEngravaCore) -> None:
        assert not await store.delete_thought("nonexistent")

    async def test_list_thoughts(self, store: SqliteEngravaCore) -> None:
        for i in range(3):
            await store.create_thought(_make_thought(thought_id=f"t-{i:03d}", updated_cycle=i))
        results = await store.list_thoughts(limit=10)
        assert len(results) == 3

    async def test_list_thoughts_filter_priority(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001", priority=Priority.P1))
        await store.create_thought(_make_thought("t-002", priority=Priority.P3))
        results = await store.list_thoughts(priority="P1")
        assert len(results) == 1
        assert results[0].priority == Priority.P1


class TestSqliteEngravaCoreEdge:
    """Test edge CRUD on SqliteEngravaCore."""

    async def test_create_and_get_edges(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-a"))
        await store.create_thought(_make_thought("t-b"))

        edge = EdgeRecord(
            edge_id="e-001",
            from_thought_id="t-a",
            to_thought_id="t-b",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.9,
            created_cycle=0,
            source=KnowledgeSource.EXPERIENCE,
        )
        await store.create_edge(edge)

        edges = await store.get_edges("t-a", direction="OUT")
        assert len(edges) == 1
        assert edges[0].edge_type == EdgeType.ASSOCIATED

    async def test_get_edges_limit_none_preserves_unbounded_behaviour(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """``limit=None`` (the default) is unchanged: every matching edge is returned."""
        await store.create_thought(_make_thought("t-a"))
        async with store.suspend_auto_commit():
            for i in range(5):
                await store.create_thought(_make_thought(f"t-n-{i}"))
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"e-{i}",
                        from_thought_id="t-a",
                        to_thought_id=f"t-n-{i}",
                        edge_type=EdgeType.ASSOCIATED,
                        weight=(i + 1) / 10,
                        created_cycle=0,
                    ),
                )

        edges = await store.get_edges("t-a", direction="OUT")
        assert len(edges) == 5

    async def test_get_edges_limit_bounds_result_to_highest_weight(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A ``limit`` keeps the highest-``weight`` edges, not an arbitrary subset."""
        await store.create_thought(_make_thought("t-hub"))
        weights = [0.1, 0.9, 0.5, 0.7, 0.3]
        async with store.suspend_auto_commit():
            for i, w in enumerate(weights):
                await store.create_thought(_make_thought(f"t-hub-n-{i}"))
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"e-hub-{i}",
                        from_thought_id="t-hub",
                        to_thought_id=f"t-hub-n-{i}",
                        edge_type=EdgeType.ASSOCIATED,
                        weight=w,
                        created_cycle=0,
                    ),
                )

        edges = await store.get_edges("t-hub", direction="OUT", limit=2)
        assert len(edges) == 2
        assert [e.weight for e in edges] == sorted(weights, reverse=True)[:2]

    async def test_get_edges_limit_bounds_rows_read_at_sql_layer(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A large adjacency proves the bound is enforced in SQL, not after ``fetchall()``.

        Instruments the actual number of rows the SQLite cursor hands back to
        Python for the ``get_edges`` call — not just the length of the final
        returned list — so a regression that reintroduces "fetch everything,
        then slice in Python" would still fail this even though its *final*
        result would look identical.
        """
        await store.create_thought(_make_thought("t-hub-large"))
        hub_edge_count = 600
        async with store.suspend_auto_commit():
            for i in range(hub_edge_count):
                await store.create_thought(_make_thought(f"t-hub-large-n-{i}"))
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"e-hub-large-{i}",
                        from_thought_id="t-hub-large",
                        to_thought_id=f"t-hub-large-n-{i}",
                        edge_type=EdgeType.ASSOCIATED,
                        weight=(i + 1) / (hub_edge_count + 1),
                        created_cycle=0,
                    ),
                )

        # The one-time PRAGMA that builds an edge read's select list is not part of the read.
        await store._edge_select_list()
        rows_read: list[int] = []
        real_fetchall = aiosqlite.Cursor.fetchall

        async def _counting_fetchall(self: aiosqlite.Cursor) -> list[aiosqlite.Row]:
            result = list(await real_fetchall(self))
            rows_read.append(len(result))
            return result

        monkeypatch.setattr(aiosqlite.Cursor, "fetchall", _counting_fetchall)

        bound = 10
        edges = await store.get_edges("t-hub-large", direction="OUT", limit=bound)

        assert len(edges) == bound
        # Every row the cursor ever handed back across this call sums to
        # exactly the bound, not the underlying 600-edge adjacency — proving
        # the LIMIT is enforced in SQL, not by truncating an already-fetched
        # Python list.
        assert sum(rows_read) == bound

    async def test_get_edges_rejects_negative_limit(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A negative ``limit`` is rejected before it reaches SQL.

        SQLite reads a negative ``LIMIT`` as "no limit", so an unvalidated
        negative value would silently return every edge instead of raising.
        The message must name both the argument and the offending value — an
        unanchored search for the value's ``repr`` is not enough: ``-1`` is a
        substring of ``-1000000``, so a fix that always reported
        ``-1000000`` would still satisfy a bare ``match`` on ``-1``'s
        ``repr``. Anchoring the pattern at the end of the message (the value
        is always the last thing in it) rules that out.

        "Before it reaches SQL" is checked, not just claimed: the
        connection's own ``execute`` is replaced with a function that fails
        the test if it is ever invoked, so a fix that ran the query and only
        then raised the same ``ValueError`` would still be caught, not just
        one that never runs the query at all.
        """
        await store.create_thought(_make_thought("t-hub-neg"))
        async with store.suspend_auto_commit():
            for i in range(3):
                await store.create_thought(_make_thought(f"t-hub-neg-n-{i}"))
                await store.create_edge(
                    EdgeRecord(
                        edge_id=f"e-hub-neg-{i}",
                        from_thought_id="t-hub-neg",
                        to_thought_id=f"t-hub-neg-n-{i}",
                        edge_type=EdgeType.ASSOCIATED,
                        weight=(i + 1) / 10,
                        created_cycle=0,
                    ),
                )

        execute_called = False

        async def _fail_if_executed(*_args: object, **_kwargs: object) -> object:
            nonlocal execute_called
            execute_called = True
            msg = "get_edges ran a query before validating a negative limit"
            raise AssertionError(msg)

        monkeypatch.setattr(store._db, "execute", _fail_if_executed)

        for bad_limit in (-1, -1_000_000):
            with pytest.raises(
                ValueError,
                match=rf"limit.*{re.escape(repr(bad_limit))}$",
            ):
                await store.get_edges("t-hub-neg", direction="OUT", limit=bad_limit)
            assert not execute_called

    async def test_get_edges_limit_zero_returns_empty_list(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """``limit=0`` is a valid bound: it returns no edges, not every edge."""
        await store.create_thought(_make_thought("t-hub-zero"))
        await store.create_thought(_make_thought("t-hub-zero-n"))
        await store.create_edge(
            EdgeRecord(
                edge_id="e-hub-zero",
                from_thought_id="t-hub-zero",
                to_thought_id="t-hub-zero-n",
                edge_type=EdgeType.ASSOCIATED,
                weight=0.5,
                created_cycle=0,
            ),
        )

        edges = await store.get_edges("t-hub-zero", direction="OUT", limit=0)
        assert edges == []

    async def test_get_edges_rejects_bool_limit(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``bool`` is an ``int`` subclass but never a meaningful edge count.

        As in :meth:`test_get_edges_rejects_negative_limit`, the message must
        name the offending value, anchored at the end, not just the
        argument, and the rejection must happen before any query runs —
        checked the same way, by failing the test if ``execute`` is called.
        """
        await store.create_thought(_make_thought("t-hub-bool"))

        execute_called = False

        async def _fail_if_executed(*_args: object, **_kwargs: object) -> object:
            nonlocal execute_called
            execute_called = True
            msg = "get_edges ran a query before validating a boolean limit"
            raise AssertionError(msg)

        monkeypatch.setattr(store._db, "execute", _fail_if_executed)

        for bad_limit in (True, False):
            with pytest.raises(
                TypeError,
                match=rf"limit.*{re.escape(repr(bad_limit))}$",
            ):
                await store.get_edges("t-hub-bool", direction="OUT", limit=bad_limit)
            assert not execute_called

    async def test_delete_edge(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-a"))
        await store.create_thought(_make_thought("t-b"))
        edge = EdgeRecord(
            edge_id="e-001",
            from_thought_id="t-a",
            to_thought_id="t-b",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.9,
            created_cycle=0,
        )
        await store.create_edge(edge)
        assert await store.delete_edge("e-001")


class TestSqliteEngravaCoreEmbedding:
    """Test embedding operations on SqliteEngravaCore."""

    async def test_store_and_get_embedding(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001"))
        emb = await store.store_embedding("t-001", [0.1, 0.2, 0.3])
        assert emb.dimension == 3

        fetched = await store.get_embedding("t-001")
        assert fetched is not None
        assert fetched.dimension == 3

    async def test_search_similar(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001"))
        await store.create_thought(_make_thought("t-002"))
        await store.store_embedding("t-001", [1.0, 0.0, 0.0])
        await store.store_embedding("t-002", [0.9, 0.1, 0.0])

        results = await store.search_similar([1.0, 0.0, 0.0], top_k=5)
        assert len(results) == 2
        assert results[0][0] == "t-001"

    async def test_store_embedding_reuses_rowid_for_same_embedding_id(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        await store.create_thought(_make_thought("t-001"))

        embedding_id = "emb-stable"
        await store.store_embedding("t-001", [0.1, 0.2, 0.3], embedding_id=embedding_id)
        cursor = await store._db.execute(
            "SELECT rowid FROM embedding WHERE embedding_id = ?",
            (embedding_id,),
        )
        first_row = await cursor.fetchone()
        assert first_row is not None

        await store.store_embedding("t-001", [0.3, 0.2, 0.1], embedding_id=embedding_id)
        cursor = await store._db.execute(
            "SELECT rowid, dimension FROM embedding WHERE embedding_id = ?",
            (embedding_id,),
        )
        second_row = await cursor.fetchone()

        assert second_row is not None
        assert second_row["rowid"] == first_row["rowid"]
        assert second_row["dimension"] == 3


class TestSqliteEngravaCoreAction:
    """Test action CRUD on SqliteEngravaCore."""

    async def test_create_and_get_actions(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001"))
        action = ActionRecord(
            action_id="a-001",
            source_thought_id="t-001",
            action_type=ActionType.CLI_OUTPUT,
            intent="Test action",
            status=ActionStatus.PLANNED,
            verification_status=VerificationStatus.PENDING,
        )
        await store.create_action(action)

        actions = await store.get_actions("t-001")
        assert len(actions) == 1
        assert actions[0].action_type == ActionType.CLI_OUTPUT

    async def test_get_actions_empty(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001"))
        actions = await store.get_actions("t-001")
        assert actions == []

    async def test_multiple_actions(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001"))
        for i in range(3):
            action = ActionRecord(
                action_id=f"a-{i:03d}",
                source_thought_id="t-001",
                action_type=ActionType.CLI_OUTPUT,
                intent=f"Action {i}",
                status=ActionStatus.PLANNED,
                verification_status=VerificationStatus.PENDING,
            )
            await store.create_action(action)
        actions = await store.get_actions("t-001")
        assert len(actions) == 3


class TestActionRecordStateMachine:
    """Verify ActionRecord state machine transitions."""

    def _make_action(
        self,
        status: ActionStatus = ActionStatus.PLANNED,
    ) -> ActionRecord:
        return ActionRecord(
            action_id="a-001",
            source_thought_id="t-001",
            action_type=ActionType.CLI_OUTPUT,
            intent="Test action",
            status=status,
            verification_status=VerificationStatus.PENDING,
        )

    def test_planned_to_executing(self) -> None:
        a = self._make_action(ActionStatus.PLANNED)
        assert a.can_transition_to(ActionStatus.EXECUTING)
        a2 = a.evolve(status=ActionStatus.EXECUTING)
        assert a2.status == ActionStatus.EXECUTING

    def test_planned_to_blocked(self) -> None:
        a = self._make_action(ActionStatus.PLANNED)
        assert a.can_transition_to(ActionStatus.BLOCKED)
        a2 = a.evolve(status=ActionStatus.BLOCKED)
        assert a2.status == ActionStatus.BLOCKED

    def test_executing_to_confirmed(self) -> None:
        a = self._make_action(ActionStatus.EXECUTING)
        assert a.can_transition_to(ActionStatus.CONFIRMED)
        a2 = a.evolve(status=ActionStatus.CONFIRMED)
        assert a2.status == ActionStatus.CONFIRMED

    def test_executing_to_failed(self) -> None:
        a = self._make_action(ActionStatus.EXECUTING)
        assert a.can_transition_to(ActionStatus.FAILED)
        a2 = a.evolve(status=ActionStatus.FAILED)
        assert a2.status == ActionStatus.FAILED

    def test_blocked_to_planned(self) -> None:
        a = self._make_action(ActionStatus.BLOCKED)
        assert a.can_transition_to(ActionStatus.PLANNED)
        a2 = a.evolve(status=ActionStatus.PLANNED)
        assert a2.status == ActionStatus.PLANNED

    def test_confirmed_is_terminal(self) -> None:
        a = self._make_action(ActionStatus.CONFIRMED)
        assert not a.can_transition_to(ActionStatus.PLANNED)
        assert not a.can_transition_to(ActionStatus.EXECUTING)

    def test_failed_is_terminal(self) -> None:
        a = self._make_action(ActionStatus.FAILED)
        assert not a.can_transition_to(ActionStatus.PLANNED)
        assert not a.can_transition_to(ActionStatus.EXECUTING)

    def test_invalid_planned_to_confirmed(self) -> None:
        a = self._make_action(ActionStatus.PLANNED)
        assert not a.can_transition_to(ActionStatus.CONFIRMED)
        with pytest.raises(InvalidTransitionError):
            a.evolve(status=ActionStatus.CONFIRMED)

    def test_invalid_planned_to_failed(self) -> None:
        a = self._make_action(ActionStatus.PLANNED)
        assert not a.can_transition_to(ActionStatus.FAILED)
        with pytest.raises(InvalidTransitionError):
            a.evolve(status=ActionStatus.FAILED)

    def test_invalid_executing_to_planned(self) -> None:
        a = self._make_action(ActionStatus.EXECUTING)
        assert not a.can_transition_to(ActionStatus.PLANNED)
        with pytest.raises(InvalidTransitionError):
            a.evolve(status=ActionStatus.PLANNED)

    def test_full_happy_path(self) -> None:
        a = self._make_action(ActionStatus.PLANNED)
        a = a.evolve(status=ActionStatus.EXECUTING)
        a = a.evolve(status=ActionStatus.CONFIRMED)
        assert a.status == ActionStatus.CONFIRMED

    def test_blocked_retry_path(self) -> None:
        a = self._make_action(ActionStatus.PLANNED)
        a = a.evolve(status=ActionStatus.BLOCKED)
        a = a.evolve(status=ActionStatus.PLANNED)
        a = a.evolve(status=ActionStatus.EXECUTING)
        a = a.evolve(status=ActionStatus.CONFIRMED)
        assert a.status == ActionStatus.CONFIRMED

    def test_evolve_non_status_field(self) -> None:
        a = self._make_action()
        a2 = a.evolve(intent="Updated intent")
        assert a2.intent == "Updated intent"
        assert a.intent == "Test action"

    def test_frozen(self) -> None:
        a = self._make_action()
        with pytest.raises(Exception):
            a.status = ActionStatus.EXECUTING  # type: ignore[misc]


class TestSqliteEngravaCoreSuspendCommit:
    """Test transaction control on SqliteEngravaCore."""

    async def test_suspend_auto_commit(self, store: SqliteEngravaCore) -> None:
        async with store.suspend_auto_commit():
            await store.create_thought(_make_thought("t-001"))
        # After exiting context, auto-commit should resume
        fetched = await store.get_thought("t-001")
        assert fetched is not None


# ---------------------------------------------------------------------------
# FTS5 full-text search
# ---------------------------------------------------------------------------


class TestFTS5Schema:
    """Verify that ensure_schema creates FTS5 tables and sets _fts_available."""

    async def test_thought_has_implicit_rowid(self, db: aiosqlite.Connection) -> None:
        """thought table must have implicit rowid for FTS5 content sync."""
        store = SqliteEngravaCore(db)
        await store.create_thought(_make_thought("t-001"))
        cursor = await db.execute("SELECT rowid FROM thought LIMIT 1")
        row = await cursor.fetchone()
        assert row is not None

    async def test_fts_table_exists_after_ensure_schema(self, db: aiosqlite.Connection) -> None:
        cursor = await db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='thought_fts'"
        )
        assert await cursor.fetchone() is not None

    async def test_fts_available_flag(self, store: SqliteEngravaCore) -> None:
        assert store._fts_available is True

    async def test_fts_unavailable_on_legacy_db(self) -> None:
        """search_fts returns [] when thought_fts does not exist."""
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        # Create only the thought table, no FTS5
        await conn.execute(
            "CREATE TABLE thought ("
            "  thought_id TEXT PRIMARY KEY, thought_type TEXT NOT NULL,"
            "  essence TEXT NOT NULL, content TEXT NOT NULL,"
            "  priority TEXT NOT NULL, lifecycle_status TEXT NOT NULL DEFAULT 'CREATED',"
            "  created_cycle INTEGER NOT NULL DEFAULT 0,"
            "  updated_cycle INTEGER NOT NULL DEFAULT 0,"
            "  source TEXT NOT NULL DEFAULT 'human',"
            "  confidence REAL, embedding_ref TEXT,"
            "  source_type TEXT NOT NULL DEFAULT 'EXPERIENCE',"
            "  confirmation_count INTEGER NOT NULL DEFAULT 0,"
            "  consolidated_from TEXT,"
            "  visibility TEXT NOT NULL DEFAULT 'selective'"
            ")"
        )
        await conn.commit()
        store = SqliteEngravaCore(conn)
        await store._probe_fts()
        assert store._fts_available is False
        results = await store.search_fts("anything")
        assert results == []
        await conn.close()

    async def test_user_version_set_to_current(self, db: aiosqlite.Connection) -> None:
        cursor = await db.execute("PRAGMA user_version")
        row = await cursor.fetchone()
        assert row is not None
        assert int(row[0]) == 22

    async def test_search_fts_lazy_probes_index(self, db: aiosqlite.Connection) -> None:
        """search_fts should work without an explicit _probe_fts call."""
        store = SqliteEngravaCore(db)
        await store.create_thought(
            _make_thought("t-001", essence="Kowalski report", content="Quarterly analysis")
        )
        assert store._fts_available is False
        assert store._fts_probed is False

        results = await store.search_fts("Kowalski")

        assert results == [("t-001", results[0][1])]
        assert results[0][1] > 0.0
        assert store._fts_available is True
        assert store._fts_probed is True

    async def test_ensure_schema_upgrades_v2_fts_tokenizer(self) -> None:
        """ensure_schema should rebuild core v2 FTS for hyphenated prefixes."""
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode = WAL")
        await conn.execute("PRAGMA foreign_keys = ON")

        # Build the current core schema, then roll the FTS5 index back to the
        # legacy v1 state under test: the original virtual table tokenized ``-``
        # as an operator (no ``tokenchars '-_'``), so hyphenated prefix searches
        # such as ``REQ-FUNC*`` could not match. The ``thought`` table itself is
        # left at the current schema so the current ``create_thought`` insert
        # (all core columns) seeds a row cleanly; only the FTS index + triggers
        # are downgraded and ``user_version`` is reset to 2 to mimic a database
        # that predates the hyphen-aware FTS rebuild.
        bootstrap_store = SqliteEngravaCore(conn)
        await bootstrap_store.ensure_schema()
        await conn.execute("DROP TRIGGER IF EXISTS thought_fts_insert")
        await conn.execute("DROP TRIGGER IF EXISTS thought_fts_delete")
        await conn.execute("DROP TRIGGER IF EXISTS thought_fts_update")
        await conn.execute("DROP TABLE IF EXISTS thought_fts")
        await conn.execute(
            "CREATE VIRTUAL TABLE thought_fts USING fts5("
            "  essence, content, content='thought', content_rowid='rowid'"
            ")"
        )
        await conn.execute(
            "CREATE TRIGGER thought_fts_insert AFTER INSERT ON thought BEGIN "
            "  INSERT INTO thought_fts(rowid, essence, content) "
            "  VALUES (new.rowid, new.essence, new.content); "
            "END"
        )
        await conn.execute(
            "CREATE TRIGGER thought_fts_delete AFTER DELETE ON thought BEGIN "
            "  INSERT INTO thought_fts(thought_fts, rowid, essence, content) "
            "  VALUES ('delete', old.rowid, old.essence, old.content); "
            "END"
        )
        await conn.execute(
            "CREATE TRIGGER thought_fts_update AFTER UPDATE OF essence, content ON thought BEGIN "
            "  INSERT INTO thought_fts(thought_fts, rowid, essence, content) "
            "  VALUES ('delete', old.rowid, old.essence, old.content); "
            "  INSERT INTO thought_fts(rowid, essence, content) "
            "  VALUES (new.rowid, new.essence, new.content); "
            "END"
        )
        await conn.execute("PRAGMA user_version = 2")
        await conn.commit()

        legacy_store = SqliteEngravaCore(conn)
        await legacy_store.create_thought(
            _make_thought("t-legacy", essence="General", content="REQ-FUNC-003 compliance")
        )

        upgraded_store = SqliteEngravaCore(conn)
        await upgraded_store.ensure_schema()
        results = await upgraded_store.search_fts("REQ-FUNC*")

        assert len(results) == 1
        assert results[0][0] == "t-legacy"
        await conn.close()


class TestFTS5TriggerSync:
    """Verify that FTS5 index stays in sync with thought table mutations."""

    async def test_insert_syncs_to_fts(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="Kowalski report", content="Quarterly analysis")
        )
        results = await store.search_fts("Kowalski")
        assert len(results) == 1
        assert results[0][0] == "t-001"

    async def test_update_syncs_to_fts(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="Alpha project", content="Initial draft")
        )
        await store.update_thought("t-001", essence="Beta project", updated_cycle=1)
        # Old term should not be found
        old_results = await store.search_fts("Alpha")
        assert len(old_results) == 0
        # New term should be found
        new_results = await store.search_fts("Beta")
        assert len(new_results) == 1
        assert new_results[0][0] == "t-001"

    async def test_delete_syncs_to_fts(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="Temporary note", content="Will be deleted")
        )
        assert len(await store.search_fts("Temporary")) == 1
        await store.delete_thought("t-001")
        assert len(await store.search_fts("Temporary")) == 0


class TestSearchFTS:
    """Verify search_fts results and BM25 ranking."""

    async def test_empty_query_returns_empty(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001"))
        assert await store.search_fts("") == []
        assert await store.search_fts("   ") == []

    async def test_no_match_returns_empty(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="Hello world", content="Some content")
        )
        results = await store.search_fts("nonexistent")
        assert results == []

    async def test_basic_keyword_search(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="projekt Alpha", content="Opis projektu Alpha")
        )
        await store.create_thought(
            _make_thought("t-002", essence="raport Beta", content="Opis raportu Beta")
        )
        results = await store.search_fts("Alpha")
        assert len(results) == 1
        assert results[0][0] == "t-001"

    async def test_content_field_search(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="General", content="REQ-FUNC-003 compliance")
        )
        results = await store.search_fts('"REQ-FUNC-003"')
        assert len(results) == 1
        assert results[0][0] == "t-001"

    async def test_prefix_search(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(
            _make_thought("t-001", essence="General", content="REQ-FUNC-001 first")
        )
        await store.create_thought(
            _make_thought("t-002", essence="General", content="REQ-FUNC-002 second")
        )
        results = await store.search_fts("REQ-FUNC*")
        thought_ids = {r[0] for r in results}
        assert "t-001" in thought_ids
        assert "t-002" in thought_ids

    async def test_top_k_limit(self, store: SqliteEngravaCore) -> None:
        for i in range(5):
            await store.create_thought(
                _make_thought(f"t-{i:03d}", essence=f"Topic {i}", content="common keyword")
            )
        results = await store.search_fts("common", top_k=3)
        assert len(results) == 3

    async def test_bm25_ranking_order(self, store: SqliteEngravaCore) -> None:
        """Thought with keyword in both essence and content should rank higher."""
        await store.create_thought(
            _make_thought(
                "t-low",
                essence="General note",
                content="A long text that mentions Kowalski once",
            )
        )
        await store.create_thought(
            _make_thought(
                "t-high",
                essence="Kowalski report",
                content="Kowalski delivered the Kowalski analysis",
            )
        )
        results = await store.search_fts("Kowalski")
        assert len(results) == 2
        # t-high should rank first (more occurrences, appears in essence)
        assert results[0][0] == "t-high"

    async def test_scores_are_positive(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(_make_thought("t-001", essence="Test", content="Test content"))
        results = await store.search_fts("Test")
        assert len(results) == 1
        assert results[0][1] > 0.0

    async def test_natural_language_query_with_question_mark(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        await store.create_thought(
            _make_thought(
                "t-001",
                essence="Alpha project summary",
                content="The alpha project shipped successfully.",
            )
        )
        results = await store.search_fts("Alpha shipped successfully?")
        assert len(results) == 1
        assert results[0][0] == "t-001"

    async def test_natural_language_query_with_currency_symbol(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        await store.create_thought(
            _make_thought(
                "t-002",
                essence="Coupon redemption note",
                content="I redeemed a $5 coupon on coffee creamer at ShopRite.",
            )
        )
        results = await store.search_fts("coffee creamer $5?")
        assert len(results) == 1
        assert results[0][0] == "t-002"


class TestSearchFTSNaturalLanguage:
    """Natural-language queries reach the FTS index under OR-matching.

    These tests pin the behaviour contract for bare (non-expert) queries:
    function words must not block a match, contractions/clitics must not
    silently miss, and pasted URLs/timestamps must never raise. Expert
    syntax (quoted phrases, uppercase boolean operators, column filters)
    is preserved unchanged by the no-regression class below.
    """

    async def test_function_words_do_not_block_match(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """An NL question matches a doc sharing only content tokens."""
        await store.create_thought(
            _make_thought(
                "t-job",
                essence="Career background",
                content="Before this job I worked as a marketing specialist at a small startup",
            )
        )
        results = await store.search_fts("what did I say about the marketing specialist job")
        thought_ids = {r[0] for r in results}
        assert "t-job" in thought_ids

    async def test_distinctive_tokens_plus_function_words_match(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """Distinctive content tokens plus arbitrary function words still match."""
        await store.create_thought(
            _make_thought(
                "t-dog",
                essence="Pet anecdote",
                content="I told you about my sisters dog last week",
            )
        )
        results = await store.search_fts("what was the thing about my sisters dog")
        thought_ids = {r[0] for r in results}
        assert "t-dog" in thought_ids

    async def test_contraction_query_matches(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A possessive/contraction query splits on the clitic and still matches."""
        await store.create_thought(
            _make_thought(
                "t-sister",
                essence="Family note",
                content="My sister's dog is a golden retriever",
            )
        )
        results = await store.search_fts("sister's")
        thought_ids = {r[0] for r in results}
        assert "t-sister" in thought_ids

    async def test_non_english_clitic_query_matches(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A French elision query splits on the apostrophe and still matches."""
        await store.create_thought(
            _make_thought(
                "t-ecole",
                essence="Langue note",
                content="l'école française est fermée",
            )
        )
        results = await store.search_fts("l'école")
        thought_ids = {r[0] for r in results}
        assert "t-ecole" in thought_ids

    async def test_url_query_does_not_raise(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A pasted URL is tokenized, not read as a column filter — no crash."""
        await store.create_thought(
            _make_thought(
                "t-url",
                essence="Docs link",
                content="see the example.com documentation for details",
            )
        )
        results = await store.search_fts("see http://example.com docs")
        assert isinstance(results, list)

    async def test_url_fragments_become_useful_terms(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """URL fragments become OR-terms that match a doc mentioning the host."""
        await store.create_thought(
            _make_thought(
                "t-url",
                essence="Docs link",
                content="see the example.com documentation for details",
            )
        )
        results = await store.search_fts("see http://example.com docs")
        thought_ids = {r[0] for r in results}
        assert "t-url" in thought_ids

    async def test_timestamp_query_does_not_raise(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A bare timestamp token (``12:30``) is sanitized, never read as a column."""
        await store.create_thought(
            _make_thought(
                "t-meeting",
                essence="Calendar",
                content="meeting scheduled at half past noon",
            )
        )
        results = await store.search_fts("meeting at 12:30")
        assert isinstance(results, list)

    async def test_or_ranking_prefers_all_distinctive_tokens(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A doc with all distinctive tokens outranks one with a single low-info token."""
        await store.create_thought(
            _make_thought(
                "t-all",
                essence="Marketing role",
                content="the marketing specialist startup job summary",
            )
        )
        await store.create_thought(
            _make_thought(
                "t-one",
                essence="Unrelated",
                content="a note about the job and nothing else relevant here",
            )
        )
        results = await store.search_fts("marketing specialist startup job")
        assert len(results) >= 2
        assert results[0][0] == "t-all"

    async def test_malformed_expression_degrades_to_empty(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A residual malformed FTS5 expression degrades to no hits, not a crash."""
        await store.create_thought(
            _make_thought("t-x", essence="General", content="some indexable content")
        )
        # Force a syntactically invalid MATCH expression past the normalizer to
        # exercise the defense-in-depth degradation in search_fts.
        monkeypatch.setattr(
            _retrieval_module,
            "_normalize_fts_query",
            lambda _query: 'unterminated "phrase',
        )
        with caplog.at_level(logging.WARNING):
            results = await store.search_fts("anything")
        assert results == []
        assert any("FTS MATCH failed" in record.message for record in caplog.records)


class TestSearchFTSExpertSyntaxPreserved:
    """Expert FTS syntax keeps its current semantics after the OR change.

    Each test here must pass both before and after the natural-language
    OR-matching change: quoted phrases, hyphenated prefixes, uppercase
    boolean operators, and whitelisted column filters are untouched.
    """

    async def test_quoted_phrase_keeps_phrase_semantics(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A quoted phrase matches only adjacent terms, not scattered tokens."""
        await store.create_thought(
            _make_thought(
                "t-adjacent",
                essence="Outing",
                content="we visited the dog park yesterday",
            )
        )
        await store.create_thought(
            _make_thought(
                "t-scattered",
                essence="Notes",
                content="the dog slept while we walked to the car park",
            )
        )
        results = await store.search_fts('"dog park"')
        thought_ids = {r[0] for r in results}
        assert thought_ids == {"t-adjacent"}

    async def test_hyphenated_prefix_matches_identifier(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A hyphenated prefix query still matches an identifier doc."""
        await store.create_thought(
            _make_thought(
                "t-id",
                essence="General",
                content="REQ-FUNC-003 compliance",
            )
        )
        results = await store.search_fts("REQ-FUNC*")
        thought_ids = {r[0] for r in results}
        assert "t-id" in thought_ids

    async def test_uppercase_and_keeps_conjunction(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """``cats AND dogs`` requires both terms (expert mode)."""
        await store.create_thought(
            _make_thought("t-both", essence="Pets", content="cats and dogs together")
        )
        await store.create_thought(
            _make_thought("t-cats", essence="Pets", content="just cats here")
        )
        results = await store.search_fts("cats AND dogs")
        thought_ids = {r[0] for r in results}
        assert thought_ids == {"t-both"}

    async def test_lowercase_not_is_ordinary_term(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """Lowercase ``not`` is an ordinary OR-term, not a boolean operator."""
        await store.create_thought(
            _make_thought(
                "t-trip",
                essence="Travel",
                content="why did the trip happen and where did we go",
            )
        )
        # If 'not' were treated as a boolean NOT, this would error or exclude.
        results = await store.search_fts("why did I not go")
        thought_ids = {r[0] for r in results}
        assert "t-trip" in thought_ids

    async def test_whitelisted_essence_column_filter(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """``essence:meeting`` still filters on the essence column."""
        await store.create_thought(
            _make_thought("t-ess", essence="meeting agenda", content="unrelated body")
        )
        await store.create_thought(
            _make_thought("t-body", essence="agenda", content="meeting body text")
        )
        results = await store.search_fts("essence:meeting")
        thought_ids = {r[0] for r in results}
        assert thought_ids == {"t-ess"}

    async def test_whitelisted_content_column_filter(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """``content:meeting`` still filters on the content column."""
        await store.create_thought(
            _make_thought("t-ess", essence="meeting agenda", content="unrelated body")
        )
        await store.create_thought(
            _make_thought("t-body", essence="agenda", content="meeting body text")
        )
        results = await store.search_fts("content:meeting")
        thought_ids = {r[0] for r in results}
        assert thought_ids == {"t-body"}

    async def test_unknown_column_filter_is_sanitized(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A non-whitelisted ``word:value`` token is sanitized — no column error."""
        await store.create_thought(
            _make_thought("t-rand", essence="General", content="randomword value pairing")
        )
        # Must not raise "no such column: randomword".
        results = await store.search_fts("randomword:value")
        thought_ids = {r[0] for r in results}
        assert "t-rand" in thought_ids

    async def test_empty_and_unsafe_queries_return_empty(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """Empty, whitespace-only, and only-unsafe-char queries return empty cleanly."""
        await store.create_thought(_make_thought("t-x", essence="x", content="x"))
        assert await store.search_fts("") == []
        assert await store.search_fts("   ") == []
        assert await store.search_fts("!!! @@@ ###") == []
