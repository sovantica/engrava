"""A missing edge raises a typed ``EdgeNotFoundError`` that is still a ``ValueError``.

``invalidate_edge`` and ``update_edge`` used to raise a bare ``ValueError("Edge not
found: ...")``, the same type as a malformed ``valid_until``. The typed error
subclasses ``ValueError``, so a handler written for the old type keeps working.
``delete_edge`` keeps its own contract for a missing id: ``False`` without a token,
``StaleDataError`` with one.
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import aiosqlite
import pytest

import engrava
from engrava import (
    EdgeNotFoundError,
    EngravaError,
    SqliteEngravaCore,
    StaleDataError,
)
from engrava.domain.enums import (
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
)
from engrava.domain.models._revision_token import encode_revision_token
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    await s.create_thought(_thought("a"))
    await s.create_thought(_thought("b"))
    await s.create_edge(
        EdgeRecord(
            edge_id="e1",
            from_thought_id="a",
            to_thought_id="b",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.5,
            created_cycle=0,
            source=KnowledgeSource.EXPERIENCE,
        )
    )
    yield s
    await conn.close()


class TestTheErrorType:
    def test_it_is_an_engrava_error_and_a_value_error(self) -> None:
        assert issubclass(EdgeNotFoundError, EngravaError)
        assert issubclass(EdgeNotFoundError, ValueError)

    def test_it_is_the_exported_class(self) -> None:
        from engrava.domain import exceptions as domain_exceptions

        assert engrava.EdgeNotFoundError is domain_exceptions.EdgeNotFoundError
        assert "EdgeNotFoundError" in engrava.__all__

    def test_it_carries_the_id_and_the_established_message(self) -> None:
        error = EdgeNotFoundError("nope")

        assert error.edge_id == "nope"
        assert error.message == "Edge not found: nope"
        assert str(error) == "Edge not found: nope"

    def test_it_round_trips_through_pickle(self) -> None:
        original = EdgeNotFoundError("nope")

        restored = pickle.loads(pickle.dumps(original))  # noqa: S301 -- round trip of a local value

        assert type(restored) is EdgeNotFoundError
        assert restored.edge_id == "nope"
        assert restored.message == original.message
        assert str(restored) == str(original)
        assert restored.args == original.args


class TestAMissingEdge:
    async def test_invalidate_edge_raises_the_typed_error(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(EdgeNotFoundError, match="Edge not found: nope") as excinfo:
            await store.invalidate_edge("nope", "2026-01-01T00:00:00+00:00")

        assert excinfo.value.edge_id == "nope"
        assert isinstance(excinfo.value, ValueError)

    async def test_update_edge_raises_the_typed_error(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(EdgeNotFoundError, match="Edge not found: nope") as excinfo:
            await store.update_edge("nope", weight=0.2)

        assert excinfo.value.edge_id == "nope"

    async def test_a_well_formed_token_for_an_absent_edge_gets_the_typed_error(
        self, store: SqliteEngravaCore
    ) -> None:
        forged = encode_revision_token(epoch=0, entity="edge", entity_id="nope", revision=0)

        with pytest.raises(EdgeNotFoundError):
            await store.update_edge("nope", weight=0.2, expected_revision=forged)
        with pytest.raises(EdgeNotFoundError):
            await store.invalidate_edge(
                "nope", "2026-01-01T00:00:00+00:00", expected_revision=forged
            )

    async def test_an_edge_deleted_after_a_token_was_issued_gets_the_typed_error(
        self, store: SqliteEngravaCore
    ) -> None:
        versioned = await store.get_edge_versioned("e1")
        assert versioned is not None
        await store.delete_edge("e1")

        with pytest.raises(EdgeNotFoundError):
            await store.update_edge("e1", weight=0.2, expected_revision=versioned.token)

    async def test_the_read_back_after_a_write_raises_the_typed_error(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(EdgeNotFoundError, match="Edge not found: gone"):
            await store._read_back_edge("gone")

    async def test_an_old_handler_for_value_error_still_catches_it(
        self, store: SqliteEngravaCore
    ) -> None:
        caught: ValueError | None = None
        try:
            await store.update_edge("nope", weight=0.2)
        except ValueError as exc:
            caught = exc

        assert isinstance(caught, EdgeNotFoundError)


class TestOtherValueErrorsStayPlain:
    async def test_a_malformed_valid_until_is_a_plain_value_error(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(ValueError, match="ISO-8601") as excinfo:
            await store.invalidate_edge("e1", "not-a-date")

        assert type(excinfo.value) is ValueError

    async def test_a_malformed_valid_until_wins_over_a_missing_edge(
        self, store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(ValueError, match="ISO-8601") as excinfo:
            await store.invalidate_edge("nope", "not-a-date")

        assert type(excinfo.value) is ValueError

    async def test_an_inverted_interval_is_a_plain_value_error(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.update_edge("e1", valid_from="2025-01-01T00:00:00+00:00")

        with pytest.raises(ValueError, match="inverted validity interval") as excinfo:
            await store.invalidate_edge("e1", "2024-01-01T00:00:00+00:00")

        assert type(excinfo.value) is ValueError


class TestDeleteEdgeKeepsItsOwnContract:
    async def test_a_missing_id_returns_false_without_a_token(
        self, store: SqliteEngravaCore
    ) -> None:
        assert await store.delete_edge("nope") is False

    async def test_a_missing_id_raises_stale_data_with_a_token(
        self, store: SqliteEngravaCore
    ) -> None:
        versioned = await store.get_edge_versioned("e1")
        assert versioned is not None
        await store.delete_edge("e1")

        with pytest.raises(StaleDataError) as excinfo:
            await store.delete_edge("e1", expected_revision=versioned.token)

        assert not isinstance(excinfo.value, EdgeNotFoundError)
