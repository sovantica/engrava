"""``ReadOnlyEngrava`` refuses each MindQL mutation before it evaluates anything.

All ten pairs, parsed and hand-built, raise ``ReadOnlyViolationError`` naming the command. The
refusal is the first thing the view does: a malformed plan, an extension map whose truth test
raises, and a wrapped store without ``execute_mindql`` all still end in the same error, the
suppression context is never entered and nothing reaches the wrapped store.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import ReadOnlyEngrava, ReadOnlyViolationError
from engrava.mindql.parser import MindQLAssignment, MindQLCommand, MindQLQuery, parse
from tests._mindql_mutation_support import (
    FUTURE,
    hand_built,
    journal_types,
    seeded_store,
    table_rows,
)
from tests.test_read_only_view_covers_every_write import _BoundarySpy, _MinimalReadStore

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

    from engrava import SqliteEngravaCore

_TEXTS: dict[tuple[str, str], str] = {
    ("CREATE", "thought"): (
        "CREATE THOUGHT 'n-1' SET thought_type = OBSERVATION, essence = 'x', content = 'y', "
        "priority = P2, lifecycle_status = ACTIVE, source = 's'"
    ),
    ("UPDATE", "thought"): "UPDATE THOUGHT 't-1' SET essence = 'x'",
    ("DELETE", "thought"): "DELETE THOUGHT 't-3'",
    ("INVALIDATE", "thought"): f"INVALIDATE THOUGHT 't-1' AT '{FUTURE}'",
    ("CREATE", "edge"): (
        "CREATE EDGE 'n-e' SET from_thought_id = 't-2', to_thought_id = 't-3', "
        "edge_type = ASSOCIATED, weight = 0.5, created_cycle = 0"
    ),
    ("UPDATE", "edge"): "UPDATE EDGE 'e-1' SET weight = 0.9",
    ("DELETE", "edge"): "DELETE EDGE 'e-1'",
    ("INVALIDATE", "edge"): f"INVALIDATE EDGE 'e-1' AT '{FUTURE}'",
    ("CREATE", "action"): (
        "CREATE ACTION 'n-a' SET source_thought_id = 't-1', action_type = TOOL_CALL, "
        "intent = 'go', status = PLANNED, verification_status = PENDING"
    ),
    ("UPDATE", "action"): "UPDATE ACTION 'a-1' SET status = EXECUTING",
}
_PAIRS = list(_TEXTS)
_IDS = [f"{verb}-{entity}" for verb, entity in _PAIRS]


class _TruthTestRaises(dict[str, object]):
    """An extension map whose truth test raises, so evaluating it at all is visible."""

    def __bool__(self) -> bool:
        msg = "the extension map was evaluated"
        raise RuntimeError(msg)

    def __len__(self) -> int:
        msg = "the extension map was measured"
        raise RuntimeError(msg)


@pytest.fixture
async def spied() -> AsyncIterator[tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy]]:
    """A seeded store behind a spy that records what reaches it."""
    conn, store, _ = await seeded_store()
    yield conn, store, _BoundarySpy(store)
    await conn.close()


async def _state(conn: aiosqlite.Connection) -> object:
    return [
        await table_rows(conn, "thought"),
        await table_rows(conn, "edge"),
        await table_rows(conn, "action"),
        await journal_types(conn),
    ]


class TestEveryMutationIsRefused:
    """Ten pairs, two ways to obtain the plan."""

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS, ids=_IDS)
    async def test_a_parsed_plan_is_refused_and_forwards_nothing(
        self,
        spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy],
        verb: str,
        entity: str,
    ) -> None:
        """State first: nothing reached the store, no suppression block, no row changed."""
        conn, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store
        before = await _state(conn)

        with pytest.raises(ReadOnlyViolationError) as raised:
            await view.execute_mindql(parse(_TEXTS[verb, entity]))

        assert spy.calls == []
        assert spy.blocks_entered == 0
        assert await _state(conn) == before
        assert raised.value.operation == "execute_mindql"
        assert verb in str(raised.value)
        assert str(raised.value) == raised.value.message

    @pytest.mark.parametrize(("verb", "entity"), _PAIRS, ids=_IDS)
    async def test_a_hand_built_plan_is_refused_the_same_way(
        self,
        spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy],
        verb: str,
        entity: str,
    ) -> None:
        """The plan need not come from ``parse()``."""
        conn, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store
        before = await _state(conn)
        plan = hand_built(verb, entity, "t-1")

        with pytest.raises(ReadOnlyViolationError) as raised:
            await view.execute_mindql(plan)

        assert spy.calls == []
        assert await _state(conn) == before
        assert verb in str(raised.value)

    async def test_the_same_plan_changes_the_store_when_it_is_not_behind_the_view(self) -> None:
        """The counter-case: the delete is real, so "nothing changed" above proves something."""
        conn, store, _ = await seeded_store()
        try:
            before = await _state(conn)

            await store.execute_mindql(parse(_TEXTS["DELETE", "thought"]))

            assert await _state(conn) != before
        finally:
            await conn.close()

    @pytest.mark.parametrize("text", ["FIND thoughts", "COUNT thoughts", "SELECT 1"])
    async def test_a_read_query_is_still_forwarded(
        self,
        spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy],
        text: str,
    ) -> None:
        """The control: the refusal is for mutations only."""
        _, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store

        await view.execute_mindql(parse(text))

        assert len(spy.calls) == 1
        assert spy.blocks_entered == 1


class TestTheRefusalComesFirst:
    """Nothing else about the call is looked at before the command is."""

    async def test_a_malformed_mutation_plan_is_still_a_read_only_violation(
        self, spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy]
    ) -> None:
        """No validation error: the view does not validate a plan it refuses."""
        _, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store
        malformed = [
            hand_built("UPDATE", "thought", "", assignments=[]),  # type: ignore[arg-type]
            hand_built("DELETE", "action", 5),  # type: ignore[arg-type]
            MindQLQuery(command=MindQLCommand.CREATE),
            MindQLQuery(
                command=MindQLCommand.UPDATE,
                table="thought",
                entity_id="t-1",
                assignments=(MindQLAssignment(("a", "b"), {1, 2}),),  # type: ignore[arg-type]
                explain=True,
                raw_sql="SELECT 1",
            ),
        ]

        for plan in malformed:
            with pytest.raises(ReadOnlyViolationError):
                await view.execute_mindql(plan)

        assert spy.calls == []

    @pytest.mark.parametrize("verb", ["CREATE", "UPDATE", "DELETE", "INVALIDATE"])
    async def test_an_extension_map_whose_truth_test_raises_is_never_evaluated(
        self,
        spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy],
        verb: str,
    ) -> None:
        """The refusal wins over the map: the map's own error never surfaces."""
        _, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store
        plan = hand_built(
            verb, "thought", "t-1", valid_until=FUTURE if verb == "INVALIDATE" else None
        )

        with pytest.raises(ReadOnlyViolationError):
            await view.execute_mindql(plan, extensions=_TruthTestRaises())  # type: ignore[arg-type]

        assert spy.calls == []

    async def test_the_same_map_does_raise_for_a_read_query(
        self, spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy]
    ) -> None:
        """The control: the map's truth test is live, so the case above is not vacuous."""
        _, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store

        with pytest.raises(RuntimeError, match="evaluated"):
            await view.execute_mindql(parse("FIND thoughts"), extensions=_TruthTestRaises())  # type: ignore[arg-type]

    async def test_the_suppression_context_is_never_entered(
        self, spied: tuple[aiosqlite.Connection, SqliteEngravaCore, _BoundarySpy]
    ) -> None:
        """Across all ten pairs, no block is entered on the wrapped store."""
        _, _, spy = spied
        view = ReadOnlyEngrava(spy)  # type: ignore[arg-type]  # a spy stands in for the store

        for pair in _PAIRS:
            with pytest.raises(ReadOnlyViolationError):
                await view.execute_mindql(parse(_TEXTS[pair]))

        assert spy.blocks_entered == 0

    async def test_a_store_without_execute_mindql_still_gives_the_violation(self) -> None:
        """The capability is not looked up first, so the missing method never gets to raise."""
        view = ReadOnlyEngrava(_MinimalReadStore())  # type: ignore[arg-type]  # a stand-in that meets the constructor's requirement only

        with pytest.raises(ReadOnlyViolationError):
            await view.execute_mindql(parse(_TEXTS["DELETE", "thought"]))
