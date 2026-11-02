"""An extension map may not register one of the four mutation verbs.

``CREATE``, ``UPDATE``, ``DELETE`` and ``INVALIDATE`` are reserved: the parser recognises them
ahead of any extension. ``execute_mindql`` and the executor (for a direct user) refuse a map that
registers one, whatever the query, before anything runs. An ordinary extension still works.
"""

from __future__ import annotations

import pytest

from engrava import MindQLExtension
from engrava.mindql.executor import MindQLExecutor
from engrava.mindql.parser import MindQLParseError, parse
from tests._mindql_mutation_support import hand_built, seeded_store, table_rows

_VERBS = ["CREATE", "UPDATE", "DELETE", "INVALIDATE"]


async def _handler(accessor: object, args: list[str]) -> list[dict[str, object]]:
    del accessor, args
    return [{"ran": True}]


def _extension(name: str) -> dict[str, MindQLExtension]:
    return {name: MindQLExtension(command_name=name, handler=_handler, description="probe")}


class TestTheStoreRefusesTheMap:
    """``execute_mindql`` checks the map before it dispatches or runs anything."""

    @pytest.mark.parametrize("verb", [*_VERBS, "create", "Update"])
    @pytest.mark.parametrize("query_text", ["FIND thoughts", "COUNT thoughts"])
    async def test_a_read_query_with_such_a_map_is_refused(
        self, verb: str, query_text: str
    ) -> None:
        """The read is not run: the error comes first."""
        conn, store, _ = await seeded_store()
        try:
            with pytest.raises(MindQLParseError, match="reserved"):
                await store.execute_mindql(parse(query_text), extensions=_extension(verb))
        finally:
            await conn.close()

    @pytest.mark.parametrize("verb", _VERBS)
    async def test_a_mutation_with_such_a_map_is_not_dispatched(self, verb: str) -> None:
        """The delete does not happen when the map is refused."""
        conn, store, _ = await seeded_store()
        try:
            before = await table_rows(conn, "thought")

            with pytest.raises(MindQLParseError, match="reserved"):
                await store.execute_mindql(
                    hand_built("DELETE", "thought", "t-3"), extensions=_extension(verb)
                )

            assert await table_rows(conn, "thought") == before
        finally:
            await conn.close()

    async def test_an_ordinary_extension_does_not_stop_a_mutation(self) -> None:
        """The control: a map with ``PING`` is not refused, and the mutation runs."""
        conn, store, _ = await seeded_store()
        try:
            result = await store.execute_mindql(
                hand_built("DELETE", "thought", "t-3"), extensions=_extension("PING")
            )

            assert result.rows[0]["id"] == "t-3"
            assert "t-3" not in [row["thought_id"] for row in await table_rows(conn, "thought")]
        finally:
            await conn.close()


class TestTheExecutorRefusesTheMap:
    """``MindQLExecutor`` is the other entry point and holds the same rule."""

    @pytest.mark.parametrize("verb", _VERBS)
    async def test_a_direct_user_gets_the_refusal(self, verb: str) -> None:
        """Before any SQL: the error is the reserved-name one."""
        conn, _, _ = await seeded_store()
        try:
            executor = MindQLExecutor(conn, extensions=_extension(verb))

            with pytest.raises(MindQLParseError, match="reserved"):
                await executor.execute(parse("FIND thoughts"))
        finally:
            await conn.close()

    async def test_an_ordinary_extension_runs_through_both_entries(self) -> None:
        """The control: ``PING`` is registered and its handler runs."""
        conn, store, _ = await seeded_store()
        try:
            plan = parse("PING", known_extensions={"PING"})

            through_store = await store.execute_mindql(plan, extensions=_extension("PING"))
            through_executor = await MindQLExecutor(conn, extensions=_extension("PING")).execute(
                plan
            )

            assert through_store.rows == [{"ran": True}]
            assert through_executor.rows == [{"ran": True}]
        finally:
            await conn.close()
