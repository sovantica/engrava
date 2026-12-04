"""A listing and a count refuse a visibility that is not a ``ThoughtVisibility``.

``list_thoughts(visibility="nonsense")`` returned an empty list where a typo
should fail, while the search keywords already refuse such a value. This
module pins, for ``visibility`` and ``exclude_visibility`` on both
``list_thoughts`` and ``count_thoughts``:

* a ``ValueError`` that names the argument, raised before any statement runs
  and without touching the connection's transaction, including inside a
  window that holds a pending write;
* the same refusal through ``ReadOnlyEngrava``;
* the rows whose stored ``visibility`` lies outside the enum (raw SQL, a
  damaged or hand-written file), which the unfiltered count and MindQL still
  reach while the two keywords refuse the value that would name them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import aiosqlite
import pytest

from engrava import (
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.mindql.parser import parse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

Argument = Literal["visibility", "exclude_visibility"]
Method = Literal["list_thoughts", "count_thoughts"]

_METHODS: tuple[Method, ...] = ("list_thoughts", "count_thoughts")
_ARGUMENTS: tuple[Argument, ...] = ("visibility", "exclude_visibility")
# Values that are not a ThoughtVisibility member or its exact string value.
_REFUSED: tuple[object, ...] = ("nonsense", "", "PUBLIC", b"public", 1)


def _thought(thought_id: str, visibility: ThoughtVisibility | None = None) -> ThoughtRecord:
    """Build a minimal thought with the given visibility (the default when ``None``)."""
    extra = {} if visibility is None else {"visibility": visibility}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="essence",
        content="essence",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata={},
        **extra,
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store with one thought per visibility value."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        await s.create_thought(_thought("t-private", ThoughtVisibility.PRIVATE))
        await s.create_thought(_thought("t-selective", ThoughtVisibility.SELECTIVE))
        await s.create_thought(_thought("t-public", ThoughtVisibility.PUBLIC))
        yield s
    finally:
        await conn.close()


def _call(
    target: SqliteEngravaCore | ReadOnlyEngrava, method: Method, argument: Argument, value: object
) -> Awaitable[object]:
    """Call ``method`` on ``target`` with ``argument`` set to ``value`` (and nothing else)."""
    bound: Callable[..., Awaitable[object]] = getattr(target, method)
    return bound(**{argument: value})


async def _trace(store: SqliteEngravaCore) -> list[str]:
    """Return a list that collects every statement the store's connection runs from now on."""
    statements: list[str] = []
    await store._db.set_trace_callback(statements.append)
    return statements


class TestRefusal:
    """An unknown value is a caller error, raised before any statement runs."""

    @pytest.mark.parametrize("method", _METHODS)
    @pytest.mark.parametrize("argument", _ARGUMENTS)
    @pytest.mark.parametrize("value", _REFUSED, ids=repr)
    async def test_value_error_naming_the_argument_and_no_statement(
        self, store: SqliteEngravaCore, method: Method, argument: Argument, value: object
    ) -> None:
        statements = await _trace(store)
        in_transaction = store._db.in_transaction

        with pytest.raises(ValueError, match=rf"^{argument} must be") as raised:
            await _call(store, method, argument, value)

        assert statements == []
        assert store._db.in_transaction is in_transaction
        message = str(raised.value)
        assert message.startswith(f"{argument} must be")
        assert repr(value) in message
        for allowed in ThoughtVisibility:
            assert repr(allowed.value) in message

    @pytest.mark.parametrize("method", _METHODS)
    @pytest.mark.parametrize("argument", _ARGUMENTS)
    @pytest.mark.parametrize("value", _REFUSED, ids=repr)
    async def test_inside_a_window_with_a_pending_write(
        self, store: SqliteEngravaCore, method: Method, argument: Argument, value: object
    ) -> None:
        async with store.suspend_auto_commit():
            await store.create_thought(_thought("t-pending", ThoughtVisibility.PUBLIC))
            assert store._db.in_transaction
            statements = await _trace(store)

            with pytest.raises(ValueError, match=rf"^{argument} must be"):
                await _call(store, method, argument, value)

            assert statements == []
            assert store._db.in_transaction
            # The window still holds its write: the count sees the pending row.
            assert await store.count_thoughts(visibility="public") == 2

        assert not store._db.in_transaction
        assert await store.count_thoughts(visibility="public") == 2

    @pytest.mark.parametrize("argument", _ARGUMENTS)
    async def test_the_other_keyword_is_not_blamed(
        self, store: SqliteEngravaCore, argument: Argument
    ) -> None:
        other: Argument = "exclude_visibility" if argument == "visibility" else "visibility"

        with pytest.raises(ValueError, match=rf"^{argument} must be"):
            await store.count_thoughts(**{argument: "nonsense", other: "public"})

    @pytest.mark.parametrize("method", _METHODS)
    @pytest.mark.parametrize("argument", _ARGUMENTS)
    @pytest.mark.parametrize("value", [ThoughtVisibility.PUBLIC, "public"], ids=repr)
    async def test_a_member_and_its_value_are_not_refused(
        self, store: SqliteEngravaCore, method: Method, argument: Argument, value: object
    ) -> None:
        result = await _call(store, method, argument, value)

        if method == "count_thoughts":
            assert result == (1 if argument == "visibility" else 2)
        else:
            assert isinstance(result, list)
            assert len(result) == (1 if argument == "visibility" else 2)


class TestReadOnlyEngravaRefuses:
    """The view forwards the value, so the refusal is the store's own."""

    @pytest.mark.parametrize("method", _METHODS)
    @pytest.mark.parametrize("argument", _ARGUMENTS)
    @pytest.mark.parametrize("value", _REFUSED, ids=repr)
    async def test_same_value_error(
        self, store: SqliteEngravaCore, method: Method, argument: Argument, value: object
    ) -> None:
        with pytest.raises(ValueError, match=rf"^{argument} must be") as from_store:
            await _call(store, method, argument, value)
        statements = await _trace(store)

        with pytest.raises(ValueError, match=rf"^{argument} must be") as from_view:
            await _call(ReadOnlyEngrava(store), method, argument, value)

        assert statements == []
        assert str(from_view.value) == str(from_store.value)


class TestStoredValuesOutsideTheEnum:
    """Rows written with raw SQL: reachable by the count and MindQL, not by the keywords."""

    @pytest.fixture
    async def damaged(self, store: SqliteEngravaCore) -> SqliteEngravaCore:
        """The store above plus two rows stored as ``''`` and ``'nonsense'``."""
        await store.create_thought(_thought("t-empty"))
        await store.create_thought(_thought("t-nonsense"))
        for thought_id, stored in (("t-empty", ""), ("t-nonsense", "nonsense")):
            await store._db.execute(
                "UPDATE thought SET visibility = ? WHERE thought_id = ?", (stored, thought_id)
            )
        await store._db.commit()
        return store

    async def test_an_unfiltered_count_counts_them(self, damaged: SqliteEngravaCore) -> None:
        assert await damaged.count_thoughts() == 5

    async def test_an_exclusion_of_a_real_value_counts_them(
        self, damaged: SqliteEngravaCore
    ) -> None:
        assert await damaged.count_thoughts(exclude_visibility="public") == 4
        assert await damaged.count_thoughts(exclude_visibility="private") == 4
        assert await damaged.count_thoughts(visibility="public") == 1

    @pytest.mark.parametrize(
        ("stored", "expected_id"), [("", "t-empty"), ("nonsense", "t-nonsense")]
    )
    async def test_mindql_find_and_count_reach_them(
        self, damaged: SqliteEngravaCore, stored: str, expected_id: str
    ) -> None:
        found = await damaged.execute_mindql(parse(f"FIND thoughts WHERE visibility = '{stored}'"))
        counted = await damaged.execute_mindql(
            parse(f"COUNT thoughts WHERE visibility = '{stored}'")
        )

        assert [row["thought_id"] for row in found.rows] == [expected_id]
        assert counted.count == 1

    @pytest.mark.parametrize("method", _METHODS)
    @pytest.mark.parametrize("argument", _ARGUMENTS)
    @pytest.mark.parametrize("stored", ["", "nonsense"])
    async def test_the_keywords_refuse_the_value_that_would_name_them(
        self, damaged: SqliteEngravaCore, method: Method, argument: Argument, stored: str
    ) -> None:
        before = await damaged.count_thoughts()

        with pytest.raises(ValueError, match=rf"^{argument} must be"):
            await _call(damaged, method, argument, stored)

        assert await damaged.count_thoughts() == before == 5
