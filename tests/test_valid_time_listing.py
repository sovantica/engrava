"""``valid_time=`` on ``list_thoughts`` and ``count_thoughts``.

Pins, beyond the semantics (``tests/test_valid_time_oracle.py``):

* the predicate is applied before ``LIMIT`` / ``OFFSET``, so every page of a filtered
  listing is the slice of the filtered sequence it names, a non-final page is full,
  offsets count in the filtered sequence, and the count equals the length of that
  sequence;
* it combines with every existing listing filter by ``AND``: rows matching both, only
  the valid-time predicate and only the other one are told apart;
* the read-only view and the read protocol carry the keyword, and the view forwards it.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Literal

import aiosqlite
import pytest

from engrava import (
    FieldOp,
    FieldPredicate,
    MetadataFilter,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ValidTime,
)
from engrava.domain.protocols.engrava_read import EngravaReadProtocol
from engrava.infrastructure.read_only_store import _StoreReadsBeyondTheProtocol
from tests._valid_time_support import (
    FACTORIAL_AT,
    MID,
    T1,
    T3,
    T4,
    factorial_ids,
    populate_factorial,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from engrava import ThoughtRecord

OrderBy = Literal["updated_cycle", "updated_at", "created_at"]
ORDER_VALUES: tuple[OrderBy, ...] = ("updated_cycle", "updated_at", "created_at")
#: Three predicates that select the same rows of the alternating fixture below.
SAME_ROWS = (
    ValidTime.at(MID),
    ValidTime.within(T1, T3),
    ValidTime.between(T1, T3),
)
ROW_COUNT = 14


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await conn.close()


async def _populate_alternating(store: SqliteEngravaCore) -> set[str]:
    """Store ROW_COUNT rows alternately inside and outside the probe; return the inside ids."""
    included: set[str] = set()
    for index in range(ROW_COUNT):
        inside = index % 2 == 0
        thought_id = f"row-{index:02d}"
        await store.create_thought(
            thought(
                thought_id,
                updated_cycle=index,
                valid_from=T1 if inside else T3,
                valid_until=T3 if inside else T4,
            )
        )
        if inside:
            included.add(thought_id)
    return included


def _ids(thoughts: list[ThoughtRecord]) -> list[str]:
    return [t.thought_id for t in thoughts]


class TestPages:
    """Each page is the slice of the filtered sequence; the count is its length."""

    @pytest.mark.parametrize("predicate", SAME_ROWS)
    @pytest.mark.parametrize("order_by", ORDER_VALUES)
    async def test_every_page_is_a_slice_of_the_filtered_sequence(
        self,
        store: SqliteEngravaCore,
        predicate: ValidTime,
        order_by: OrderBy,
    ) -> None:
        included = await _populate_alternating(store)
        everything = await store.list_thoughts(order_by=order_by, limit=1000)
        sequence = [t.thought_id for t in everything if t.thought_id in included]
        assert len(sequence) == ROW_COUNT // 2
        assert len(everything) == ROW_COUNT, "the unfiltered listing must hold the excluded rows"

        limit = 3
        pages = [
            await store.list_thoughts(
                valid_time=predicate,
                order_by=order_by,
                limit=limit,
                offset=offset,
            )
            for offset in range(0, len(sequence) + limit, limit)
        ]

        for number, page in enumerate(pages):
            offset = number * limit
            assert _ids(page) == sequence[offset : offset + limit], (number, offset)
            if offset + limit < len(sequence):
                assert len(page) == limit, f"page {number} is not full"
        assert [i for page in pages for i in _ids(page)] == sequence
        assert await store.count_thoughts(valid_time=predicate) == len(sequence)

    async def test_an_offset_counts_in_the_filtered_sequence(
        self, store: SqliteEngravaCore
    ) -> None:
        included = await _populate_alternating(store)
        everything = await store.list_thoughts(limit=1000)
        sequence = [t.thought_id for t in everything if t.thought_id in included]

        for offset in (1, 2, 5):
            page = await store.list_thoughts(valid_time=SAME_ROWS[0], limit=4, offset=offset)

            assert _ids(page) == sequence[offset : offset + 4], offset

    async def test_a_page_past_the_end_is_empty_and_limit_zero_returns_nothing(
        self, store: SqliteEngravaCore
    ) -> None:
        await _populate_alternating(store)

        assert await store.list_thoughts(valid_time=SAME_ROWS[0], offset=7) == []
        assert await store.list_thoughts(valid_time=SAME_ROWS[0], limit=0) == []

    async def test_a_predicate_that_selects_nothing_lists_and_counts_nothing(
        self, store: SqliteEngravaCore
    ) -> None:
        await _populate_alternating(store)
        nothing = ValidTime.at("1999-01-01")

        assert await store.list_thoughts(valid_time=nothing) == []
        assert await store.count_thoughts(valid_time=nothing) == 0


def _conjunctions() -> list[tuple[str, dict[str, Any], set[str]]]:
    """Each existing listing filter, with the factorial rows it selects beside the predicate."""
    scope_a = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])
    return [
        ("filters", {"filters": scope_a}, factorial_ids(valid="in", scope="a")),
        ("visibility", {"visibility": "public"}, factorial_ids(valid="in", visibility="public")),
        (
            "exclude_visibility",
            {"exclude_visibility": "private"},
            factorial_ids(valid="in", visibility="public"),
        ),
        ("thought_type", {"thought_type": "TASK"}, factorial_ids(valid="in", kind="task")),
        (
            "all together",
            {
                "filters": scope_a,
                "visibility": "public",
                "exclude_visibility": "private",
                "thought_type": "TASK",
            },
            factorial_ids(valid="in", scope="a", visibility="public", kind="task"),
        ),
    ]


class TestConjunctionWithExistingFilters:
    """``valid_time`` is ANDed with every other listing filter, never replacing one."""

    @pytest.mark.parametrize(("name", "kwargs", "expected"), _conjunctions())
    async def test_list_thoughts(
        self,
        store: SqliteEngravaCore,
        name: str,
        kwargs: dict[str, Any],
        expected: set[str],
    ) -> None:
        await populate_factorial(store)
        predicate = ValidTime.at(FACTORIAL_AT)

        existing_only = {t.thought_id for t in await store.list_thoughts(limit=1000, **kwargs)}
        valid_only = {
            t.thought_id for t in await store.list_thoughts(valid_time=predicate, limit=1000)
        }
        both = {
            t.thought_id
            for t in await store.list_thoughts(valid_time=predicate, limit=1000, **kwargs)
        }

        # The fixture tells the three apart: each alone selects a strict superset.
        assert valid_only == factorial_ids(valid="in")
        assert existing_only > expected, name
        assert valid_only > expected, name
        assert both == expected, name


class TestCountConjunction:
    """``count_thoughts`` combines the predicate with the filters it already takes."""

    async def test_with_filters_and_a_column_filter(self, store: SqliteEngravaCore) -> None:
        await populate_factorial(store)
        predicate = ValidTime.at(FACTORIAL_AT)
        scope_a = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])

        assert await store.count_thoughts(valid_time=predicate, filters=scope_a) == len(
            factorial_ids(valid="in", scope="a")
        )
        assert await store.count_thoughts(valid_time=predicate, thought_type="OBSERVATION") == len(
            factorial_ids(valid="in", kind="obs")
        )
        assert await store.count_thoughts(
            valid_time=predicate, filters=scope_a, thought_type="TASK"
        ) == len(factorial_ids(valid="in", scope="a", kind="task"))
        assert await store.count_thoughts(thought_type="TASK") > await store.count_thoughts(
            valid_time=predicate, thought_type="TASK"
        )


class TestViewAndProtocol:
    """``ReadOnlyEngrava``, the read protocol and the beyond-protocol slice carry the keyword."""

    @pytest.mark.parametrize(
        "method",
        [
            SqliteEngravaCore.list_thoughts,
            ReadOnlyEngrava.list_thoughts,
            EngravaReadProtocol.list_thoughts,
            SqliteEngravaCore.count_thoughts,
            ReadOnlyEngrava.count_thoughts,
            _StoreReadsBeyondTheProtocol.count_thoughts,
        ],
        ids=lambda method: method.__qualname__,
    )
    def test_each_declaration_is_a_keyword_only_optional_valid_time(
        self, method: Callable[..., object]
    ) -> None:
        parameter = inspect.signature(method).parameters["valid_time"]

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None
        assert parameter.annotation == "ValidTime | None"

    async def test_the_view_lists_and_counts_what_the_store_does(
        self, store: SqliteEngravaCore
    ) -> None:
        await populate_factorial(store)
        view = ReadOnlyEngrava(store)
        predicate = ValidTime.at(FACTORIAL_AT)

        listed = await view.list_thoughts(valid_time=predicate, limit=1000)

        assert {t.thought_id for t in listed} == factorial_ids(valid="in")
        assert await view.count_thoughts(valid_time=predicate) == len(factorial_ids(valid="in"))

    async def test_the_view_forwards_the_keyword_by_name(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        predicate = ValidTime.at(FACTORIAL_AT)
        listed: dict[str, object] = {}
        counted: dict[str, object] = {}

        async def spy_list(*_args: object, **kwargs: object) -> list[ThoughtRecord]:
            listed.update(kwargs)
            return []

        async def spy_count(*_args: object, **kwargs: object) -> int:
            counted.update(kwargs)
            return 0

        monkeypatch.setattr(store, "list_thoughts", spy_list)
        monkeypatch.setattr(store, "count_thoughts", spy_count)
        view = ReadOnlyEngrava(store)

        await view.list_thoughts(valid_time=predicate)
        await view.count_thoughts(valid_time=predicate)

        assert listed.get("valid_time") is predicate
        assert counted.get("valid_time") is predicate

    async def test_the_view_still_satisfies_the_protocol(self, store: SqliteEngravaCore) -> None:
        assert isinstance(ReadOnlyEngrava(store), EngravaReadProtocol)
