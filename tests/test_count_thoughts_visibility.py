"""``count_thoughts`` takes the visibility filters of ``list_thoughts``.

``list_thoughts`` filters on the thought's own ``visibility`` column and
``count_thoughts`` could not, so a caller could not count the set it pages
through. This module pins:

* ``count_thoughts(visibility=, exclude_visibility=)`` equals the rows over
  every page of ``list_thoughts`` under the same keywords, alone and together
  with ``thought_type=`` and ``filters=``, with an explicit expected number
  for every case;
* ``ReadOnlyEngrava.count_thoughts`` forwards both keywords by name and
  returns the store's count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    FieldOp,
    FieldPredicate,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PRIVATE = ThoughtVisibility.PRIVATE
SELECTIVE = ThoughtVisibility.SELECTIVE
PUBLIC = ThoughtVisibility.PUBLIC

OBSERVATION = ThoughtType.OBSERVATION
NOTE = ThoughtType.NOTE

SCOPE_A = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])

# How many thoughts the fixture holds per (visibility, type, scope). Each
# visibility value has a different total (4, 7, 6) and, inside it, rows that
# match and rows that miss the type and the scope, so a count that drops any
# one term lands on a different number.
_LAYOUT: dict[ThoughtVisibility, dict[tuple[ThoughtType, str], int]] = {
    PRIVATE: {(OBSERVATION, "a"): 1, (OBSERVATION, "b"): 2, (NOTE, "a"): 1},
    SELECTIVE: {(OBSERVATION, "a"): 2, (OBSERVATION, "b"): 1, (NOTE, "a"): 3, (NOTE, "b"): 1},
    PUBLIC: {(OBSERVATION, "a"): 3, (OBSERVATION, "b"): 1, (NOTE, "a"): 1, (NOTE, "b"): 1},
}

_PAGE = 3


def _thought(
    thought_id: str,
    *,
    visibility: ThoughtVisibility,
    thought_type: ThoughtType,
    scope: str,
    updated_cycle: int,
) -> ThoughtRecord:
    """Build a thought with the given visibility, type and scope, otherwise default."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence="essence",
        content="essence",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=updated_cycle,
        source="test",
        metadata={"scope": scope},
        visibility=visibility,
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store holding the layout above (17 thoughts)."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    try:
        cycle = 0
        for visibility, groups in _LAYOUT.items():
            for (thought_type, scope), how_many in groups.items():
                for i in range(how_many):
                    cycle += 1
                    await s.create_thought(
                        _thought(
                            f"{visibility.value}-{thought_type.value}-{scope}-{i}",
                            visibility=visibility,
                            thought_type=thought_type,
                            scope=scope,
                            updated_cycle=cycle,
                        )
                    )
        yield s
    finally:
        await conn.close()


async def _listed_ids(
    store: SqliteEngravaCore,
    *,
    visibility: str | None = None,
    exclude_visibility: str | None = None,
    thought_type: str | None = None,
    filters: MetadataFilter | None = None,
) -> list[str]:
    """Return the ids of every page of ``list_thoughts`` under the filters, page by page."""
    ids: list[str] = []
    offset = 0
    while True:
        page = await store.list_thoughts(
            visibility=visibility,
            exclude_visibility=exclude_visibility,
            thought_type=thought_type,
            filters=filters,
            limit=_PAGE,
            offset=offset,
        )
        ids.extend(t.thought_id for t in page)
        if len(page) < _PAGE:
            return ids
        offset += _PAGE


def _as(value: ThoughtVisibility, *, member: bool) -> str:
    """Return ``value`` as the member itself or as its string spelling."""
    return value if member else value.value


_BOTH_SPELLINGS = pytest.mark.parametrize("member", [False, True], ids=["string", "member"])


class TestFixture:
    """The fixture is the layout the expected numbers below are computed from."""

    async def test_totals_differ_per_visibility(self, store: SqliteEngravaCore) -> None:
        assert await store.count_thoughts() == 17
        assert await store.count_thoughts(visibility="private") == 4
        assert await store.count_thoughts(visibility="selective") == 7
        assert await store.count_thoughts(visibility="public") == 6


class TestVisibilityAlone:
    """``visibility=`` and ``exclude_visibility=`` count the rows the listing pages through."""

    @_BOTH_SPELLINGS
    @pytest.mark.parametrize(
        ("value", "expected"), [(PRIVATE, 4), (SELECTIVE, 7), (PUBLIC, 6)], ids=str
    )
    async def test_visibility(
        self, store: SqliteEngravaCore, value: ThoughtVisibility, expected: int, member: bool
    ) -> None:
        wanted = _as(value, member=member)

        listed = await _listed_ids(store, visibility=wanted)
        counted = await store.count_thoughts(visibility=wanted)

        assert len(listed) == len(set(listed)) == expected
        assert counted == expected

    @_BOTH_SPELLINGS
    @pytest.mark.parametrize(
        ("value", "expected"), [(PRIVATE, 13), (SELECTIVE, 10), (PUBLIC, 11)], ids=str
    )
    async def test_exclude_visibility(
        self, store: SqliteEngravaCore, value: ThoughtVisibility, expected: int, member: bool
    ) -> None:
        unwanted = _as(value, member=member)

        listed = await _listed_ids(store, exclude_visibility=unwanted)
        counted = await store.count_thoughts(exclude_visibility=unwanted)

        assert len(listed) == len(set(listed)) == expected
        assert counted == expected


class TestVisibilityWithTheOtherFilters:
    """A visibility keyword narrows the count together with ``thought_type=`` and ``filters=``."""

    @pytest.mark.parametrize(
        ("value", "counts"),
        [
            # (type only, scope only, type and scope, the visibility keyword alone)
            (PRIVATE, (3, 2, 1, 4)),
            (SELECTIVE, (3, 5, 2, 7)),
            (PUBLIC, (4, 4, 3, 6)),
        ],
        ids=str,
    )
    async def test_visibility(
        self, store: SqliteEngravaCore, value: ThoughtVisibility, counts: tuple[int, int, int, int]
    ) -> None:
        type_only, scope_only, both, visibility_only = counts
        cases: list[tuple[str | None, MetadataFilter | None, int]] = [
            ("OBSERVATION", None, type_only),
            (None, SCOPE_A, scope_only),
            ("OBSERVATION", SCOPE_A, both),
        ]
        for thought_type, filters, expected in cases:
            listed = await _listed_ids(
                store, visibility=value.value, thought_type=thought_type, filters=filters
            )
            counted = await store.count_thoughts(
                visibility=value.value, thought_type=thought_type, filters=filters
            )

            assert len(listed) == len(set(listed)) == expected, (thought_type, filters)
            assert counted == expected, (thought_type, filters)
            assert counted != visibility_only, (thought_type, filters)

    @pytest.mark.parametrize(
        ("value", "counts"),
        [
            # (type only, scope only, type and scope, the exclusion alone)
            (PRIVATE, (7, 9, 5, 13)),
            (SELECTIVE, (7, 6, 4, 10)),
            (PUBLIC, (6, 7, 3, 11)),
        ],
        ids=str,
    )
    async def test_exclude_visibility(
        self, store: SqliteEngravaCore, value: ThoughtVisibility, counts: tuple[int, int, int, int]
    ) -> None:
        type_only, scope_only, both, exclusion_only = counts
        cases: list[tuple[str | None, MetadataFilter | None, int]] = [
            ("OBSERVATION", None, type_only),
            (None, SCOPE_A, scope_only),
            ("OBSERVATION", SCOPE_A, both),
        ]
        for thought_type, filters, expected in cases:
            listed = await _listed_ids(
                store, exclude_visibility=value.value, thought_type=thought_type, filters=filters
            )
            counted = await store.count_thoughts(
                exclude_visibility=value.value, thought_type=thought_type, filters=filters
            )

            assert len(listed) == len(set(listed)) == expected, (thought_type, filters)
            assert counted == expected, (thought_type, filters)
            assert counted != exclusion_only, (thought_type, filters)


class TestBothKeywordsTogether:
    """The two keywords are one conjunction, in the count as in the list."""

    @pytest.mark.parametrize(
        ("visibility", "exclude_visibility", "expected"),
        [
            # An exclusion of another value removes nothing from an inclusion.
            ("public", "private", 6),
            ("private", "selective", 4),
            # The same value on both sides is empty.
            ("public", "public", 0),
            ("selective", "selective", 0),
        ],
    )
    async def test_conjunction(
        self, store: SqliteEngravaCore, visibility: str, exclude_visibility: str, expected: int
    ) -> None:
        listed = await _listed_ids(
            store, visibility=visibility, exclude_visibility=exclude_visibility
        )
        counted = await store.count_thoughts(
            visibility=visibility, exclude_visibility=exclude_visibility
        )

        assert len(listed) == expected
        assert counted == expected

    async def test_the_same_value_with_the_other_filters_is_empty(
        self, store: SqliteEngravaCore
    ) -> None:
        counted = await store.count_thoughts(
            visibility="public",
            exclude_visibility="public",
            thought_type="OBSERVATION",
            filters=SCOPE_A,
        )

        assert counted == 0

    async def test_no_keyword_counts_everything(self, store: SqliteEngravaCore) -> None:
        assert await store.count_thoughts() == len(await _listed_ids(store)) == 17
        assert await store.count_thoughts(visibility=None, exclude_visibility=None) == 17


class TestReadOnlyEngravaCount:
    """The read-only view forwards both keywords by name and returns the store's count."""

    async def test_visibility_reaches_the_store(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> int:
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(store, "count_thoughts", spy)

        await ReadOnlyEngrava(store).count_thoughts(
            visibility="selective", exclude_visibility="private"
        )

        assert captured.get("visibility") == "selective"

    async def test_exclude_visibility_reaches_the_store(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        async def spy(*_args: object, **kwargs: object) -> int:
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(store, "count_thoughts", spy)

        await ReadOnlyEngrava(store).count_thoughts(
            visibility="selective", exclude_visibility="private"
        )

        assert captured.get("exclude_visibility") == "private"

    @pytest.mark.parametrize(
        ("keywords", "expected"),
        [
            ({"visibility": "public"}, 6),
            ({"exclude_visibility": "public"}, 11),
            ({"visibility": "public", "exclude_visibility": "private"}, 6),
            ({"visibility": "public", "exclude_visibility": "public"}, 0),
        ],
        ids=["include", "exclude", "include-and-other-exclude", "same-value"],
    )
    async def test_the_view_counts_what_the_store_counts(
        self, store: SqliteEngravaCore, keywords: dict[str, str], expected: int
    ) -> None:
        in_store = await store.count_thoughts(**keywords)
        in_view = await ReadOnlyEngrava(store).count_thoughts(**keywords)

        assert in_store == expected
        assert in_view == expected
