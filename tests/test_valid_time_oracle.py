"""``ValidTime`` selects exactly the rows the MindQL predicate of the same name selects.

The fixture holds open, half-open, closed, zero-length and sub-second intervals
whose bounds sit on the instants probed, so every boundary decides a row. Three
checks, each over the same grid of probes:

* the compiled fragment, run over the table, equals MindQL;
* the same equals a plain-Python reading of the documented definitions (so MindQL
  and the fragment cannot drift together unseen);
* hand-computed boundary cases, so equality of two implementations is not the only
  evidence.

The listing-level check (``list_thoughts`` / ``count_thoughts``) is the second
class of this module.
"""

from __future__ import annotations

import datetime
import itertools
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore, parse
from engrava.domain.models.filters import ValidTime, ValidTimeKind
from tests._valid_time_support import (
    FAR_PAST,
    INTERVALS,
    MID,
    PROBES,
    T0,
    T1,
    T1_FRACTION,
    T2,
    T3,
    T3_FRACTION,
    T4,
    mindql_ids,
    populate_intervals,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _grid() -> list[ValidTime]:
    """Every kind over the probes: each instant, and each window with start <= end."""
    predicates = [ValidTime.at(instant) for instant in PROBES]
    pairs = [
        (start, end)
        for start, end in itertools.product(PROBES, repeat=2)
        if datetime.datetime.fromisoformat(start) <= datetime.datetime.fromisoformat(end)
    ]
    predicates += [ValidTime.within(start, end) for start, end in pairs]
    predicates += [ValidTime.between(start, end) for start, end in pairs]
    return predicates


def _reference_ids(predicate: ValidTime) -> set[str]:
    """Read the documented definitions with ``datetime``, with no SQL and no MindQL."""
    start = datetime.datetime.fromisoformat(predicate.start)
    end = datetime.datetime.fromisoformat(predicate.end) if predicate.end is not None else None
    selected: set[str] = set()
    for name, (raw_from, raw_until) in INTERVALS.items():
        valid_from = datetime.datetime.fromisoformat(raw_from) if raw_from is not None else None
        valid_until = datetime.datetime.fromisoformat(raw_until) if raw_until is not None else None
        if predicate.kind is ValidTimeKind.AT:
            matches = (valid_from is None or valid_from <= start) and (
                valid_until is None or valid_until > start
            )
        elif predicate.kind is ValidTimeKind.WITHIN:
            assert end is not None
            matches = (valid_from is None or valid_from < end) and (
                valid_until is None or valid_until > start
            )
        else:
            assert end is not None
            matches = (
                valid_from is not None
                and valid_until is not None
                and valid_from >= start
                and valid_until <= end
            )
        if matches:
            selected.add(name)
    return selected


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """In-memory store holding one thought per interval of the fixture."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(conn)
    await s.ensure_schema()
    await populate_intervals(s)
    try:
        yield s
    finally:
        await conn.close()


async def _fragment_ids(store: SqliteEngravaCore, predicate: ValidTime) -> set[str]:
    """Run the compiled fragment over the table, with no listing and no MindQL."""
    fragment, params = predicate.compile()
    cursor = await store._db.execute(f"SELECT thought_id FROM thought WHERE {fragment}", params)  # noqa: S608
    return {str(row["thought_id"]) for row in await cursor.fetchall()}


class TestFragmentMatchesMindQL:
    """The compiled fragment selects what MindQL and the definitions select."""

    async def test_every_probe_equals_mindql(self, store: SqliteEngravaCore) -> None:
        grid = _grid()
        assert len(grid) > 100

        for predicate in grid:
            expected = await mindql_ids(store, predicate)
            assert await _fragment_ids(store, predicate) == expected, predicate

    async def test_every_probe_equals_the_definitions(self, store: SqliteEngravaCore) -> None:
        for predicate in _grid():
            assert await mindql_ids(store, predicate) == _reference_ids(predicate), predicate

    async def test_the_grid_decides_every_row_both_ways(self, store: SqliteEngravaCore) -> None:
        """A row matched by every probe, or by none, would pin nothing."""
        grid = _grid()
        selections = [await mindql_ids(store, predicate) for predicate in grid]

        for name in INTERVALS:
            hits = sum(name in selection for selection in selections)
            assert 0 < hits < len(grid), name


class TestBoundaryCases:
    """Hand-computed boundaries: the exclusive end of ``at``, ``within`` and equal bounds."""

    CASES = (
        # valid_until is exclusive: a row ending at T3 is gone at T3, one starting there is in.
        (ValidTime.at(T3), {"open", "from_t1", "t0_t4", "t3_t4"}),
        # valid_from is inclusive: a row starting at T1 is in, one ending there is gone.
        (ValidTime.at(T1), {"open", "from_t1", "until_t3", "t1_t3", "t0_t4", "fraction_end"}),
        # A zero-length interval holds no instant.
        (
            ValidTime.at(T2),
            {"open", "from_t1", "until_t3", "t1_t3", "t0_t4", "fraction_start", "fraction_end"},
        ),
        # Closed containment, both ends inclusive, open bounds never.
        (ValidTime.between(T1, T3), {"t1_t3", "fraction_start", "fraction_end", "t2_t2"}),
        (ValidTime.between(T2, T2), {"t2_t2"}),
        # The window is half-open on both intervals: sharing only T3 is no overlap.
        (ValidTime.within(T3, T4), {"open", "from_t1", "t0_t4", "t3_t4"}),
        # Equal bounds keep MindQL's meaning: the rows with T3 strictly inside.
        (ValidTime.within(T3, T3), {"open", "from_t1", "t0_t4"}),
        # A sub-second bound orders after the whole second.
        (
            ValidTime.at(T1_FRACTION),
            {"open", "from_t1", "until_t3", "t1_t3", "t0_t4", "fraction_start", "fraction_end"},
        ),
        (
            ValidTime.at(T3_FRACTION),
            {"open", "from_t1", "t0_t4", "t1_t3", "until_t3", "fraction_start"},
        ),
        (ValidTime.at(FAR_PAST), {"open", "until_t0", "until_t3"}),
        (
            ValidTime.at(MID),
            {"open", "from_t1", "until_t3", "t1_t3", "t0_t4", "fraction_start", "fraction_end"},
        ),
        (ValidTime.at(T0), {"open", "until_t3", "t0_t1", "t0_t4"}),
        (ValidTime.at(T4), {"open", "from_t1", "from_t4"}),
    )

    @pytest.mark.parametrize(("predicate", "expected"), CASES)
    async def test_the_fragment_selects_the_expected_ids(
        self, store: SqliteEngravaCore, predicate: ValidTime, expected: set[str]
    ) -> None:
        assert await _fragment_ids(store, predicate) == expected

    @pytest.mark.parametrize(("predicate", "expected"), CASES)
    async def test_mindql_selects_the_same_ids(
        self, store: SqliteEngravaCore, predicate: ValidTime, expected: set[str]
    ) -> None:
        assert await mindql_ids(store, predicate) == expected


class TestReversedWindows:
    """MindQL accepts a reversed window; the API call rejects it (the one deliberate difference)."""

    def test_the_api_rejects_what_mindql_accepts(self) -> None:
        parse(f"FIND thoughts WHERE valid_within '{T3}' '{T1}'")
        parse(f"FIND thoughts WHERE valid_between '{T3}' '{T1}'")

        with pytest.raises(ValueError, match="must not be after end"):
            ValidTime.within(T3, T1)
        with pytest.raises(ValueError, match="must not be after end"):
            ValidTime.between(T3, T1)


class TestListingMatchesMindQL:
    """``list_thoughts`` and ``count_thoughts`` select what MindQL selects."""

    async def test_every_probe_equals_mindql_through_list_thoughts(
        self, store: SqliteEngravaCore
    ) -> None:
        for predicate in _grid():
            expected = await mindql_ids(store, predicate)
            listed = await store.list_thoughts(valid_time=predicate, limit=1000)

            assert {t.thought_id for t in listed} == expected, predicate
            assert len(listed) == len(expected), predicate

    async def test_every_probe_counts_what_mindql_selects(self, store: SqliteEngravaCore) -> None:
        for predicate in _grid():
            expected = await mindql_ids(store, predicate)

            assert await store.count_thoughts(valid_time=predicate) == len(expected), predicate

    async def test_without_the_predicate_every_row_is_listed_and_counted(
        self, store: SqliteEngravaCore
    ) -> None:
        assert {t.thought_id for t in await store.list_thoughts(limit=1000)} == set(INTERVALS)
        assert await store.count_thoughts() == len(INTERVALS)
        assert await store.count_thoughts(valid_time=None) == len(INTERVALS)


class TestTimestampSpellingsThroughListing:
    """One instant, however it is spelled, selects the same rows."""

    SPELLINGS = (
        (T1, "2026-02-01T00:00:00", "2026-02-01 00:00:00", "2026-02-01T02:00:00+02:00"),
        (T3, "2026-04-01T00:00:00", "2026-04-01T00:00:00Z", "2026-03-31T19:00:00-05:00"),
        (T1_FRACTION, "2026-02-01T00:00:00.5", "2026-02-01T01:00:00.500000+01:00"),
    )

    async def _listed(self, store: SqliteEngravaCore, predicate: ValidTime) -> set[str]:
        return {t.thought_id for t in await store.list_thoughts(valid_time=predicate, limit=1000)}

    @pytest.mark.parametrize("spellings", SPELLINGS)
    async def test_at(self, store: SqliteEngravaCore, spellings: tuple[str, ...]) -> None:
        canonical, *others = spellings
        expected = await self._listed(store, ValidTime.at(canonical))
        assert expected, "the instant selects nothing, so it proves nothing"

        for spelling in others:
            assert await self._listed(store, ValidTime.at(spelling)) == expected, spelling
            assert await store.count_thoughts(valid_time=ValidTime.at(spelling)) == len(expected)

    async def test_a_naive_window_is_utc(self, store: SqliteEngravaCore) -> None:
        for build in (ValidTime.within, ValidTime.between):
            expected = await self._listed(store, build(T1, T3))
            naive = await self._listed(store, build("2026-02-01T00:00:00", "2026-04-01T00:00:00"))
            shifted = await self._listed(
                store, build("2026-02-01T02:00:00+02:00", "2026-03-31T19:00:00-05:00")
            )

            assert expected
            assert naive == expected
            assert shifted == expected
