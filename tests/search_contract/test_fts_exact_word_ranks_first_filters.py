"""Eligibility decides who is returned and who counts as an exact match.

The exact-match flag is selected next to the score, and every filter stays in the outer
``WHERE``: expiry, the retired-REFLECTION floor, the archived exclusion and the caller's
filter. A row that is not eligible is never returned, whichever group it would be in,
and the scaling uses the returned rows only. When the only exact match is excluded, the
returned rows hold one group and their scores are raw.

Every case runs on the primary path (``a-b``) and through the failed-expert retry
(``"a-b"?``). The expiry replay follows ``tests/test_expiry_judged_at_recency_now.py``:
a search given a historical ``recency_now`` returns an exact row that has expired since.

Everything runs against in-memory SQLite.
"""

from __future__ import annotations

import datetime

import pytest

from engrava.domain.enums import Priority, ThoughtType
from tests.search_contract.exact_rank_support import (
    PART_WEIGHT,
    PRIORITY_P2_FILTER,
    Doc,
    StatementTrace,
    bound,
    expected_grouped,
    fillers,
    mark,
    open_store,
    original_search,
)

_OWN = '"a-b"'
_PARTS = "a OR b"
_EXPANDED = '"a-b" OR a OR b'
_PAST = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=1)).isoformat()

#: ``a-b`` is read as a bare query; ``"a-b"?`` fails first and is retried as one.
_BOTH_PATHS = pytest.mark.parametrize("query", ["a-b", '"a-b"?'], ids=["primary", "retry"])


def _failures(query: str) -> int:
    return 1 if query.endswith("?") else 0


class TestTheOnlyExactMatchIsExcluded:
    """One group is returned, at raw scores, and the eligible part row fills the slot."""

    @_BOTH_PATHS
    @pytest.mark.parametrize("how", ["archived", "expired", "filtered"])
    @pytest.mark.parametrize("top_k", [1, 10])
    async def test_part_rows_are_returned_at_their_raw_scores(
        self, query: str, how: str, top_k: int
    ) -> None:
        """The excluded exact row is absent and the part rows keep their raw scores."""
        docs = [
            Doc("ex", "a-b", priority=Priority.P1 if how == "filtered" else Priority.P2),
            Doc("part-1", "a b"),
            Doc("part-2", "a"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            if how == "archived":
                await mark(store, "ex", lifecycle_status="ARCHIVED")
            if how == "expired":
                await mark(store, "ex", expires_at=_PAST)
            clause = PRIORITY_P2_FILTER if how == "filtered" else None
            raw = await original_search(store, _EXPANDED, filter_clause=clause)
            results = await store.search_fts(query, top_k=top_k, _filter_clause=clause)

        assert store.fts_match_failure_count == _failures(query)
        assert "ex" not in {thought_id for thought_id, _ in results}
        assert [i for i, _ in raw] == ["part-1", "part-2"]
        assert results == raw[:top_k]


class TestOtherExactMatchesRemain:
    """The scaling reads the returned rows only."""

    @_BOTH_PATHS
    @pytest.mark.parametrize("how", ["archived", "expired", "filtered"])
    async def test_the_excluded_row_does_not_set_the_scale(self, query: str, how: str) -> None:
        """With ``ex-1`` out, ``ex-2`` is the lowest exact score and the part scales to half.

        ``ex-1`` scores below ``ex-2``, so a scale taken over the excluded row too would
        differ.
        """
        docs = [
            Doc("ex-1", "a-b x x", priority=Priority.P1 if how == "filtered" else Priority.P2),
            Doc("ex-2", "a-b"),
            Doc("part", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            unfiltered = dict(await original_search(store, _EXPANDED))
            if how == "archived":
                await mark(store, "ex-1", lifecycle_status="ARCHIVED")
            if how == "expired":
                await mark(store, "ex-1", expires_at=_PAST)
            clause = PRIORITY_P2_FILTER if how == "filtered" else None
            raw = dict(await original_search(store, _EXPANDED, filter_clause=clause))
            expected = await expected_grouped(
                store, _OWN, _PARTS, _EXPANDED, 10, filter_clause=clause
            )
            results = await store.search_fts(query, top_k=10, _filter_clause=clause)

        assert unfiltered["ex-1"] < unfiltered["ex-2"] == raw["ex-2"]
        assert raw["part"] > raw["ex-2"] / 2  # the part row is scaled down
        assert [i for i, _ in results] == ["ex-2", "part"]
        assert results == expected
        assert results[0][1] == raw["ex-2"]
        assert results[1][1] == raw["ex-2"] / 2


#: A caller filter with two parameters, so their binding order is observable.
_TWO_PARAMETER_FILTER: tuple[str, list[object]] = (
    "t.thought_type = ? AND t.priority = ?",
    ["OBSERVATION", "P2"],
)


class TestFilterParameters:
    """The grouped statement binds the caller's filter parameters in their order."""

    @_BOTH_PATHS
    async def test_a_two_parameter_filter_binds_in_order(self, query: str) -> None:
        """Both parameters follow the expiry instant in order; the exact row is returned."""
        docs = [Doc("ex", "a-b"), Doc("part", "a b"), *fillers(3)]
        async with open_store(docs) as store:
            trace = StatementTrace(store)
            with trace.recording():
                results = await store.search_fts(
                    query, top_k=1, _filter_clause=_TWO_PARAMETER_FILTER
                )

        assert [i for i, _ in results] == ["ex"]
        _, params = trace.calls[-1]
        assert bound(params) == (PART_WEIGHT, _OWN, _PARTS, _EXPANDED)
        assert params[5:] == ("OBSERVATION", "P2", 1)


class TestArchivedAndRetiredRows:
    """``include_archived`` re-admits archived observations; a retired REFLECTION stays out."""

    @_BOTH_PATHS
    async def test_an_archived_observation_holding_the_token_is_in_the_first_group(
        self, query: str
    ) -> None:
        """Archived observations are exact matches; an archived REFLECTION stays excluded."""
        docs = [
            Doc("arch-obs", "a-b"),
            Doc("arch-refl", "a-b", thought_type=ThoughtType.REFLECTION),
            Doc("part", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            await mark(store, "arch-obs", lifecycle_status="ARCHIVED")
            await mark(store, "arch-refl", lifecycle_status="ARCHIVED")
            default = await store.search_fts(query, top_k=10)
            results = await store.search_fts(query, top_k=10, include_archived=True)
            expected = await expected_grouped(
                store, _OWN, _PARTS, _EXPANDED, 10, include_archived=True
            )

        assert [i for i, _ in default] == ["part"]
        assert [i for i, _ in results] == ["arch-obs", "part"]
        assert results == expected

    @_BOTH_PATHS
    async def test_a_done_reflection_holding_the_token_gives_its_slot_to_the_part_row(
        self, query: str
    ) -> None:
        """A non-ACTIVE REFLECTION is out, so at ``top_k=1`` the part row comes back, raw."""
        docs = [
            Doc("refl-done", "a-b", thought_type=ThoughtType.REFLECTION),
            Doc("part", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            await mark(store, "refl-done", lifecycle_status="DONE")
            raw = dict(await original_search(store, _EXPANDED))
            results = await store.search_fts(query, top_k=1)

        assert results == [("part", raw["part"])]

    @_BOTH_PATHS
    async def test_part_rows_that_are_not_eligible_are_not_returned(self, query: str) -> None:
        """Archived, expired, filtered-out and retired part rows are out; ACTIVE ones stay."""
        docs = [
            Doc("refl-exact", "a-b", thought_type=ThoughtType.REFLECTION),
            Doc("part-archived", "a b"),
            Doc("part-expired", "a b"),
            Doc("part-filtered", "a b", priority=Priority.P1),
            Doc("part-refl-done", "a b", thought_type=ThoughtType.REFLECTION),
            Doc("part-live", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            await mark(store, "part-archived", lifecycle_status="ARCHIVED")
            await mark(store, "part-expired", expires_at=_PAST)
            await mark(store, "part-refl-done", lifecycle_status="DONE")
            results = await store.search_fts(query, top_k=10, _filter_clause=PRIORITY_P2_FILTER)
            expected = await expected_grouped(
                store, _OWN, _PARTS, _EXPANDED, 10, filter_clause=PRIORITY_P2_FILTER
            )

        assert [i for i, _ in results] == ["refl-exact", "part-live"]
        assert results == expected

    @_BOTH_PATHS
    async def test_eligible_part_rows_are_in_the_second_group(self, query: str) -> None:
        """An ACTIVE REFLECTION and, with ``include_archived``, an archived observation, follow."""
        docs = [
            Doc("exact", "a-b"),
            Doc("part-refl", "a b", thought_type=ThoughtType.REFLECTION),
            Doc("part-archived", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            await mark(store, "part-archived", lifecycle_status="ARCHIVED")
            default = await store.search_fts(query, top_k=10)
            results = await store.search_fts(query, top_k=10, include_archived=True)
            expected = await expected_grouped(
                store, _OWN, _PARTS, _EXPANDED, 10, include_archived=True
            )

        assert [i for i, _ in default] == ["exact", "part-refl"]
        assert [i for i, _ in results] == ["exact", "part-archived", "part-refl"]
        assert results == expected
        assert results[0][1] / 2 >= max(score for _, score in results[1:])


class TestExpiryReplay:
    """A search given ``recency_now`` returns an exact row that expired after that instant."""

    @pytest.mark.parametrize("query", ["a-b", '"a-b"?'], ids=["primary", "retry"])
    async def test_search_hybrid_judges_the_exact_row_at_recency_now(self, query: str) -> None:
        """Two hours back ``gone`` is live; two hours ahead only ``forever`` and the parts are."""
        host_now = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
        hour = datetime.timedelta(hours=1)
        docs = [
            Doc("gone", "a-b"),
            Doc("later", "a-b"),
            Doc("forever", "a-b"),
            Doc("part", "a b"),
            *fillers(3),
        ]
        async with open_store(docs) as store:
            await mark(store, "gone", expires_at=(host_now - hour).isoformat())
            await mark(store, "later", expires_at=(host_now + hour).isoformat())

            async def ids(recency_now: str | None) -> set[str]:
                result = await store.search_hybrid(query, recency_now=recency_now)
                return {thought_id for thought_id, _ in result.results}

            back = await ids((host_now - 2 * hour).isoformat())
            ahead = await ids((host_now + 2 * hour).isoformat())
            now = await ids(None)

        assert back == {"gone", "later", "forever", "part"}
        assert ahead == {"forever", "part"}
        assert now == {"later", "forever", "part"}
