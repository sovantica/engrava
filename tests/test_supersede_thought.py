"""``supersede_thought``: one call closes a thought and opens its successor.

The verb is the default way to replace a fact: the predecessor's valid time ends
and the successor's begins at one instant, with a ``SUPERSEDES`` edge between
them. This module covers what a call writes, the instant, every refusal (with the
store left exactly as it was), the revision token and chains. Atomicity under
failure is in ``test_supersede_thought_atomicity.py``, the successor's follow-up
in ``test_supersede_thought_follow_up.py``.
"""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING, Any

import pytest

from engrava import (
    EdgeType,
    EngravaError,
    InvalidRevisionTokenError,
    KnowledgeSource,
    MalformedRestoreEpochError,
    StaleDataError,
    SupersessionError,
    SupersessionResult,
    ThoughtNotFoundError,
    parse,
)
from tests._supersession_support import AT, START, journal_types, open_store, tables, thought
from tests._token_support import set_epoch

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava import SqliteEngravaCore, ThoughtRecord

#: One microsecond before ``AT``: the last instant the predecessor is valid.
JUST_BEFORE = "2026-05-31T23:59:59.999999+00:00"


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """A journal-enabled in-memory store."""
    opened = await open_store()
    yield opened
    await opened._db.close()


async def _valid_at(store: SqliteEngravaCore, instant: str) -> set[str]:
    """The ids MindQL's ``valid_at`` returns for ``instant``."""
    result = await store.execute_mindql(parse(f"FIND thoughts WHERE valid_at '{instant}'"))
    return {str(row["thought_id"]) for row in result.rows}


class TestWhatTheCallWrites:
    """The close, the opening, the edge and the journal, in one call."""

    async def test_it_closes_the_predecessor_and_opens_the_successor_at_the_instant(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a", valid_from=START))

        result = await store.supersede_thought("a", thought("b"), at=AT)

        old = await store.get_thought("a")
        new = await store.get_thought("b")
        assert old is not None
        assert new is not None
        assert old.valid_from == START
        assert old.valid_until == AT
        assert new.valid_from == AT
        assert new.valid_until is None
        edges = await store.get_edges("a")
        assert len(edges) == 1
        assert edges[0].edge_type is EdgeType.SUPERSEDES
        assert (edges[0].from_thought_id, edges[0].to_thought_id) == ("b", "a")
        assert edges[0].valid_from == AT
        assert edges[0].weight == 1.0
        assert isinstance(result, SupersessionResult)
        assert result.predecessor == old
        assert result.successor == new
        assert result.lineage == edges[0]

    async def test_the_interval_is_half_open_so_exactly_one_of_them_is_valid_at_each_instant(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a", valid_from=START))
        await store.supersede_thought("a", thought("b"), at=AT)

        assert await _valid_at(store, JUST_BEFORE) == {"a"}
        assert await _valid_at(store, AT) == {"b"}

    async def test_the_edge_takes_its_cycle_and_source_from_the_successor(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))

        result = await store.supersede_thought(
            "a",
            thought(
                "b", created_cycle=7, updated_cycle=7, source_type=KnowledgeSource.DISTILLED_LLM
            ),
            at=AT,
        )

        assert result.lineage.created_cycle == 7
        assert result.lineage.source is KnowledgeSource.DISTILLED_LLM

    async def test_it_journals_the_close_the_insert_and_the_edge_in_that_order(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        before = len(await journal_types(store))

        result = await store.supersede_thought("a", thought("b"), at=AT)

        assert (await journal_types(store))[before:] == [
            ("UPDATE_THOUGHT", "a"),
            ("INSERT_THOUGHT", "b"),
            ("INSERT_EDGE", result.lineage.edge_id),
        ]

    async def test_the_predecessor_is_written_once_so_its_revision_moves_by_one(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        row = await store._get_thought_row("a")
        assert row is not None
        revision = int(row["revision"])

        await store.supersede_thought("a", thought("b"), at=AT)

        row = await store._get_thought_row("a")
        assert row is not None
        assert int(row["revision"]) == revision + 1

    async def test_an_offset_is_converted_to_utc_like_every_valid_time_value(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))

        result = await store.supersede_thought("a", thought("b"), at="2026-06-01T02:00:00+02:00")

        assert result.predecessor.valid_until == AT
        assert result.successor.valid_from == AT
        assert result.lineage.valid_from == AT


class TestEmptyIntervals:
    """Intervals are half open, so an empty one is a legal outcome."""

    async def test_the_instant_may_equal_the_predecessors_start(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a", valid_from=AT))

        result = await store.supersede_thought("a", thought("b"), at=AT)

        assert result.predecessor.valid_from == result.predecessor.valid_until == AT
        assert await _valid_at(store, AT) == {"b"}

    async def test_the_successor_may_end_at_the_instant(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(thought("a"))

        result = await store.supersede_thought("a", thought("b", valid_until=AT), at=AT)

        assert result.successor.valid_from == result.successor.valid_until == AT

    async def test_a_successor_that_already_starts_at_the_instant_is_accepted(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))

        result = await store.supersede_thought("a", thought("b", valid_from=AT), at=AT)

        assert result.successor.valid_from == AT


class _FixedClock(datetime.datetime):
    """A ``datetime`` whose ``now`` is the instant the test sets on the class."""

    fixed: datetime.datetime

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> _FixedClock:
        instant = cls.fixed if tz is None else cls.fixed.astimezone(tz)
        return cls(*instant.timetuple()[:6], instant.microsecond, tzinfo=instant.tzinfo)


class TestTheDefaultInstant:
    """Without ``at`` the instant is now, in the canonical UTC form."""

    @pytest.mark.parametrize(
        ("moment", "canonical"),
        [
            (
                datetime.datetime(2026, 9, 25, 12, 0, 0, 500000, tzinfo=datetime.UTC),
                "2026-09-25T12:00:00.500000+00:00",
            ),
            (
                datetime.datetime(2026, 9, 25, 12, 0, 0, tzinfo=datetime.UTC),
                "2026-09-25T12:00:00+00:00",
            ),
        ],
        ids=["with-a-fraction", "whole-second"],
    )
    async def test_both_stored_instants_are_the_clock_in_canonical_form(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        moment: datetime.datetime,
        canonical: str,
    ) -> None:
        await store.create_thought(thought("a"))
        _FixedClock.fixed = moment
        successor = thought("b")

        with monkeypatch.context() as patch:
            patch.setattr(datetime, "datetime", _FixedClock)
            result = await store.supersede_thought("a", successor)

        assert result.predecessor.valid_until == canonical
        assert result.successor.valid_from == canonical
        assert result.lineage.valid_from == canonical
        stored = await store.get_thought("a")
        assert stored is not None
        assert stored.valid_until == canonical

    async def test_it_is_a_current_instant_when_the_clock_is_real(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        started = datetime.datetime.now(datetime.UTC)

        result = await store.supersede_thought("a", thought("b"))

        assert result.successor.valid_from is not None
        assert result.successor.valid_from == result.predecessor.valid_until
        stamped = datetime.datetime.fromisoformat(result.successor.valid_from)
        assert started <= stamped <= datetime.datetime.now(datetime.UTC)


async def _assert_refused(
    store: SqliteEngravaCore,
    reason: str,
    predecessor_id: str,
    successor: ThoughtRecord,
    **call: Any,  # noqa: ANN401 -- keywords forwarded to the call under test
) -> SupersessionError:
    """Call the verb, expect ``SupersessionError(reason)``, and prove nothing changed."""
    before = await tables(store)
    with pytest.raises(SupersessionError) as raised:
        await store.supersede_thought(predecessor_id, successor, **call)
    assert await tables(store) == before
    assert raised.value.reason == reason
    assert raised.value.predecessor_id == predecessor_id
    assert raised.value.successor_id == successor.thought_id
    return raised.value


class TestRefusals:
    """Each refusal names its reason and leaves the store exactly as it was."""

    async def test_a_thought_cannot_supersede_itself(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(thought("a"))

        await _assert_refused(store, "self_supersession", "a", thought("a"), at=AT)

    async def test_a_predecessor_that_already_has_a_successor_is_refused(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        await store.supersede_thought("a", thought("b"), at="2026-03-01T00:00:00+00:00")

        await _assert_refused(store, "predecessor_superseded", "a", thought("c"), at=AT)

    @pytest.mark.parametrize("closed_at", ["2026-03-01T00:00:00+00:00", AT])
    async def test_a_predecessor_closed_at_or_before_the_instant_is_refused(
        self, store: SqliteEngravaCore, closed_at: str
    ) -> None:
        await store.create_thought(thought("a", valid_from=START, valid_until=closed_at))

        await _assert_refused(store, "predecessor_closed", "a", thought("b"), at=AT)

    async def test_an_instant_before_the_predecessors_start_is_refused(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a", valid_from=AT))

        await _assert_refused(store, "instant_before_start", "a", thought("b"), at=START)

    async def test_a_successor_that_starts_at_another_instant_is_refused(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))

        await _assert_refused(
            store, "successor_valid_from_mismatch", "a", thought("b", valid_from=START), at=AT
        )

    async def test_a_successor_that_ends_before_the_instant_is_refused(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))

        await _assert_refused(
            store, "successor_interval_inverted", "a", thought("b", valid_until=START), at=AT
        )

    async def test_a_successor_with_the_id_of_another_stored_thought_is_refused(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("b"))

        await _assert_refused(store, "successor_exists", "a", thought("b"), at=AT)

    async def test_the_same_content_is_not_deduplicated_into_the_existing_thought(
        self, store: SqliteEngravaCore
    ) -> None:
        """A supersession always inserts a new row; matching content does not reuse one."""
        await store.create_thought(thought("a"))
        twin = thought("b", content="content of a")

        result = await store.supersede_thought("a", twin, at=AT)

        assert result.successor.thought_id == "b"

    async def test_it_is_also_a_value_error_and_an_engrava_error(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))

        error = await _assert_refused(store, "self_supersession", "a", thought("a"))

        assert isinstance(error, ValueError)
        assert isinstance(error, EngravaError)

    async def test_a_missing_predecessor_is_not_found_and_nothing_is_written(
        self, store: SqliteEngravaCore
    ) -> None:
        before = await tables(store)

        with pytest.raises(ThoughtNotFoundError):
            await store.supersede_thought("missing", thought("b"), at=AT)

        assert await tables(store) == before

    @pytest.mark.parametrize("at", ["not a date", "", "2026-13-01T00:00:00+00:00"])
    async def test_an_instant_that_is_not_a_timestamp_is_a_value_error_and_nothing_is_written(
        self, store: SqliteEngravaCore, at: str
    ) -> None:
        await store.create_thought(thought("a"))
        before = await tables(store)

        with pytest.raises(ValueError, match="ISO-8601"):
            await store.supersede_thought("a", thought("b"), at=at)

        assert await tables(store) == before

    async def test_the_first_failing_check_names_the_reason(self, store: SqliteEngravaCore) -> None:
        """Several checks could fail at once; the order is the documented one."""
        await store.create_thought(thought("a", valid_from=AT, valid_until=AT))
        await store.create_thought(thought("b"))
        # Self-supersession before everything, existence of the id included.
        await _assert_refused(
            store, "self_supersession", "a", thought("a", valid_from=START), at=START
        )
        # A closed predecessor before the instant being early.
        await _assert_refused(
            store, "predecessor_closed", "a", thought("b", valid_from=START), at=AT
        )
        # An early instant before the successor's own faults.
        await _assert_refused(
            store, "instant_before_start", "a", thought("b", valid_from=AT), at=START
        )
        # The successor's start before its end, before its id.
        await store.create_thought(thought("c"))
        await _assert_refused(
            store, "successor_valid_from_mismatch", "c", thought("b", valid_from=START), at=AT
        )
        await _assert_refused(
            store, "successor_interval_inverted", "c", thought("b", valid_until=START), at=AT
        )


class TestTheRevisionToken:
    """``expected_revision`` guards the predecessor, as it does for ``invalidate_thought``."""

    async def test_a_stale_token_is_refused_and_nothing_is_written(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        versioned = await store.get_thought_versioned("a")
        assert versioned is not None
        await store.update_thought("a", essence="changed after the read")
        before = await tables(store)

        with pytest.raises(StaleDataError):
            await store.supersede_thought(
                "a", thought("b"), at=AT, expected_revision=versioned.token
            )

        assert await tables(store) == before

    async def test_a_current_token_lets_the_call_through(self, store: SqliteEngravaCore) -> None:
        await store.create_thought(thought("a"))
        versioned = await store.get_thought_versioned("a")
        assert versioned is not None

        result = await store.supersede_thought(
            "a", thought("b"), at=AT, expected_revision=versioned.token
        )

        assert result.predecessor.valid_until == AT

    async def test_a_stale_token_is_reported_before_a_refusal_the_row_would_give(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        versioned = await store.get_thought_versioned("a")
        assert versioned is not None
        await store.update_thought("a", essence="changed after the read")

        with pytest.raises(StaleDataError):
            await store.supersede_thought(
                "a", thought("a"), at=AT, expected_revision=versioned.token
            )

    async def test_a_token_for_another_thought_is_refused_before_anything_is_read(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        await store.create_thought(thought("other"))
        other = await store.get_thought_versioned("other")
        assert other is not None
        before = await tables(store)

        with pytest.raises(InvalidRevisionTokenError):
            await store.supersede_thought("a", thought("b"), at=AT, expected_revision=other.token)

        assert await tables(store) == before

    async def test_a_malformed_restore_epoch_is_reported_before_any_check_of_the_verb(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a"))
        versioned = await store.get_thought_versioned("a")
        assert versioned is not None
        await set_epoch(store._db, "not a number")
        before = await tables(store)

        with pytest.raises(MalformedRestoreEpochError):
            await store.supersede_thought(
                "a", thought("a"), at=AT, expected_revision=versioned.token
            )

        assert await tables(store) == before


class TestChains:
    """A thought has one successor; a successor can have its own."""

    async def test_a_to_b_to_c_leaves_two_edges_and_one_current_thought(
        self, store: SqliteEngravaCore
    ) -> None:
        first, second = "2026-03-01T00:00:00+00:00", "2026-09-01T00:00:00+00:00"
        await store.create_thought(thought("a", valid_from=START))

        await store.supersede_thought("a", thought("b"), at=first)
        await store.supersede_thought("b", thought("c"), at=second)

        assert await _valid_at(store, "2026-02-01T00:00:00+00:00") == {"a"}
        assert await _valid_at(store, AT) == {"b"}
        assert await _valid_at(store, "2026-10-01T00:00:00+00:00") == {"c"}
        lineage = {
            (edge.from_thought_id, edge.to_thought_id)
            for edge in await store.list_edges()
            if edge.edge_type is EdgeType.SUPERSEDES
        }
        assert lineage == {("b", "a"), ("c", "b")}

    @pytest.mark.parametrize("again", ["2026-03-01T00:00:00+00:00", "2026-01-15T00:00:00+00:00"])
    async def test_a_second_successor_is_refused_even_at_an_earlier_instant(
        self, store: SqliteEngravaCore, again: str
    ) -> None:
        """An earlier ``at`` would not branch the chain: the edge, not the instant, decides."""
        await store.create_thought(thought("a", valid_from=START))
        await store.supersede_thought("a", thought("b"), at="2026-03-01T00:00:00+00:00")

        await _assert_refused(store, "predecessor_superseded", "a", thought("c"), at=again)

    async def test_a_planned_end_after_the_instant_is_moved_back_to_it(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.create_thought(thought("a", valid_from=START))
        await store.invalidate_thought("a", "2026-12-01T00:00:00+00:00")

        result = await store.supersede_thought("a", thought("b"), at=AT)

        assert result.predecessor.valid_until == AT
        assert await _valid_at(store, "2026-07-01T00:00:00+00:00") == {"b"}
