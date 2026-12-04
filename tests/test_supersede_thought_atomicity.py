"""``supersede_thought`` is one write unit: it happens whole or not at all.

The close, the insert and the edge each make their own row write and journal
entry, and each is failure-atomic on its own. The verb adds a savepoint around
the three, so a failure in a later one also undoes the earlier ones:

* **top level** (no transaction of the caller's): a failure leaves the
  predecessor open at its old revision, no successor, no edge and no journal
  entry, durably, and a later unrelated commit publishes none of it;
* **inside a caller's ``suspend_auto_commit()`` window**: nothing is committed
  until the window exits, an error that leaves the window rolls everything back,
  and a failure the caller catches undoes the supersession alone: the caller's
  earlier and later writes in the window are kept.

Failures are injected after a step's own row write, so the earlier steps have
already written and a missing savepoint shows.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from engrava import SqliteEngravaCore
from tests._supersession_support import (
    AT,
    START,
    committed_tables,
    journal_types,
    open_store,
    tables,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path


class _Injected(Exception):  # noqa: N818 -- a test marker, not a public error
    """The failure the tests plant."""


#: The steps a failure is planted after: the successor's insert, the edge's insert
#: (both after their own row write), and the edge's journal append (after its row).
_POINTS = ["successor-insert", "edge-insert", "edge-journal-append"]
_FAILURES = [_Injected("planted"), asyncio.CancelledError()]
_FAILURE_IDS = ["exception", "cancellation"]


def _plant(store: SqliteEngravaCore, point: str, failure: BaseException) -> None:
    """Make ``point`` fail with ``failure`` on its first run, after its own row write."""
    if point == "edge-journal-append":
        journal = store._journal
        assert journal is not None
        original_tail = journal._get_latest_entry_state
        calls = {"count": 0}

        async def failing_third_append(*args: object, **kwargs: object) -> object:
            calls["count"] += 1
            if calls["count"] == 3:  # close, insert, then the edge's own append
                raise failure
            return await original_tail(*args, **kwargs)

        journal._get_latest_entry_state = failing_third_append  # type: ignore[method-assign,assignment]
        return
    name = {"successor-insert": "_insert_new_thought_row", "edge-insert": "create_edge"}[point]
    original: Callable[..., Awaitable[object]] = getattr(store, name)

    armed = {"once": True}

    async def fail_after_writing(*args: object, **kwargs: object) -> object:
        result = await original(*args, **kwargs)
        if armed["once"]:
            armed["once"] = False
            raise failure
        return result

    setattr(store, name, fail_after_writing)


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A journal-enabled store on a real file, so durability is read on another connection."""
    opened = await open_store(str(tmp_path / "supersede.db"))
    await opened.create_thought(thought("a", valid_from=START))
    yield opened
    await opened._db.close()


def _path(store: SqliteEngravaCore, tmp_path: Path) -> Path:
    del store
    return tmp_path / "supersede.db"


class TestTopLevel:
    """No transaction of the caller's is open when the call starts."""

    @pytest.mark.parametrize("failure", _FAILURES, ids=_FAILURE_IDS)
    @pytest.mark.parametrize("point", _POINTS)
    async def test_a_failure_leaves_the_store_as_it_was(
        self, store: SqliteEngravaCore, tmp_path: Path, point: str, failure: BaseException
    ) -> None:
        before = await tables(store)
        _plant(store, point, failure)

        with pytest.raises(type(failure)):
            await store.supersede_thought("a", thought("b"), at=AT)

        assert await tables(store) == before
        assert await committed_tables(_path(store, tmp_path)) == before
        assert not store._db.in_transaction

    @pytest.mark.parametrize("point", _POINTS)
    async def test_a_later_commit_does_not_publish_the_failed_call(
        self, store: SqliteEngravaCore, tmp_path: Path, point: str
    ) -> None:
        _plant(store, point, _Injected("planted"))
        with pytest.raises(_Injected):
            await store.supersede_thought("a", thought("b"), at=AT)
        before_later = await tables(store)

        await store.create_thought(thought("later"))

        committed = await committed_tables(_path(store, tmp_path))
        assert [row["thought_id"] for row in committed["thought"]] == ["a", "later"]
        assert committed["edge"] == []
        assert before_later["edge"] == []
        # The predecessor row is untouched: still open, still the creation revision.
        old = next(row for row in committed["thought"] if row["thought_id"] == "a")
        assert old == next(row for row in before_later["thought"] if row["thought_id"] == "a")
        assert await journal_types(store) == [("INSERT_THOUGHT", "a"), ("INSERT_THOUGHT", "later")]

    async def test_the_same_call_succeeds_when_repeated_after_a_failure(
        self, store: SqliteEngravaCore, tmp_path: Path
    ) -> None:
        _plant(store, "edge-insert", _Injected("planted"))
        with pytest.raises(_Injected):
            await store.supersede_thought("a", thought("b"), at=AT)

        result = await store.supersede_thought("a", thought("b"), at=AT)

        committed = await committed_tables(_path(store, tmp_path))
        assert [row["thought_id"] for row in committed["thought"]] == ["a", "b"]
        assert [row["edge_id"] for row in committed["edge"]] == [result.lineage.edge_id]

    async def test_a_success_is_committed_when_the_call_returns(
        self, store: SqliteEngravaCore, tmp_path: Path
    ) -> None:
        await store.supersede_thought("a", thought("b"), at=AT)

        committed = await committed_tables(_path(store, tmp_path))
        assert await tables(store) == committed
        assert [row["thought_id"] for row in committed["thought"]] == ["a", "b"]
        assert len(committed["edge"]) == 1
        assert not store._db.in_transaction


class TestInsideACallersWindow:
    """The caller owns the transaction; the verb adds a savepoint inside it."""

    async def test_nothing_is_committed_until_the_window_exits(
        self, store: SqliteEngravaCore, tmp_path: Path
    ) -> None:
        path = _path(store, tmp_path)
        before = await committed_tables(path)

        async with store.suspend_auto_commit():
            await store.supersede_thought("a", thought("b"), at=AT)

            assert store._db.in_transaction
            assert await committed_tables(path) == before
            assert len((await tables(store))["edge"]) == 1

        committed = await committed_tables(path)
        assert [row["thought_id"] for row in committed["thought"]] == ["a", "b"]
        assert len(committed["edge"]) == 1
        assert await tables(store) == committed

    @pytest.mark.parametrize("failure", _FAILURES, ids=_FAILURE_IDS)
    async def test_an_error_that_leaves_the_window_rolls_everything_back(
        self, store: SqliteEngravaCore, tmp_path: Path, failure: BaseException
    ) -> None:
        before = await committed_tables(_path(store, tmp_path))

        async def window_that_fails() -> None:
            async with store.suspend_auto_commit():
                await store.create_thought(thought("earlier"))
                await store.supersede_thought("a", thought("b"), at=AT)
                raise failure

        with pytest.raises(type(failure)):
            await window_that_fails()

        assert await committed_tables(_path(store, tmp_path)) == before
        assert await tables(store) == before

    @pytest.mark.parametrize("failure", _FAILURES, ids=_FAILURE_IDS)
    @pytest.mark.parametrize("point", _POINTS)
    async def test_a_failure_the_caller_catches_undoes_the_supersession_and_nothing_else(
        self, store: SqliteEngravaCore, tmp_path: Path, point: str, failure: BaseException
    ) -> None:
        before = await committed_tables(_path(store, tmp_path))

        async with store.suspend_auto_commit():
            await store.create_thought(thought("earlier"))
            _plant(store, point, failure)
            with pytest.raises(type(failure)):
                await store.supersede_thought("a", thought("b"), at=AT)
            await store.create_thought(thought("later"))

        committed = await committed_tables(_path(store, tmp_path))
        assert [row["thought_id"] for row in committed["thought"]] == ["a", "earlier", "later"]
        assert committed["edge"] == []
        # The predecessor row is byte for byte what it was: open, same revision.
        assert committed["thought"][0] == before["thought"][0]
        # Two journal entries more than before: the caller's two creates, none of the call's.
        assert len(committed["journal_entry"]) == len(before["journal_entry"]) + 2
        assert [row["mutation_type"] for row in committed["journal_entry"][-2:]] == [
            "INSERT_THOUGHT"
        ] * 2

    async def test_the_call_can_be_repeated_in_the_same_window_after_a_caught_failure(
        self, store: SqliteEngravaCore, tmp_path: Path
    ) -> None:
        async with store.suspend_auto_commit():
            _plant(store, "edge-insert", _Injected("planted"))
            with pytest.raises(_Injected):
                await store.supersede_thought("a", thought("b"), at=AT)
            await store.supersede_thought("a", thought("b"), at=AT)

        committed = await committed_tables(_path(store, tmp_path))
        assert [row["thought_id"] for row in committed["thought"]] == ["a", "b"]
        assert len(committed["edge"]) == 1
