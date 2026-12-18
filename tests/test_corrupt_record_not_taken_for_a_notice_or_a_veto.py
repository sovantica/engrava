"""A damaged stored record reaches the caller from two broad handlers that could hide it.

The no-embeddings notice probe skips the notice when its read fails, and a derived insert
treats the error its ``_vetoed_insert_error`` builds as a veto. Neither may do that with a
``CorruptRecordError``: the first would return an empty search result although the probe met a
damaged record, the second would silently count the damaged-record error as a veto and return
zero counts. Each test stands a ``CorruptRecordError`` in for the damage the read or the
override would meet, and expects it to reach the caller.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from engrava import CorruptRecordError
from tests._search_notice_support import open_store, provider, reset_flags
from tests._token_support import thought
from tests._vetoed_insert_support import MARKER, build_store
from tests.test_vetoed_insert_derived import Producer

if TYPE_CHECKING:
    import sqlite3

    from engrava import EngravaError


def _damaged() -> CorruptRecordError:
    """A new error on each call, so no traceback carries frames over from another test."""
    return CorruptRecordError("thought", "damaged-1", ("metadata_json",))


async def test_a_damaged_record_met_by_the_notice_probe_reaches_the_search() -> None:
    def hydrating(cursor: sqlite3.Cursor, row: tuple[object, ...]) -> tuple[object, ...]:
        if cursor.description[0][0].startswith("EXISTS (SELECT 1 FROM embedding"):
            raise _damaged()  # stands in for a damaged record the inventory read hydrates
        return row

    reset_flags()
    async with open_store(provider=provider()) as store:
        store._db.row_factory = hydrating  # type: ignore[assignment]
        with pytest.raises(CorruptRecordError):
            await store.recall("alpha")
    reset_flags()


async def test_a_damaged_record_is_not_taken_for_a_veto_of_a_derived_insert() -> None:
    db, store, _ = await build_store(hooks=Producer([f"{MARKER} child"]))

    def damaged(thought_id: str) -> EngravaError:
        return _damaged()

    store._vetoed_insert_error = damaged  # type: ignore[method-assign]
    try:
        await store.create_thought(thought("src"))
        with pytest.raises(CorruptRecordError):
            await store.derive_existing("src")
    finally:
        await db.close()
