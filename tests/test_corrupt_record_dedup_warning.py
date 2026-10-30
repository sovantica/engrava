"""The by-hash duplicate scan skips a damaged candidate and says so with one WARNING.

A damaged row cannot be the match of a deduplicating write, so the scan passes over it and a
usable row behind it still matches; the skip is reported, once per skipped row, with the
record's kind, id, columns and cause types. The log record holds none of the stored text and
carries no ``exc_info``. The scan is the one read that skips a damaged record; every other read
raises (see ``test_corrupt_record_reads.py``).
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import TYPE_CHECKING

import pytest

from engrava import SqliteEngravaCore
from tests._corrupt_record_support import (
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    RecordingHandler,
    damage_thought,
    new_store,
    open_connection,
    thought,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import aiosqlite

    from engrava.domain.models.thought import ThoughtRecord

_SAME = "Identical content for a dedup lookup."
_CORE_LOGGER = "engrava.infrastructure.sqlite.engrava_core"
_NAMED = re.compile(r"stored thought '([^']+)'")


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection) -> SqliteEngravaCore:
    return await new_store(conn)


@pytest.fixture
def log() -> RecordingHandler:
    handler = RecordingHandler()
    logger = logging.getLogger("engrava")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(previous)


async def _via_get_or_create(store: SqliteEngravaCore, candidate: ThoughtRecord) -> str:
    return (await store.get_or_create(candidate))[0].thought_id


async def _via_upsert(store: SqliteEngravaCore, candidate: ThoughtRecord) -> str:
    return (await store.upsert_by_hash(candidate)).thought_id


async def _via_create(store: SqliteEngravaCore, candidate: ThoughtRecord) -> str:
    return (await store.create_thought(candidate, deduplicate=True)).thought_id


async def _via_bulk(store: SqliteEngravaCore, candidate: ThoughtRecord) -> str:
    return (await store.bulk_store([candidate], deduplicate=True))[0].thought_id


_PATHS: dict[str, Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]]] = {
    "get_or_create": _via_get_or_create,
    "upsert_by_hash": _via_upsert,
    "create_thought_dedup": _via_create,
    "bulk_store_dedup": _via_bulk,
}


def _warnings(log: RecordingHandler) -> list[logging.LogRecord]:
    return [r for r in log.records if r.levelno == logging.WARNING and r.name == _CORE_LOGGER]


def _warned_ids(log: RecordingHandler) -> list[str]:
    """The id each by-hash WARNING names, sorted: one entry per warning."""
    ids = [m.group(1) for r in _warnings(log) if (m := _NAMED.search(log.format(r))) is not None]
    assert len(ids) == len(_warnings(log))
    return sorted(ids)


class _NestingStore(SqliteEngravaCore):
    """A store whose pre-insert seam makes a deduplicating write of its own, once."""

    inner: ThoughtRecord | None = None

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        pending, self.inner = self.inner, None
        if pending is not None:
            await self.create_thought(pending, deduplicate=True)
        return thought


class _Scans:
    count = 0


def _count_scans(store: SqliteEngravaCore) -> _Scans:
    """Count the by-hash scans the store runs from here on."""
    scans = _Scans()
    original = store._get_thought_by_content_hash

    async def counting(content_hash: str, *, scope: str | None) -> ThoughtRecord | None:
        scans.count += 1
        return await original(content_hash, scope=scope)

    store._get_thought_by_content_hash = counting  # type: ignore[method-assign]
    return scans


#: Every damage but the one nested past SQLite's own JSON depth limit: SQLite reads that
#: metadata as invalid JSON, so the scan's scope predicate never offers the row as a candidate.
_CANDIDATE_DAMAGES = [d for d in THOUGHT_DAMAGES if d.name != "deep-nesting-fails-decoding"]


class TestTheSkipIsReported:
    @pytest.mark.parametrize("path", sorted(_PATHS))
    @pytest.mark.parametrize("damage", _CANDIDATE_DAMAGES, ids=repr)
    async def test_one_warning_names_the_skipped_record_and_a_usable_row_still_matches(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        path: str,
        damage: Damage,
    ) -> None:
        await store.create_thought(thought("bad", content=_SAME))
        await store.create_thought(thought("good", content=_SAME))
        await damage_thought(conn, "bad", damage)

        matched = await _PATHS[path](store, thought("new", content=_SAME))

        assert matched == "good"
        [record] = _warnings(log)
        text = log.format(record)
        assert "'bad'" in text
        assert "stored thought" in text
        for column in damage.columns:
            assert column in text
        for cause in damage.cause_types:
            assert cause in text
        assert SENTINEL not in text
        assert record.exc_info is None
        assert all(SENTINEL not in line for line in log.formatted())

    async def test_a_miss_names_each_skipped_row_once_although_get_or_create_scans_twice(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, log: RecordingHandler
    ) -> None:
        names = ("bad-1", "bad-2", "bad-3")
        for name in names:
            await store.create_thought(thought(name, content=_SAME))
            await damage_thought(conn, name, THOUGHT_DAMAGES[1])
        scans = _count_scans(store)

        record, created = await store.get_or_create(thought("new", content=_SAME))

        assert (created, record.thought_id) == (True, "new")
        assert scans.count == 2
        assert _warned_ids(log) == sorted(names)

    @pytest.mark.parametrize("path", sorted(_PATHS))
    async def test_every_path_names_each_skipped_row_once_on_a_miss(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        path: str,
    ) -> None:
        names = ("bad-1", "bad-2")
        for name in names:
            await store.create_thought(thought(name, content=_SAME))
            await damage_thought(conn, name, THOUGHT_DAMAGES[1])

        assert await _PATHS[path](store, thought("new", content=_SAME)) == "new"

        assert _warned_ids(log) == sorted(names)

    async def test_a_batch_names_each_skipped_row_once_although_every_item_looks(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, log: RecordingHandler
    ) -> None:
        names = ("bad-1", "bad-2")
        for name in names:
            await store.create_thought(thought(name, content=_SAME))
            await damage_thought(conn, name, THOUGHT_DAMAGES[1])
        scans = _count_scans(store)

        stored = await store.bulk_store(
            [thought(f"new-{n}", content=_SAME) for n in range(3)], deduplicate=True
        )

        assert [t.thought_id for t in stored] == ["new-0", "new-0", "new-0"]
        assert scans.count == 3
        assert _warned_ids(log) == sorted(names)

    @pytest.mark.parametrize("path", sorted(_PATHS))
    async def test_the_next_call_names_the_rows_again(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        path: str,
    ) -> None:
        """Once per call, not once per store: an earlier call must not silence a later one."""
        await store.create_thought(thought("bad", content=_SAME))
        await damage_thought(conn, "bad", THOUGHT_DAMAGES[1])

        await _PATHS[path](store, thought("new", content=_SAME))
        await _PATHS[path](store, thought("other", content=_SAME))

        assert _warned_ids(log) == ["bad", "bad"]

    async def test_a_write_nested_in_the_seam_keeps_its_own_record_of_the_rows_it_named(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, log: RecordingHandler
    ) -> None:
        """The inner call is a call of its own, and the outer call's record is back after it."""
        await store.create_thought(thought("bad", content=_SAME))
        await damage_thought(conn, "bad", THOUGHT_DAMAGES[1])
        nesting = _NestingStore(conn)
        await nesting._probe_fts()
        nesting.inner = thought("inner", content=_SAME)

        record, created = await nesting.get_or_create(thought("outer", content=_SAME))

        assert (record.thought_id, created) == ("inner", False)
        assert _warned_ids(log) == ["bad", "bad"]

    async def test_a_lookup_outside_a_write_names_the_row_on_every_look(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, log: RecordingHandler
    ) -> None:
        await store.create_thought(thought("bad", content=_SAME))
        await damage_thought(conn, "bad", THOUGHT_DAMAGES[1])
        content_hash = hashlib.sha256(_SAME.encode()).hexdigest()

        assert await store._get_thought_by_content_hash(content_hash, scope=None) is None
        assert await store._get_thought_by_content_hash(content_hash, scope=None) is None

        assert _warned_ids(log) == ["bad", "bad"]

    async def test_a_row_nested_past_sqlites_depth_limit_is_never_offered_as_a_candidate(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, log: RecordingHandler
    ) -> None:
        await store.create_thought(thought("bad", content=_SAME))
        await damage_thought(conn, "bad", THOUGHT_DAMAGES[-1])

        record, created = await store.get_or_create(thought("new", content=_SAME))

        assert (created, record.thought_id) == (True, "new")
        assert _warnings(log) == []

    async def test_a_usable_first_row_skips_nothing_and_warns_of_nothing(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, log: RecordingHandler
    ) -> None:
        await store.create_thought(thought("good", content=_SAME))
        await store.create_thought(thought("bad", content=_SAME))
        await damage_thought(conn, "bad", THOUGHT_DAMAGES[1])

        matched = await _via_get_or_create(store, thought("new", content=_SAME))

        assert matched == "good"
        assert _warnings(log) == []

    async def test_a_healthy_store_logs_nothing(
        self, store: SqliteEngravaCore, log: RecordingHandler
    ) -> None:
        await store.create_thought(thought("good", content=_SAME))

        await _via_get_or_create(store, thought("new", content=_SAME))

        assert [r for r in log.records if r.levelno >= logging.WARNING] == []
