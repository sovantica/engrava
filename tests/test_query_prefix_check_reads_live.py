"""The query-prefix check reads the stored prefix live, on every text-driven search.

A locked corpus's prefix can be replaced by another connection (a restore or a
re-embed), so a reader that already searched successfully must see the change on
its next text-driven search. Anything that remembered the prefix for the life of
the reader would keep answering from the old value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import EmbeddingQueryPrefixMismatchError, SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import _METADATA_QUERY_PREFIX
from tests.test_embedding_providers import _RolePrefixSpy

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


def _provider() -> _RolePrefixSpy:
    return _RolePrefixSpy(
        model_name="live-model",
        document_prefix="passage: ",
        query_prefix="query: ",
    )


def _thought() -> ThoughtRecord:
    return ThoughtRecord(
        thought_id="t-live",
        thought_type=ThoughtType.OBSERVATION,
        essence="essence",
        content="content",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def locked_reader(tmp_path: Path) -> AsyncIterator[tuple[SqliteEngravaCore, str]]:
    """A store whose corpus is locked under ``query: ``, and the path of its database."""
    path = str(tmp_path / "live.db")
    db = await aiosqlite.connect(path)
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA journal_mode = WAL")
    store = SqliteEngravaCore(db, embedding_provider=_provider(), auto_embed=True)
    await store.ensure_schema()
    await store.create_thought(_thought())
    yield store, path
    await db.close()


async def _replace_the_stored_prefix_from_another_connection(path: str, prefix: str) -> None:
    other = await aiosqlite.connect(path)
    try:
        await other.execute("PRAGMA journal_mode = WAL")
        cursor = await other.execute(
            "UPDATE _metadata SET value = ? WHERE key = ?",
            (prefix, _METADATA_QUERY_PREFIX),
        )
        assert cursor.rowcount == 1
        await other.commit()
    finally:
        await other.close()


_TEXT_DRIVEN_SEARCHES = ["search_hybrid", "search_reflections_only"]


@pytest.mark.parametrize("search", _TEXT_DRIVEN_SEARCHES)
async def test_a_warmed_reader_sees_a_prefix_replaced_by_another_connection(
    locked_reader: tuple[SqliteEngravaCore, str], search: str
) -> None:
    store, path = locked_reader
    run = getattr(store, search)

    await run("find it", top_k=5)

    await _replace_the_stored_prefix_from_another_connection(path, "search: ")

    with pytest.raises(EmbeddingQueryPrefixMismatchError):
        await run("find it", top_k=5)


@pytest.mark.parametrize("search", _TEXT_DRIVEN_SEARCHES)
async def test_the_same_reader_succeeds_while_the_prefix_matches(
    locked_reader: tuple[SqliteEngravaCore, str], search: str
) -> None:
    store, _path = locked_reader
    run = getattr(store, search)

    await run("find it", top_k=5)
    await run("find it again", top_k=5)
