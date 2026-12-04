"""Callbacks that read a damaged stored record, for the handlers that wrap extension code.

A hooks class, a manifest or dreaming factory, a lazy module attribute and an entry point
are loaded by ``engrava`` through handlers that turn an ordinary failure into a configuration
error or a log line. Each callback here reads the one thought ``template`` of the database at
``DB_PATH`` (which a test has damaged) from synchronous code, the way an extension that
opens the store in its factory would, so the read raises ``CorruptRecordError``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from typing import TYPE_CHECKING

import aiosqlite

from engrava import DefaultEngravaHooks, SqliteEngravaCore

if TYPE_CHECKING:
    from engrava.config import DreamingConfig

#: The database file ``read_damaged_record`` opens; a test sets it.
DB_PATH: str | None = None


async def _read() -> None:
    assert DB_PATH is not None
    conn = await aiosqlite.connect(DB_PATH)
    conn.row_factory = aiosqlite.Row
    try:
        await SqliteEngravaCore(conn).get_thought("template")
    finally:
        await conn.close()


def read_damaged_record() -> None:
    """Read the damaged thought from synchronous code; raises ``CorruptRecordError``."""
    asyncio.run(_read())


def read_damaged_record_from_a_thread() -> None:
    """Read the damaged thought from synchronous code that runs inside a running event loop.

    ``asyncio.run`` refuses to start in a thread that already runs a loop, so the read runs
    in a worker thread of its own. It raises ``CorruptRecordError``.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(read_damaged_record).result()


class HooksReadingDamagedRecord(DefaultEngravaHooks):
    """A hooks class whose constructor reads the damaged record."""

    def __init__(self) -> None:
        read_damaged_record()


class HooksThatFail(DefaultEngravaHooks):
    """A hooks class whose constructor fails for an ordinary reason."""

    def __init__(self) -> None:
        msg = "plain failure"
        raise RuntimeError(msg)


def manifest_reading_damaged_record() -> object:
    """A manifest factory that reads the damaged record."""
    read_damaged_record()
    return object()


def manifest_that_fails() -> object:
    """A manifest factory that fails for an ordinary reason."""
    msg = "plain failure"
    raise RuntimeError(msg)


def dreaming_reading_damaged_record(config: DreamingConfig) -> object:
    """A dreaming factory that reads the damaged record."""
    del config
    read_damaged_record()
    return object()


def dreaming_that_fails(config: DreamingConfig) -> object:
    """A dreaming factory that fails for an ordinary reason."""
    del config
    msg = "plain failure"
    raise RuntimeError(msg)
