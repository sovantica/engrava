"""Shared helpers for the tests of the vector-search notices.

Nothing here imports the private notice helper at module level, so a test file
that only uses public behaviour still collects, and fails on its assertions,
against a build that has no such helper.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import inspect
import os
import signal
import time
import warnings
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import CallbackProvider, SqliteEngravaCore

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine


PROVIDER_MISSING = (
    "Vector search was skipped because no embedding provider is configured, so this search "
    "did not use vector similarity. To search by meaning, configure an embedding provider: "
    "https://docs.engrava.ai/guides/embeddings/ . To silence this warning, set "
    "search.default_vector_weight to 0 (calls that pass no vector_weight), or pass "
    "vector_weight=0 to search_hybrid()."
)
NO_EMBEDDINGS = (
    "Vector search returned no matches, and the store currently has no embedding rows. "
    "Embeddings are stored automatically when a provider is configured with "
    "embeddings.auto_embed true, later by backfill_embeddings() with a provider, or by "
    "store_embedding() with vectors you supply: https://docs.engrava.ai/guides/embeddings/"
)


DIM = 32


def embed(text: str) -> list[float]:
    """Embed text as an L2-normalized bag-of-words hashing vector."""
    vector = [0.0] * DIM
    for token in text.lower().split():
        digest = hashlib.sha1(token.encode("utf-8")).digest()  # noqa: S324
        vector[int.from_bytes(digest[:4], "big") % DIM] += 1.0
    norm = sum(value * value for value in vector) ** 0.5
    return vector if norm == 0.0 else [value / norm for value in vector]


def provider() -> CallbackProvider:
    """A deterministic embedding provider."""
    return CallbackProvider(callback=embed, dimension=DIM, model_name="notice-test-model")


def reset_flags() -> None:
    """Release both once-per-process flags, when the build has them."""
    try:
        module = importlib.import_module("engrava.infrastructure.sqlite.core._search_notices")
    except ModuleNotFoundError:
        return
    module._PROVIDER_MISSING.reset()
    module._NO_EMBEDDINGS.reset()


@contextlib.asynccontextmanager
async def open_store(
    *, provider: CallbackProvider | None = None, auto_embed: bool = False
) -> AsyncIterator[SqliteEngravaCore]:
    """An in-memory store with the schema, closed on exit."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    store = SqliteEngravaCore(conn, embedding_provider=provider, auto_embed=auto_embed)
    await store.ensure_schema()
    try:
        yield store
    finally:
        await conn.close()


def notice_texts(caught: list[warnings.WarningMessage]) -> list[str]:
    """The notice warnings among ``caught``, by text."""
    texts = [str(item.message) for item in caught if item.category is UserWarning]
    return [text for text in texts if text in {PROVIDER_MISSING, NO_EMBEDDINGS}]


async def recorded(awaitable: Awaitable[object]) -> list[warnings.WarningMessage]:
    """Await ``awaitable`` and return every warning it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await awaitable
    return caught


def line_after_this() -> int:
    """The line number after the caller's current line."""
    frame = inspect.currentframe()
    assert frame is not None
    assert frame.f_back is not None
    return frame.f_back.f_lineno + 1


def fork_child_count(work: Callable[[], Coroutine[object, object, None]]) -> int:
    """Run ``work`` in a forked child and return how many notice warnings it made."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover -- the child process
        status = 1
        try:
            os.close(read_fd)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                asyncio.run(work())
            os.write(write_fd, str(len(notice_texts(caught))).encode())
            status = 0
        finally:
            os._exit(status)
    os.close(write_fd)
    deadline = time.monotonic() + 30
    try:
        while True:
            done, _status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                pytest.fail("the forked child did not finish: the notice lock was inherited held")
            time.sleep(0.01)
        return int(os.read(read_fd, 16) or b"-1")
    finally:
        os.close(read_fd)


async def empty_store_with_provider_search() -> None:
    """Recall on an empty store that has a provider."""
    async with open_store(provider=provider()) as store:
        await store.recall("alpha")


async def plain_store_search() -> None:
    """Recall on a store with no provider."""
    async with open_store() as store:
        await store.recall("alpha")
