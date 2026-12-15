"""The private notice helper's own contracts: claims, races, cancellation, fork and collector.

These reach into ``_search_notices`` (its flags, its lock, the inventory read it
awaits), so they pin the helper rather than a public call. The public behaviour
is in ``test_search_notices.py``.
"""

from __future__ import annotations

import asyncio
import os
import threading
import warnings
from typing import TYPE_CHECKING

import pytest

from engrava.infrastructure.sqlite.core import _search_notices as notices
from engrava.infrastructure.sqlite.core.embedding_coverage import holds_embedding_rows
from tests._async_support import gather_structured
from tests._search_notice_support import (
    NO_EMBEDDINGS,
    fork_child_count,
    notice_texts,
    open_store,
    plain_store_search,
    provider,
    reset_flags,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    import aiosqlite


@pytest.fixture(autouse=True)
def _fresh_flags() -> Iterator[None]:
    reset_flags()
    yield
    reset_flags()


class TestFailedInventoryRead:
    async def test_a_failed_inventory_read_skips_the_notice_and_keeps_the_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def broken(_db: aiosqlite.Connection) -> bool:
            msg = "injected inventory failure"
            raise RuntimeError(msg)

        async with open_store(provider=provider()) as store:
            await store.remember("alpha beta gamma")
            expected = await store.recall("alpha")
            monkeypatch.setattr(notices, "holds_embedding_rows", broken)
            notices._NO_EMBEDDINGS.reset()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = await store.recall("alpha")
        assert notice_texts(caught) == []
        assert result.results == expected.results
        assert not notices._NO_EMBEDDINGS.is_claimed()


async def _parked(arrived: asyncio.Event, calls: list[int], *, expected: int) -> None:
    """Wait, boundedly, until ``expected`` searches are parked at the inventory read."""
    async with asyncio.timeout(5):
        await arrived.wait()
        while len(calls) < expected:  # noqa: ASYNC110 -- polling a counter another task bumps
            await asyncio.sleep(0)


class TestNoEmbeddingsConcurrency:
    @staticmethod
    def _hold(
        monkeypatch: pytest.MonkeyPatch,
    ) -> tuple[asyncio.Event, asyncio.Event, list[int]]:
        real = holds_embedding_rows
        arrived = asyncio.Event()
        release = asyncio.Event()
        calls: list[int] = []

        async def held(db: aiosqlite.Connection) -> bool:
            calls.append(1)
            arrived.set()
            await release.wait()
            return await real(db)

        monkeypatch.setattr(notices, "holds_embedding_rows", held)
        return arrived, release, calls

    async def test_two_overlapping_searches_held_at_the_inventory_warn_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        arrived, release, calls = self._hold(monkeypatch)
        async with open_store(provider=provider()) as store:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                async def release_once_parked() -> None:
                    await _parked(arrived, calls, expected=2)
                    release.set()

                await gather_structured(
                    store.recall("alpha"), store.recall("beta"), release_once_parked()
                )
        assert notice_texts(caught) == [NO_EMBEDDINGS]

    async def test_a_search_cancelled_at_the_inventory_leaves_the_flag_unclaimed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        arrived, _release, _calls = self._hold(monkeypatch)
        async with open_store(provider=provider()) as store:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                task = asyncio.create_task(store.recall("alpha"))
                await _parked(arrived, _calls, expected=1)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        assert notice_texts(caught) == []
        assert not notices._NO_EMBEDDINGS.is_claimed()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
class TestForkWithTheLockHeld:
    def test_a_fork_while_another_thread_holds_the_notice_lock_does_not_hang_the_child(
        self,
    ) -> None:
        holding = threading.Event()
        release = threading.Event()

        def hold() -> None:
            with notices._FLAG_LOCK:
                holding.set()
                release.wait(30)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            assert holding.wait(10)
            count = fork_child_count(plain_store_search)
        finally:
            release.set()
            holder.join()
        assert count == 1


class TestTheCollectorBelongsToItsTask:
    async def test_a_child_task_started_before_the_outer_search_does_not_take_it(self) -> None:
        async with open_store() as other:
            with notices.collecting_notices() as collector:
                # Created while the collector is active and not yet taken: the child
                # inherits it, and must still leave it alone.
                child = asyncio.create_task(other.search_hybrid("alpha"))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    await child
        assert collector.notices == []
        assert len(notice_texts(caught)) == 1

    async def test_the_owning_task_takes_it_and_its_nested_search_does_not(self) -> None:
        async with open_store() as store:
            with (
                notices.collecting_notices() as collector,
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                await store.search_hybrid("alpha")
        assert collector.notices == [notices.NoticeId.PROVIDER_MISSING]
        assert notice_texts(caught) == []
