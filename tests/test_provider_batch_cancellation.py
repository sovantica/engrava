"""A cancelled HuggingFace batch stops sending after the request that is in flight.

``embed_batch`` awaits one worker-thread hop per text, in order, so a cancellation of the awaiting
task is seen between two texts. The request already in a worker thread cannot be recalled and
finishes. Order, the original exception object, one request per text and all-or-nothing hold.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from engrava import CorruptRecordError, HuggingFaceProvider

TEXTS = [f"t{i}" for i in range(10)]
THIRD = 3


class Server:
    """A fake inference client that records every request and can hold one behind a barrier."""

    def __init__(self, *, block_on: int | None = None, fail_on: int | None = None) -> None:
        self.sent: list[str] = []
        self.completed = 0
        self.reached = threading.Event()
        self.barrier = threading.Event()
        self._block_on = block_on
        self._fail_on = fail_on
        self.failure: BaseException = RuntimeError("the request failed")
        self._lock = threading.Lock()

    def feature_extraction(self, text: str, model: str | None = None) -> list[float]:
        assert model is not None
        with self._lock:
            self.sent.append(text)
            number = len(self.sent)
        if number == self._block_on:
            self.reached.set()
            assert self.barrier.wait(timeout=10)
        try:
            if number == self._fail_on:
                raise self.failure
            return [float(text[1:]), 0.5]
        finally:
            with self._lock:
                self.completed += 1


def _provider(server: Server) -> HuggingFaceProvider:
    provider = HuggingFaceProvider(dimension=2)
    provider._client = server
    return provider


async def _settle(server: Server, expected: int) -> None:
    """Wait until *expected* requests have completed, then let any extra one show up."""
    for _ in range(200):
        if server.completed >= expected:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)


async def test_a_cancelled_batch_sends_nothing_after_the_request_in_flight() -> None:
    server = Server(block_on=THIRD)
    provider = _provider(server)

    task = asyncio.ensure_future(provider.embed_batch(TEXTS))
    assert await asyncio.to_thread(server.reached.wait, 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelled()
    server.barrier.set()
    await _settle(server, THIRD)

    assert server.sent == TEXTS[:THIRD]
    assert server.completed == THIRD


async def test_a_cancelled_role_batch_stops_the_same_way() -> None:
    server = Server(block_on=THIRD)
    provider = HuggingFaceProvider(dimension=2, document_prefix="")
    provider._client = server

    task = asyncio.ensure_future(provider.embed_document_batch(TEXTS))
    assert await asyncio.to_thread(server.reached.wait, 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    server.barrier.set()
    await _settle(server, THIRD)

    assert len(server.sent) == THIRD


async def test_results_come_back_in_input_order_one_request_per_text() -> None:
    server = Server()
    provider = _provider(server)

    vectors = await provider.embed_batch(TEXTS)

    assert vectors == [[float(i), 0.5] for i in range(10)]
    assert server.sent == TEXTS
    assert await provider.embed_batch([]) == []


async def test_the_dimension_is_learned_from_the_first_vector() -> None:
    provider = HuggingFaceProvider()
    provider._client = Server()

    await provider.embed_batch(TEXTS[:2])

    assert provider.dimension == 2


@pytest.mark.parametrize("position", [1, 4, 10])
async def test_a_failure_raises_that_very_exception_and_sends_nothing_after_it(
    position: int,
) -> None:
    server = Server(fail_on=position)
    provider = _provider(server)

    with pytest.raises(RuntimeError) as raised:
        await provider.embed_batch(TEXTS)

    assert raised.value is server.failure
    assert server.sent == TEXTS[:position]


async def test_a_damaged_record_error_reaches_the_caller_by_identity() -> None:
    server = Server(fail_on=2)
    damaged = CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
    server.failure = damaged
    provider = _provider(server)

    with pytest.raises(CorruptRecordError) as raised:
        await provider.embed_batch(TEXTS)

    assert raised.value is damaged
    assert server.sent == TEXTS[:2]


async def test_a_failure_leaves_no_partial_result() -> None:
    server = Server(fail_on=3)
    provider = _provider(server)
    outcome: list[Any] = []

    with pytest.raises(RuntimeError):
        outcome.append(await provider.embed_batch(TEXTS))

    assert outcome == []
