"""``OpenAICompatibleProvider.embed_batch`` keeps each request inside the caps if each text fits.

The OpenAI embeddings endpoint documents limits of 2,048 inputs and 300,000
tokens per request. The provider cuts a longer batch into consecutive requests,
counting a text as its UTF-8 byte length (never fewer than its tokens), sends a
single text over the token limit alone, and returns the vectors in input
order. These tests drive the provider through a fake transport that records
every request and, when asked, refuses one over the caps. No network is used.
"""

from __future__ import annotations

import json
import random
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
import pytest

from engrava import ConfigError, OpenAICompatibleProvider, SqliteEngravaCore
from tests._embedding_coverage_support import make_thought, open_core

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_MAX_INPUTS = 2048
_MAX_TOKENS = 300_000


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


@dataclass
class _FakeApi:
    """A fake embeddings endpoint: records requests, can enforce the caps.

    The vector for a text is ``[n, 0.0, 0.0]`` where ``n`` is the number after
    the last ``-`` in the text, so a test can tell which input a vector answers.
    Responses list the items in reverse order, because the provider must sort
    by ``index``.
    """

    enforce_caps: bool = False
    requests: list[list[str]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        inputs: list[str] = json.loads(request.content)["input"]
        self.requests.append(inputs)
        if self.enforce_caps and (
            len(inputs) > _MAX_INPUTS or sum(_size(text) for text in inputs) > _MAX_TOKENS
        ):
            return httpx.Response(400, json={"error": {"message": "request over the caps"}})
        data = [
            {"index": index, "embedding": [float(text.rsplit("-", 1)[-1]), 0.0, 0.0]}
            for index, text in enumerate(inputs)
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    @property
    def sizes(self) -> list[int]:
        """The number of inputs of each request, in order."""
        return [len(request) for request in self.requests]

    @property
    def tokens(self) -> list[int]:
        """The total UTF-8 byte length of each request, in order."""
        return [sum(_size(text) for text in request) for request in self.requests]


def _provider(api: _FakeApi, **kwargs: object) -> OpenAICompatibleProvider:
    provider = OpenAICompatibleProvider(
        model_name="fake-embedding",
        base_url="https://api.test.com/v1",
        api_key="sk-test",
        dimension=3,
        base_retry_delay_s=0,
        **kwargs,  # type: ignore[arg-type]  # forwarded keyword arguments
    )
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(api.handle), base_url="https://api.test.com/v1"
    )
    return provider


def _numbered(count: int, *, width: int = 1) -> list[str]:
    """Return ``count`` texts ``"t-<i>"`` padded with ASCII so each has about ``width`` bytes."""
    return [f"{'x' * max(0, width - len(str(i)) - 2)}t-{i}" for i in range(count)]


def _order_of(vectors: list[list[float]]) -> list[int]:
    return [int(vector[0]) for vector in vectors]


class TestTheInputCap:
    """At most ``max_inputs_per_request`` texts go in one request."""

    async def test_five_thousand_short_texts_are_sent_in_three_requests(self) -> None:
        api = _FakeApi(enforce_caps=True)
        provider = _provider(api)
        texts = _numbered(5000)

        vectors = await provider.embed_batch(texts)

        assert api.sizes == [2048, 2048, 904]
        assert _order_of(vectors) == list(range(5000))

    @pytest.mark.parametrize(
        ("count", "sizes"),
        [(2047, [2047]), (2048, [2048]), (2049, [2048, 1]), (4096, [2048, 2048])],
    )
    async def test_the_boundary_is_at_the_cap(self, count: int, sizes: list[int]) -> None:
        api = _FakeApi()
        provider = _provider(api)

        vectors = await provider.embed_batch(_numbered(count))

        assert api.sizes == sizes
        assert _order_of(vectors) == list(range(count))

    async def test_an_empty_batch_sends_no_request(self) -> None:
        api = _FakeApi()
        provider = _provider(api)

        assert await provider.embed_batch([]) == []
        assert api.requests == []

    async def test_a_single_text_is_one_request_through_embed(self) -> None:
        api = _FakeApi()
        provider = _provider(api)

        vector = await provider.embed("only-7")

        assert vector == [7.0, 0.0, 0.0]
        assert api.requests == [["only-7"]]


class TestTheTokenCap:
    """At most ``max_tokens_per_request`` UTF-8 bytes go in one request."""

    async def test_texts_totalling_900000_bytes_never_exceed_the_cap_in_a_request(self) -> None:
        api = _FakeApi(enforce_caps=True)
        provider = _provider(api)
        # Token-dense text: three bytes a character in CJK, four in emoji.
        cjk = "\u6f22" * 1500 + "-{i}"
        emoji = "\U0001f600" * 1100 + "-{i}"
        ascii_text = "a" * 2000 + "-{i}"
        shapes = [cjk, emoji, ascii_text]
        texts = [shapes[i % 3].format(i=i) for i in range(300)]
        assert sum(_size(text) for text in texts) >= 900_000

        vectors = await provider.embed_batch(texts)

        assert len(api.requests) >= 3
        assert max(api.tokens) <= _MAX_TOKENS
        assert [text for request in api.requests for text in request] == texts
        assert _order_of(vectors) == list(range(300))

    async def test_requests_are_cut_as_late_as_possible(self) -> None:
        api = _FakeApi()
        provider = _provider(api)
        texts = _numbered(7, width=100_000)

        await provider.embed_batch(texts)

        assert api.sizes == [3, 3, 1]
        assert api.tokens[0] <= _MAX_TOKENS < api.tokens[0] + _size(texts[3])

    @pytest.mark.parametrize(("extra", "sizes"), [(0, [2]), (1, [1, 1])])
    async def test_the_cut_falls_between_the_cap_and_one_byte_over(
        self, extra: int, sizes: list[int]
    ) -> None:
        api = _FakeApi()
        provider = _provider(api)
        first = "a" * 149_998 + "-0"
        second = "b" * (149_998 + extra) + "-1"
        assert _size(first) + _size(second) == _MAX_TOKENS + extra

        await provider.embed_batch([first, second])

        assert api.sizes == sizes

    async def test_random_sizes_keep_every_request_inside_both_caps_and_in_order(self) -> None:
        rng = random.Random(7)  # noqa: S311 -- a seeded generator for reproducible test data
        api = _FakeApi(enforce_caps=True)
        provider = _provider(api, max_inputs_per_request=50)
        accent = "\u00e9"
        texts = [accent * rng.randrange(0, 20_000) + f"-{i}" for i in range(400)]

        vectors = await provider.embed_batch(texts)

        assert max(api.sizes) <= 50
        assert max(api.tokens) <= _MAX_TOKENS
        assert len(api.requests) > 8
        assert [text for request in api.requests for text in request] == texts
        assert _order_of(vectors) == list(range(400))


class TestATextAboveTheCap:
    """A text that cannot fit is sent alone, between its neighbours' requests."""

    async def test_it_goes_in_a_request_of_its_own(self) -> None:
        api = _FakeApi()
        provider = _provider(api)
        big = "z" * (_MAX_TOKENS + 1000) + "-1"
        texts = ["small-0", big, "small-2"]

        vectors = await provider.embed_batch(texts)

        assert api.requests == [["small-0"], [big], ["small-2"]]
        assert _order_of(vectors) == [0, 1, 2]

    async def test_first_and_last_positions_are_handled_too(self) -> None:
        api = _FakeApi()
        provider = _provider(api)
        big_first = "z" * (_MAX_TOKENS + 1) + "-0"
        big_last = "y" * (_MAX_TOKENS + 1) + "-2"

        await provider.embed_batch([big_first, "small-1", big_last])

        assert api.requests == [[big_first], ["small-1"], [big_last]]

    async def test_the_apis_own_error_surfaces(self) -> None:
        api = _FakeApi(enforce_caps=True)
        provider = _provider(api, max_attempts=1)
        big = "z" * (_MAX_TOKENS + 1) + "-1"

        with pytest.raises(RuntimeError, match="OpenAI embeddings API error 400"):
            await provider.embed_batch(["small-0", big, "small-2"])

        assert api.requests == [["small-0"], [big]]


class TestConfiguredCaps:
    """The caps are constructor options with the OpenAI limits as defaults."""

    async def test_small_caps_cut_the_batch_where_both_limits_say(self) -> None:
        api = _FakeApi()
        provider = _provider(api, max_inputs_per_request=3, max_tokens_per_request=10)
        texts = ["aaaa-0", "bb-1", "c-2", "d-3", "e-4", "f-5", "g-6"]

        vectors = await provider.embed_batch(texts)

        # 6 + 4 = 10 bytes fills the first request; the next text would make 13.
        # The second holds three texts, the input limit; the last takes the rest.
        assert api.requests == [["aaaa-0", "bb-1"], ["c-2", "d-3", "e-4"], ["f-5", "g-6"]]
        assert _order_of(vectors) == list(range(7))

    def test_the_defaults_are_the_openai_limits(self) -> None:
        provider = OpenAICompatibleProvider(api_key="k")

        assert provider._max_inputs_per_request == _MAX_INPUTS
        assert provider._max_tokens_per_request == _MAX_TOKENS

    @pytest.mark.parametrize("name", ["max_inputs_per_request", "max_tokens_per_request"])
    @pytest.mark.parametrize("value", [0, -1, True, "5", 2.5, None])
    def test_a_value_that_is_not_a_positive_integer_is_refused(
        self, name: str, value: object
    ) -> None:
        with pytest.raises(ConfigError, match=name):
            OpenAICompatibleProvider(api_key="k", **{name: value})  # type: ignore[arg-type]  # an invalid value, on purpose

    async def test_each_request_is_retried_on_its_own(self) -> None:
        api = _FakeApi()
        calls = 0

        def flaky(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 2:
                return httpx.Response(503, text="busy")
            return api.handle(request)

        provider = _provider(api, max_inputs_per_request=2)
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(flaky), base_url="https://api.test.com/v1"
        )

        vectors = await provider.embed_batch(_numbered(4))

        assert _order_of(vectors) == [0, 1, 2, 3]
        assert calls == 3
        assert api.sizes == [2, 2]


@pytest.fixture
async def store_with_the_api(tmp_path: Path) -> AsyncIterator[tuple[SqliteEngravaCore, _FakeApi]]:
    """A store whose provider is the OpenAI-compatible one over a fake API with the real caps."""
    api = _FakeApi(enforce_caps=True)
    provider = _provider(api, max_attempts=1)
    store = await open_core(tmp_path / "bulk.db", provider)  # type: ignore[arg-type]  # a real provider
    try:
        yield store, api
    finally:
        await store.close()


class TestBulkStoreOfLongTexts:
    """A ``bulk_store`` whose texts together exceed the token cap succeeds."""

    async def test_a_batch_over_the_token_cap_is_stored_with_every_vector(
        self, store_with_the_api: tuple[SqliteEngravaCore, _FakeApi]
    ) -> None:
        store, api = store_with_the_api
        thoughts = [
            make_thought(f"long-{index}", content=f"{'w' * 70_000}-{index}") for index in range(5)
        ]
        assert sum(_size(thought.content) for thought in thoughts) > _MAX_TOKENS

        stored = await store.bulk_store(thoughts)

        assert [thought.thought_id for thought in stored] == [t.thought_id for t in thoughts]
        assert len(api.requests) >= 2
        assert max(api.tokens) <= _MAX_TOKENS
        cursor = await store._db.execute(
            "SELECT owner_id FROM embedding WHERE owner_type = 'THOUGHT' ORDER BY owner_id"
        )
        assert [row[0] for row in await cursor.fetchall()] == sorted(
            thought.thought_id for thought in thoughts
        )
        coverage = (await store.metrics()).embeddings
        assert coverage is not None
        assert (coverage.eligible, coverage.embedded, coverage.missing) == (5, 5, 0)

    async def test_the_vectors_belong_to_their_thoughts(
        self, store_with_the_api: tuple[SqliteEngravaCore, _FakeApi]
    ) -> None:
        store, _api = store_with_the_api
        thoughts = [
            make_thought(f"long-{index}", content=f"{'w' * 70_000}-{index}", essence=f"e-{index}")
            for index in range(5)
        ]

        await store.bulk_store(thoughts)

        for index in range(5):
            embedding = await store.get_embedding(f"long-{index}")
            assert embedding is not None
            assert embedding.vector_blob[:4] == struct.pack("f", float(index))
