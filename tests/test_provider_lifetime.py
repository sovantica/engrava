"""Whoever builds an embedding provider closes it, and whoever is handed one does not.

Every store that resolves a provider from configuration closes it when the store closes:
``from_config``, ``open_store``, ``open_read_only`` and ``EngravaManager``, with and without a
``base_config``. A provider the caller passes in (to the constructor, to ``open_store``, or
through a manager factory that may hand one object to several services) stays open and its
``aclose()`` is never called. A provider whose ``aclose()`` ran is usable again afterwards.

Every HTTP client here talks to a ``httpx.MockTransport``; nothing opens a socket.
"""

from __future__ import annotations

import contextlib
import types
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
import yaml

from engrava import (
    EngravaConfig,
    HuggingFaceProvider,
    OllamaProvider,
    SqliteEngravaCore,
    open_read_only,
    open_store,
)
from engrava.embeddings.openai_compatible import OpenAICompatibleProvider
from engrava.infrastructure.service_manager import EngravaManager
from tests._provider_close_support import (
    KINDS,
    VECTOR,
    Http,
    engrava_config,
    route_to_mock_transport,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> Http:
    """Route every client a provider builds to a mock transport, and record each one."""
    return route_to_mock_transport(monkeypatch)


class _Spy(OllamaProvider):
    """A real provider that counts how often ``aclose()`` is called."""

    def __init__(self) -> None:
        super().__init__(dimension=3)
        self.aclose_calls = 0

    async def aclose(self) -> None:
        self.aclose_calls += 1
        await super().aclose()


# -- Stores that build their provider -----------------------------------------------------


@contextlib.asynccontextmanager
async def _from_config(tmp_path: Path, kind: str) -> AsyncIterator[SqliteEngravaCore]:
    path = tmp_path / "engrava.yaml"
    path.write_text(
        yaml.dump(
            {
                "database": {"path": str(tmp_path / "a.db")},
                "embeddings": {"provider": kind, "auto_embed": False, "api_key": "sk-test"},
            }
        ),
        encoding="utf-8",
    )
    store = await SqliteEngravaCore.from_config(path)
    try:
        yield store
    finally:
        await store.close()


@contextlib.asynccontextmanager
async def _open_store(tmp_path: Path, kind: str) -> AsyncIterator[SqliteEngravaCore]:
    async with open_store(tmp_path / "b.db", config=engrava_config(kind)) as store:
        yield store


@contextlib.asynccontextmanager
async def _manager_with_base_config(tmp_path: Path, kind: str) -> AsyncIterator[SqliteEngravaCore]:
    manager = EngravaManager(data_dir=tmp_path / "svc", base_config=engrava_config(kind))
    try:
        yield await manager.get_store("one")
    finally:
        await manager.close_all()


@contextlib.asynccontextmanager
async def _manager_without_base_config(
    tmp_path: Path, kind: str
) -> AsyncIterator[SqliteEngravaCore]:
    manager = EngravaManager(
        data_dir=tmp_path / "svc", default_embeddings=engrava_config(kind).embeddings
    )
    try:
        yield await manager.get_store("one")
    finally:
        await manager.close_all()


@contextlib.asynccontextmanager
async def _read_only(tmp_path: Path, kind: str) -> AsyncIterator[SqliteEngravaCore]:
    async with open_store(tmp_path / "c.db"):
        pass
    async with open_read_only(tmp_path / "c.db", config=engrava_config(kind)) as view:
        yield view._inner  # the wrapped store, to read its provider


OPENERS: dict[str, Callable[..., Any]] = {
    "from_config": _from_config,
    "open_store": _open_store,
    "manager_with_base_config": _manager_with_base_config,
    "manager_without_base_config": _manager_without_base_config,
    "open_read_only": _read_only,
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("opener", list(OPENERS))
async def test_a_store_closes_the_provider_it_built(
    opener: str, kind: str, tmp_path: Path, http: Http
) -> None:
    async with OPENERS[opener](tmp_path, kind) as store:
        provider = store._embedding_provider
        assert provider is not None
        assert store._owns_embedding_provider is True
        await provider.embed("hello")
        client = http.clients[-1]
        assert client.is_closed is False

    assert client.is_closed is True
    vector = await provider.embed("hello again")
    assert vector == VECTOR
    assert len(http.clients) == 2
    assert http.clients[-1] is not client
    assert http.clients[-1].is_closed is False
    await provider.aclose()
    assert http.clients[-1].is_closed is True


# -- A provider the caller passes in stays the caller's ----------------------------------


async def _assert_untouched(spy: _Spy, http: Http) -> None:
    assert spy.aclose_calls == 0
    assert http.clients[-1].is_closed is False
    assert await spy.embed("still usable") == VECTOR


async def test_open_store_leaves_a_given_provider_open(tmp_path: Path, http: Http) -> None:
    spy = _Spy()
    async with open_store(tmp_path / "a.db", embedding_provider=spy) as store:
        assert store._owns_embedding_provider is False
        await spy.embed("hello")
    await _assert_untouched(spy, http)


async def test_open_store_leaves_a_given_provider_open_when_config_names_another(
    tmp_path: Path, http: Http
) -> None:
    spy = _Spy()
    async with open_store(
        tmp_path / "a.db", config=engrava_config("openai-compatible"), embedding_provider=spy
    ) as store:
        assert store._embedding_provider is spy
        assert store._owns_embedding_provider is False
        await spy.embed("hello")
    await _assert_untouched(spy, http)


async def test_open_read_only_leaves_a_given_provider_open(tmp_path: Path, http: Http) -> None:
    async with open_store(tmp_path / "a.db"):
        pass
    spy = _Spy()
    async with open_read_only(tmp_path / "a.db", embedding_provider=spy):
        await spy.embed("hello")
    await _assert_untouched(spy, http)


async def test_a_store_made_by_the_constructor_leaves_a_given_provider_open(
    http: Http,
) -> None:
    spy = _Spy()
    conn = await aiosqlite.connect(":memory:")
    store = SqliteEngravaCore(conn, embedding_provider=spy)
    store._owns_connection = True
    assert store._owns_embedding_provider is False
    await spy.embed("hello")
    await store.close()
    await _assert_untouched(spy, http)


@pytest.mark.parametrize("with_base_config", [True, False])
async def test_one_provider_shared_by_two_services_is_never_closed(
    with_base_config: bool, tmp_path: Path, http: Http
) -> None:
    shared = _Spy()
    manager = EngravaManager(
        data_dir=tmp_path / "svc",
        base_config=EngravaConfig() if with_base_config else None,
        embedding_provider_factory=lambda _name: shared,
    )
    first = await manager.get_store("one")
    second = await manager.get_store("two")
    assert first._embedding_provider is second._embedding_provider is shared
    assert first._owns_embedding_provider is second._owns_embedding_provider is False
    await shared.embed("hello")

    await manager.delete_service("one")
    await _assert_untouched(shared, http)
    await manager.close_all()
    await _assert_untouched(shared, http)


async def test_a_factory_that_returns_none_falls_back_to_a_provider_the_store_owns(
    tmp_path: Path, http: Http
) -> None:
    manager = EngravaManager(
        data_dir=tmp_path / "svc",
        default_embeddings=engrava_config("ollama").embeddings,
        embedding_provider_factory=lambda _name: None,
    )
    store = await manager.get_store("one")
    assert store._owns_embedding_provider is True
    provider = store._embedding_provider
    assert provider is not None
    await provider.embed("hello")
    await manager.close_all()
    assert http.clients[-1].is_closed is True


async def test_a_store_without_a_provider_owns_none(tmp_path: Path) -> None:
    async with open_store(tmp_path / "a.db") as store:
        assert store._embedding_provider is None
        assert store._owns_embedding_provider is False


# -- aclose() on the providers ------------------------------------------------------------


def _remote(kind: str) -> OllamaProvider | OpenAICompatibleProvider:
    if kind == "ollama":
        return OllamaProvider(dimension=3)
    return OpenAICompatibleProvider(api_key="sk-test", dimension=3)


@pytest.mark.parametrize("kind", KINDS)
class TestRemoteProviderAclose:
    async def test_a_provider_that_never_embedded_has_nothing_to_close(
        self, kind: str, http: Http
    ) -> None:
        provider = _remote(kind)
        await provider.aclose()
        await provider.aclose()
        assert http.clients == []
        assert provider._client is None

    async def test_aclose_closes_the_client_and_resets_it(self, kind: str, http: Http) -> None:
        provider = _remote(kind)
        await provider.embed("hello")
        client = http.clients[0]
        await provider.aclose()
        assert client.is_closed is True
        assert provider._client is None

    async def test_aclose_twice_closes_once(self, kind: str, http: Http) -> None:
        provider = _remote(kind)
        await provider.embed("hello")
        await provider.aclose()
        await provider.aclose()
        assert len(http.clients) == 1
        assert http.clients[0].is_closed is True

    async def test_the_provider_embeds_again_with_a_new_client(self, kind: str, http: Http) -> None:
        provider = _remote(kind)
        await provider.embed("one")
        await provider.aclose()
        assert await provider.embed("two") == VECTOR
        assert len(http.clients) == 2
        assert http.clients[1].is_closed is False
        assert len(http.requests) == 2
        await provider.aclose()


class TestHuggingFaceProviderAclose:
    async def test_aclose_calls_the_close_of_a_client_that_has_one(self) -> None:
        closed: list[bool] = []
        provider = HuggingFaceProvider(dimension=3)
        provider._client = types.SimpleNamespace(close=lambda: closed.append(True))
        await provider.aclose()
        assert closed == [True]
        assert provider._client is None

    async def test_aclose_accepts_a_client_without_a_close(self) -> None:
        provider = HuggingFaceProvider(dimension=3)
        provider._client = types.SimpleNamespace()
        await provider.aclose()
        assert provider._client is None

    async def test_aclose_without_a_client_is_a_no_op_and_idempotent(self) -> None:
        provider = HuggingFaceProvider(dimension=3)
        await provider.aclose()
        await provider.aclose()
        assert provider._client is None

    async def test_aclose_twice_closes_once(self) -> None:
        closed: list[bool] = []
        provider = HuggingFaceProvider(dimension=3)
        provider._client = types.SimpleNamespace(close=lambda: closed.append(True))
        await provider.aclose()
        await provider.aclose()
        assert closed == [True]

    async def test_the_provider_builds_a_new_client_afterwards(self) -> None:
        pytest.importorskip("huggingface_hub")
        provider = HuggingFaceProvider(dimension=3)
        first = provider._get_client()
        await provider.aclose()
        assert provider._client is None
        second = provider._get_client()
        assert second is not first
        await provider.aclose()
