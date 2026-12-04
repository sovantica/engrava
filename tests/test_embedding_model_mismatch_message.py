"""``EmbeddingModelMismatchError`` names the way out as well as the problem.

The first sentence and the attributes are the contract callers match on; the
tail says there is no in-place migration and names the one path the tool has:
the matching provider, or a snapshot restored with ``--clear --re-embed`` into a
database configured with the new provider.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from engrava import (
    CallbackProvider,
    EmbeddingModelMismatchError,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    open_store,
)

if TYPE_CHECKING:
    from pathlib import Path

_TAIL = (
    "Use the matching provider, or move the data: snapshot it, then restore with "
    "--clear --re-embed into a database configured with the new provider."
)


def test_the_message_keeps_its_first_sentence_and_names_the_restore_path() -> None:
    error = EmbeddingModelMismatchError("m-a", "m-b", 4, 8)

    assert str(error) == (
        "Embedding model mismatch: database has 'm-a' (dim=4), but provider offers "
        f"'m-b' (dim=8). {_TAIL}"
    )


def test_the_message_without_a_configured_dimension_names_the_restore_path() -> None:
    error = EmbeddingModelMismatchError("m-a", "m-b", 4, None)

    assert str(error) == (
        f"Embedding model mismatch: database has 'm-a' (dim=4), but provider offers 'm-b'. {_TAIL}"
    )


def test_the_attributes_are_unchanged() -> None:
    error = EmbeddingModelMismatchError("m-a", "m-b", 4, 8)

    assert (
        error.stored_model,
        error.configured_model,
        error.stored_dimension,
        error.configured_dimension,
    ) == ("m-a", "m-b", 4, 8)


def _provider(model: str) -> CallbackProvider:
    return CallbackProvider(callback=lambda _text: [0.5] * 4, dimension=4, model_name=model)


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="essence",
        content="content",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=1,
        updated_cycle=1,
        source="test",
    )


def test_the_error_a_store_raises_carries_the_restore_path(tmp_path: Path) -> None:
    path = str(tmp_path / "locked.db")

    async def lock_to_m_a() -> None:
        async with open_store(path, embedding_provider=_provider("m-a")) as store:
            await store.create_thought(_thought("t-1"))
            await store.store_embedding("t-1", [0.5] * 4, model_name="m-a")

    async def open_with_m_b() -> None:
        async with open_store(path, embedding_provider=_provider("m-b")) as store:
            await store.verify_embedding_model()

    asyncio.run(lock_to_m_a())
    with pytest.raises(EmbeddingModelMismatchError) as caught:
        asyncio.run(open_with_m_b())

    assert str(caught.value).endswith(_TAIL)
    assert "database has 'm-a' (dim=4), but provider offers 'm-b' (dim=4)." in str(caught.value)
