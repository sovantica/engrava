"""The two vector-search notices a library caller gets as a ``UserWarning``.

A hybrid search that ran without its vector arm, or whose vector arm had no
stored vector to compare against, used to look like a search that found no
match. These tests pin, through public calls only, when each notice fires,
that it fires once per process, what text it carries, and where the warning
points. The private helper's own contracts are in
``test_search_notices_internals.py``.
"""

from __future__ import annotations

import asyncio
import os
import warnings
from typing import TYPE_CHECKING

import pytest

from engrava import ReadOnlyEngrava
from tests._async_support import gather_structured
from tests._search_notice_support import (
    NO_EMBEDDINGS,
    PROVIDER_MISSING,
    embed,
    empty_store_with_provider_search,
    fork_child_count,
    line_after_this,
    notice_texts,
    open_store,
    provider,
    recorded,
    reset_flags,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _fresh_flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reset both notice flags independently and scrub the CLI's environment."""
    monkeypatch.delenv("ENGRAVA_DB", raising=False)
    monkeypatch.delenv("ENGRAVA_CONFIG", raising=False)
    reset_flags()
    yield
    reset_flags()


class TestProviderMissingNotice:
    async def test_store_recall_warns_once_at_the_caller(self) -> None:
        async with open_store() as store:
            await store.remember("alpha beta gamma")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                line = line_after_this()
                await store.recall("alpha")
            assert [str(w.message) for w in caught] == [PROVIDER_MISSING]
            assert caught[0].category is UserWarning
            assert caught[0].filename == __file__
            assert caught[0].lineno == line

    async def test_store_search_hybrid_warns_at_the_caller(self) -> None:
        async with open_store() as store:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                line = line_after_this()
                await store.search_hybrid("alpha")
            assert notice_texts(caught) == [PROVIDER_MISSING]
            assert (caught[0].filename, caught[0].lineno) == (__file__, line)

    async def test_read_only_recall_warns_at_the_caller(self) -> None:
        async with open_store() as store:
            view = ReadOnlyEngrava(store)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                line = line_after_this()
                await view.recall("alpha")
            assert notice_texts(caught) == [PROVIDER_MISSING]
            assert (caught[0].filename, caught[0].lineno) == (__file__, line)

    async def test_read_only_search_hybrid_warns_at_the_caller(self) -> None:
        async with open_store() as store:
            view = ReadOnlyEngrava(store)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                line = line_after_this()
                await view.search_hybrid("alpha")
            assert notice_texts(caught) == [PROVIDER_MISSING]
            assert (caught[0].filename, caught[0].lineno) == (__file__, line)

    async def test_a_second_search_is_silent(self) -> None:
        async with open_store() as store:
            first = await recorded(store.recall("alpha"))
            second = await recorded(store.recall("alpha beta"))
        assert notice_texts(first) == [PROVIDER_MISSING]
        assert notice_texts(second) == []

    async def test_zero_vector_weight_is_silent(self) -> None:
        async with open_store() as store:
            caught = await recorded(store.search_hybrid("alpha", vector_weight=0))
        assert notice_texts(caught) == []

    async def test_a_caller_vector_is_not_this_notice(self) -> None:
        async with open_store() as store:
            caught = await recorded(store.search_hybrid("alpha", embed("alpha")))
        assert PROVIDER_MISSING not in notice_texts(caught)

    async def test_a_blank_query_is_silent(self) -> None:
        async with open_store() as store:
            caught = await recorded(store.search_hybrid("   "))
        assert notice_texts(caught) == []

    async def test_a_provider_is_silent(self) -> None:
        async with open_store(provider=provider(), auto_embed=True) as store:
            await store.remember("alpha beta gamma")
            caught = await recorded(store.recall("alpha"))
        assert PROVIDER_MISSING not in notice_texts(caught)

    async def test_overlapping_searches_warn_once(self) -> None:
        async with open_store() as store:
            caught = await recorded(
                gather_structured(
                    store.recall("alpha"), store.recall("beta"), store.recall("gamma")
                )
            )
        assert notice_texts(caught) == [PROVIDER_MISSING]

    async def test_the_flag_is_per_process_not_per_store(self) -> None:
        async with open_store() as first:
            await first.recall("alpha")
        async with open_store() as second:
            caught = await recorded(second.recall("alpha"))
        assert notice_texts(caught) == []

    async def test_a_write_never_warns(self) -> None:
        async with open_store() as store:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                await store.remember("alpha beta gamma")
        assert notice_texts(caught) == []


class TestNoEmbeddingsNotice:
    async def test_a_provider_without_auto_embed_and_one_write_warns_once(self) -> None:
        async with open_store(provider=provider(), auto_embed=False) as store:
            await store.remember("alpha beta gamma")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                line = line_after_this()
                await store.recall("alpha")
            again = await recorded(store.recall("alpha"))
        assert [str(w.message) for w in caught] == [NO_EMBEDDINGS]
        assert (caught[0].filename, caught[0].lineno) == (__file__, line)
        assert notice_texts(again) == []

    async def test_a_caller_vector_on_an_empty_store_without_a_provider_warns(self) -> None:
        async with open_store() as store:
            caught = await recorded(store.search_hybrid("alpha", embed("alpha")))
        assert notice_texts(caught) == [NO_EMBEDDINGS]

    async def test_a_stored_vector_means_no_notice(self) -> None:
        async with open_store() as store:
            thought = await store.remember("alpha beta gamma")
            await store.store_embedding(
                thought.thought_id, embed("alpha beta gamma"), model_name="notice-test-model"
            )
            caught = await recorded(store.search_hybrid("zzz", embed("alpha")))
        assert NO_EMBEDDINGS not in notice_texts(caught)

    async def test_a_filtered_miss_with_vectors_present_is_silent(self) -> None:
        async with open_store(provider=provider(), auto_embed=True) as store:
            await store.remember("alpha beta gamma")
            caught = await recorded(store.recall("alpha", thought_type="DECISION"))
        assert NO_EMBEDDINGS not in notice_texts(caught)

    async def test_a_degenerate_caller_vector_has_no_notice_and_moves_the_counter(self) -> None:
        async with open_store() as store:
            before = store.vector_arm_degradation_count
            caught = await recorded(store.search_hybrid("alpha", [0.0, 0.0, 0.0, 0.0]))
            assert store.vector_arm_degradation_count == before + 1
        assert NO_EMBEDDINGS not in notice_texts(caught)

    async def test_the_flag_is_per_process_across_stores(self) -> None:
        async with open_store(provider=provider()) as first:
            first_caught = await recorded(first.recall("alpha"))
        async with open_store(provider=provider()) as second:
            second_caught = await recorded(second.recall("alpha"))
        assert notice_texts(first_caught) == [NO_EMBEDDINGS]
        assert notice_texts(second_caught) == []

    async def test_emptying_the_table_again_brings_the_notice_back(self) -> None:
        async with open_store(provider=provider(), auto_embed=True) as store:
            await store.remember("alpha beta gamma")
            missed = await recorded(store.recall("alpha", thought_type="DECISION"))
            await store._db.execute("DELETE FROM embedding")
            await store._db.commit()
            emptied = await recorded(store.recall("alpha", thought_type="DECISION"))
        assert notice_texts(missed) == []
        assert notice_texts(emptied) == [NO_EMBEDDINGS]

    async def test_provider_missing_then_no_embeddings_both_arrive(self) -> None:
        async with open_store() as store:
            first = await recorded(store.recall("alpha"))
            second = await recorded(store.search_hybrid("alpha", embed("alpha")))
        assert notice_texts(first) == [PROVIDER_MISSING]
        assert notice_texts(second) == [NO_EMBEDDINGS]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
class TestFork:
    def test_a_forked_child_delivers_its_own_no_embeddings_notice(self) -> None:
        parent = asyncio.run(recorded(empty_store_with_provider_search()))
        assert notice_texts(parent) == [NO_EMBEDDINGS]

        assert fork_child_count(empty_store_with_provider_search) == 1
