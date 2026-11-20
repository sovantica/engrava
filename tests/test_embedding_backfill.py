"""``backfill_embeddings()`` embeds the thoughts that have no vector.

When auto-embed fails the thought stays committed without a vector. The verb
embeds exactly those thoughts, oldest first, in bounded batches:

* it works from the same definition of "eligible" and "embedded" as the metrics
  section, so a dreaming reflection is left alone and everything else is not;
* the texts and the document-role route are the ones auto-embed uses, so the
  vector it stores equals the one auto-embed would have stored;
* outcomes are per item: a failed provider call fails its batch, a refused
  vector fails that thought only, and the run goes on;
* a thought edited, deleted or embedded by someone else while its batch was in
  flight keeps no vector from this run.

``tests/_embedding_coverage_support.py`` builds the shared database.
"""

from __future__ import annotations

import asyncio
import importlib.util
import struct
from typing import TYPE_CHECKING

import pytest

from engrava import (
    ConfigError,
    ConnectionQuarantinedError,
    EmbeddingBackfillResult,
    EmbeddingDimensionUnknownError,
    EmbeddingModelMismatchError,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    VectorDimensionMismatchError,
)
from engrava.infrastructure.sqlite.engrava_core import _build_embed_input
from tests._embedding_coverage_support import (
    DIMENSION,
    FAIL_MARKER,
    MODEL,
    WRONG_WIDTH_MARKER,
    Population,
    ProviderOutageError,
    RoleAwareScriptedProvider,
    ScriptedProvider,
    build_population,
    constant_vector,
    hashed_vector,
    make_thought,
    open_core,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


@pytest.fixture
async def population(tmp_path: Path) -> AsyncIterator[Population]:
    """The database with one thought of each kind the coverage rules tell apart."""
    built = await build_population(tmp_path / "population.db")
    yield built
    await built.close()


async def _thought_ids(store: SqliteEngravaCore, query: str) -> list[str]:
    cursor = await store._db.execute(query)
    return [row[0] for row in await cursor.fetchall()]


async def _vector_owners(store: SqliteEngravaCore) -> list[str]:
    """Return the owner of every ``THOUGHT`` embedding row, sorted."""
    return await _thought_ids(
        store,
        "SELECT owner_id FROM embedding WHERE owner_type = 'THOUGHT' "
        "ORDER BY owner_id, embedding_id",
    )


async def _stored_vector(store: SqliteEngravaCore, thought_id: str) -> list[float]:
    cursor = await store._db.execute(
        "SELECT vector_blob, dimension FROM embedding "
        "WHERE owner_id = ? AND owner_type = 'THOUGHT'",
        (thought_id,),
    )
    row = await cursor.fetchone()
    assert row is not None, thought_id
    return list(struct.unpack(f"{row[1]}f", row[0]))


async def _quiet_store(
    tmp_path: Path, provider: ScriptedProvider, count: int, *, prefix: str = "t"
) -> SqliteEngravaCore:
    """A store holding *count* thoughts, none with a vector, created oldest first."""
    store = await open_core(tmp_path / "quiet.db", provider, auto_embed=False)
    for index in range(count):
        await store.create_thought(make_thought(f"{prefix}-{index:02d}"))
    return store


async def _store_identity(store: SqliteEngravaCore, model_name: str, dimension: int) -> None:
    """Record an embedding identity in ``_metadata`` as a first stored vector would."""
    await store._db.execute(
        "INSERT OR REPLACE INTO _metadata (key, value) VALUES ('embedding_model_name', ?)",
        (model_name,),
    )
    await store._db.execute(
        "INSERT OR REPLACE INTO _metadata (key, value) VALUES ('embedding_dimension', ?)",
        (str(dimension),),
    )
    await store._db.commit()


async def _tables(store: SqliteEngravaCore) -> dict[str, list[tuple[object, ...]]]:
    """Return the rows of the tables a refused run must leave as they were."""
    tables: dict[str, list[tuple[object, ...]]] = {}
    for name, query in {
        "thought": "SELECT * FROM thought ORDER BY thought_id",
        "embedding": "SELECT * FROM embedding ORDER BY embedding_id",
        "metadata": (
            "SELECT * FROM _metadata "
            "WHERE key NOT IN "
            "('embedding_generation', 'vector_index_generation', 'revision_floor') ORDER BY key"
        ),
    }.items():
        cursor = await store._db.execute(query)
        tables[name] = [tuple(row) for row in await cursor.fetchall()]
    return tables


class _LazyProvider:
    """A provider that cannot answer ``dimension`` until its first embedding."""

    model_name = MODEL

    def __init__(self) -> None:
        self._dimension: int | None = None
        self.calls = 0

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            msg = "dimension not known before the first embedding"
            raise EmbeddingDimensionUnknownError(msg)
        return self._dimension

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self._dimension = DIMENSION
        return [constant_vector(text) for text in texts]


@pytest.fixture
async def closing() -> AsyncIterator[list[SqliteEngravaCore]]:
    """Collect the stores a test opens and close them afterwards."""
    stores: list[SqliteEngravaCore] = []
    yield stores
    for store in stores:
        await store.close()


class TestEmbedsExactlyTheMissingOnes:
    """The missing thoughts, oldest first; then nothing more to do."""

    async def test_embeds_the_missing_thoughts_in_creation_order(
        self, population: Population
    ) -> None:
        population.provider.fail_marker = None
        cursor = await population.store._db.execute(
            "SELECT thought_id, essence, content FROM thought WHERE thought_id IN "
            "('fail-1', 'fail-2', 'quiet-1', 'quiet-2', 'caller-reflection')"
        )
        by_id = {row[0]: (row[1], row[2]) for row in await cursor.fetchall()}
        expected_texts = [_build_embed_input(*by_id[i]) for i in population.missing]
        population.provider.batch_calls.clear()

        result = await population.store.backfill_embeddings()

        coverage = (await population.store.metrics()).embeddings
        assert coverage is not None
        assert (coverage.eligible, coverage.embedded, coverage.missing) == (12, 12, 0)
        assert result.embedded == population.missing
        assert result.failed == {}
        assert result.remaining == 0
        assert population.provider.batch_calls == [expected_texts]

    async def test_a_second_run_embeds_nothing(self, population: Population) -> None:
        population.provider.fail_marker = None
        await population.store.backfill_embeddings()
        population.provider.batch_calls.clear()
        rows_before = await _thought_ids(
            population.store, "SELECT embedding_id FROM embedding ORDER BY embedding_id"
        )

        result = await population.store.backfill_embeddings()

        assert (
            await _thought_ids(
                population.store, "SELECT embedding_id FROM embedding ORDER BY embedding_id"
            )
            == rows_before
        )
        assert population.provider.batch_calls == []
        assert result == EmbeddingBackfillResult(embedded=[], failed={}, remaining=0)

    async def test_a_thought_that_has_a_vector_is_never_embedded_again(
        self, population: Population
    ) -> None:
        population.provider.fail_marker = None
        cursor = await population.store._db.execute(
            "SELECT embedding_id, created_at, vector_blob FROM embedding "
            "WHERE owner_id IN ('m-a-0', 'two-rows') ORDER BY embedding_id"
        )
        before = [tuple(row) for row in await cursor.fetchall()]
        assert len(before) == 3

        await population.store.backfill_embeddings()

        cursor = await population.store._db.execute(
            "SELECT embedding_id, created_at, vector_blob FROM embedding "
            "WHERE owner_id IN ('m-a-0', 'two-rows') ORDER BY embedding_id"
        )
        assert [tuple(row) for row in await cursor.fetchall()] == before
        embedded_texts = population.provider.batch_calls[-1]
        assert not any("m-a-0" in text or "violin" in text for text in embedded_texts)

    async def test_a_dreaming_reflection_is_left_alone(self, population: Population) -> None:
        population.provider.fail_marker = None
        cursor = await population.store._db.execute(
            "SELECT embedding_id, model_name, created_at, vector_blob FROM embedding "
            "WHERE owner_id IN (?, ?, ?, ?) ORDER BY embedding_id",
            tuple(population.excluded),
        )
        before = [tuple(row) for row in await cursor.fetchall()]
        assert len(before) == 1
        assert before[0][1] == "dreaming-centroid"

        result = await population.store.backfill_embeddings()

        cursor = await population.store._db.execute(
            "SELECT embedding_id, model_name, created_at, vector_blob FROM embedding "
            "WHERE owner_id IN (?, ?, ?, ?) ORDER BY embedding_id",
            tuple(population.excluded),
        )
        assert [tuple(row) for row in await cursor.fetchall()] == before
        assert set(result.embedded).isdisjoint(population.excluded)
        assert set(result.failed).isdisjoint(population.excluded)

    async def test_the_failed_auto_embeds_are_closed_with_the_vector_the_provider_gives(
        self, population: Population
    ) -> None:
        population.provider.fail_marker = None

        await population.store.backfill_embeddings()

        assert await _stored_vector(population.store, "fail-1") == constant_vector("")
        assert await _stored_vector(population.store, "quiet-2") == constant_vector("")

    async def test_the_oldest_created_at_comes_first_whatever_the_insertion_order(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await open_core(tmp_path / "order.db", provider, auto_embed=False)
        closing.append(store)
        stamps = {
            "inserted-first": "2026-03-01T00:00:00.000000+00:00",
            "inserted-second": "2026-01-01T00:00:00.000000+00:00",
            "inserted-third": "2026-02-01T00:00:00.000000+00:00",
            "z-tie-first": "2026-04-01T00:00:00.000000+00:00",
            "a-tie-second": "2026-04-01T00:00:00.000000+00:00",
        }
        for thought_id, stamp in stamps.items():
            await store.create_thought(make_thought(thought_id, created_at=stamp))

        result = await store.backfill_embeddings()

        assert result.embedded == [
            "inserted-second",
            "inserted-third",
            "inserted-first",
            "z-tie-first",
            "a-tie-second",
        ]

    async def test_equal_timestamps_are_walked_in_insertion_order_across_pages(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await open_core(tmp_path / "ties.db", ScriptedProvider(), auto_embed=False)
        closing.append(store)
        stamp = "2026-04-01T00:00:00.000000+00:00"
        for thought_id in ("c-first", "b-second", "a-third", "d-fourth"):
            await store.create_thought(make_thought(thought_id, created_at=stamp))

        result = await store.backfill_embeddings(batch_size=1)

        assert result.embedded == ["c-first", "b-second", "a-third", "d-fourth"]
        assert result.remaining == 0

    async def test_a_thought_without_created_at_comes_first(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await _quiet_store(tmp_path, ScriptedProvider(), 3)
        closing.append(store)
        await store._db.execute("UPDATE thought SET created_at = NULL WHERE thought_id = 't-02'")
        await store._db.commit()

        result = await store.backfill_embeddings()

        assert result.embedded == ["t-02", "t-00", "t-01"]


class TestTheTextAndTheRouteAreAutoEmbeds:
    """The backfilled vector equals the auto-embedded one."""

    async def test_a_role_aware_provider_embeds_documents_in_the_document_role(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = RoleAwareScriptedProvider()
        store = await open_core(tmp_path / "role.db", provider, auto_embed=False)
        closing.append(store)
        auto = await open_core(
            tmp_path / "role.db", provider, auto_embed=True, connection=store._db
        )
        await store.create_thought(make_thought("backfilled", content="same words", essence="same"))
        await auto.create_thought(
            make_thought("auto-embedded", content="same words", essence="same")
        )
        raw_vector = hashed_vector(_build_embed_input("same", "same words"))

        result = await store.backfill_embeddings()

        assert result.embedded == ["backfilled"]
        backfilled = await _stored_vector(store, "backfilled")
        assert backfilled == await _stored_vector(store, "auto-embedded")
        assert backfilled != pytest.approx(raw_vector)
        assert provider.single_calls == []
        assert provider.batch_calls == []

    async def test_a_plain_provider_gets_the_texts_auto_embed_builds(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await open_core(tmp_path / "plain.db", provider, auto_embed=False)
        closing.append(store)
        await store.create_thought(
            make_thought("prefix", content="Opening words and more", essence="Opening words")
        )
        await store.create_thought(
            make_thought("distinct", content="Some body", essence="A distinct essence")
        )

        await store.backfill_embeddings()

        assert provider.batch_calls == [["Opening words and more", "A distinct essence\nSome body"]]


class TestOutcomesArePerItem:
    """A failed batch fails its thoughts, a refused vector fails one."""

    async def test_a_failed_batch_is_recorded_and_the_other_batches_are_stored(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(fail_batch_calls=frozenset({2}))
        store = await _quiet_store(tmp_path, provider, 6)
        closing.append(store)

        result = await store.backfill_embeddings(batch_size=2)

        assert await _vector_owners(store) == ["t-00", "t-01", "t-04", "t-05"]
        assert len(provider.batch_calls) == 3
        assert result.embedded == ["t-00", "t-01", "t-04", "t-05"]
        assert result.failed == {
            "t-02": ProviderOutageError.__name__,
            "t-03": ProviderOutageError.__name__,
        }
        assert result.remaining == 2

    async def test_valid_wrong_width_valid_stores_exactly_the_two_valid_vectors(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(wrong_width_marker=WRONG_WIDTH_MARKER)
        store = await open_core(tmp_path / "width.db", provider, auto_embed=False)
        closing.append(store)
        await store.create_thought(make_thought("first"))
        await store.create_thought(make_thought("middle", content=f"{WRONG_WIDTH_MARKER} text"))
        await store.create_thought(make_thought("last"))

        result = await store.backfill_embeddings(batch_size=3)

        assert await _vector_owners(store) == ["first", "last"]
        assert len(provider.batch_calls) == 1
        assert result.embedded == ["first", "last"]
        assert result.failed == {"middle": VectorDimensionMismatchError.__name__}
        assert result.remaining == 1
        coverage = (await store.metrics()).embeddings
        assert coverage is not None
        assert (coverage.embedded, coverage.missing) == (2, 1)

    @pytest.mark.parametrize("difference", ["dimension", "document_prefix"])
    async def test_a_mismatch_the_preflight_cannot_see_fails_each_thought_and_the_run_goes_on(
        self, tmp_path: Path, closing: list[SqliteEngravaCore], difference: str
    ) -> None:
        """The stored model name matches, so only ``store_embedding`` can refuse.

        The dimension and the document-prefix fingerprint are checked per
        thought: every thought fails with the mismatch, and every batch is still
        sent.
        """
        provider: ScriptedProvider = (
            RoleAwareScriptedProvider(vector=constant_vector)
            if difference == "document_prefix"
            else ScriptedProvider()
        )
        store = await _quiet_store(tmp_path, provider, 4)
        closing.append(store)
        await _store_identity(
            store, MODEL, DIMENSION + 4 if difference == "dimension" else DIMENSION
        )

        result = await store.backfill_embeddings(batch_size=2)

        assert await _vector_owners(store) == []
        assert len(provider.batch_calls) + len(getattr(provider, "document_calls", [])) == 2
        assert result.embedded == []
        assert result.failed == dict.fromkeys(
            ["t-00", "t-01", "t-02", "t-03"], EmbeddingModelMismatchError.__name__
        )
        assert result.remaining == 4

    async def test_a_provider_that_returns_too_few_vectors_fails_the_batch(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        class _Short(ScriptedProvider):
            async def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return (await super().embed_batch(texts))[:-1]

        store = await _quiet_store(tmp_path, _Short(), 3)
        closing.append(store)

        result = await store.backfill_embeddings(batch_size=3)

        assert await _vector_owners(store) == []
        assert set(result.failed) == {"t-00", "t-01", "t-02"}
        assert set(result.failed.values()) == {"EmbeddingProviderContractError"}
        assert result.remaining == 3


class TestAStoredModelThatDiffersEndsTheRunBeforeTheFirstCall:
    """A store-wide refusal: the stored model name is not the provider's."""

    async def test_a_mismatched_model_name_raises_before_any_provider_call(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 4)
        closing.append(store)
        await _store_identity(store, "older-model", DIMENSION)
        before = await _tables(store)

        with pytest.raises(EmbeddingModelMismatchError) as raised:
            await store.backfill_embeddings(batch_size=2)

        assert provider.single_calls == []
        assert provider.batch_calls == []
        assert await _tables(store) == before
        assert store._db.in_transaction is False
        assert raised.value.stored_model == "older-model"
        assert raised.value.configured_model == MODEL
        assert raised.value.stored_dimension == DIMENSION
        assert raised.value.configured_dimension == DIMENSION

    async def test_a_provider_that_does_not_know_its_dimension_yet_is_refused_the_same_way(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = _LazyProvider()
        store = await open_core(tmp_path / "lazy.db", provider, auto_embed=False)  # type: ignore[arg-type]  # a structural fake
        closing.append(store)
        await store.create_thought(make_thought("t-00"))
        await _store_identity(store, "older-model", DIMENSION)
        before = await _tables(store)

        with pytest.raises(EmbeddingModelMismatchError) as raised:
            await store.backfill_embeddings()

        assert provider.calls == 0
        assert await _tables(store) == before
        assert raised.value.configured_dimension is None
        assert "dim=None" not in str(raised.value)
        assert "older-model" in str(raised.value)
        assert MODEL in str(raised.value)

    async def test_a_nothing_to_do_run_is_refused_too(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await open_core(tmp_path / "empty.db", provider, auto_embed=False)
        closing.append(store)
        await _store_identity(store, "older-model", DIMENSION)

        with pytest.raises(EmbeddingModelMismatchError):
            await store.backfill_embeddings()

    async def test_a_matching_model_name_runs_normally(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 3)
        closing.append(store)
        await _store_identity(store, MODEL, DIMENSION)

        result = await store.backfill_embeddings()

        assert result.embedded == ["t-00", "t-01", "t-02"]
        assert result.failed == {}
        assert result.remaining == 0

    async def test_no_stored_identity_runs_normally_and_records_it(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 3)
        closing.append(store)
        assert (await _tables(store))["metadata"] == []

        result = await store.backfill_embeddings()

        assert result.embedded == ["t-00", "t-01", "t-02"]
        coverage = (await store.metrics()).embeddings
        assert coverage is not None
        assert (coverage.model_name, coverage.dimension) == (MODEL, DIMENSION)

    async def test_no_stored_identity_runs_normally_for_a_provider_with_no_dimension_yet(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = _LazyProvider()
        store = await open_core(tmp_path / "lazy-ok.db", provider, auto_embed=False)  # type: ignore[arg-type]  # a structural fake
        closing.append(store)
        for index in range(3):
            await store.create_thought(make_thought(f"t-{index:02d}"))

        result = await store.backfill_embeddings()

        assert provider.calls == 1
        assert result.embedded == ["t-00", "t-01", "t-02"]
        assert result.remaining == 0

    async def test_a_database_without_the_metadata_table_runs_normally(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await _quiet_store(tmp_path, ScriptedProvider(), 2)
        closing.append(store)
        await store._db.execute("DROP TABLE _metadata")
        await store._db.commit()

        # No table means no stored identity: the preflight reads nothing. The
        # first store then recreates the table and locks the identity.
        result = await store.backfill_embeddings()

        assert result.embedded == ["t-00", "t-01"]


class TestLimitAndBatchSizeBoundTheWork:
    """The provider is called in batches no larger than ``batch_size``."""

    async def test_batch_size_bounds_every_provider_call(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 10)
        closing.append(store)

        result = await store.backfill_embeddings(batch_size=4)

        assert [len(batch) for batch in provider.batch_calls] == [4, 4, 2]
        assert len(result.embedded) == 10
        assert result.remaining == 0

    async def test_limit_bounds_the_thoughts_tried(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 10)
        closing.append(store)

        result = await store.backfill_embeddings(batch_size=3, limit=7)

        assert [len(batch) for batch in provider.batch_calls] == [3, 3, 1]
        assert result.embedded == [f"t-{index:02d}" for index in range(7)]
        assert result.remaining == 3

    async def test_a_second_run_continues_where_the_limit_stopped(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await _quiet_store(tmp_path, ScriptedProvider(), 6)
        closing.append(store)

        first = await store.backfill_embeddings(limit=4)
        second = await store.backfill_embeddings(limit=4)

        assert first.embedded == ["t-00", "t-01", "t-02", "t-03"]
        assert second.embedded == ["t-04", "t-05"]
        assert (first.remaining, second.remaining) == (2, 0)

    async def test_failed_thoughts_count_against_the_limit(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(fail_batch_calls=frozenset({1, 2, 3, 4}))
        store = await _quiet_store(tmp_path, provider, 10)
        closing.append(store)

        result = await store.backfill_embeddings(batch_size=2, limit=5)

        assert [len(batch) for batch in provider.batch_calls] == [2, 2, 1]
        assert len(result.failed) == 5
        assert result.remaining == 10

    async def test_a_limit_of_zero_tries_nothing(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 3)
        closing.append(store)

        result = await store.backfill_embeddings(limit=0)

        assert provider.batch_calls == []
        assert result == EmbeddingBackfillResult(embedded=[], failed={}, remaining=3)

    async def test_a_batch_size_above_the_candidates_makes_one_call(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 3)
        closing.append(store)

        await store.backfill_embeddings(batch_size=1000)

        assert [len(batch) for batch in provider.batch_calls] == [3]

    async def test_a_failed_thought_is_not_tried_again_by_the_same_run(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(fail_marker=FAIL_MARKER)
        store = await open_core(tmp_path / "once.db", provider, auto_embed=False)
        closing.append(store)
        await store.create_thought(make_thought("bad", content=f"{FAIL_MARKER} text"))
        await store.create_thought(make_thought("good"))

        result = await store.backfill_embeddings(batch_size=1)

        assert provider.batch_calls == [
            [f"essence of bad\n{FAIL_MARKER} text"],
            ["essence of good\ncontent of good"],
        ]
        assert result.embedded == ["good"]
        assert result.failed == {"bad": ProviderOutageError.__name__}
        assert result.remaining == 1

    async def test_candidates_are_read_a_page_at_a_time(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await _quiet_store(tmp_path, ScriptedProvider(), 10)
        closing.append(store)
        statements: list[str] = []
        await store._db.set_trace_callback(statements.append)
        try:
            await store.backfill_embeddings(batch_size=3)
        finally:
            await store._db.set_trace_callback(lambda _statement: None)

        pages = [s for s in statements if s.startswith("SELECT t.thought_id, t.essence")]
        # Three full pages, the page of one thought, and the empty page that ends the run.
        assert [s.rsplit("LIMIT ", 1)[1] for s in pages] == ["3", "3", "3", "3", "3"]


class TestInvalidArguments:
    """Invalid values raise ``ValueError`` before anything is read or sent."""

    @pytest.mark.parametrize("batch_size", [0, -1, True, False, "3", 1.5, None])
    async def test_an_invalid_batch_size_is_refused(
        self, tmp_path: Path, closing: list[SqliteEngravaCore], batch_size: object
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 2)
        closing.append(store)

        with pytest.raises(ValueError, match="batch_size"):
            await store.backfill_embeddings(batch_size=batch_size)  # type: ignore[arg-type]  # an invalid value, on purpose

        assert provider.batch_calls == []
        assert await _vector_owners(store) == []

    @pytest.mark.parametrize("limit", [-1, True, False, "3", 1.5])
    async def test_an_invalid_limit_is_refused(
        self, tmp_path: Path, closing: list[SqliteEngravaCore], limit: object
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 2)
        closing.append(store)

        with pytest.raises(ValueError, match="limit"):
            await store.backfill_embeddings(limit=limit)  # type: ignore[arg-type]  # an invalid value, on purpose

        assert provider.batch_calls == []
        assert await _vector_owners(store) == []

    async def test_a_store_without_a_provider_raises_a_config_error(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        store = await open_core(tmp_path / "bare.db", None)
        closing.append(store)
        await store.create_thought(make_thought("t-1"))

        with pytest.raises(ConfigError, match="no embedding provider is configured"):
            await store.backfill_embeddings()

        assert await _vector_owners(store) == []

    async def test_the_verb_takes_keywords_only(self, tmp_path: Path) -> None:
        store = await open_core(tmp_path / "kw.db", ScriptedProvider(), auto_embed=False)
        try:
            with pytest.raises(TypeError):
                await store.backfill_embeddings(64)  # type: ignore[misc]  # positional on purpose
        finally:
            await store.close()


class TestAThoughtThatChangedWhileItsBatchWasInFlight:
    """No stale vector, no overwrite, no failure recorded."""

    async def test_an_edited_thought_keeps_no_vector_from_the_old_text(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(vector=hashed_vector)
        store = await _quiet_store(tmp_path, provider, 3)
        closing.append(store)

        async def edit(_texts: list[str]) -> None:
            await store.update_thought("t-01", content="rewritten while the batch was in flight")

        provider.before_batch = edit

        result = await store.backfill_embeddings()

        assert await _vector_owners(store) == ["t-00", "t-02"]
        assert result.embedded == ["t-00", "t-02"]
        assert result.failed == {}
        assert result.remaining == 1

    async def test_an_edit_that_auto_embeds_keeps_the_vector_of_the_new_text(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(vector=hashed_vector, fail_marker=FAIL_MARKER)
        store = await open_core(tmp_path / "edit.db", provider, auto_embed=True)
        closing.append(store)
        for thought_id in ("t-00", "t-01"):
            with pytest.raises(ProviderOutageError):
                await store.create_thought(
                    make_thought(thought_id, content=f"{FAIL_MARKER} {thought_id}")
                )
        provider.fail_marker = None
        new_content = "rewritten while the batch was in flight"

        async def edit(_texts: list[str]) -> None:
            provider.before_batch = None
            await store.update_thought("t-01", content=new_content)

        provider.before_batch = edit

        result = await store.backfill_embeddings()

        assert result.embedded == ["t-00"]
        assert result.failed == {}
        assert result.remaining == 0
        assert await _vector_owners(store) == ["t-00", "t-01"]
        assert await _stored_vector(store, "t-01") == hashed_vector(
            _build_embed_input("essence of t-01", new_content)
        )

    async def test_a_deleted_thought_is_skipped_without_a_failure(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 3)
        closing.append(store)

        async def delete(_texts: list[str]) -> None:
            await store.delete_thought("t-01")

        provider.before_batch = delete

        result = await store.backfill_embeddings()

        assert await _vector_owners(store) == ["t-00", "t-02"]
        assert result.embedded == ["t-00", "t-02"]
        assert result.failed == {}
        assert result.remaining == 0

    async def test_a_vector_stored_by_someone_else_is_not_overwritten(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 2)
        closing.append(store)
        theirs = [0.0, 0.0, 0.0, 1.0]

        async def store_theirs(_texts: list[str]) -> None:
            await store.store_embedding("t-00", theirs, model_name=MODEL)

        provider.before_batch = store_theirs

        result = await store.backfill_embeddings()

        assert await _stored_vector(store, "t-00") == theirs
        assert result.embedded == ["t-01"]
        assert result.failed == {}
        assert result.remaining == 0


class TestTheProviderIsCalledWithoutTheWriteLock:
    """A slow provider call must not hold up other writers of the store."""

    async def test_another_task_can_write_while_a_batch_is_in_flight(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 2)
        closing.append(store)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_the_batch(_texts: list[str]) -> None:
            entered.set()
            await release.wait()

        provider.before_batch = hold_the_batch
        run = asyncio.create_task(store.backfill_embeddings())
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)

            await asyncio.wait_for(
                store.create_thought(make_thought("written-meanwhile")), timeout=5
            )
        finally:
            release.set()
        result = await run

        # The thought written meanwhile is newer than the page in flight, so the
        # run's next page picks it up.
        assert result.embedded == ["t-00", "t-01", "written-meanwhile"]
        assert result.remaining == 0


class TestARunThatEndsEarlyKeepsWhatItStored:
    """Each vector is committed on its own; some failures end the run."""

    async def test_an_exception_that_is_not_an_exception_ends_the_run_and_keeps_the_stored_vectors(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 6)
        closing.append(store)

        async def cancel_the_third_batch(_texts: list[str]) -> None:
            if len(provider.batch_calls) == 3:
                raise asyncio.CancelledError

        provider.before_batch = cancel_the_third_batch

        with pytest.raises(asyncio.CancelledError):
            await store.backfill_embeddings(batch_size=2)

        assert await _vector_owners(store) == ["t-00", "t-01", "t-02", "t-03"]
        assert store._db.in_transaction is False
        provider.before_batch = None
        assert (await store.backfill_embeddings()).embedded == ["t-04", "t-05"]

    async def test_a_quarantined_connection_ends_the_run_instead_of_failing_each_thought(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 4)
        closing.append(store)
        real_store_embedding = store.store_embedding
        calls = 0

        async def quarantine_on_the_second(*args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls == 2:
                msg = "forced"
                raise ConnectionQuarantinedError(msg)
            return await real_store_embedding(*args, **kwargs)  # type: ignore[arg-type]  # forwarded

        store.store_embedding = quarantine_on_the_second  # type: ignore[method-assign]  # the forced failure

        with pytest.raises(ConnectionQuarantinedError):
            await store.backfill_embeddings(batch_size=4)

        assert await _vector_owners(store) == ["t-00"]

    async def test_a_quarantined_store_refuses_before_reading_anything(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider()
        store = await _quiet_store(tmp_path, provider, 2)
        closing.append(store)
        store._connection_quarantined = True
        store._quarantine_reason = "forced"
        try:
            with pytest.raises(ConnectionQuarantinedError):
                await store.backfill_embeddings()
        finally:
            store._connection_quarantined = False

        assert provider.batch_calls == []


class TestJournalAndView:
    """The verb adds no journal entry, as ``store_embedding`` adds none.

    The read-only view refuses the verb.
    """

    async def test_with_journaling_on_the_verb_adds_no_journal_entry_as_store_embedding_adds_none(
        self, tmp_path: Path
    ) -> None:
        population = await build_population(tmp_path / "journal.db", journal=True)
        try:
            population.provider.fail_marker = None
            before = await _thought_ids(
                population.store, "SELECT entry_id FROM journal_entry ORDER BY sequence_number"
            )
            await population.store.store_embedding("quiet-1", constant_vector(""), model_name=MODEL)
            after_direct = await _thought_ids(
                population.store, "SELECT entry_id FROM journal_entry ORDER BY sequence_number"
            )

            result = await population.store.backfill_embeddings()

            after_backfill = await _thought_ids(
                population.store, "SELECT entry_id FROM journal_entry ORDER BY sequence_number"
            )
            assert after_direct == before
            assert after_backfill == before
            assert len(result.embedded) == len(population.missing) - 1
            assert (await population.store.verify_journal()).valid is True
        finally:
            await population.close()

    async def test_the_read_only_view_refuses_the_verb_and_changes_nothing(
        self, population: Population
    ) -> None:
        population.provider.fail_marker = None
        view = ReadOnlyEngrava(population.store)
        before = await _thought_ids(
            population.store, "SELECT embedding_id FROM embedding ORDER BY embedding_id"
        )
        population.provider.batch_calls.clear()

        for call in (
            view.backfill_embeddings(),
            view.backfill_embeddings(batch_size=2, limit=1),
        ):
            with pytest.raises(ReadOnlyViolationError) as raised:
                await call
            assert raised.value.operation == "backfill_embeddings"

        assert population.provider.batch_calls == []
        assert before == await _thought_ids(
            population.store, "SELECT embedding_id FROM embedding ORDER BY embedding_id"
        )
        assert (await population.store.metrics()).embeddings is not None


sqlite_vec_required = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None,
    reason="sqlite-vec package not installed",
)


class TestOnTheSqliteVecBackend:
    """Each backfilled vector reaches the vector index as any stored vector does."""

    @sqlite_vec_required
    async def test_backfilled_vectors_are_in_the_index_and_searchable(
        self, tmp_path: Path, closing: list[SqliteEngravaCore]
    ) -> None:
        provider = ScriptedProvider(vector=hashed_vector, wrong_width_marker=WRONG_WIDTH_MARKER)
        store = await open_core(tmp_path / "vec.db", provider, auto_embed=False)
        closing.append(store)
        await store._configure_vector_backend(
            backend_name="sqlite-vec", embedding_dimension=DIMENSION
        )
        for index in range(3):
            await store.create_thought(make_thought(f"t-{index}"))
        await store.create_thought(make_thought("t-bad", content=f"{WRONG_WIDTH_MARKER} text"))

        result = await store.backfill_embeddings()

        cursor = await store._db.execute("SELECT COUNT(*) FROM embedding_vec")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 3
        assert result.embedded == ["t-0", "t-1", "t-2"]
        assert result.failed == {"t-bad": VectorDimensionMismatchError.__name__}
        wanted = hashed_vector(_build_embed_input("essence of t-1", "content of t-1"))
        hits = await store.search_similar(wanted, top_k=1)
        assert [thought_id for thought_id, _score in hits] == ["t-1"]


class TestTheResultType:
    """The result is a frozen value with the three documented fields."""

    def test_the_defaults_describe_an_empty_run(self) -> None:
        result = EmbeddingBackfillResult()

        assert (result.embedded, result.failed, result.remaining) == ([], {}, 0)

    def test_the_result_is_frozen(self) -> None:
        result = EmbeddingBackfillResult(remaining=1)

        with pytest.raises(AttributeError):
            result.remaining = 0  # type: ignore[misc]  # the assignment is the thing under test
