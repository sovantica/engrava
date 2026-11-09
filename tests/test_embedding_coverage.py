"""The metrics snapshot says how much of memory is embedded.

``EngravaMetrics.embeddings`` counts, in SQL, the thoughts that should own a
vector (*eligible*), those that do (*embedded*) and those that do not
(*missing*), and reports the model identity the store recorded.

The rules these tests pin:

* every thought is eligible except a REFLECTION that dreaming wrote: one whose
  ``source_type`` is ``DREAMING``, or that has an outgoing ``CONSOLIDATED_FROM``
  edge. A REFLECTION a caller made, and a thought created with auto-embed off,
  are eligible;
* a thought is embedded when it owns at least one ``embedding`` row whose owner
  type is ``THOUGHT``, however many rows it owns; a row of another owner type
  does not count;
* the section is ``None`` when the store has no provider and holds no row, and
  an unmeasured snapshot carries none.

``tests/_embedding_coverage_support.py`` builds the shared database.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from engrava import (
    EdgeRecord,
    EdgeType,
    EmbeddingCoverage,
    EngravaMetrics,
    KnowledgeSource,
    MetricsConfig,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.cli.main import cli
from engrava.infrastructure.sqlite.core import embedding_coverage
from tests._embedding_coverage_support import (
    DIMENSION,
    MODEL,
    Population,
    ScriptedProvider,
    build_population,
    constant_vector,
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


async def _store(
    tmp_path: Path, provider: ScriptedProvider | None, *, auto_embed: bool = True
) -> AsyncIterator[SqliteEngravaCore]:
    store = await open_core(tmp_path / "store.db", provider, auto_embed=auto_embed)
    try:
        yield store
    finally:
        await store.close()


@pytest.fixture
async def bare(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store with no embedding provider."""
    async for store in _store(tmp_path, None):
        yield store


@pytest.fixture
async def with_provider(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store whose provider works and whose auto-embed is on."""
    async for store in _store(tmp_path, ScriptedProvider()):
        yield store


@pytest.fixture
async def quiet(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store with a provider and auto-embed off, so nothing it creates has a vector."""
    async for store in _store(tmp_path, ScriptedProvider(), auto_embed=False):
        yield store


async def _coverage(store: SqliteEngravaCore) -> EmbeddingCoverage:
    section = (await store.metrics()).embeddings
    assert section is not None
    return section


class TestCountsAreExact:
    """The counts match the database, thought by thought."""

    async def test_eligible_embedded_and_missing_match_the_population(
        self, population: Population
    ) -> None:
        coverage = await _coverage(population.store)

        assert coverage.eligible == len(population.embedded) + len(population.missing)
        assert coverage.embedded == len(population.embedded)
        assert coverage.missing == len(population.missing)
        assert (coverage.eligible, coverage.embedded, coverage.missing) == (12, 7, 5)

    async def test_a_thought_with_two_rows_counts_once(self, population: Population) -> None:
        cursor = await population.store._db.execute(
            "SELECT COUNT(*) FROM embedding WHERE owner_id = 'two-rows'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 2

        coverage = await _coverage(population.store)

        assert "two-rows" in population.embedded
        assert coverage.embedded == len(population.embedded)

    async def test_a_row_of_another_owner_type_does_not_count(self, population: Population) -> None:
        cursor = await population.store._db.execute(
            "SELECT owner_type FROM embedding WHERE owner_id = 'fail-2'"
        )
        assert [row[0] for row in await cursor.fetchall()] == ["ACTION"]

        coverage = await _coverage(population.store)

        assert "fail-2" in population.missing
        assert coverage.missing == len(population.missing)

    async def test_dreaming_reflections_are_in_neither_count(self, population: Population) -> None:
        cursor = await population.store._db.execute(
            "SELECT thought_id, source_type FROM thought WHERE thought_type = 'REFLECTION' "
            "ORDER BY thought_id"
        )
        reflections = {row[0]: row[1] for row in await cursor.fetchall()}
        reflection_a, reflection_b = population.excluded[:2]
        assert reflections[reflection_a] == KnowledgeSource.DREAMING.value
        assert reflections[reflection_b] == KnowledgeSource.DREAMING.value
        cursor = await population.store._db.execute(
            "SELECT owner_id, model_name FROM embedding WHERE owner_id IN (?, ?)",
            (reflection_a, reflection_b),
        )
        stored = {row[0]: row[1] for row in await cursor.fetchall()}
        # Dreaming stored one centroid, for the second reflection; the first one's write failed.
        assert reflection_a not in stored
        assert stored[reflection_b] == "dreaming-centroid"

        coverage = await _coverage(population.store)

        assert coverage.eligible == 12
        assert coverage.embedded == 7

    async def test_a_caller_made_reflection_and_an_auto_embed_off_thought_are_eligible(
        self, population: Population
    ) -> None:
        assert {"caller-reflection", "quiet-1", "quiet-2"} <= set(population.missing)

        coverage = await _coverage(population.store)

        assert coverage.missing == 5

    async def test_the_identity_is_the_one_recorded_in_metadata(
        self, population: Population
    ) -> None:
        coverage = await _coverage(population.store)

        assert coverage.model_name == MODEL
        assert coverage.dimension == DIMENSION


class TestEachExclusionRuleOnItsOwn:
    """Each clause of the dreaming exclusion removes a thought from the counts alone."""

    async def test_a_reflection_with_the_dreaming_source_type_is_excluded(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("plain"))
        await quiet.create_thought(
            make_thought(
                "dreamed",
                thought_type=ThoughtType.REFLECTION,
                source_type=KnowledgeSource.DREAMING,
            )
        )

        assert (await _coverage(quiet)).eligible == 1

    async def test_a_reflection_with_a_lineage_edge_is_excluded(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("plain"))
        await quiet.create_thought(make_thought("outlived", thought_type=ThoughtType.REFLECTION))
        await quiet.create_edge(
            EdgeRecord(
                edge_id="e-1",
                from_thought_id="outlived",
                to_thought_id="plain",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
            )
        )

        assert (await _coverage(quiet)).eligible == 1

    async def test_an_incoming_lineage_edge_does_not_exclude_the_member(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("member"))
        await quiet.create_thought(make_thought("summary", thought_type=ThoughtType.REFLECTION))
        await quiet.create_edge(
            EdgeRecord(
                edge_id="e-1",
                from_thought_id="summary",
                to_thought_id="member",
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
            )
        )

        coverage = await _coverage(quiet)

        assert coverage.eligible == 1
        assert coverage.missing == 1

    async def test_a_reflection_without_either_mark_is_eligible(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("by-hand", thought_type=ThoughtType.REFLECTION))

        coverage = await _coverage(quiet)

        assert (coverage.eligible, coverage.embedded, coverage.missing) == (1, 0, 1)

    async def test_a_non_reflection_with_the_dreaming_source_type_is_eligible(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("odd", source_type=KnowledgeSource.DREAMING))

        assert (await _coverage(quiet)).eligible == 1

    async def test_the_sql_literals_are_the_enum_values(self) -> None:
        assert f"'{ThoughtType.REFLECTION.value}'" in embedding_coverage.ELIGIBLE_THOUGHT
        assert f"'{KnowledgeSource.DREAMING.value}'" in embedding_coverage.ELIGIBLE_THOUGHT
        assert f"'{EdgeType.CONSOLIDATED_FROM.value}'" in embedding_coverage.ELIGIBLE_THOUGHT


class TestTheSectionIsAbsentWhenThereIsNothingToCover:
    """``embeddings`` is ``None`` without a provider and without any row."""

    async def test_no_provider_and_no_row_gives_none(self, bare: SqliteEngravaCore) -> None:
        await bare.create_thought(make_thought("t-1"))

        snapshot = await bare.metrics()

        assert snapshot.measured is True
        assert snapshot.embeddings is None

    async def test_a_provider_without_a_row_gives_a_section_of_zeros(
        self, with_provider: SqliteEngravaCore
    ) -> None:
        coverage = await _coverage(with_provider)

        assert coverage == EmbeddingCoverage(0, 0, 0, None, None)

    async def test_no_provider_but_a_row_gives_the_section(self, bare: SqliteEngravaCore) -> None:
        await bare.create_thought(make_thought("t-1"))
        await bare.create_thought(make_thought("t-2"))
        await bare.store_embedding("t-1", constant_vector(""), model_name=MODEL)

        coverage = await _coverage(bare)

        assert (coverage.eligible, coverage.embedded, coverage.missing) == (2, 1, 1)
        assert (coverage.model_name, coverage.dimension) == (MODEL, DIMENSION)

    async def test_a_row_of_another_owner_type_alone_gives_the_section(
        self, bare: SqliteEngravaCore
    ) -> None:
        await bare.create_thought(make_thought("t-1"))
        await bare._db.execute(
            "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension, "
            "vector_blob, created_at) VALUES ('e-1', 'ACTION', 't-1', 'm', 1, x'0000803f', "
            "'2026-01-01T00:00:00+00:00')"
        )
        await bare._db.commit()

        coverage = await _coverage(bare)

        assert (coverage.eligible, coverage.embedded, coverage.missing) == (1, 0, 1)

    async def test_an_empty_store_with_a_provider_has_no_identity(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("t-1"))

        coverage = await _coverage(quiet)

        assert (coverage.model_name, coverage.dimension) == (None, None)
        assert (coverage.eligible, coverage.embedded, coverage.missing) == (1, 0, 1)

    async def test_the_identity_is_read_once_verified_before_any_vector_exists(
        self, quiet: SqliteEngravaCore
    ) -> None:
        await quiet.create_thought(make_thought("t-1"))
        await quiet.verify_embedding_model()

        coverage = await _coverage(quiet)

        assert (coverage.model_name, coverage.dimension) == (MODEL, DIMENSION)
        assert coverage.embedded == 0

    async def test_a_database_without_the_metadata_table_reports_no_identity(
        self, bare: SqliteEngravaCore
    ) -> None:
        await bare.create_thought(make_thought("t-1"))
        await bare.store_embedding("t-1", constant_vector(""), model_name=MODEL)
        await bare._db.execute("DROP TABLE _metadata")
        await bare._db.commit()

        coverage = await _coverage(bare)

        assert (coverage.model_name, coverage.dimension) == (None, None)
        assert coverage.embedded == 1


class TestDisabledAndViewedMetrics:
    """The placeholder stays SQL-free; the read-only view returns the same section."""

    async def test_the_disabled_placeholder_has_no_section_and_runs_no_sql(self) -> None:
        mock_conn = AsyncMock()
        store = SqliteEngravaCore(
            mock_conn,
            embedding_provider=ScriptedProvider(),  # type: ignore[arg-type]  # a structural fake
            metrics_config=MetricsConfig(enabled=False),
        )

        snapshot = await store.metrics()

        assert snapshot.measured is False
        assert snapshot.embeddings is None
        mock_conn.execute.assert_not_called()

    async def test_a_measured_snapshot_runs_only_counting_statements(
        self, population: Population
    ) -> None:
        statements: list[str] = []
        await population.store._db.set_trace_callback(statements.append)
        try:
            await population.store.metrics()
        finally:
            await population.store._db.set_trace_callback(lambda _statement: None)

        verbs = {statement.split(None, 1)[0].upper() for statement in statements}
        assert verbs <= {"SELECT", "PRAGMA"}
        assert not any("vector_blob" in statement for statement in statements)

    async def test_the_view_returns_the_same_section(self, population: Population) -> None:
        view = ReadOnlyEngrava(population.store)

        through_view = (await view.metrics()).embeddings
        direct = (await population.store.metrics()).embeddings

        assert through_view is not None
        assert through_view == direct
        assert (through_view.eligible, through_view.embedded, through_view.missing) == (12, 7, 5)


class TestTheSnapshotShape:
    """``embeddings`` follows ``measured`` in positional order; the schema version is ``3``."""

    def test_the_schema_version_is_three(self) -> None:
        assert EngravaMetrics().schema_version == 3

    def test_embeddings_defaults_to_none(self) -> None:
        assert EngravaMetrics().embeddings is None

    def test_embeddings_follows_measured_in_the_positional_order(self) -> None:
        names = [field.name for field in dataclasses.fields(EngravaMetrics)]

        assert names[-2:] == ["measured", "embeddings"]

    def test_the_section_is_frozen(self) -> None:
        coverage = EmbeddingCoverage(eligible=2, embedded=1, missing=1)

        with pytest.raises(dataclasses.FrozenInstanceError):
            coverage.missing = 0  # type: ignore[misc]  # the assignment is the thing under test


class TestCliInfo:
    """``engrava info`` prints the section and the bumped shape version."""

    @pytest.fixture
    def database(self, tmp_path: Path) -> Path:
        import asyncio

        path = tmp_path / "population.db"

        async def _build() -> None:
            built = await build_population(path)
            await built.close()

        asyncio.run(_build())
        return path

    def test_json_carries_the_section_and_the_shape_version(self, database: Path) -> None:
        result = CliRunner().invoke(cli, ["--db", str(database), "--format", "json", "info"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["metrics_schema_version"] == 3
        assert data["embeddings"] == {
            "eligible": 12,
            "embedded": 7,
            "missing": 5,
            "model_name": MODEL,
            "dimension": DIMENSION,
        }

    def test_text_names_the_coverage_and_the_model(self, database: Path) -> None:
        result = CliRunner().invoke(cli, ["--db", str(database), "info"])

        assert result.exit_code == 0, result.output
        assert (
            f"Embeddings: 7 of 12 embedded, 5 missing (model: {MODEL}, dimension: {DIMENSION})"
            in result.stdout
        )

    def test_json_has_a_null_section_for_a_store_without_vectors(self, tmp_path: Path) -> None:
        import asyncio

        path = tmp_path / "plain.db"

        async def _build() -> None:
            store = await open_core(path, None)
            await store.create_thought(make_thought("t-1"))
            await store.close()

        asyncio.run(_build())

        result = CliRunner().invoke(cli, ["--db", str(path), "--format", "json", "info"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["embeddings"] is None
        assert "Embeddings:" not in CliRunner().invoke(cli, ["--db", str(path), "info"]).stdout
