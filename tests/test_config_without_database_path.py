"""A configuration needs no database path when an opener supplies one.

``EngravaConfig.database_path`` is optional and ``None`` by default. The openers
(``open_store``, ``open_read_only``) and ``EngravaManager`` open a path of their
own, so a configuration passed to them has nothing to name; a configuration
loaded from a YAML file still carries the path it was loaded with, and the two
callers that read it (``SqliteEngravaCore.from_config`` and the command line)
refuse a configuration that has none.

The tests are grouped by behaviour:

* construction: the default, the values kept, the values refused;
* the field list, pinned so a change to any field is a visible decision;
* the openers and the manager: a path-less configuration works, and a path the
  configuration does carry is still ignored;
* the two readers of the path.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

import engrava.config
from engrava import (
    EmbeddingConfig,
    EngravaConfig,
    EngravaManager,
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    load_config,
    open_read_only,
    open_store,
)
from engrava.cli.config import EngravaCLIConfig
from engrava.cli.store_resolution import resolve_store_target
from engrava.config_validation import ConfigError

# ---------------------------------------------------------------------------
# 1. Construction
# ---------------------------------------------------------------------------

_PATH_REFUSAL = "EngravaConfig.database_path must be a Path or None"


class TestConstruction:
    """The field defaults to ``None``, keeps a ``Path`` and refuses everything else."""

    def test_a_default_configuration_has_no_database_path(self) -> None:
        assert EngravaConfig().database_path is None

    def test_a_configuration_with_only_a_setting_has_no_database_path(self) -> None:
        config = EngravaConfig(embeddings=EmbeddingConfig(auto_embed=True))
        assert config.database_path is None
        assert config.embeddings is not None
        assert config.embeddings.auto_embed is True

    def test_a_positional_path_is_kept(self) -> None:
        assert EngravaConfig(Path("x.db")).database_path == Path("x.db")

    def test_a_keyword_path_is_kept(self) -> None:
        assert EngravaConfig(database_path=Path("x.db")).database_path == Path("x.db")

    def test_an_explicit_none_is_kept(self) -> None:
        assert EngravaConfig(database_path=None).database_path is None

    @pytest.mark.parametrize("value", ["./t.db", b"x", 1], ids=["str", "bytes", "int"])
    def test_a_value_that_is_not_a_path_is_refused(self, value: object) -> None:
        with pytest.raises(ConfigError) as refused:
            EngravaConfig(database_path=value)  # type: ignore[arg-type]
        assert type(refused.value) is ConfigError
        assert str(refused.value) == _PATH_REFUSAL


# ---------------------------------------------------------------------------
# 2. The field list
# ---------------------------------------------------------------------------

#: Every field of ``EngravaConfig`` in declaration order: name, annotation as
#: written, and the default (or "no default"). A change to any of them, such as
#: ``database_path`` required again or its annotation narrowed back to ``Path``,
#: fails here, because no other gate records a configuration's fields.
_ENGRAVA_CONFIG_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("database_path", "Path | None", "default=None"),
    ("wal_mode", "bool", "default=True"),
    ("hooks_class", "str | None", "default=None"),
    ("vector_backend", "str", "default='numpy'"),
    ("embedding_dimension", "int", "default=384"),
    ("dreaming", "DreamingConfig | None", "default=None"),
    ("hygiene_policy", "HygienePolicyConfig | None", "default=None"),
    ("embeddings", "EmbeddingConfig | None", "default=None"),
    ("search", "SearchConfig", "factory=SearchConfig"),
    ("services", "ServicesConfig | None", "default=None"),
    ("journal", "JournalConfig", "factory=JournalConfig"),
    ("ttl", "TTLConfig", "factory=TTLConfig"),
    ("metrics", "MetricsConfig", "factory=MetricsConfig"),
    ("ingest", "IngestConfig", "factory=IngestConfig"),
    ("derive", "DeriveGates", "factory=DeriveGates"),
    ("extension_manifest_paths", "list[str]", "factory=list"),
    ("extension_discover", "bool", "default=False"),
)


def _default_of(field: dataclasses.Field[object]) -> str:
    """Return a field's default as text: its value, its factory, or "no default"."""
    if field.default is not dataclasses.MISSING:
        return f"default={field.default!r}"
    if field.default_factory is not dataclasses.MISSING:
        return f"factory={field.default_factory.__name__}"
    return "no default"


class TestFieldList:
    """``EngravaConfig``'s fields are pinned, in order."""

    def test_the_fields_are_exactly_these(self) -> None:
        actual = tuple(
            (field.name, str(field.type), _default_of(field))
            for field in dataclasses.fields(EngravaConfig)
        )
        assert actual == _ENGRAVA_CONFIG_FIELDS


# ---------------------------------------------------------------------------
# 3. The openers and the manager
# ---------------------------------------------------------------------------


class _FixedProvider:
    """An embedding provider with one recognisable vector, so a stored vector is checkable."""

    dimension = 4
    model_name = "fixed-test-model"

    async def embed(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


def _thought(thought_id: str, essence: str = "a note about the harbour") -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=essence,
        content=f"{essence} ({thought_id})",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="test",
        updated_cycle=0,
    )


async def _main_file(store: SqliteEngravaCore) -> str:
    """Return the file the store's main database is attached to ("" for a private one)."""
    cursor = await store._db.execute("PRAGMA database_list")
    rows = await cursor.fetchall()
    return str(rows[0][2])


def _is_file(reported: str, expected: Path) -> bool:
    """Return whether *reported* (a ``PRAGMA database_list`` file) is the *expected* file."""
    return Path(reported).resolve() == expected.resolve()


def _database_names(directory: Path) -> list[str]:
    """Return the names of the database files directly under *directory*."""
    return sorted(path.name for path in directory.glob("*.db"))


def _entries(directory: Path) -> list[Path]:
    """Return everything directly under *directory*."""
    return list(directory.iterdir())


def _auto_embed_config() -> EngravaConfig:
    return EngravaConfig(embeddings=EmbeddingConfig(auto_embed=True))


class TestOpenersTakeAPathlessConfiguration:
    """A configuration without a path is wired by the openers and the manager."""

    async def test_open_store_in_memory_embeds_a_stored_thought(self) -> None:
        async with open_store(
            ":memory:", config=_auto_embed_config(), embedding_provider=_FixedProvider()
        ) as store:
            assert await _main_file(store) == ""
            await store.create_thought(_thought("t-1"))
            embedding = await store.get_embedding("t-1")
            assert embedding is not None
            assert embedding.model_name == "fixed-test-model"

    async def test_open_store_on_a_file_opens_the_file_passed(self, tmp_path: Path) -> None:
        target = tmp_path / "passed.db"
        async with open_store(
            target, config=_auto_embed_config(), embedding_provider=_FixedProvider()
        ) as store:
            assert _is_file(await _main_file(store), target)
            await store.create_thought(_thought("t-1"))
            assert await store.get_embedding("t-1") is not None
        assert target.exists()
        assert _database_names(tmp_path) == ["passed.db"]

    async def test_open_read_only_reads_the_thought_from_the_file_passed(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "passed.db"
        async with open_store(
            target, config=_auto_embed_config(), embedding_provider=_FixedProvider()
        ) as store:
            await store.create_thought(_thought("t-1"))
        async with open_read_only(
            target, config=_auto_embed_config(), embedding_provider=_FixedProvider()
        ) as view:
            assert isinstance(view, ReadOnlyEngrava)
            thought = await view.get_thought("t-1")
            assert thought is not None
            assert thought.thought_id == "t-1"
            with pytest.raises(ReadOnlyViolationError):
                await view.create_thought(_thought("t-2"))

    async def test_the_manager_builds_a_service_store_at_its_own_path(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "services"
        manager = EngravaManager(
            data_dir=data_dir,
            base_config=_auto_embed_config(),
            embedding_provider_factory=lambda _name: _FixedProvider(),
        )
        try:
            store = await manager.get_store("alpha")
            assert _is_file(await _main_file(store), data_dir / "alpha.db")
            await store.create_thought(_thought("t-1"))
            assert await store.get_embedding("t-1") is not None
        finally:
            await manager.close_all()
        assert _database_names(data_dir) == ["alpha.db"]


class TestAConfigurationsOwnPathStaysIgnored:
    """A path the configuration does carry never decides which file is opened."""

    async def test_open_read_only_reads_the_database_passed_not_the_configurations(
        self, tmp_path: Path
    ) -> None:
        passed = tmp_path / "passed.db"
        carried = tmp_path / "carried.db"
        async with open_store(passed) as store:
            await store.create_thought(_thought("t-passed"))
        async with open_store(carried) as store:
            await store.create_thought(_thought("t-carried"))
        async with open_read_only(passed, config=EngravaConfig(database_path=carried)) as view:
            assert await view.get_thought("t-passed") is not None
            assert await view.get_thought("t-carried") is None

    async def test_the_manager_opens_its_service_store_not_the_configurations_path(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "services"
        carried = tmp_path / "carried.db"
        manager = EngravaManager(
            data_dir=data_dir, base_config=EngravaConfig(database_path=carried)
        )
        try:
            store = await manager.get_store("alpha")
            assert _is_file(await _main_file(store), data_dir / "alpha.db")
        finally:
            await manager.close_all()
        assert (data_dir / "alpha.db").exists()
        assert not carried.exists()


# ---------------------------------------------------------------------------
# 4. Where a path is required
# ---------------------------------------------------------------------------


class TestWhereAPathIsRequired:
    """A configuration file still names its database, and its readers refuse one that does not."""

    @pytest.mark.parametrize(
        "document",
        [{}, {"database": {}}, {"database": {"wal_mode": True}}],
        ids=["empty", "empty-section", "no-path"],
    )
    def test_yaml_without_a_database_path_is_refused(
        self, tmp_path: Path, document: dict[str, object]
    ) -> None:
        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(yaml.safe_dump(document), encoding="utf-8")
        with pytest.raises(ConfigError, match=r"'database\.path' is required"):
            load_config(config_file)

    def test_yaml_with_a_database_path_still_carries_it(self, tmp_path: Path) -> None:
        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(yaml.safe_dump({"database": {"path": "./x.db"}}), encoding="utf-8")
        assert load_config(config_file).database_path == Path("./x.db")

    async def test_from_config_refuses_a_configuration_without_a_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(engrava.config, "load_config", lambda _path: EngravaConfig())
        with pytest.raises(ConfigError, match=r"database\.path"):
            await SqliteEngravaCore.from_config(tmp_path / "engrava.yaml")
        assert _entries(tmp_path) == []

    def test_the_command_line_refuses_a_configuration_without_a_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(engrava.config, "load_config", lambda _path: EngravaConfig())
        cli_config = EngravaCLIConfig(
            db_path=tmp_path / "default.db", config_path=tmp_path / "engrava.yaml"
        )
        with pytest.raises(ConfigError, match=r"database\.path"):
            resolve_store_target(cli_config, db_explicit=False)
        assert _entries(tmp_path) == []
