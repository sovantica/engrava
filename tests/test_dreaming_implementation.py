"""Dreaming is a declared extension: ``DreamingConfig.implementation`` names it.

The store builder never names ``DreamingExtension``.  With dreaming enabled it
resolves ``extensions.dreaming.implementation`` -- a dotted path whose default is
the shipped extension -- the way it resolves ``hooks.class``: import by name,
call with the ``DreamingConfig``, require a consolidator.  Any failure is a
``ConfigError`` that names the path, raised at store creation before the
schema is written.
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
import sys
import textwrap
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import DreamingExtension, SqliteEngravaCore
from engrava._composition import compose_dreaming_consolidator
from engrava.config import ConfigError, DreamingConfig, _parse_dreaming, load_config
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

_DEFAULT_PATH = "engrava.extensions.dreaming.DreamingExtension"
_PACKAGE = "engrava_fixture_dreaming"
_CYCLE = 100

_IMPLEMENTATIONS_SOURCE = textwrap.dedent(
    '''\
    """Dreaming implementations for the tests."""

    from engrava.domain.dreaming import ConsolidationResult


    class Recorder:
        built = []

        def __init__(self, config):
            self.config = config
            self.calls = []
            Recorder.built.append(self)

        async def run_consolidation(self, store, current_cycle):
            self.calls.append((type(store).__name__, current_cycle))
            return ConsolidationResult(candidates_evaluated=7, promoted_count=3)


    def build(config):
        return Recorder(config)


    NOT_CALLABLE = 5


    def builds_text(config):
        return "not a consolidator"


    class Incomplete:
        def __init__(self, config):
            self.config = config


    class Exploding:
        def __init__(self, config):
            raise RuntimeError("cannot start")
    '''
)

_BROKEN_SOURCE = 'raise RuntimeError("module exploded on import")\n'

#: A module that exports lazily: reading ``Raises`` fails the way a lazy export
#: does when its optional dependency is missing, and ``Absent`` is a plain
#: missing attribute reported through ``__getattr__``.
_LAZY_SOURCE = textwrap.dedent(
    """\
    def __getattr__(name):
        if name == "Raises":
            raise RuntimeError("optional dependency unavailable in lazy export")
        raise AttributeError(f"module has no attribute {name!r}")
    """
)


@pytest.fixture
def implementations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Make the fixture package importable and return its dotted name."""
    package = tmp_path / "site" / _PACKAGE
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "impls.py").write_text(_IMPLEMENTATIONS_SOURCE, encoding="utf-8")
    (package / "broken.py").write_text(_BROKEN_SOURCE, encoding="utf-8")
    (package / "lazy.py").write_text(_LAZY_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    yield f"{_PACKAGE}.impls"
    for name in [n for n in sys.modules if n == _PACKAGE or n.startswith(f"{_PACKAGE}.")]:
        del sys.modules[name]


def _write_config(tmp_path: Path, dreaming: str) -> Path:
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f"database:\n  path: {tmp_path / 'store.db'}\nextensions:\n  dreaming:\n{dreaming}",
        encoding="utf-8",
    )
    return config_path


def _observation(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"Essence {thought_id}",
        content=f"Content of {thought_id} about apples and oranges and pears.",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=_CYCLE,
        source="test",
    )


_OPEN_GATES = (
    "    enabled: true\n"
    "    max_p1_fraction: 0.5\n"
    "    gates:\n"
    "      min_age_cycles: 0\n"
    "      allow_zero_confirmation: true\n"
    "      enable_reflections: false\n"
)


# ------------------------------------------------------------------
# The configuration key
# ------------------------------------------------------------------


def test_the_default_implementation_is_the_shipped_extension() -> None:
    assert DreamingConfig().implementation == _DEFAULT_PATH
    parsed = _parse_dreaming({"enabled": True})
    assert parsed is not None
    assert parsed.implementation == _DEFAULT_PATH


def test_a_yaml_implementation_is_parsed_and_a_direct_one_is_kept() -> None:
    parsed = _parse_dreaming({"enabled": True, "implementation": "my_pkg.mod.Dreamer"})
    assert parsed is not None
    assert parsed.implementation == "my_pkg.mod.Dreamer"
    assert DreamingConfig(implementation="my_pkg.mod.Dreamer").implementation == (
        "my_pkg.mod.Dreamer"
    )


@pytest.mark.parametrize("bad", [None, 7, True, ["a.B"], b"a.B"])
def test_a_non_string_implementation_is_refused_on_both_paths(bad: object) -> None:
    with pytest.raises(ConfigError, match="implementation"):
        DreamingConfig(implementation=bad)  # type: ignore[arg-type]  # the wrong type is the behaviour under test
    with pytest.raises(ConfigError, match=r"extensions\.dreaming\.implementation"):
        _parse_dreaming({"enabled": True, "implementation": bad})


def test_a_yaml_file_carries_the_implementation_through_the_loader(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path, "    implementation: my_pkg.mod.Dreamer\n"))

    assert config.dreaming is not None
    assert config.dreaming.implementation == "my_pkg.mod.Dreamer"


# ------------------------------------------------------------------
# The default path behaves as the hard-wired construction did
# ------------------------------------------------------------------


def test_the_default_resolution_builds_the_shipped_extension_on_the_given_config() -> None:
    config = DreamingConfig(enabled=True)

    consolidator = compose_dreaming_consolidator(config)

    assert type(consolidator) is DreamingExtension
    assert consolidator.config is config


async def test_a_store_built_from_config_consolidates_like_a_hand_wired_one(
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path, _OPEN_GATES)
    configured = await SqliteEngravaCore.from_config(config_path)
    reference_db = await aiosqlite.connect(str(tmp_path / "reference.db"))
    reference_db.row_factory = aiosqlite.Row
    reference = SqliteEngravaCore(db=reference_db, access_tracking_enabled=True)
    try:
        await reference.ensure_schema()
        dreaming = load_config(config_path).dreaming
        assert dreaming is not None
        reference.attach_dreaming_extension(DreamingExtension(config=dreaming))
        for store in (configured, reference):
            for index in range(4):
                await store.create_thought(_observation(f"obs-{index}"))

        assert type(configured._dreaming_extension) is DreamingExtension
        configured_result = await configured.consolidate(current_cycle=_CYCLE)
        reference_result = await reference.consolidate(current_cycle=_CYCLE)

        assert configured_result.promoted_count >= 1
        assert configured_result == reference_result
    finally:
        await configured.close()
        await reference_db.close()


# ------------------------------------------------------------------
# A declared implementation is used
# ------------------------------------------------------------------


@pytest.mark.parametrize("attribute", ["Recorder", "build"], ids=["class", "factory"])
async def test_a_custom_implementation_is_built_with_the_config_and_run(
    tmp_path: Path, implementations: str, attribute: str
) -> None:
    config_path = _write_config(
        tmp_path, f"    enabled: true\n    implementation: {implementations}.{attribute}\n"
    )

    store = await SqliteEngravaCore.from_config(config_path)
    try:
        recorder = sys.modules[implementations].Recorder.built[-1]
        assert store._dreaming_extension is recorder
        assert recorder.config == load_config(config_path).dreaming

        result = await store.consolidate(current_cycle=5)

        assert recorder.calls == [("SqliteEngravaCore", 5)]
        assert (result.candidates_evaluated, result.promoted_count) == (7, 3)
    finally:
        await store.close()


async def test_a_disabled_dreaming_does_not_import_its_implementation(
    tmp_path: Path, implementations: str
) -> None:
    config_path = _write_config(
        tmp_path, f"    enabled: false\n    implementation: {_PACKAGE}.broken.Anything\n"
    )

    store = await SqliteEngravaCore.from_config(config_path)
    try:
        assert store._dreaming_extension is None
    finally:
        await store.close()

    assert f"{_PACKAGE}.broken" not in sys.modules


# ------------------------------------------------------------------
# A path that cannot be resolved fails store creation, naming the path
# ------------------------------------------------------------------


def _bad_paths() -> list[tuple[str, Callable[[str], str], str]]:
    """``(id, path given the fixture package, text the message must carry)``."""
    return [
        ("not-dotted", lambda _: "Plain", "dotted path"),
        ("no-such-module", lambda _: "no_such_pkg_for_dreaming.Impl", "Cannot import"),
        ("module-raises", lambda _: f"{_PACKAGE}.broken.Anything", "module exploded on import"),
        ("no-such-attribute", lambda p: f"{p}.Missing", "not found"),
        ("lazy-export-raises", lambda _: f"{_PACKAGE}.lazy.Raises", "optional dependency"),
        ("lazy-export-missing", lambda _: f"{_PACKAGE}.lazy.Absent", "not found"),
        ("not-callable", lambda p: f"{p}.NOT_CALLABLE", "not callable"),
        ("construction-raises", lambda p: f"{p}.Exploding", "cannot start"),
        ("builds-text", lambda p: f"{p}.builds_text", "'str'"),
        ("lacks-run-consolidation", lambda p: f"{p}.Incomplete", "'Incomplete'"),
    ]


@pytest.mark.parametrize(
    ("path_for", "expected"),
    [pytest.param(path_for, expected, id=name) for name, path_for, expected in _bad_paths()],
)
async def test_an_unresolvable_implementation_fails_store_creation_and_writes_no_schema(
    tmp_path: Path,
    implementations: str,
    path_for: Callable[[str], str],
    expected: str,
) -> None:
    path = path_for(implementations)
    config_path = _write_config(tmp_path, f"    enabled: true\n    implementation: {path}\n")

    with pytest.raises(ConfigError) as raised:
        await SqliteEngravaCore.from_config(config_path)

    assert repr(path) in str(raised.value)
    assert expected in str(raised.value)
    with contextlib.closing(sqlite3.connect(tmp_path / "store.db")) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM sqlite_master").fetchone() == (0,)


@pytest.mark.parametrize(
    ("path_for", "expected"),
    [pytest.param(path_for, expected, id=name) for name, path_for, expected in _bad_paths()],
)
def test_the_composition_root_raises_a_config_error_naming_every_path_it_cannot_resolve(
    implementations: str, path_for: Callable[[str], str], expected: str
) -> None:
    path = path_for(implementations)

    with pytest.raises(ConfigError) as raised:
        compose_dreaming_consolidator(DreamingConfig(enabled=True, implementation=path))

    assert repr(path) in str(raised.value)
    assert expected in str(raised.value)


def test_a_failure_while_reading_the_attribute_keeps_its_cause(implementations: str) -> None:
    config = DreamingConfig(enabled=True, implementation=f"{_PACKAGE}.lazy.Raises")

    with pytest.raises(ConfigError) as raised:
        compose_dreaming_consolidator(config)

    assert type(raised.value.__cause__) is RuntimeError
    assert "optional dependency unavailable" in str(raised.value.__cause__)


def test_a_missing_attribute_reported_by_a_lazy_export_reads_as_not_found(
    implementations: str,
) -> None:
    config = DreamingConfig(enabled=True, implementation=f"{_PACKAGE}.lazy.Absent")

    with pytest.raises(ConfigError, match=re.escape("has no 'Absent'")) as raised:
        compose_dreaming_consolidator(config)

    assert type(raised.value.__cause__) is AttributeError
