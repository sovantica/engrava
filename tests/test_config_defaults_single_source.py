"""Every fallback to a configuration default reads the configuration class.

A default that a configuration class owns (a ``SearchConfig`` weight, a ``JournalConfig``
flag, an ``EmbeddingConfig`` switch, a key a YAML parser gives a missing value) must have
exactly one source: the class. A literal copy of it, in the retrieval engine, in the store
builder, in a config parser or in the command line, is a second source that a change to the
class leaves behind.

The structural tests below walk the source tree, so they judge the shape and not one
spelling: no conditional expression, ``.get`` default, assignment, return or keyword carries
a literal where the class already holds that value. A detector that matched nothing would
pass for any tree, so each rule is also run on small snippets, a flagged one and a clean one.

The behavioural pins show the values themselves did not move: each parser's absent or empty
section equals the class's own instance, and a store with no ``SearchConfig`` answers
exactly as one given ``SearchConfig()``.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import importlib.util
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

import engrava
import engrava.config as config_module
from engrava import SearchConfig, SqliteEngravaCore
from engrava.domain.enums import EdgeType, KnowledgeSource, LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord
from engrava.domain.protocols.derived_records import DeriveGates

if TYPE_CHECKING:
    from engrava.domain.models.search import HybridSearchResult

_SRC = Path(engrava.__file__).resolve().parent

#: The configuration dataclasses of ``engrava.config`` and the names of their fields.
_CONFIG_CLASSES: tuple[type, ...] = tuple(
    obj
    for obj in vars(config_module).values()
    if isinstance(obj, type)
    and dataclasses.is_dataclass(obj)
    and obj.__module__ == config_module.__name__
)
_FIELD_NAMES: frozenset[str] = frozenset(
    f.name for cls in _CONFIG_CLASSES for f in dataclasses.fields(cls)
)


# ---------------------------------------------------------------------------
# Detectors: one per rule, each over an AST so a snippet can exercise it
# ---------------------------------------------------------------------------


def _is_signed_number(node: ast.expr) -> bool:
    """True for a number, a bool or a negated number."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int | float | bool)
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub | ast.UAdd)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int | float)
    )


def _is_scalar_literal(node: ast.expr) -> bool:
    """True for a number, bool or string constant, or a negated number."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    return _is_signed_number(node)


def _is_literal(node: ast.expr) -> bool:
    """A scalar literal, or a non-empty tuple, list, set or ``frozenset(...)`` of them."""
    if _is_scalar_literal(node):
        return True
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return bool(node.elts) and all(_is_scalar_literal(e) for e in node.elts)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "frozenset"
        and len(node.args) == 1
        and _is_literal(node.args[0])
    )


def _is_module_constant_name(node: ast.expr) -> bool:
    """True for an upper-case name such as ``_DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS``."""
    return isinstance(node, ast.Name) and node.id.lstrip("_").isupper()


def _conditional_fallbacks(tree: ast.AST) -> list[str]:
    """A conditional fallback ``X.field if X [is not None] else <number, bool or constant name>``.

    The test is on the same ``X`` whose attribute the body reads, and the else branch is a
    numeric or bool constant (a negated one included) or the name of a module constant.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.IfExp):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.IsNot)
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
        ):
            test = test.left
        body = node.body
        if not (isinstance(body, ast.Attribute) and ast.dump(body.value) == ast.dump(test)):
            continue
        if _is_signed_number(node.orelse) or _is_module_constant_name(node.orelse):
            found.append(ast.unparse(node))
    return found


def _parse_functions(tree: ast.AST) -> list[ast.FunctionDef]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_parse_")
    ]


def _all_functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]


def _get_literal_defaults(tree: ast.AST) -> list[str]:
    """A ``_parse_*`` function calls ``.get(<string>, <literal>)``."""
    return [
        f"{func.name}: {ast.unparse(node)}"
        for func in _parse_functions(tree)
        for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and _is_literal(node.args[1])
    ]


def _assignments(func: ast.AST) -> list[tuple[str, ast.expr, int]]:
    """Every ``name = value`` and ``name: T = value`` in a function: name, value, line."""
    out: list[tuple[str, ast.expr, int]] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            out.extend(
                (t.id, node.value, node.lineno) for t in node.targets if isinstance(t, ast.Name)
            )
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            out.append((node.target.id, node.value, node.lineno))
    return out


def _literal_field_locals(tree: ast.AST, field_names: frozenset[str]) -> list[str]:
    """A function assigns a literal to a local named as a configuration field."""
    return [
        f"{func.name}: {name} = {ast.unparse(value)}"
        for func in _all_functions(tree)
        for name, value, _ in _assignments(func)
        if name in field_names and _is_literal(value)
    ]


def _literal_beside_field_read(tree: ast.AST, field_names: frozenset[str]) -> list[str]:
    """A function assigns a literal to a local it also assigns from a field read."""
    found: list[str] = []
    for func in _all_functions(tree):
        assigned = _assignments(func)
        from_field = {
            name
            for name, value, _ in assigned
            if isinstance(value, ast.Attribute) and value.attr in field_names
        }
        found.extend(
            f"{func.name}: {name} = {ast.unparse(value)}"
            for name, value, _ in assigned
            if name in from_field and _is_literal(value)
        )
    return found


def _literal_returns(tree: ast.AST) -> list[str]:
    """A ``_parse_*`` function returns a literal or a tuple with a literal element."""
    found: list[str] = []
    for func in _parse_functions(tree):
        for node in ast.walk(func):
            if not isinstance(node, ast.Return) or node.value is None:
                continue
            value = node.value
            if _is_literal(value) or (
                isinstance(value, ast.Tuple) and any(_is_literal(e) for e in value.elts)
            ):
                found.append(f"{func.name}: return {ast.unparse(value)}")
    return found


def _literal_default_keywords(tree: ast.AST) -> list[str]:
    """A call passes ``default=`` a literal."""
    return [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and any(kw.arg == "default" and _is_literal(kw.value) for kw in node.keywords)
    ]


def _parsed(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _source_modules() -> list[Path]:
    return sorted(_SRC.rglob("*.py"))


# ---------------------------------------------------------------------------
# The detectors judge what they claim to: a flagged and a clean snippet each
# ---------------------------------------------------------------------------


class TestDetectorsHaveTeeth:
    """Each rule flags the shape it names and leaves the shapes it excludes alone."""

    @pytest.mark.parametrize(
        "snippet",
        [
            "x = cfg.limit if cfg is not None else 4",
            "x = cfg.limit if cfg else 0.3",
            "x = cfg.flag if cfg else True",
            "x = cfg.gain if cfg else -1.5",
            "x = self._c.limit if self._c is not None else _DEFAULT_LIMIT",
        ],
    )
    def test_conditional_flagged(self, snippet: str) -> None:
        assert len(_conditional_fallbacks(ast.parse(snippet))) == 1

    @pytest.mark.parametrize(
        "snippet",
        [
            "x = t.essence if t is not None else None",
            "x = s.data_dir if s else cfg.db_path.parent",
            "x = a.limit if b is not None else 4",
            "x = cfg.limit if cfg is not None else other",
            "x = cfg.limit if cfg is None else 4",
        ],
    )
    def test_conditional_not_flagged(self, snippet: str) -> None:
        assert _conditional_fallbacks(ast.parse(snippet)) == []

    @pytest.mark.parametrize(
        "snippet",
        [
            "def _parse_x(raw):\n    return raw.get('k', 3)",
            "def _parse_x(raw):\n    return raw.get('k', 'lpa')",
            "def _parse_x(raw):\n    return raw.get('k', ('A',))",
            "def _parse_x(raw):\n    return raw.get('k', frozenset({'code'}))",
            "def _parse_x(raw):\n    return raw.get('k', -2)",
        ],
    )
    def test_get_default_flagged(self, snippet: str) -> None:
        assert len(_get_literal_defaults(ast.parse(snippet))) == 1

    @pytest.mark.parametrize(
        "snippet",
        [
            "def _parse_x(raw):\n    return raw.get('k', X.k)",
            "def _parse_x(raw):\n    return raw.get('k', {})",
            "def _parse_x(raw):\n    return raw.get('k', [])",
            "def _parse_x(raw):\n    return raw.get('k')",
            "def helper(raw):\n    return raw.get('k', 3)",
        ],
    )
    def test_get_default_not_flagged(self, snippet: str) -> None:
        assert _get_literal_defaults(ast.parse(snippet)) == []

    def test_literal_field_local(self) -> None:
        names = frozenset({"backend", "limit"})
        flagged = "def f():\n    backend = 'numpy'\n    limit: int = 7"
        clean = "def f():\n    backend = X.backend\n    other = 3\n    msg = 'text'"
        assert len(_literal_field_locals(ast.parse(flagged), names)) == 2
        assert _literal_field_locals(ast.parse(clean), names) == []

    def test_literal_beside_field_read(self) -> None:
        names = frozenset({"enabled"})
        flagged = "def f(c):\n    flag = False\n    flag = c.enabled"
        clean_read = "def f(c):\n    flag = c.enabled"
        clean_unrelated = "def f(c):\n    flag = False\n    other = c.enabled"
        assert len(_literal_beside_field_read(ast.parse(flagged), names)) == 1
        assert _literal_beside_field_read(ast.parse(clean_read), names) == []
        assert _literal_beside_field_read(ast.parse(clean_unrelated), names) == []

    @pytest.mark.parametrize(
        ("snippet", "count"),
        [
            ("def _parse_x(raw):\n    return 'any'", 1),
            ("def _parse_x(raw):\n    return ('P1',)", 1),
            ("def _parse_x(raw):\n    return paths, False", 1),
            ("def _parse_x(raw):\n    return paths, ('P1',)", 1),
            ("def _parse_x(raw):\n    return paths, frozenset({'code'})", 1),
            ("def _parse_x(raw):\n    return [], X.flag", 0),
            ("def _parse_x(raw):\n    return X.mode", 0),
            ("def helper(raw):\n    return 'any'", 0),
        ],
    )
    def test_returns(self, snippet: str, count: int) -> None:
        assert len(_literal_returns(ast.parse(snippet))) == count

    def test_default_keyword(self) -> None:
        flagged = "def f():\n    g(a, default=frozenset({'code'}))"
        at_module_level = "value = helper(default=1)"
        in_a_class_body = "class C:\n    value = helper(default=frozenset({'code'}))"
        clean = "def f():\n    g(a, default=None)\n    g(a, default=X.field)\n    g(a, d=1)"
        assert len(_literal_default_keywords(ast.parse(flagged))) == 1
        assert len(_literal_default_keywords(ast.parse(at_module_level))) == 1
        assert len(_literal_default_keywords(ast.parse(in_a_class_body))) == 1
        assert _literal_default_keywords(ast.parse(clean)) == []


# ---------------------------------------------------------------------------
# The source tree carries no second copy of a configuration default
# ---------------------------------------------------------------------------


class TestNoSecondCopyOfAConfigurationDefault:
    """Walk ``src/engrava``: no fallback holds a literal the configuration class holds."""

    def test_the_configuration_classes_were_found(self) -> None:
        names = {cls.__name__ for cls in _CONFIG_CLASSES}
        assert {"SearchConfig", "JournalConfig", "EmbeddingConfig", "HygienePolicyConfig"} <= names
        assert "recency_now_half_life_seconds" in _FIELD_NAMES

    def test_no_conditional_fallback_to_a_constant(self) -> None:
        """No ``X.field if X else <constant>`` anywhere in ``src/engrava``."""
        offenders = [
            f"{path.relative_to(_SRC)}: {text}"
            for path in _source_modules()
            for text in _conditional_fallbacks(_parsed(path))
        ]
        assert offenders == [], f"a configuration default is copied as a literal: {offenders}"

    def test_no_parser_get_default_is_a_literal(self) -> None:
        """No ``_parse_*`` function in ``config.py`` calls ``.get(key, <literal>)``."""
        offenders = _get_literal_defaults(_parsed(_SRC / "config.py"))
        assert offenders == [], f"a parser repeats a class default as a literal: {offenders}"

    def test_no_config_function_assigns_a_literal_to_a_field_named_local(self) -> None:
        """No function of ``config.py`` starts a field-named local from a literal."""
        offenders = _literal_field_locals(_parsed(_SRC / "config.py"), _FIELD_NAMES)
        assert offenders == [], f"a parser keeps a literal copy of a default: {offenders}"

    def test_no_function_keeps_a_literal_beside_a_field_read(self) -> None:
        """No function sets a literal on a local it later takes from a config field."""
        offenders = [
            f"{path.relative_to(_SRC)}: {text}"
            for path in _source_modules()
            for text in _literal_beside_field_read(_parsed(path), _FIELD_NAMES)
        ]
        assert offenders == [], f"a fallback copies a configuration default: {offenders}"

    def test_no_parser_returns_a_literal(self) -> None:
        """No ``_parse_*`` function in ``config.py`` returns a literal for an absent value."""
        offenders = _literal_returns(_parsed(_SRC / "config.py"))
        assert offenders == [], f"a parser returns a literal copy of a default: {offenders}"

    def test_no_call_passes_a_literal_default_keyword(self) -> None:
        """No call in ``config.py`` passes ``default=`` a literal."""
        offenders = _literal_default_keywords(_parsed(_SRC / "config.py"))
        assert offenders == [], f"a call repeats a class default as a literal: {offenders}"


class TestTheRecencyHalfLifeConstantFollowsTheClass:
    """The constant stays a name (it is re-exported) but cannot drift from the class."""

    def test_constant_equals_the_search_config_default(self) -> None:
        from engrava.infrastructure.sqlite.core.retrieval import (
            _DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS,
        )

        assert (
            config_module.SearchConfig().recency_now_half_life_seconds
            == _DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS
        )


# ---------------------------------------------------------------------------
# The parsers: an absent or empty section is the class's own instance
# ---------------------------------------------------------------------------

#: Parsers whose optional section, absent or empty, yields the class's own instance.
_OPTIONAL_SECTION_PARSERS: tuple[tuple[str, type], ...] = (
    ("_parse_metrics", config_module.MetricsConfig),
    ("_parse_ingest", config_module.IngestConfig),
    ("_parse_derive", DeriveGates),
    ("_parse_search", config_module.SearchConfig),
    ("_parse_journal", config_module.JournalConfig),
    ("_parse_ttl", config_module.TTLConfig),
)
#: Parsers whose absent section means "feature off" (``None``) but whose empty section is
#: the class's own instance.
_FEATURE_OFF_PARSERS: tuple[tuple[str, type], ...] = (
    ("_parse_dreaming", config_module.DreamingConfig),
    ("_parse_hygiene", config_module.HygienePolicyConfig),
    ("_parse_embeddings", config_module.EmbeddingConfig),
)
#: Sub-section parsers only ever called with a mapping (``None`` is a ``ConfigError``).
_MAPPING_ONLY_PARSERS: tuple[tuple[str, type], ...] = (
    ("_parse_edge_creation", config_module.EdgeCreationConfig),
    ("_parse_gates", config_module.DreamingGates),
)


class TestParsersReadTheClassDefaults:
    """What a parser gives a missing key equals what the class gives a missing argument."""

    @pytest.mark.parametrize(("parser", "cls"), _OPTIONAL_SECTION_PARSERS)
    def test_absent_and_empty_section_equal_the_class_instance(
        self, parser: str, cls: type
    ) -> None:
        parse = getattr(config_module, parser)
        assert parse(None) == cls()
        assert parse({}) == cls()

    @pytest.mark.parametrize(("parser", "cls"), _FEATURE_OFF_PARSERS)
    def test_empty_section_equals_the_class_instance_and_absent_means_off(
        self, parser: str, cls: type
    ) -> None:
        parse = getattr(config_module, parser)
        assert parse({}) == cls()
        assert parse(None) is None

    @pytest.mark.parametrize(("parser", "cls"), _MAPPING_ONLY_PARSERS)
    def test_empty_mapping_equals_the_class_instance(self, parser: str, cls: type) -> None:
        assert getattr(config_module, parser)({}) == cls()
        with pytest.raises(config_module.ConfigError):
            getattr(config_module, parser)(None)

    def test_every_parser_that_builds_a_configuration_class_is_classified(self) -> None:
        """A new ``_parse_*`` function for a configuration class must be classified here."""
        classified = {
            name
            for name, _ in (
                *_OPTIONAL_SECTION_PARSERS,
                *_FEATURE_OFF_PARSERS,
                *_MAPPING_ONLY_PARSERS,
            )
        } | {
            "_parse_config",  # the document root, pinned below
            "_parse_services",  # needs a data_dir, pinned below
            "_parse_service_config",  # one named service, needs its name
        }
        class_names = {cls.__name__ for cls in _CONFIG_CLASSES} | {"DeriveGates"}
        builders = {
            func.name
            for func in _parse_functions(_parsed(_SRC / "config.py"))
            if func.returns is not None
            and any(
                isinstance(node, ast.Name) and node.id in class_names
                for node in ast.walk(func.returns)
            )
        }
        assert builders - classified == set(), (
            f"classify these parsers: {sorted(builders - classified)}"
        )
        assert classified <= builders, (
            f"classified but no longer a builder: {classified - builders}"
        )

    def test_the_manifests_parser_defaults_discover_from_the_class(self) -> None:
        default = config_module.EngravaConfig().extension_discover
        assert config_module._parse_manifests(None) == ([], default)
        assert config_module._parse_manifests([]) == ([], default)
        assert config_module._parse_manifests({}) == ([], default)
        assert config_module._parse_manifests(["pkg.mod:MANIFEST"]) == (
            ["pkg.mod:MANIFEST"],
            default,
        )
        assert config_module._parse_manifests({"paths": ["pkg.mod:MANIFEST"]}) == (
            ["pkg.mod:MANIFEST"],
            default,
        )

    def test_the_services_parser_defaults_the_default_service_from_the_class(self) -> None:
        parsed = config_module._parse_services({"data_dir": "services"})
        assert parsed == config_module.ServicesConfig(data_dir=Path("services"))
        assert parsed is not None
        assert parsed.default_service == config_module.ServicesConfig.default_service

    @pytest.mark.parametrize(
        "extensions",
        [None, {}, {"vector": None}, {"vector": {}}],
        ids=["absent", "empty", "null-vector", "empty-vector"],
    )
    def test_the_root_parser_defaults_database_and_vector_from_the_class(
        self, extensions: dict[str, object] | None
    ) -> None:
        raw: dict[str, object] = {"database": {"path": "store.db"}}
        if extensions is not None:
            raw["extensions"] = extensions
        assert config_module._parse_config(raw) == config_module.EngravaConfig(
            database_path=Path("store.db")
        )


# ---------------------------------------------------------------------------
# The command line: no --config file means the classes' own defaults
# ---------------------------------------------------------------------------
#
# The end-to-end counterparts already in tests/test_cli.py, class TestGc:
# ``test_gc_keeps_pinned_and_p1_by_default`` (protects as HygienePolicyConfig() does) and
# ``test_gc_without_config_journals_nothing`` (journals as JournalConfig() does).


class _StopBuildError(Exception):
    """Raised by a recording stand-in for the store, once it has seen its arguments."""


class TestTheCommandLineReadsTheClassDefaults:
    """``engrava gc`` starts from the class defaults and replaces them from a config file."""

    async def test_archived_gc_without_a_config_file(self, tmp_path: Path) -> None:
        from engrava.cli import main as cli_main
        from engrava.cli.config import EngravaCLIConfig

        cfg = EngravaCLIConfig(db_path=tmp_path / "none.db")
        clause, params, journal_enabled, protected = await cli_main._resolve_gc_protection(
            cfg, include_pinned=False
        )
        assert journal_enabled is config_module.JournalConfig().enabled
        assert protected == config_module.HygienePolicyConfig().protected_priorities
        defaults = list(config_module.HygienePolicyConfig().protected_priorities)
        assert params == [json.dumps(defaults)]
        assert clause.startswith("lifecycle_status = 'ARCHIVED' AND pinned = 0")

    async def test_archived_gc_replaces_them_from_a_config_file(self, tmp_path: Path) -> None:
        from engrava.cli import main as cli_main
        from engrava.cli.config import EngravaCLIConfig

        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(
            "database:\n  path: store.db\njournal:\n  enabled: true\n"
            "hygiene_policy:\n  protected_priorities: [P2, P3]\n",
            encoding="utf-8",
        )
        cfg = EngravaCLIConfig(db_path=tmp_path / "none.db", config_path=config_file)
        _, params, journal_enabled, protected = await cli_main._resolve_gc_protection(
            cfg, include_pinned=False
        )
        assert journal_enabled is True
        assert protected == ("P2", "P3")
        assert params == [json.dumps(["P2", "P3"])]

    async def test_expired_gc_without_a_config_file_builds_its_store_from_the_class_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engrava.cli import main as cli_main
        from engrava.cli.config import EngravaCLIConfig

        seen: dict[str, object] = {}

        class _Recorder:
            def __init__(self, *_args: object, **kwargs: object) -> None:
                seen.update(kwargs)
                raise _StopBuildError

        monkeypatch.setattr(
            "engrava.infrastructure.sqlite.engrava_core.SqliteEngravaCore", _Recorder
        )
        cfg = EngravaCLIConfig(db_path=tmp_path / "none.db")
        with pytest.raises(_StopBuildError):
            await cli_main._gc_expired(None, cfg, dry_run=True)  # type: ignore[arg-type]
        assert seen["journal_enabled"] is config_module.JournalConfig().enabled
        assert seen["hygiene_policy"] is None

    async def test_expired_gc_replaces_the_journal_flag_from_a_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engrava.cli import main as cli_main
        from engrava.cli.config import EngravaCLIConfig

        seen: dict[str, object] = {}

        class _Recorder:
            def __init__(self, *_args: object, **kwargs: object) -> None:
                seen.update(kwargs)
                raise _StopBuildError

        monkeypatch.setattr(
            "engrava.infrastructure.sqlite.engrava_core.SqliteEngravaCore", _Recorder
        )
        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(
            "database:\n  path: store.db\njournal:\n  enabled: true\n", encoding="utf-8"
        )
        cfg = EngravaCLIConfig(db_path=tmp_path / "none.db", config_path=config_file)
        with pytest.raises(_StopBuildError):
            await cli_main._gc_expired(None, cfg, dry_run=True)  # type: ignore[arg-type]
        assert seen["journal_enabled"] is True


# ---------------------------------------------------------------------------
# The store builder and the service manager: no EmbeddingConfig means the class
# ---------------------------------------------------------------------------


class TestEmbeddingSwitchesWithoutAConfigurationReadTheClass:
    """A store given a provider and no ``EmbeddingConfig`` takes the class's own switches."""

    async def test_the_configured_store_builder(self, tmp_path: Path) -> None:
        from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
        from tests._embedding_coverage_support import ScriptedProvider

        defaults = config_module.EmbeddingConfig()
        built: list[SqliteEngravaCore] = []
        try:
            for name, embeddings in (("bare", None), ("given", config_module.EmbeddingConfig())):
                store = await SqliteEngravaCore._build_configured_store(
                    config_module.EngravaConfig(database_path=tmp_path / f"{name}.db"),
                    tmp_path / f"{name}.db",
                    embeddings=embeddings,
                    embedding_provider=ScriptedProvider(dimension=384),
                    cycle_provider=None,
                    write_lock_acquire_timeout_seconds=5.0,
                    close_timeout_seconds=5.0,
                )
                built.append(store)
            for store in built:
                assert store._auto_embed is defaults.auto_embed
                assert store._require_embedding is defaults.require_embedding
        finally:
            for store in built:
                await store.close()

    async def test_the_service_manager(self, tmp_path: Path) -> None:
        from engrava.infrastructure.service_manager import EngravaManager
        from tests._embedding_coverage_support import ScriptedProvider

        manager = EngravaManager(
            tmp_path / "services",
            default_embeddings=None,
            embedding_provider_factory=lambda _name: ScriptedProvider(dimension=384),
        )
        try:
            store = await manager.get_store("alpha")
            assert store._auto_embed is config_module.EmbeddingConfig().auto_embed
        finally:
            await manager.close_all()


# ---------------------------------------------------------------------------
# The retrieval engine: no SearchConfig answers as SearchConfig() does
# ---------------------------------------------------------------------------
#
# One database is seeded once and copied, so both stores read identical rows and
# timestamps. Each scenario is a search whose answer depends on a group of SearchConfig
# fields; the sensitivity test changes each field in turn and requires the answer to
# change, so a scenario that ignored its field could not pass the equality for free.


def _thought(
    thought_id: str,
    text: str,
    *,
    thought_type: ThoughtType = ThoughtType.OBSERVATION,
    priority: Priority = Priority.P3,
    metadata: dict[str, str] | None = None,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=text,
        content=text,
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=dict(metadata or {}),
    )


def _edge(from_id: str, to_id: str, edge_type: EdgeType, weight: float) -> EdgeRecord:
    return EdgeRecord(
        edge_id=f"{from_id}>{to_id}",
        from_thought_id=from_id,
        to_thought_id=to_id,
        edge_type=edge_type,
        weight=weight,
        created_cycle=0,
        source=KnowledgeSource.DREAMING,
    )


async def _seed_database(path: Path) -> None:
    """Rows for every scenario; each uses a query word no other group shares."""
    conn = await aiosqlite.connect(str(path))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    try:
        await store.ensure_schema()
        for index, priority in enumerate((Priority.P1, Priority.P2, Priority.P3, Priority.P4)):
            await store.create_thought(_thought(f"prio{index}", "priorityterm", priority=priority))
        for index in range(6):
            await store.create_thought(
                _thought(
                    f"cap-r{index}", "capterm capterm capterm", thought_type=ThoughtType.REFLECTION
                )
            )
        for index in range(4):
            await store.create_thought(_thought(f"cap-o{index}", "capterm"))
        for index in range(2):
            await store.create_thought(
                _thought(f"exp-r{index}", "expterm", thought_type=ThoughtType.REFLECTION)
            )
        for index in range(8):
            await store.create_thought(_thought(f"exp-s{index}", f"source{index} unrelated"))
            await store.create_edge(
                _edge("exp-r0", f"exp-s{index}", EdgeType.CONSOLIDATED_FROM, 1.0 - index * 0.05)
            )
        await store.create_thought(_thought("exp-s-other", "other unrelated"))
        await store.create_edge(_edge("exp-r1", "exp-s-other", EdgeType.CONSOLIDATED_FROM, 0.9))
        await store.create_thought(_thought("g-hub", "graphterm hub"))
        for index in range(8):
            await store.create_thought(_thought(f"g-n{index}", f"graphterm n{index}"))
            await store.create_edge(
                _edge("g-hub", f"g-n{index}", EdgeType.ASSOCIATED, 1.0 - index * 0.05)
            )
        for index in range(12):
            text = " ".join(["colterm"] * (12 - index))
            unit = "u0" if index < 8 else f"u{index}"
            await store.create_thought(_thought(f"col{index}", text, metadata={"unit": unit}))
    finally:
        await conn.close()


#: One instant for every call, so the two stores are asked the same question.
_RECENCY_NOW = (datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=14)).isoformat()


async def _search_priority(store: SqliteEngravaCore) -> HybridSearchResult:
    return await store.search_hybrid("priorityterm", priority_weight=1.0, top_k=10)


async def _search_recency_now(store: SqliteEngravaCore) -> HybridSearchResult:
    return await store.search_hybrid(
        "priorityterm", recency_now=_RECENCY_NOW, recency_weight=1.0, top_k=10
    )


async def _search_reflections(store: SqliteEngravaCore) -> HybridSearchResult:
    return await store.search_hybrid("capterm", top_k=5)


async def _search_expansion(store: SqliteEngravaCore) -> HybridSearchResult:
    return await store.search_hybrid("expterm", top_k=20)


async def _search_graph(store: SqliteEngravaCore) -> HybridSearchResult:
    return await store.search_hybrid("graphterm", graph_weight=1.0, top_k=20)


async def _search_collapse(store: SqliteEngravaCore) -> HybridSearchResult:
    return await store.search_hybrid(
        "colterm", collapse_key="$.unit", top_k=3, fts_top_k=2, vector_top_k=2
    )


#: scenario, the fields it depends on, and a value for each that is not the default
_SCENARIOS: tuple[tuple[object, tuple[tuple[str, float | bool], ...]], ...] = (
    (
        _search_priority,
        (
            ("priority_boost_p1", 0.5),
            ("priority_boost_p2", 0.2),
            ("priority_boost_p3", 0.9),
            ("priority_boost_p4", 0.5),
        ),
    ),
    (_search_recency_now, (("recency_now_half_life_seconds", 3600),)),
    (_search_reflections, (("reflection_topk_cap", 1.0), ("reflection_boost", 2.0))),
    (
        _search_expansion,
        (
            ("graph_expansion_enabled", False),
            ("graph_expansion_top_n", 1),
            ("graph_expansion_propagation_factor", 0.2),
            ("graph_expansion_max_sources_per_reflection", 2),
            ("graph_expansion_reflection_source_ceiling", 3),
        ),
    ),
    (_search_graph, (("graph_edge_decay", 0.9), ("max_neighbors_per_candidate", 1))),
    (_search_collapse, (("collapse_pool_factor", 1),)),
)
_SCENARIO_CASES = [
    pytest.param(scenario, field_name, value, id=field_name)
    for scenario, fields in _SCENARIOS
    for field_name, value in fields
]


async def _answer(
    seed: Path, tmp_path: Path, name: str, scenario: object, config: SearchConfig | None
) -> HybridSearchResult:
    """The scenario's answer from a private copy of the seeded database."""
    target = tmp_path / f"{name}.db"
    shutil.copyfile(seed, target)
    conn = await aiosqlite.connect(str(target))
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn, search_config=config)
    try:
        await store.ensure_schema()
        return await scenario(store)  # type: ignore[operator, no-any-return]
    finally:
        await conn.close()


class TestAStoreWithoutASearchConfigAnswersAsTheClassSays:
    """A store with no ``SearchConfig`` and one given ``SearchConfig()`` answer alike."""

    @pytest.fixture
    async def seed(self, tmp_path: Path) -> Path:
        path = tmp_path / "seed.db"
        await _seed_database(path)
        return path

    @pytest.mark.parametrize("scenario", [s for s, _ in _SCENARIOS], ids=lambda s: s.__name__)
    async def test_no_config_equals_the_default_config(
        self, seed: Path, tmp_path: Path, scenario: object
    ) -> None:
        bare = await _answer(seed, tmp_path, "bare", scenario, None)
        given = await _answer(seed, tmp_path, "given", scenario, SearchConfig())
        assert bare.results
        assert bare == given

    @pytest.mark.parametrize(("scenario", "field_name", "value"), _SCENARIO_CASES)
    async def test_the_scenario_depends_on_the_field_it_names(
        self, seed: Path, tmp_path: Path, scenario: object, field_name: str, value: float | bool
    ) -> None:
        """Changing the field changes the answer, so equality above is not vacuous."""
        default = await _answer(seed, tmp_path, "default", scenario, SearchConfig())
        changed = await _answer(
            seed, tmp_path, "changed", scenario, SearchConfig(**{field_name: value})
        )
        assert changed != default

    def test_every_search_config_field_the_engine_reads_has_a_scenario(self) -> None:
        """A field added to the fallbacks is added to a scenario (or to the exemptions)."""
        covered = {name for _, fields in _SCENARIOS for name, _ in fields}
        weights_resolved_elsewhere = {
            "default_fts_weight",
            "default_vector_weight",
            "default_recency_weight",
            "default_priority_weight",
            "default_graph_weight",
            "recency_half_life",
        }
        vec0_only = {"vec0_overfetch_factor"}
        every = {f.name for f in dataclasses.fields(SearchConfig)}
        assert every - covered == weights_resolved_elsewhere | vec0_only


class TestTheVec0OverfetchFollowsTheClass:
    """The sqlite-vec arm over-fetches by ``vec0_overfetch_factor`` with or without a config."""

    @pytest.mark.skipif(
        importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec package not installed"
    )
    async def test_a_store_without_a_config_fetches_as_the_default_config_does(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests._vec0_window_support import QUERY, add, open_store, watch

        fetches: dict[str, list[int]] = {}
        for label, config in (
            ("bare", None),
            ("given", SearchConfig()),
            ("changed", SearchConfig(vec0_overfetch_factor=2)),
        ):
            store = await open_store(tmp_path, label, search_config=config)
            try:
                for index in range(6):
                    await add(store, f"c{index:04d}", 0.01 + 0.0016 * index)
                seen = watch(monkeypatch, store)
                await store.search_similar(QUERY, top_k=50)
                fetches[label] = seen.fetches
            finally:
                await store.close()

        assert fetches["bare"] == fetches["given"] == [50 * SearchConfig().vec0_overfetch_factor]
        assert fetches["changed"] == [100]
