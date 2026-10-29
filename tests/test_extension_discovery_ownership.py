"""The store builder owns manifest discovery.

Discovery used to run inside ``engrava.config`` (``resolve_manifests`` imported
and called it), so configuration reached for an infrastructure concern.  Now
configuration only declares (``extension_discover``) and the store builder
resolves: with the flag set it calls ``discover_manifests(strict=True)`` itself,
once, and a broken installed extension fails the build.

``resolve_manifests(..., discover=True)`` stays as a deprecated adapter for
callers that still pass it; this file pins what it does, and pins by an AST scan
of the source tree that discovery has exactly two callers and three importers.
"""

from __future__ import annotations

import ast
import contextlib
import sqlite3
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import engrava
import engrava.config
import engrava.infrastructure.extension_discovery as discovery
from engrava import SqliteEngravaCore
from engrava.config import ConfigError, EngravaConfig, load_config, resolve_manifests
from tests._throwaway_distribution import (
    DEFAULT_GROUP,
    PACKAGE,
    entry_target,
    installed_distribution,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from engrava.domain.manifest import ExtensionManifest

_MODULES = (f"{PACKAGE}.manifests", f"{PACKAGE}.broken")


def _write_config(tmp_path: Path, *, manifests: str = "  discover: true\n") -> Path:
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f"database:\n  path: {tmp_path / 'store.db'}\nmanifests:\n{manifests}",
        encoding="utf-8",
    )
    return config_path


def _names(manifests: Sequence[ExtensionManifest]) -> list[str]:
    return [manifest.name for manifest in manifests]


@pytest.fixture
def install_distribution(tmp_path: Path) -> Iterator[Callable[..., None]]:
    """Return a function that installs a throwaway distribution for one test.

    The distribution is written to a directory of its own, so the database a
    test builds beside it is not mistaken for part of it.
    """
    root = tmp_path / "site"
    root.mkdir()
    with contextlib.ExitStack() as stack:

        def install(entries: Sequence[tuple[str, str]]) -> None:
            stack.enter_context(installed_distribution(root, entries, group=DEFAULT_GROUP))

        yield install


class _CallLog:
    """The arguments of every call a spy has seen, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []


@pytest.fixture
def discovery_spy(monkeypatch: pytest.MonkeyPatch) -> _CallLog:
    """Replace ``discover_manifests`` with a spy that records and forwards."""
    real: Callable[..., list[ExtensionManifest]] = discovery.discover_manifests
    log = _CallLog()

    def forward(*args: object, **kwargs: object) -> list[ExtensionManifest]:
        log.calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(discovery, "discover_manifests", forward)
    return log


# ------------------------------------------------------------------
# A broken installed extension fails store creation
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "cause"),
    [
        pytest.param(entry_target("X", module="broken"), "module exploded on import", id="import"),
        pytest.param(entry_target("make_failure"), "factory exploded", id="factory-raises"),
        pytest.param(entry_target("NUMBER"), "'int'", id="not-a-manifest"),
    ],
)
async def test_a_broken_extension_fails_store_creation_before_any_schema_exists(
    tmp_path: Path, install_distribution: Callable[..., None], target: str, cause: str
) -> None:
    install_distribution([("first", entry_target("FIRST")), ("broken", target)])
    config_path = _write_config(tmp_path)

    with pytest.raises(ConfigError) as raised:
        await SqliteEngravaCore.from_config(config_path)

    assert "'broken'" in str(raised.value)
    assert cause in str(raised.value)
    with contextlib.closing(sqlite3.connect(tmp_path / "store.db")) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM sqlite_master").fetchone() == (0,)


async def test_discovery_is_off_unless_the_configuration_asks_for_it(
    tmp_path: Path, install_distribution: Callable[..., None], discovery_spy: _CallLog
) -> None:
    install_distribution([("broken", entry_target("X", module="broken"))])
    config_path = _write_config(tmp_path, manifests="  discover: false\n")

    store = await SqliteEngravaCore.from_config(config_path)
    try:
        assert store._manifests == ()
    finally:
        await store.close()

    assert discovery_spy.calls == []
    assert f"{PACKAGE}.broken" not in sys.modules


async def test_discovered_manifests_reach_the_store_after_the_declared_paths(
    tmp_path: Path, install_distribution: Callable[..., None]
) -> None:
    install_distribution(
        [("second", entry_target("SECOND")), ("made", entry_target("make_manifest"))]
    )
    declared = f"{PACKAGE}.manifests:FIRST"
    config_path = _write_config(
        tmp_path, manifests=f"  discover: true\n  paths:\n    - '{declared}'\n"
    )

    store = await SqliteEngravaCore.from_config(config_path)
    try:
        assert _names(store._manifests) == ["fixture-first", "fixture-second", "fixture-made"]
    finally:
        await store.close()


# ------------------------------------------------------------------
# The builder calls discovery; the resolver does not
# ------------------------------------------------------------------


async def test_the_builder_calls_strict_discovery_once_and_the_resolver_never_discovers(
    tmp_path: Path,
    install_distribution: Callable[..., None],
    discovery_spy: _CallLog,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_distribution([("first", entry_target("FIRST"))])
    resolver_calls: list[dict[str, object]] = []

    def resolver_spy(paths: list[str], **kwargs: object) -> list[ExtensionManifest]:
        resolver_calls.append(kwargs)
        return resolve_manifests(paths, **kwargs)  # type: ignore[arg-type]  # forwarded verbatim

    monkeypatch.setattr(engrava.config, "resolve_manifests", resolver_spy)

    store = await SqliteEngravaCore.from_config(_write_config(tmp_path))
    try:
        assert _names(store._manifests) == ["fixture-first"]
    finally:
        await store.close()

    assert discovery_spy.calls == [((), {"strict": True})]
    assert len(resolver_calls) == 1
    assert not resolver_calls[0].get("discover", False)


def test_the_resolver_without_discover_neither_imports_nor_calls_discovery(
    monkeypatch: pytest.MonkeyPatch, discovery_spy: _CallLog
) -> None:
    # A ``None`` entry makes any import of the module raise, old path included.
    monkeypatch.setitem(sys.modules, "engrava.infrastructure.extension_discovery", None)
    monkeypatch.setitem(sys.modules, "engrava.extensions.discovery", None)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_manifests([]) == []
        assert resolve_manifests([], discover=False) == []

    assert discovery_spy.calls == []


def test_building_a_config_with_discovery_enabled_scans_no_entry_point(
    tmp_path: Path, install_distribution: Callable[..., None]
) -> None:
    install_distribution(
        [("first", entry_target("FIRST")), ("broken", entry_target("X", "broken"))]
    )

    config = EngravaConfig(database_path=tmp_path / "store.db", extension_discover=True)
    loaded = load_config(_write_config(tmp_path))

    assert config.extension_discover is True
    assert loaded.extension_discover is True
    assert [name for name in _MODULES if name in sys.modules] == []


# ------------------------------------------------------------------
# resolve_manifests(discover=True): a deprecated, behaviour-preserving adapter
# ------------------------------------------------------------------


def test_the_deprecated_adapter_warns_once_and_discovers_as_before(
    install_distribution: Callable[..., None], caplog: pytest.LogCaptureFixture
) -> None:
    install_distribution(
        [
            ("second", entry_target("SECOND")),
            ("broken", entry_target("X", module="broken")),
            ("wrong", entry_target("NUMBER")),
            ("made", entry_target("make_manifest")),
        ]
    )
    declared = f"{PACKAGE}.manifests:FIRST"

    with warnings.catch_warnings(record=True) as caught, caplog.at_level("WARNING"):
        warnings.simplefilter("always")
        resolved = resolve_manifests([declared], discover=True)

    assert _names(resolved) == ["fixture-first", "fixture-second", "fixture-made"]
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert "resolve_manifests(discover=True) is deprecated" in str(deprecations[0].message)
    assert Path(deprecations[0].filename) == Path(__file__)
    skipped = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(skipped) == 2
    assert any("'broken'" in message for message in skipped)
    assert any("'wrong'" in message for message in skipped)


def test_the_deprecated_adapter_stays_lenient_where_the_builder_is_strict(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution([("broken", entry_target("X", module="broken"))])

    with pytest.warns(DeprecationWarning, match="discover=True"):
        assert resolve_manifests([], discover=True) == []
    with pytest.raises(ConfigError):
        discovery.discover_manifests(strict=True)


def test_discover_false_warns_about_nothing(
    install_distribution: Callable[..., None],
) -> None:
    install_distribution([("first", entry_target("FIRST"))])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_manifests([]) == []
        assert resolve_manifests([f"{PACKAGE}.manifests:SECOND"], discover=False) != []
    assert f"{PACKAGE}.broken" not in sys.modules


# ------------------------------------------------------------------
# Who may call and import discovery: an AST scan of the source tree
# ------------------------------------------------------------------

_SOURCE_ROOT = Path(engrava.__file__).parent
_DISCOVERY_FUNCTION = "discover_manifests"
_HOME_MODULE = "engrava.infrastructure.extension_discovery"
_ALIAS_MODULE = "engrava.extensions.discovery"
#: The module itself and its deprecated alias are what the scan guards, so they
#: are not scanned.
_UNSCANNED = frozenset({"infrastructure/extension_discovery.py", "extensions/discovery.py"})
_MODULE_LEVEL = "<module>"

#: Every place the source tree calls discovery.  The deprecated adapter keeps
#: the config resolver on the list until its parameter is removed.
_ALLOWED_CALLERS = frozenset(
    {
        ("config.py", "resolve_manifests"),
        ("infrastructure/sqlite/engrava_core.py", "_resolve_manifests"),
    }
)
#: Every place the source tree imports discovery or names it as a string: the
#: same two call sites, plus the package facade's re-export (and its
#: ``__all__`` entry), which the boundary rules allow.
_ALLOWED_REFERENCES = frozenset({*_ALLOWED_CALLERS, ("__init__.py", _MODULE_LEVEL)})


class _ReferenceScanner(ast.NodeVisitor):
    """Collects the calls to, and imports of, discovery in one source file.

    Each finding is ``(file, enclosing function or "<module>")``.
    """

    def __init__(self, relative: str) -> None:
        self.relative = relative
        self.scope = [_MODULE_LEVEL]
        self.calls: set[tuple[str, str]] = set()
        self.references: set[tuple[str, str]] = set()

    def _here(self) -> tuple[str, str]:
        return (self.relative, self.scope[-1])

    def _within(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._within(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._within(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name == _DISCOVERY_FUNCTION:
            self.calls.add(self._here())
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        if any(alias.name in {_HOME_MODULE, _ALIAS_MODULE} for alias in node.names):
            self.references.add(self._here())

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = self._absolute(node)
        names = {alias.name for alias in node.names}
        if (
            module in {_HOME_MODULE, _ALIAS_MODULE}
            or _DISCOVERY_FUNCTION in names
            or (module == "engrava.infrastructure" and "extension_discovery" in names)
            or (module == "engrava.extensions" and "discovery" in names)
        ):
            self.references.add(self._here())

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value in {_HOME_MODULE, _ALIAS_MODULE, _DISCOVERY_FUNCTION}:
            self.references.add(self._here())

    def _absolute(self, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ""
        package = ["engrava", *self.relative.removesuffix(".py").split("/")[:-1]]
        base = package[: len(package) - (node.level - 1)]
        return ".".join([*base, node.module] if node.module else base)


def _scan(source: str, relative: str) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    scanner = _ReferenceScanner(relative)
    scanner.visit(ast.parse(source))
    return scanner.calls, scanner.references


def _scan_tree() -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    calls: set[tuple[str, str]] = set()
    references: set[tuple[str, str]] = set()
    for path in sorted(_SOURCE_ROOT.rglob("*.py")):
        relative = path.relative_to(_SOURCE_ROOT).as_posix()
        if relative in _UNSCANNED:
            continue
        found_calls, found_references = _scan(path.read_text(encoding="utf-8"), relative)
        calls |= found_calls
        references |= found_references
    return calls, references


def test_discovery_is_called_only_by_the_adapter_and_the_builder() -> None:
    calls, _ = _scan_tree()

    assert calls == _ALLOWED_CALLERS


def test_discovery_is_imported_only_by_its_callers_and_the_facade() -> None:
    _, references = _scan_tree()

    assert references == _ALLOWED_REFERENCES


_HOME_IMPORT = "from engrava.infrastructure.extension_discovery import discover_manifests\n"

#: ``(source, file, scopes that call discovery, scopes that reference it)``
_SCANNER_CASES = {
    "call in a function": ("def f():\n    discover_manifests()\n", "x.py", ["f"], []),
    "call through a module": (
        "def f(m):\n    m.discover_manifests(strict=True)\n",
        "x.py",
        ["f"],
        [],
    ),
    "module-level import": (_HOME_IMPORT, "x.py", [], [_MODULE_LEVEL]),
    "deferred import": (f"def g():\n    {_HOME_IMPORT}", "x.py", [], ["g"]),
    "async method import": (
        f"class C:\n    async def m(self):\n        {_HOME_IMPORT}",
        "x.py",
        [],
        ["m"],
    ),
    "old path import": (
        "from engrava.extensions.discovery import discover_manifests\n",
        "x.py",
        [],
        [_MODULE_LEVEL],
    ),
    "module import": (
        "import engrava.infrastructure.extension_discovery\n",
        "x.py",
        [],
        [_MODULE_LEVEL],
    ),
    "package import": (
        "from engrava.infrastructure import extension_discovery\n",
        "x.py",
        [],
        [_MODULE_LEVEL],
    ),
    "relative import": (
        "from .extension_discovery import discover_manifests\n",
        "infrastructure/x.py",
        [],
        [_MODULE_LEVEL],
    ),
    "dynamic import by string": (
        "import importlib\nm = importlib.import_module('engrava.extensions.discovery')\n",
        "x.py",
        [],
        [_MODULE_LEVEL],
    ),
    "lookup by name": ("n = getattr(m, 'discover_manifests')\n", "x.py", [], [_MODULE_LEVEL]),
    "unrelated code": ("import json\njson.dumps({})\n", "x.py", [], []),
}


@pytest.mark.parametrize(
    ("source", "relative", "call_scopes", "reference_scopes"),
    list(_SCANNER_CASES.values()),
    ids=list(_SCANNER_CASES),
)
def test_the_scan_sees_what_it_is_meant_to_forbid(
    source: str, relative: str, call_scopes: list[str], reference_scopes: list[str]
) -> None:
    """Each shape of reference is found, so the two tests above cannot pass blind."""
    calls, references = _scan(source, relative)

    assert calls == {(relative, scope) for scope in call_scopes}
    assert references == {(relative, scope) for scope in reference_scopes}
