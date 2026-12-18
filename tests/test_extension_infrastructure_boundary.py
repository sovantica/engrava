"""Architecture contracts for the Dreaming extension boundary.

The import walk below is a **static source-dependency contract**, not a model
of Python's runtime import closure.  It parses each ``engrava`` source file and
follows only the module names those files name literally, so it deliberately
does not see:

* dynamic imports -- ``importlib.import_module`` and friends, or any import
  whose target is assembled at runtime;
* string-based plugin or entry-point discovery, where the dependency is a
  configuration value rather than an import statement.  The walk is blind to
  it, so a second scan reads the string constants of the modules reachable
  from infrastructure and ``engrava.config`` for dotted paths into
  ``engrava.extensions`` and holds them to an exact list;
* module-level ``__getattr__`` hooks that resolve attributes lazily;
* dependencies that are not ``.py`` sources, such as native extension modules
  and stub-only ``.pyi`` files;
* imports performed by implicitly-loaded parent ``__init__.py`` files.  These
  are excluded on purpose: importing anything under ``engrava`` executes
  ``engrava/__init__.py``, which re-exports the whole public surface, so
  charging every module with its ancestors' imports would make every module
  depend on everything and the graph would say nothing.

What it does catch is the case this boundary is about: a source file naming a
module it must not depend on, including imports deferred into a function body
and imports guarded by ``TYPE_CHECKING``, since both couple the two modules at
the source level and neither may be used to slip a dependency past the
contract.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import logging
import re
import sys
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

import engrava
import engrava._composition as composition_root
import engrava.domain.dreaming as inward_dreaming
import engrava.domain.protocols.dreaming as dreaming_protocols
import engrava.extensions.dreaming as dreaming_extension
import engrava.infrastructure.sqlite.core.lifecycle as sqlite_lifecycle
import engrava.infrastructure.sqlite.engrava_core as sqlite_core
import engrava.infrastructure.sqlite.hygiene as sqlite_hygiene
from engrava.config import DreamingConfig
from engrava.domain.dreaming import (
    CENTROID_MODEL_NAME,
    DEFAULT_SIGNALS,
    ActionOutcomeSignal,
    ConfidenceSignal,
    ConfirmationSignal,
    ConsolidationResult,
    DreamingContext,
    FrequencySignal,
    RecencySignal,
    StalenessSignal,
    compute_centroid,
    default_signal_active,
)
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions import dreaming_signals as legacy_signals
from engrava.infrastructure.sqlite import centroid as legacy_centroid

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet
    from types import ModuleType


_DREAMING_STORE_CAPABILITIES = {
    "count_thoughts",
    "create_edge",
    "create_thought",
    "delete_thought",
    "get_edges",
    "get_embedding",
    "get_thought",
    "list_edges",
    "list_thoughts",
    "retire_orphan_reflections",
    "scope_partitions",
    "search_similar",
    "store_embedding",
    "suspend_auto_commit",
    "thought_exists_by_source",
    "update_thought",
}


def _module_path(module: ModuleType) -> Path:
    module_file = module.__file__
    assert module_file is not None
    return Path(module_file)


def _import_targets(module: ModuleType) -> set[str]:
    tree = ast.parse(_module_path(module).read_text(encoding="utf-8"))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            targets.add(node.module)
    return targets


def test_inward_dreaming_modules_have_no_outward_dependencies() -> None:
    for module in (inward_dreaming, dreaming_protocols):
        imports = _import_targets(module)
        assert not any(
            target.startswith(("engrava.extensions", "engrava.infrastructure"))
            for target in imports
        )


def test_dreaming_extension_has_no_sqlite_dependency() -> None:
    imports = _import_targets(dreaming_extension)
    assert not any(target.startswith("engrava.infrastructure.sqlite") for target in imports)
    source = _module_path(dreaming_extension).read_text(encoding="utf-8")
    assert "SqliteEngravaCore" not in source


def test_sqlite_modules_do_not_import_dreaming_implementation() -> None:
    for module in (sqlite_core, sqlite_lifecycle, sqlite_hygiene):
        imports = _import_targets(module)
        assert not any(target.startswith("engrava.extensions.dreaming") for target in imports)
    core_source = _module_path(sqlite_core).read_text(encoding="utf-8")
    assert "DreamingExtension" not in core_source
    assert "DreamingConsolidatorProtocol" in core_source


def test_composition_root_builds_dreaming_without_importing_it() -> None:
    imports = _import_targets(composition_root)
    assert not any(target.startswith("engrava.extensions") for target in imports)

    consolidator = composition_root.compose_dreaming_consolidator(DreamingConfig(enabled=True))
    assert isinstance(consolidator, dreaming_extension.DreamingExtension)


def test_dreaming_store_protocol_exposes_exact_capability_set() -> None:
    protocol_members = {
        name
        for name, value in dreaming_protocols.DreamingStoreProtocol.__dict__.items()
        if not name.startswith("_") and callable(value)
    }
    assert protocol_members == _DREAMING_STORE_CAPABILITIES


def test_legacy_and_top_level_imports_reexport_inward_objects() -> None:
    assert legacy_signals.DreamingContext is inward_dreaming.DreamingContext
    assert legacy_signals.DreamingSignalProtocol is inward_dreaming.DreamingSignalProtocol
    assert legacy_signals.DEFAULT_SIGNALS is inward_dreaming.DEFAULT_SIGNALS
    assert legacy_centroid.compute_centroid is inward_dreaming.compute_centroid
    assert legacy_centroid.CENTROID_MODEL_NAME == inward_dreaming.CENTROID_MODEL_NAME
    # ``engrava.extensions.dreaming`` defines no ``__all__``, so a type checker does not
    # see ``ConsolidationResult`` as one of its attributes; the runtime lookup is the
    # identity the legacy path promises.
    consolidation_result = "ConsolidationResult"
    assert getattr(dreaming_extension, consolidation_result) is inward_dreaming.ConsolidationResult
    top_level_exports = (
        "ActionOutcomeSignal",
        "ConfidenceSignal",
        "ConfirmationSignal",
        "ConsolidationResult",
        "DreamingContext",
        "DreamingSignalProtocol",
        "FrequencySignal",
        "RecencySignal",
        "StalenessSignal",
    )
    for name in top_level_exports:
        assert getattr(engrava, name) is getattr(inward_dreaming, name)


class _ConfiguredSubclass(sqlite_core.SqliteEngravaCore):
    """Concrete subclass used to pin the classmethod's ``Self`` behavior."""


async def test_from_config_preserves_subclass_construction(tmp_path: Path) -> None:
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f"database:\n  path: {tmp_path / 'subclass.db'}\n",
        encoding="utf-8",
    )

    store = await _ConfiguredSubclass.from_config(config_path)
    try:
        assert type(store) is _ConfiguredSubclass
    finally:
        await store.close()


# ------------------------------------------------------------------
# Transitive import boundary
# ------------------------------------------------------------------

_PACKAGE_ROOT = Path(engrava.__file__).parent

#: The module that builds optional components from configuration.  The SQLite
#: facade reaches it through a deferred import; it resolves a declared dotted
#: path and imports no extension itself.
_COMPOSITION_ROOT = "engrava._composition"
_COMPOSITION_ENTRY = "engrava.infrastructure.sqlite.engrava_core"

#: Crossings from an extension into infrastructure that the walk below allows.  None
#: exist.  They are enumerated so the walk below can be an exact allow-list
#: instead of a "known-bad prefix" filter -- extending this tuple is an
#: architecture decision, not a test fix.
#:
#: The sqlite-vec vector backend is not an entry here: it is a SQLite adapter,
#: not an extension, and lives in ``engrava.infrastructure.sqlite``. Importing
#: it as ``engrava.extensions.vector_sqlite_vec`` resolves through a
#: ``sys.modules`` alias to that module -- see that module and
#: ``test_vector_sqlite_vec_alias_is_the_same_module_object`` below.  The
#: manifest discovery helper is not an entry either: it lives in
#: ``engrava.infrastructure.extension_discovery`` and the old
#: ``engrava.extensions.discovery`` path is an alias to it.  Dreaming is not an
#: entry: the composition root resolves ``DreamingConfig.implementation`` by
#: dotted path instead of importing the extension.
_ALLOWED_EXTENSION_CROSSINGS: frozenset[tuple[str, str]] = frozenset()


def _package_modules(package_root: Path = _PACKAGE_ROOT) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for path in sorted(package_root.rglob("*.py")):
        parts = list(path.relative_to(package_root.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join(parts)] = path
    return modules


def _resolve_relative_import(module: str, path: Path, node: ast.ImportFrom) -> str:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    parts = package.split(".")
    base = parts[: len(parts) - (node.level - 1)]
    return ".".join([*base, node.module] if node.module else base)


def _module_edges(module: str, path: Path, known: set[str]) -> set[str]:
    """Collect the ``engrava`` modules one source file names in an import.

    See the module docstring for what this static walk covers and what it
    deliberately leaves out.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    edges: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            edges.update(alias.name for alias in node.names if alias.name in known)
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_relative_import(module, path, node) if node.level else node.module
            if target is None:
                continue
            if target in known:
                edges.add(target)
            edges.update(
                f"{target}.{alias.name}"
                for alias in node.names
                if f"{target}.{alias.name}" in known
            )
    return edges


def _import_graph(package_root: Path = _PACKAGE_ROOT) -> dict[str, set[str]]:
    modules = _package_modules(package_root)
    known = set(modules)
    return {name: _module_edges(name, path, known) for name, path in modules.items()}


def _is_extension(module: str) -> bool:
    return module == "engrava.extensions" or module.startswith("engrava.extensions.")


def _infrastructure_modules(graph: dict[str, set[str]]) -> list[str]:
    return sorted(
        name
        for name in graph
        if name == "engrava.infrastructure" or name.startswith("engrava.infrastructure.")
    )


def _reachable_from_infrastructure(graph: dict[str, set[str]]) -> set[str]:
    """Walk outward from every infrastructure module, stopping at extensions.

    Traversal does not continue *through* an extension module: once the
    boundary is crossed the edge has already been recorded, and whatever an
    extension imports afterwards is not an infrastructure dependency.
    """
    seeds = _infrastructure_modules(graph)
    seen = set(seeds)
    queue = deque(seeds)
    while queue:
        current = queue.popleft()
        if _is_extension(current):
            continue
        for target in graph[current]:
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def _route_from_infrastructure(graph: dict[str, set[str]], target: str) -> list[str]:
    parents: dict[str, str] = {}
    seeds = _infrastructure_modules(graph)
    seen = set(seeds)
    queue = deque(seeds)
    while queue:
        current = queue.popleft()
        if current == target:
            route = [current]
            while route[-1] in parents:
                route.append(parents[route[-1]])
            return list(reversed(route))
        if _is_extension(current):
            continue
        for neighbour in sorted(graph[current]):
            if neighbour not in seen:
                seen.add(neighbour)
                parents[neighbour] = current
                queue.append(neighbour)
    return [target]


def _extension_crossings(graph: dict[str, set[str]]) -> set[tuple[str, str]]:
    return {
        (source, target)
        for source in _reachable_from_infrastructure(graph)
        if not _is_extension(source)
        for target in graph[source]
        if _is_extension(target)
    }


def _describe_boundary_drift(
    graph: dict[str, set[str]],
    unexpected: AbstractSet[tuple[str, str]],
    stale: AbstractSet[tuple[str, str]],
) -> str:
    lines = [
        f"new infrastructure -> extension edge: {source} -> {target}"
        f"\n    reached as: {' -> '.join([*_route_from_infrastructure(graph, source), target])}"
        for source, target in sorted(unexpected)
    ]
    lines += [
        f"allow-listed edge no longer exists, delete it from the allow-list: {source} -> {target}"
        for source, target in sorted(stale)
    ]
    return "\n".join(lines)


def _import_drift(graph: dict[str, set[str]], allowed: frozenset[tuple[str, str]]) -> str:
    crossings = _extension_crossings(graph)
    return _describe_boundary_drift(graph, crossings - allowed, allowed - crossings)


def test_the_import_allow_list_is_empty() -> None:
    assert not _ALLOWED_EXTENSION_CROSSINGS


def test_infrastructure_reaches_extensions_only_through_allowed_edges() -> None:
    drift = _import_drift(_import_graph(), _ALLOWED_EXTENSION_CROSSINGS)
    assert not drift, f"the infrastructure -> extension boundary moved:\n{drift}"


def test_the_composition_root_is_reached_only_from_the_sqlite_facade_and_imports_no_extension() -> (
    None
):
    graph = _import_graph()
    assert _COMPOSITION_ROOT in graph[_COMPOSITION_ENTRY]

    importers = sorted(name for name, targets in graph.items() if _COMPOSITION_ROOT in targets)
    assert importers == [_COMPOSITION_ENTRY]

    assert sorted(target for target in graph[_COMPOSITION_ROOT] if _is_extension(target)) == []

    dreaming_importers = sorted(
        name
        for name in _reachable_from_infrastructure(graph)
        if not _is_extension(name)
        and any(target.startswith("engrava.extensions.dreaming") for target in graph[name])
    )
    assert dreaming_importers == []


# ------------------------------------------------------------------
# Declared dotted paths: the string scan
# ------------------------------------------------------------------

#: A dotted path (or ``module:attribute`` entry point) into an extension
#: implementation, or the ``engrava.extensions.`` prefix of one built at run
#: time.  The bare entry-point group name ``engrava.extensions`` is not a path
#: into an implementation and does not match.
_EXTENSION_PATH = re.compile(r"engrava\.extensions\.([A-Za-z_][\w.]*)?(:[A-Za-z_]\w*)?")

#: Every dotted path into ``engrava.extensions`` that ``engrava.config`` or
#: infrastructure may carry as data, as ``(module, string)``: a declared
#: default is a declaration, not a dependency, and listing it here is what
#: makes it visible.  Extending this set is an architecture decision, not a
#: test fix.
_DECLARED_EXTENSION_PATHS: frozenset[tuple[str, str]] = frozenset(
    {("engrava.config", "engrava.extensions.dreaming.DreamingExtension")}
)


def _scanned_modules(graph: dict[str, set[str]]) -> list[str]:
    """Return the modules whose string constants the scan reads.

    Everything reachable from infrastructure, plus ``engrava.config`` by name
    so it stays covered if infrastructure ever stops importing it.  Extension
    modules are the target of the boundary, not part of it.
    """
    names = _reachable_from_infrastructure(graph) | ({"engrava.config"} & graph.keys())
    return sorted(name for name in names if not _is_extension(name))


def _extension_path_strings(
    graph: dict[str, set[str]], modules: dict[str, Path]
) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for name in _scanned_modules(graph):
        tree = ast.parse(modules[name].read_text(encoding="utf-8"))
        found.update(
            (name, node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _EXTENSION_PATH.fullmatch(node.value)
        )
    return found


def _path_drift(found: set[tuple[str, str]], declared: frozenset[tuple[str, str]]) -> str:
    lines = [
        f"undeclared dotted path into engrava.extensions: {module}: {text!r}"
        for module, text in sorted(found - declared)
    ]
    lines += [
        f"declared dotted path no longer exists, delete it from the list: {module}: {text!r}"
        for module, text in sorted(declared - found)
    ]
    return "\n".join(lines)


def test_config_and_infrastructure_carry_only_the_declared_extension_paths() -> None:
    found = _extension_path_strings(_import_graph(), _package_modules())

    drift = _path_drift(found, _DECLARED_EXTENSION_PATHS)

    assert not drift, f"the dotted paths into engrava.extensions moved:\n{drift}"


def test_the_declared_path_is_the_dreaming_default_and_resolves_to_the_extension() -> None:
    ((module, path),) = _DECLARED_EXTENSION_PATHS

    assert module == "engrava.config"
    assert DreamingConfig().implementation == path
    module_path, _, name = path.rpartition(".")
    assert (
        getattr(importlib.import_module(module_path), name) is dreaming_extension.DreamingExtension
    )


# A synthetic ``engrava`` package, so the checks above can be shown to fail:
# the real tree is clean, and a check that is never seen failing proves nothing.

_CLEAN_TREE = {
    "__init__.py": "",
    "config.py": 'DEFAULT = "engrava.extensions.thing.Thing"\nGROUP = "engrava.extensions"\n',
    "extensions/__init__.py": "",
    "extensions/thing.py": "class Thing: ...\n",
    "infrastructure/__init__.py": "",
    "infrastructure/store.py": "from engrava import config\n",
    "cli.py": 'ELSEWHERE = "engrava.extensions.thing.Thing"\n',
}
_CLEAN_DECLARED = frozenset({("engrava.config", "engrava.extensions.thing.Thing")})


def _synthetic_report(
    tmp_path: Path,
    changes: dict[str, str],
    *,
    allowed: frozenset[tuple[str, str]] = frozenset(),
    declared: frozenset[tuple[str, str]] = _CLEAN_DECLARED,
) -> str:
    package = tmp_path / "engrava"
    for relative, source in {**_CLEAN_TREE, **changes}.items():
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    graph = _import_graph(package)
    found = _extension_path_strings(graph, _package_modules(package))
    return "\n".join(
        part for part in (_import_drift(graph, allowed), _path_drift(found, declared)) if part
    )


def test_the_checks_accept_a_clean_tree(tmp_path: Path) -> None:
    assert _synthetic_report(tmp_path, {}) == ""


_STORE = "engrava.infrastructure.store"
_THING = "engrava.extensions.thing"
_NEW_EDGE = "new infrastructure -> extension edge: "
_UNDECLARED = "undeclared dotted path into engrava.extensions: "
_STALE_PATH = "declared dotted path no longer exists, delete it from the list: "
_THING_DEFAULT = 'DEFAULT = "engrava.extensions.thing.Thing"\n'
_CASES = {
    "a new import in infrastructure": (
        {"infrastructure/store.py": "from engrava.extensions import thing\n"},
        f"{_NEW_EDGE}{_STORE} -> {_THING}",
    ),
    "a new deferred import": (
        {"infrastructure/store.py": "def f():\n    import engrava.extensions.thing\n"},
        f"{_NEW_EDGE}{_STORE} -> {_THING}",
    ),
    "a new import in config": (
        {"config.py": f"import engrava.extensions.thing\n{_THING_DEFAULT}"},
        f"{_NEW_EDGE}engrava.config -> {_THING}",
    ),
    "a new dotted-path string in infrastructure": (
        {"infrastructure/store.py": 'PATH = "engrava.extensions.other.Other"\n'},
        f"{_UNDECLARED}{_STORE}: 'engrava.extensions.other.Other'",
    ),
    "a new entry-point string in config": (
        {"config.py": f'{_THING_DEFAULT}B = "engrava.extensions.x:Y"\n'},
        f"{_UNDECLARED}engrava.config: 'engrava.extensions.x:Y'",
    ),
    "a path built at run time": (
        {"infrastructure/store.py": 'def f(n):\n    return f"engrava.extensions.{n}"\n'},
        f"{_UNDECLARED}{_STORE}: 'engrava.extensions.'",
    ),
    "a second copy of the declared string elsewhere": (
        {"infrastructure/store.py": _THING_DEFAULT},
        f"{_UNDECLARED}{_STORE}: 'engrava.extensions.thing.Thing'",
    ),
    "the declared default deleted but still listed": (
        {"config.py": 'GROUP = "engrava.extensions"\n'},
        f"{_STALE_PATH}engrava.config: 'engrava.extensions.thing.Thing'",
    ),
}


@pytest.mark.parametrize(("changes", "expected"), list(_CASES.values()), ids=list(_CASES))
def test_the_checks_fail_on_what_they_exist_to_catch(
    tmp_path: Path, changes: dict[str, str], expected: str
) -> None:
    assert expected in _synthetic_report(tmp_path, changes)


def test_an_allow_listed_edge_that_no_longer_exists_fails(tmp_path: Path) -> None:
    stale = frozenset({(_STORE, _THING)})

    report = _synthetic_report(tmp_path, {}, allowed=stale)

    assert f"allow-listed edge no longer exists, delete it from the allow-list: {_STORE}" in report


def test_an_allow_listed_edge_that_still_exists_is_accepted(tmp_path: Path) -> None:
    edge = frozenset({(_STORE, _THING)})

    report = _synthetic_report(
        tmp_path,
        {"infrastructure/store.py": "import engrava.extensions.thing\n"},
        allowed=edge,
    )

    assert report == ""


# ------------------------------------------------------------------
# Alias identity: the SQLite vector-search backend under its deprecated path
# ------------------------------------------------------------------

_OLD_VECTOR_MODULE_NAME = "engrava.extensions.vector_sqlite_vec"
_NEW_VECTOR_MODULE_NAME = "engrava.infrastructure.sqlite.vector_sqlite_vec"


@pytest.mark.filterwarnings("ignore:engrava.extensions.vector_sqlite_vec is deprecated")
def test_vector_sqlite_vec_alias_is_the_same_module_object() -> None:
    """The old import path must resolve to the *same* module object as the new one.

    This is what makes ``engrava.extensions.vector_sqlite_vec`` an alias rather
    than a re-export -- see that module's docstring for what the distinction
    protects against.
    """
    old = importlib.import_module(_OLD_VECTOR_MODULE_NAME)
    new = importlib.import_module(_NEW_VECTOR_MODULE_NAME)
    assert old is new
    assert sys.modules[_OLD_VECTOR_MODULE_NAME] is sys.modules[_NEW_VECTOR_MODULE_NAME]

    # What a "from <old path> import <symbol>" statement reads resolves to the same
    # object a caller gets from the new path. The old path is a runtime ``sys.modules``
    # alias a type checker cannot see, so it is read by attribute.
    from engrava.infrastructure.sqlite.vector_sqlite_vec import (
        SqliteVecSearchBackend as NewBackend,
    )

    symbol = "SqliteVecSearchBackend"
    assert getattr(old, symbol) is NewBackend


@pytest.mark.filterwarnings("ignore:engrava.extensions.vector_sqlite_vec is deprecated")
def test_vector_sqlite_vec_monkeypatch_via_old_path_is_observed_through_new_path() -> None:
    """A patch applied through the old path must be visible through the new one.

    This is the test a name-based re-export would fail: a re-export would
    leave a second module-like object under the old name, so a patch on its
    attribute would never be seen by code that imports and calls through the
    new path -- exactly the failure a consumer (a test, or a downstream
    package built on this one) would hit if it monkeypatches through the
    old path and expects the effect to be observed wherever the module is
    actually used.
    """
    new = importlib.import_module(_NEW_VECTOR_MODULE_NAME)
    original = new.purge_orphan_vectors
    sentinel = object()
    with patch(f"{_OLD_VECTOR_MODULE_NAME}.purge_orphan_vectors", sentinel):
        assert new.purge_orphan_vectors is sentinel
        assert importlib.import_module(_NEW_VECTOR_MODULE_NAME).purge_orphan_vectors is sentinel
    assert new.purge_orphan_vectors is original


@pytest.mark.filterwarnings("ignore:engrava.extensions.vector_sqlite_vec is deprecated")
async def test_vector_backend_logs_under_its_new_module_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The vector backend's records carry the new module name, not the deprecated one.

    The deprecated path replaces itself with the new module, so the module's
    logger is named after the new path: a deployment filtering on the new
    logger name sees the backend's warnings, and a handler on the old name sees
    nothing.  The "sqlite-vec not installed" path returns before it touches the
    connection, so no database is opened.
    """
    new = importlib.import_module(_NEW_VECTOR_MODULE_NAME)
    importlib.import_module(_OLD_VECTOR_MODULE_NAME)

    received_on_old_name: list[logging.LogRecord] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            received_on_old_name.append(record)

    old_name_logger = logging.getLogger(_OLD_VECTOR_MODULE_NAME)
    collector = _Collector(level=logging.DEBUG)
    old_name_logger.addHandler(collector)
    try:
        monkeypatch.setitem(sys.modules, "sqlite_vec", None)
        with caplog.at_level(logging.WARNING):
            loaded = await new.load_sqlite_vec(None)
    finally:
        old_name_logger.removeHandler(collector)

    assert loaded is False
    assert len(caplog.records) == 1
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "sqlite-vec not installed" in record.getMessage()
    assert record.name == _NEW_VECTOR_MODULE_NAME
    assert received_on_old_name == []


# ------------------------------------------------------------------
# Protocol signature compatibility
# ------------------------------------------------------------------

#: Members the implementation supplies as an ``@asynccontextmanager``
#: generator: ``functools.wraps`` keeps the *generator's* annotation while the
#: call returns the async context manager the protocol declares.  Each entry
#: pins both spellings, so a change to either side still fails, and the checks
#: below verify that the implementation really is such a factory -- otherwise
#: the exception could quietly cover a genuine mismatch.
_ASYNC_CONTEXT_MANAGER_MEMBERS = {
    "suspend_auto_commit": ("AbstractAsyncContextManager[None]", "AsyncIterator[None]"),
}

_VARIADIC_KINDS = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


def _declared_parameters(signature: inspect.Signature) -> list[inspect.Parameter]:
    """Return the parameters a caller supplies, i.e. everything after ``self``."""
    return list(signature.parameters.values())[1:]


def _positional_parameters(signature: inspect.Signature) -> list[inspect.Parameter]:
    return [
        parameter
        for parameter in _declared_parameters(signature)
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]


def _parameter_mismatches(
    protocol_signature: inspect.Signature,
    impl_signature: inspect.Signature,
) -> list[str]:
    mismatches: list[str] = []
    impl_positional = _positional_parameters(impl_signature)
    for index, expected in enumerate(_positional_parameters(protocol_signature)):
        actual_name = impl_positional[index].name if index < len(impl_positional) else None
        if actual_name != expected.name:
            mismatches.append(
                f"positional slot {index} is {actual_name!r}, protocol declares {expected.name!r}"
            )

    impl_parameters = {
        parameter.name: parameter for parameter in _declared_parameters(impl_signature)
    }
    for expected in _declared_parameters(protocol_signature):
        actual = impl_parameters.get(expected.name)
        if actual is None:
            mismatches.append(f"parameter {expected.name!r} is not implemented")
            continue
        if actual.kind is not expected.kind:
            mismatches.append(
                f"parameter {expected.name!r} is {actual.kind!s},"
                f" protocol declares {expected.kind!s}"
            )
        if actual.default != expected.default:
            mismatches.append(
                f"parameter {expected.name!r} defaults to {actual.default!r},"
                f" protocol declares {expected.default!r}"
            )
        if str(actual.annotation) != str(expected.annotation):
            mismatches.append(
                f"parameter {expected.name!r} is annotated {actual.annotation!r},"
                f" protocol declares {expected.annotation!r}"
            )

    declared = {parameter.name for parameter in _declared_parameters(protocol_signature)}
    mismatches += [
        f"implementation adds required parameter {parameter.name!r}"
        for parameter in impl_parameters.values()
        if parameter.name not in declared
        and parameter.default is inspect.Parameter.empty
        and parameter.kind not in _VARIADIC_KINDS
    ]
    return mismatches


def _return_annotation_mismatches(
    member: str,
    protocol_signature: inspect.Signature,
    impl_signature: inspect.Signature,
) -> list[str]:
    expected = protocol_signature.return_annotation
    actual = impl_signature.return_annotation
    exception = _ASYNC_CONTEXT_MANAGER_MEMBERS.get(member)
    if exception is not None:
        if (str(expected), str(actual)) != exception:
            return [
                (
                    f"documented return-annotation exception is stale:"
                    f" got ({str(expected)!r}, {str(actual)!r}), expected {exception!r}"
                )
            ]
        return []
    if expected is inspect.Signature.empty:
        return []
    # A protocol return type the implementation stopped declaring is drift, not
    # a comparison to skip.
    if actual is inspect.Signature.empty:
        return [f"declares no return annotation, protocol declares {expected!r}"]
    if str(expected) != str(actual):
        return [f"returns {actual!r}, protocol declares {expected!r}"]
    return []


def _callable_nature(member: object) -> str:
    """Describe how a callable delivers its result, in protocol-visible terms."""
    if inspect.iscoroutinefunction(member):
        return "a coroutine function"
    if inspect.isasyncgenfunction(member):
        return "an async generator function"
    return "a plain function"


def _async_nature_mismatches(
    member: str,
    protocol_member: object,
    implementation: object,
) -> list[str]:
    """Compare await-ability, which a signature comparison alone cannot see."""
    mismatches = []
    expected_nature = _callable_nature(protocol_member)
    actual_nature = _callable_nature(implementation)
    if expected_nature != actual_nature:
        mismatches.append(f"is {actual_nature}, protocol declares {expected_nature}")
    if member in _ASYNC_CONTEXT_MANAGER_MEMBERS:
        wrapped = getattr(implementation, "__wrapped__", None)
        if not inspect.isasyncgenfunction(wrapped):
            mismatches.append(
                "is exempted as an @asynccontextmanager factory but does not wrap"
                " an async generator"
            )
    return mismatches


def test_dreaming_store_protocol_signatures_match_the_sqlite_implementation() -> None:
    failures: dict[str, list[str]] = {}
    for member in sorted(_DREAMING_STORE_CAPABILITIES):
        implementation = getattr(sqlite_core.SqliteEngravaCore, member, None)
        if implementation is None:
            failures[member] = ["SqliteEngravaCore does not implement this capability"]
            continue
        declaration = getattr(dreaming_protocols.DreamingStoreProtocol, member)
        protocol_signature = inspect.signature(declaration)
        impl_signature = inspect.signature(implementation)
        mismatches = _parameter_mismatches(protocol_signature, impl_signature)
        mismatches += _return_annotation_mismatches(member, protocol_signature, impl_signature)
        mismatches += _async_nature_mismatches(member, declaration, implementation)
        if mismatches:
            failures[member] = mismatches
    report = "\n".join(f"{member}: {'; '.join(reasons)}" for member, reasons in failures.items())
    assert not report, f"SqliteEngravaCore drifted from DreamingStoreProtocol:\n{report}"


# ------------------------------------------------------------------
# Behaviour of the dreaming signals and helpers
# ------------------------------------------------------------------

_PARITY_CTX = DreamingContext(current_cycle=100, total_thoughts=50)


def _signal_thought(
    *,
    created_cycle: int = 0,
    updated_cycle: int = 0,
    confirmation_count: int = 0,
    confidence: float | None = None,
    access_count: int = 0,
    action_outcome_score: float | None = None,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id="parity",
        thought_type=ThoughtType.OBSERVATION,
        essence="parity candidate",
        content="parity candidate content",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=created_cycle,
        updated_cycle=updated_cycle,
        source="test",
        confirmation_count=confirmation_count,
        confidence=confidence,
        access_count=access_count,
        action_outcome_score=action_outcome_score,
    )


def test_recency_signal_scores() -> None:
    signal = RecencySignal()
    assert signal(_signal_thought(updated_cycle=100), _PARITY_CTX) == 1.0
    # A thought updated after the run cycle clamps to age zero, never above 1.0.
    assert signal(_signal_thought(updated_cycle=140), _PARITY_CTX) == 1.0
    assert signal(_signal_thought(updated_cycle=0), _PARITY_CTX) == pytest.approx(
        0.36787944117144233
    )
    assert RecencySignal(decay_rate=0.5)(
        _signal_thought(updated_cycle=98), _PARITY_CTX
    ) == pytest.approx(0.36787944117144233)


def test_staleness_signal_scores() -> None:
    signal = StalenessSignal()
    assert signal(_signal_thought(created_cycle=0, updated_cycle=0), _PARITY_CTX) == 0.0
    assert signal(_signal_thought(created_cycle=10, updated_cycle=35), _PARITY_CTX) == 0.25
    assert signal(_signal_thought(created_cycle=0, updated_cycle=100), _PARITY_CTX) == 1.0
    assert signal(_signal_thought(created_cycle=0, updated_cycle=500), _PARITY_CTX) == 1.0
    # A non-positive span is coerced to 1, so it saturates instead of dividing
    # by zero or inverting the score.
    assert StalenessSignal(max_span=0)(_signal_thought(updated_cycle=1), _PARITY_CTX) == 1.0
    assert StalenessSignal(max_span=-10)(_signal_thought(updated_cycle=1), _PARITY_CTX) == 1.0


def test_confirmation_signal_scores() -> None:
    signal = ConfirmationSignal()
    assert signal(_signal_thought(confirmation_count=0), _PARITY_CTX) == 0.0
    assert signal(_signal_thought(confirmation_count=1), _PARITY_CTX) == pytest.approx(0.2)
    assert signal(_signal_thought(confirmation_count=5), _PARITY_CTX) == 1.0
    assert signal(_signal_thought(confirmation_count=9), _PARITY_CTX) == 1.0
    for max_count in (0, -10):
        saturated = ConfirmationSignal(max_count=max_count)
        assert saturated(_signal_thought(confirmation_count=1), _PARITY_CTX) == 1.0


def test_confidence_signal_scores() -> None:
    signal = ConfidenceSignal()
    # A missing confidence is the neutral 0.5; a stored 0.0 stays 0.0.
    assert signal(_signal_thought(confidence=None), _PARITY_CTX) == 0.5
    assert signal(_signal_thought(confidence=0.0), _PARITY_CTX) == 0.0
    assert signal(_signal_thought(confidence=0.25), _PARITY_CTX) == 0.25
    assert signal(_signal_thought(confidence=1.0), _PARITY_CTX) == 1.0


def test_frequency_signal_scores() -> None:
    signal = FrequencySignal()
    assert signal(_signal_thought(access_count=0), _PARITY_CTX) == 0.0
    assert signal(_signal_thought(access_count=4), _PARITY_CTX) == pytest.approx(0.4)
    assert signal(_signal_thought(access_count=10), _PARITY_CTX) == 1.0
    assert signal(_signal_thought(access_count=25), _PARITY_CTX) == 1.0
    for max_accesses in (0, -10):
        saturated = FrequencySignal(max_accesses=max_accesses)
        assert saturated(_signal_thought(access_count=1), _PARITY_CTX) == 1.0


def test_action_outcome_signal_scores() -> None:
    signal = ActionOutcomeSignal()
    # No terminal action means no evidence, which contributes 0.0 rather than 0.5.
    assert signal(_signal_thought(action_outcome_score=None), _PARITY_CTX) == 0.0
    assert signal(_signal_thought(action_outcome_score=0.0), _PARITY_CTX) == 0.0
    assert signal(_signal_thought(action_outcome_score=0.75), _PARITY_CTX) == 0.75
    assert signal(_signal_thought(action_outcome_score=1.0), _PARITY_CTX) == 1.0


def test_cycle_signals_are_active_exactly_when_a_cycle_is_supplied() -> None:
    for name in ("recency", "staleness"):
        assert (
            default_signal_active(name, [], current_cycle=0, access_tracking_enabled=False) is True
        )
        assert (
            default_signal_active(name, [], current_cycle=None, access_tracking_enabled=True)
            is False
        )


def test_data_signals_are_active_when_any_candidate_carries_the_field() -> None:
    plain = [_signal_thought()]
    carriers = {
        "confirmation": _signal_thought(confirmation_count=1),
        # A stored 0.0 is data, so it activates the signal just like any other value.
        "confidence": _signal_thought(confidence=0.0),
        "action_outcome": _signal_thought(action_outcome_score=0.0),
    }
    for name, carrier in carriers.items():
        assert (
            default_signal_active(name, plain, current_cycle=1, access_tracking_enabled=True)
            is False
        )
        # The predicate is pool-relative: one carrier activates the whole run.
        assert (
            default_signal_active(
                name, [*plain, carrier], current_cycle=1, access_tracking_enabled=True
            )
            is True
        )


def test_frequency_signal_needs_both_tracking_and_a_recorded_access() -> None:
    accessed = [_signal_thought(access_count=1)]
    assert (
        default_signal_active("frequency", accessed, current_cycle=1, access_tracking_enabled=False)
        is False
    )
    assert (
        default_signal_active(
            "frequency", [_signal_thought()], current_cycle=1, access_tracking_enabled=True
        )
        is False
    )
    assert (
        default_signal_active("frequency", accessed, current_cycle=1, access_tracking_enabled=True)
        is True
    )


def test_unknown_signal_name_is_rejected() -> None:
    with pytest.raises(KeyError, match="not a default signal"):
        default_signal_active("nope", [], current_cycle=1, access_tracking_enabled=True)


def test_centroid_edge_cases() -> None:
    with pytest.raises(ValueError, match="at least one member vector"):
        compute_centroid([])
    assert compute_centroid([[3.0, 4.0]]) == pytest.approx([0.6, 0.8])
    # Any positive magnitude is rescaled to unit length, shorter ones included.
    assert compute_centroid([[0.3, 0.4]]) == pytest.approx([0.6, 0.8])
    # A zero mean is returned unchanged instead of dividing by zero.
    assert compute_centroid([[0.0, 0.0, 0.0]]) == [0.0, 0.0, 0.0]
    assert compute_centroid([[1.0, 0.0], [-1.0, 0.0]]) == [0.0, 0.0]
    # Each member counts by direction: [1, 1] is scaled to unit length first, so the
    # centroid bisects the two directions (22.5 degrees), not the raw mean's 26.6.
    assert compute_centroid([[1.0, 0.0], [1.0, 1.0]]) == pytest.approx(
        [0.9238795325112867, 0.3826834323650898]
    )
    assert CENTROID_MODEL_NAME == "dreaming-centroid"


def test_default_signals_registry_contents_and_order() -> None:
    # Order is part of the contract: it fixes the weighting and reporting order.
    assert list(DEFAULT_SIGNALS) == [
        "recency",
        "staleness",
        "confirmation",
        "confidence",
        "frequency",
        "action_outcome",
    ]
    assert dict(DEFAULT_SIGNALS) == {
        "recency": RecencySignal,
        "staleness": StalenessSignal,
        "confirmation": ConfirmationSignal,
        "confidence": ConfidenceSignal,
        "frequency": FrequencySignal,
        "action_outcome": ActionOutcomeSignal,
    }


def test_consolidation_result_field_defaults() -> None:
    result = ConsolidationResult(candidates_evaluated=7, promoted_count=2)
    assert result.candidates_evaluated == 7
    assert result.promoted_count == 2
    assert result.promoted_ids == []
    assert result.skipped_gate_count == 0
    assert result.scores == {}
    assert result.edges_created == 0
    assert result.reflections_created == 0
    assert result.promotion_capped is False
    assert result.p1_fraction_after == 0.0
    assert result.orphans_retired == 0
    assert result.active_signal_weights == {}
    assert result.flat_signals == []

    # Each run gets its own containers; a shared default would leak across runs.
    other = ConsolidationResult(candidates_evaluated=0, promoted_count=0)
    assert result.promoted_ids is not other.promoted_ids
    assert result.scores is not other.scores
    assert result.active_signal_weights is not other.active_signal_weights
    assert result.flat_signals is not other.flat_signals
