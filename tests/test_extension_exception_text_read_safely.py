"""Engrava reads the text of an exception that extension code raised without running it twice.

When engrava imports or calls code it was configured to load (an entry point, a hooks module or
class, a manifest factory, a dreaming implementation, a package of migration files) and that code
raises, engrava wraps the exception in its own error and puts the exception's text into the
message. The text is the exception's own ``__str__``, which the extension wrote: one that raises
would replace engrava's error with its own. Each site reads the text through ``_exception_text``.

Every site is driven through real code: a throwaway package on ``sys.path`` holds the module that
raises, so the import system, ``getattr`` and the call are the ones engrava makes. Each site runs
three kinds of exception:

* ``ordinary``: the message is exactly what it was before (the exception's own text);
* ``str_raises``: engrava raises its own error, whose message carries ``<str() raised>`` and whose
  cause is the extension's exception;
* ``corrupt``: an exception whose ``__str__`` raises ``CorruptRecordError`` propagates that
  ``CorruptRecordError``, as the guarded reader does everywhere else.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from engrava import ConfigError, CorruptRecordError, DefaultEngravaHooks, ExtensionManifest
from engrava._composition import compose_dreaming_consolidator
from engrava.config import DreamingConfig, resolve_hooks, resolve_manifests
from engrava.domain.exceptions import ExtensionMigrationError
from engrava.infrastructure.extension_discovery import discover_manifests
from engrava.infrastructure.sqlite.extension_migrations import _read_migration_sql
from tests._throwaway_distribution import PACKAGE, entry_target, installed_distribution

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

KINDS = pytest.mark.parametrize("kind", ["ordinary", "str_raises", "corrupt"])

_STR_BODY = {
    "ordinary": "    pass\n",
    "str_raises": '    def __str__(self):\n        raise RuntimeError("str exploded")\n',
    "corrupt": '    def __str__(self):\n        raise CorruptRecordError("thought", "t-1")\n',
}
_TEXT = {"ordinary": "boom text", "str_raises": "<str() raised>"}

_MIGRATION_PACKAGE = "engrava_hostile_migration_package"
_GROUP = "engrava.extensions"


def _prelude(kind: str, base: str = "Exception") -> str:
    """Source that defines ``Boom``, an exception of *kind*, and ``make()``, which builds one."""
    return (
        "from engrava import CorruptRecordError\n\n\n"
        f"class Boom({base}):\n{_STR_BODY[kind]}\n\n"
        "def make():\n    return Boom('boom text')\n"
    )


class _Extension:
    """A throwaway package that is importable while a test runs."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write(self, module: str, source: str) -> str:
        """Write *module* into the package and return its dotted name."""
        (self.root / PACKAGE / f"{module}.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()
        return f"{PACKAGE}.{module}"

    def write_migration_package(self, source: str) -> None:
        """Write a package of its own whose import runs *source*."""
        package = self.root / _MIGRATION_PACKAGE
        package.mkdir()
        (package / "__init__.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()


@pytest.fixture
def extension(tmp_path: Path) -> Iterator[_Extension]:
    """The package, with one entry point named ``hostile`` that targets ``entry:target``."""
    root = tmp_path / "site"
    root.mkdir()
    entries = [("hostile", entry_target("target", module="entry"))]
    with installed_distribution(root, entries, group=_GROUP):
        try:
            yield _Extension(root)
        finally:
            for name in [
                n
                for n in sys.modules
                if n == _MIGRATION_PACKAGE or n.startswith(_MIGRATION_PACKAGE)
            ]:
                del sys.modules[name]


def _expect(
    kind: str,
    error_type: type[Exception],
    prefix: str,
    call: Callable[[], object],
    *,
    lead: str = "",
) -> None:
    """Run *call* and check what each kind of exception makes of it.

    The message is exactly ``lead``, ``prefix`` and the exception's text (or the placeholder).
    """
    if kind == "corrupt":
        with pytest.raises(CorruptRecordError):
            call()
        return
    with pytest.raises(error_type) as caught:
        call()
    assert str(caught.value) == f"{lead}{prefix}{_TEXT[kind]}"
    assert type(caught.value.__cause__).__name__ == "Boom"


# ---------------------------------------------------------------------------
# An entry point's load or factory (discover_manifests, strict)
# ---------------------------------------------------------------------------


class TestAnEntryPoint:
    PREFIX = "Failed to load extension manifest 'hostile' from group 'engrava.extensions': "

    @KINDS
    def test_a_module_that_raises_on_import(self, extension: _Extension, kind: str) -> None:
        extension.write("entry", f"{_prelude(kind)}\nraise make()\n")

        _expect(kind, ConfigError, self.PREFIX, lambda: discover_manifests(strict=True))

    @KINDS
    def test_a_factory_that_raises(self, extension: _Extension, kind: str) -> None:
        extension.write("entry", f"{_prelude(kind)}\ndef target():\n    raise make()\n")

        _expect(kind, ConfigError, self.PREFIX, lambda: discover_manifests(strict=True))


# ---------------------------------------------------------------------------
# The dreaming implementation (the composition root)
# ---------------------------------------------------------------------------


def _compose(path: str) -> Callable[[], object]:
    return lambda: compose_dreaming_consolidator(DreamingConfig(enabled=True, implementation=path))


class TestTheDreamingImplementation:
    @KINDS
    def test_its_import_raises(self, extension: _Extension, kind: str) -> None:
        module = extension.write("imported", f"{_prelude(kind)}\nraise make()\n")
        path = f"{module}.Factory"

        _expect(
            kind,
            ConfigError,
            f"Cannot import dreaming implementation {path!r}: ",
            _compose(path),
        )

    @KINDS
    def test_reading_its_attribute_raises(self, extension: _Extension, kind: str) -> None:
        source = (
            f"{_prelude(kind)}\n"
            "def __getattr__(name):\n"
            "    if name == 'Factory':\n"
            "        raise make()\n"
            "    raise AttributeError(name)\n"
        )
        path = f"{extension.write('lazy', source)}.Factory"

        _expect(
            kind,
            ConfigError,
            f"Cannot read dreaming implementation {path!r}: ",
            _compose(path),
        )

    @KINDS
    def test_its_factory_raises(self, extension: _Extension, kind: str) -> None:
        source = f"{_prelude(kind)}\ndef Factory(config):\n    raise make()\n"
        path = f"{extension.write('factory', source)}.Factory"

        _expect(
            kind,
            ConfigError,
            f"Cannot build dreaming implementation {path!r}: ",
            _compose(path),
        )


# ---------------------------------------------------------------------------
# The hooks module and class (resolve_hooks)
# The manifest factory and module (resolve_manifests)
# ---------------------------------------------------------------------------


class TestTheHooksClass:
    @KINDS
    def test_its_module_raises_an_import_error(self, extension: _Extension, kind: str) -> None:
        module = extension.write("hooks_import", f"{_prelude(kind, 'ImportError')}\nraise make()\n")

        _expect(
            kind,
            ConfigError,
            f"Cannot import hooks module {module!r}: ",
            lambda: resolve_hooks(f"{module}.Hooks"),
        )

    @KINDS
    def test_its_constructor_raises(self, extension: _Extension, kind: str) -> None:
        source = f"{_prelude(kind)}\nclass Hooks:\n    def __init__(self):\n        raise make()\n"
        path = f"{extension.write('hooks_class', source)}.Hooks"

        _expect(
            kind,
            ConfigError,
            f"Cannot instantiate hooks class {path!r}: ",
            lambda: resolve_hooks(path),
        )


class TestTheManifest:
    @KINDS
    def test_its_factory_raises(self, extension: _Extension, kind: str) -> None:
        source = f"{_prelude(kind)}\ndef build():\n    raise make()\n"
        path = f"{extension.write('manifest_factory', source)}:build"

        _expect(
            kind,
            ConfigError,
            f"Cannot call manifest factory {path!r}: ",
            lambda: resolve_manifests([path]),
        )

    @KINDS
    def test_its_module_raises_an_import_error(self, extension: _Extension, kind: str) -> None:
        source = f"{_prelude(kind, 'ImportError')}\nraise make()\n"
        module = extension.write("manifest_import", source)

        _expect(
            kind,
            ConfigError,
            f"Cannot import manifest module {module!r}: ",
            lambda: resolve_manifests([f"{module}:build"]),
        )


# ---------------------------------------------------------------------------
# The package that holds migration files (importing it raises)
# ---------------------------------------------------------------------------


class TestAMigrationPackage:
    @KINDS
    def test_importing_the_package_raises(self, extension: _Extension, kind: str) -> None:
        extension.write_migration_package(f"{_prelude(kind)}\nraise make()\n")
        hooks_class = type(
            "Hooks", (DefaultEngravaHooks,), {"__module__": f"{_MIGRATION_PACKAGE}.hooks"}
        )
        manifest = ExtensionManifest(name="hostile", version="1.0.0", hooks_class=hooks_class)

        _expect(
            kind,
            ExtensionMigrationError,
            f"Cannot read migration file 'migrations/001.sql' from package "
            f"{_MIGRATION_PACKAGE!r}: ",
            lambda: _read_migration_sql(manifest, Path("migrations/001.sql")),
            lead="[extension='hostile', file='001.sql'] ",
        )


# ---------------------------------------------------------------------------
# discover_manifests reads the type name of a yielded object as plain text
# ---------------------------------------------------------------------------

_HOSTILE_NAME_MODULE = """\
class _Name(str):
    def __repr__(self):
        raise RuntimeError("repr of the name exploded")

    def __format__(self, spec):
        raise RuntimeError("format of the name exploded")


class _Meta(type):
    @property
    def __name__(cls):
        return NAME


class Weird(metaclass=_Meta):
    pass


target = Weird()
"""


class TestAYieldedObjectWhoseClassNameIsNotPlainText:
    MESSAGE = "Entry point 'hostile' in group 'engrava.extensions' yielded 'Weird' instead of "

    def test_a_str_subclass_with_a_raising_repr_is_a_config_error_when_strict(
        self, extension: _Extension
    ) -> None:
        extension.write("entry", _HOSTILE_NAME_MODULE.replace("NAME", "_Name('Weird')"))

        with pytest.raises(ConfigError) as caught:
            discover_manifests(strict=True)

        assert str(caught.value) == f"{self.MESSAGE}an ExtensionManifest"

    def test_it_is_skipped_with_a_warning_when_not_strict(
        self, extension: _Extension, caplog: pytest.LogCaptureFixture
    ) -> None:
        extension.write("entry", _HOSTILE_NAME_MODULE.replace("NAME", "_Name('Weird')"))

        with caplog.at_level(logging.WARNING):
            found = discover_manifests(strict=False)

        assert found == []
        [record] = [r for r in caplog.records if "yielded" in r.getMessage()]
        assert record.getMessage() == f"{self.MESSAGE}an ExtensionManifest; skipping."
        assert type(record.args[2]) is str  # type: ignore[index]

    def test_a_name_that_is_not_text_is_a_load_failure_when_strict(
        self, extension: _Extension
    ) -> None:
        extension.write("entry", _HOSTILE_NAME_MODULE.replace("NAME", "42"))

        with pytest.raises(ConfigError, match=r"^Failed to load extension manifest 'hostile'"):
            discover_manifests(strict=True)

    def test_a_name_that_is_not_text_is_skipped_when_not_strict(
        self, extension: _Extension, caplog: pytest.LogCaptureFixture
    ) -> None:
        extension.write("entry", _HOSTILE_NAME_MODULE.replace("NAME", "42"))

        with caplog.at_level(logging.WARNING):
            found = discover_manifests(strict=False)

        assert found == []
        assert [r for r in caplog.records if "Failed to load extension manifest" in r.getMessage()]
