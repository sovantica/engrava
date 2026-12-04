"""A throwaway installed distribution that declares ``engrava.extensions`` entry points.

Not a test module.  ``installed_distribution`` writes a package and a
``*.dist-info`` directory under a caller-supplied directory and puts that
directory on ``sys.path`` for the duration of a ``with`` block, which is all
``importlib.metadata`` needs to see the entry points.  Nothing is installed
into the interpreter's environment, and the package's modules are dropped from
``sys.modules`` afterwards so one test cannot see another's.

The package carries ready-made entry-point targets: two manifest instances
(``FIRST``, ``SECOND``), a manifest factory (``make_manifest``), and the three
ways of being broken -- a module that raises on import (``broken:X``), a
factory that raises (``make_failure``), and a value that is not a manifest
(``NUMBER``, ``make_text``).
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import textwrap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

DEFAULT_GROUP = "engrava.extensions"
OTHER_GROUP = "engrava.fixture_group"
PACKAGE = "engrava_fixture_distribution"
DIST_NAME = "engrava-fixture-distribution"

_MANIFESTS_SOURCE = textwrap.dedent(
    '''\
    """Entry-point targets for the throwaway distribution."""

    from engrava import DefaultEngravaHooks, ExtensionManifest

    FIRST = ExtensionManifest(
        name="fixture-first", version="1.0.0", hooks_class=DefaultEngravaHooks
    )
    SECOND = ExtensionManifest(
        name="fixture-second", version="2.0.0", hooks_class=DefaultEngravaHooks
    )
    NUMBER = 42


    def make_manifest():
        return ExtensionManifest(
            name="fixture-made", version="3.0.0", hooks_class=DefaultEngravaHooks
        )


    def make_text():
        return "not a manifest"


    def make_failure():
        raise RuntimeError("factory exploded")
    '''
)

_BROKEN_SOURCE = 'raise RuntimeError("module exploded on import")\n'


def entry_target(attribute: str, module: str = "manifests") -> str:
    """Return the ``module:attribute`` value of an entry point into the package."""
    return f"{PACKAGE}.{module}:{attribute}"


@contextlib.contextmanager
def installed_distribution(
    root: Path,
    entries: Sequence[tuple[str, str]],
    *,
    group: str = DEFAULT_GROUP,
) -> Iterator[None]:
    """Make a distribution declaring *entries* in *group* importable.

    Args:
        root: Empty directory the package and its ``dist-info`` are written to.
        entries: ``(name, value)`` entry points, in the order they are declared.
        group: The entry-point group the entries belong to.

    Yields:
        Nothing; the distribution is visible to ``importlib.metadata`` and to
        the import system while the block runs.

    """
    package_dir = root / PACKAGE
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "manifests.py").write_text(_MANIFESTS_SOURCE, encoding="utf-8")
    (package_dir / "broken.py").write_text(_BROKEN_SOURCE, encoding="utf-8")
    dist_info = root / f"{PACKAGE}-1.0.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {DIST_NAME}\nVersion: 1.0.0\n", encoding="utf-8"
    )
    lines = [f"[{group}]", *(f"{name} = {value}" for name, value in entries)]
    (dist_info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path.remove(str(root))
        importlib.invalidate_caches()
        for name in [n for n in sys.modules if n == PACKAGE or n.startswith(f"{PACKAGE}.")]:
            del sys.modules[name]
