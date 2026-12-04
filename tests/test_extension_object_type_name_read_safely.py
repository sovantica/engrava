"""An object an extension's code hands back is named in engrava's refusal as plain text.

A manifest path that resolves to something other than an ``ExtensionManifest``, and a
Dreaming implementation that builds something other than a consolidator, are refused with
a ``ConfigError`` that names the object's type. That type comes from the extension, so its
metaclass may make ``__name__`` raise or return a ``str`` subclass whose own methods raise.
The refusal is still the ``ConfigError``, with a placeholder or the plain name.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING

import pytest

from engrava._composition import compose_dreaming_consolidator
from engrava.config import ConfigError, DreamingConfig, resolve_manifests
from tests._hostile_exception_names import UNAVAILABLE, NameRaises, SubNamed, armed

if TYPE_CHECKING:
    from collections.abc import Callable

_MODULE = "_engrava_hostile_object_names"


class _Plain:
    """An ordinary object that is neither a manifest nor a consolidator."""


#: Plain classes built with the helper's metaclasses: not exceptions, the same names.
_NameRaisesObject = type(NameRaises)("NameRaisesObject", (), {})
_SubNamedObject = type(SubNamed)("SubNamedObject", (), {})

#: Each object's class and the name the refusal gives for it.
_OBJECTS = pytest.mark.parametrize(
    ("make", "expected"),
    [(_Plain, "_Plain"), (_NameRaisesObject, UNAVAILABLE), (_SubNamedObject, "SubNamed")],
    ids=["ordinary", "name_raises", "name_is_a_str_subclass"],
)


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """An importable module the tests put their objects in."""
    mod = types.ModuleType(_MODULE)
    monkeypatch.setitem(sys.modules, _MODULE, mod)
    return mod


@_OBJECTS
def test_a_manifest_path_that_is_not_a_manifest_names_its_type_as_plain_text(
    module: types.ModuleType, make: Callable[[], object], expected: str
) -> None:
    module.THING = make()  # type: ignore[attr-defined]
    path = f"{_MODULE}:THING"

    with armed(), pytest.raises(ConfigError) as caught:
        resolve_manifests([path])

    assert str(caught.value) == f"Manifest {path!r} is {expected!r}, expected ExtensionManifest"


@_OBJECTS
def test_a_dreaming_implementation_that_builds_no_consolidator_names_its_type_as_plain_text(
    module: types.ModuleType, make: Callable[[], object], expected: str
) -> None:
    module.build = lambda _config: make()  # type: ignore[attr-defined]
    path = f"{_MODULE}.build"

    with armed(), pytest.raises(ConfigError) as caught:
        compose_dreaming_consolidator(DreamingConfig(enabled=True, implementation=path))

    assert str(caught.value) == (
        f"Dreaming implementation {path!r} built {expected!r}, which is not a consolidator "
        "(it needs an async run_consolidation(store, current_cycle) method)"
    )
