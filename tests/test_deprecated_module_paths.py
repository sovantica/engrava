"""A module with a deprecated alias keeps resolving through that import path.

Two modules live in ``engrava.infrastructure`` and stay importable from
``engrava.extensions``: the manifest discovery helper and the sqlite-vec backend.
Each old path is a
``sys.modules`` alias -- the very same module object, so a patch applied through
either path is observed through the other -- and importing it emits one
``DeprecationWarning`` naming the new path.  ``import engrava`` itself must not
touch either old path.

The warning is counted in a fresh interpreter: in a long-running test session
the module is usually imported already and the import would run nothing.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import warnings
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

if TYPE_CHECKING:
    from types import ModuleType

#: ``(old path, new path, a public attribute to patch)`` of every module with an alias.
_RELOCATED = {
    "discovery": (
        "engrava.extensions.discovery",
        "engrava.infrastructure.extension_discovery",
        "discover_manifests",
    ),
    "vector": (
        "engrava.extensions.vector_sqlite_vec",
        "engrava.infrastructure.sqlite.vector_sqlite_vec",
        "purge_orphan_vectors",
    ),
}

# Imports the old path inside a recording block, then the old path again, and
# reports every warning the first import raised and whether the two paths are
# one module object.  ``engrava`` is imported beforehand so the block holds only
# what importing the old path itself does.
_PROBE = """
import importlib, json, sys, warnings
old_name, new_name = sys.argv[1:]
import engrava
with warnings.catch_warnings(record=True) as first:
    warnings.simplefilter("always")
    old = __import__(old_name, fromlist=["_"])
with warnings.catch_warnings(record=True) as second:
    warnings.simplefilter("always")
    __import__(old_name, fromlist=["_"])
new = importlib.import_module(new_name)
print(json.dumps({
    "first": [
        {"category": w.category.__name__, "message": str(w.message), "filename": w.filename}
        for w in first
    ],
    "second": len(second),
    "same_object": old is new and sys.modules[old_name] is sys.modules[new_name],
}))
"""


def _fresh(*arguments: str) -> subprocess.CompletedProcess[str]:
    search_path = os.pathsep.join(entry for entry in sys.path if entry)
    return subprocess.run(  # noqa: S603 -- fixed argv, no shell, our own probe source
        [sys.executable, *arguments],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": search_path},
    )


def _import_quietly(name: str) -> ModuleType:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return importlib.import_module(name)


def test_importing_the_package_raises_no_warning() -> None:
    completed = _fresh("-W", "error", "-c", "import engrava")

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(("old", "new", "attribute"), _RELOCATED.values(), ids=list(_RELOCATED))
def test_the_new_path_imports_without_a_warning(old: str, new: str, attribute: str) -> None:
    completed = _fresh("-W", "error", "-c", f"import {new}")

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(("old", "new", "attribute"), _RELOCATED.values(), ids=list(_RELOCATED))
def test_the_first_import_of_the_old_path_warns_once_and_names_the_new_path(
    old: str, new: str, attribute: str
) -> None:
    completed = _fresh("-c", _PROBE, old, new)

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert [w["category"] for w in report["first"]] == ["DeprecationWarning"]
    assert new in report["first"][0]["message"]
    assert old in report["first"][0]["message"]
    # Attributed to the importing script, not to the import machinery.
    assert report["first"][0]["filename"] == "<string>"
    assert report["second"] == 0
    assert report["same_object"] is True


@pytest.mark.parametrize(("old", "new", "attribute"), _RELOCATED.values(), ids=list(_RELOCATED))
def test_the_old_and_the_new_path_are_one_module_object(old: str, new: str, attribute: str) -> None:
    old_module = _import_quietly(old)
    new_module = importlib.import_module(new)

    assert old_module is new_module
    assert sys.modules[old] is sys.modules[new]


@pytest.mark.parametrize(("old", "new", "attribute"), _RELOCATED.values(), ids=list(_RELOCATED))
def test_a_patch_through_either_path_is_observed_through_the_other(
    old: str, new: str, attribute: str
) -> None:
    old_module = _import_quietly(old)
    new_module = importlib.import_module(new)
    original = getattr(new_module, attribute)
    sentinel = object()

    with patch(f"{old}.{attribute}", sentinel):
        assert getattr(new_module, attribute) is sentinel
    assert getattr(new_module, attribute) is original
    with patch(f"{new}.{attribute}", sentinel):
        assert getattr(old_module, attribute) is sentinel
    assert getattr(old_module, attribute) is original
